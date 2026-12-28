"""Rollout loop: drive an ``Episode`` with a ``GuiAgent`` and record everything.

``Rollout`` drives one episode one model reply at a time; ``run_episode``
feeds it from the agent's own model (evaluation and SFT rollouts) and the
environment server feeds it from a remote trainer. ``BatchRunner`` runs many task specs sequentially against one
benchmark session, checkpoints ``batch.json`` after each episode, and can
resume a run from its saved ``tasks.json``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from solvebind.agent.agent import GuiAgent, InvalidModelOutput, PendingCall
from solvebind.benchmark import BenchmarkSession
from solvebind.datatypes import (
    TERMINATION_ERROR,
    TERMINATION_INVALID,
    TERMINATION_STEP_BUDGET,
    TERMINATION_TIMEOUT,
    TaskSpec,
)
from solvebind.episode import Episode, EpisodeConfig
from solvebind.metrics import EpisodeModelMeter, PricingConfig, activate_model_meter
from solvebind.trajectory import (
    EPISODE_FILENAME,
    EPISODE_SCHEMA,
    PARTIAL_FILENAME,
    TrajectoryWriter,
    episode_markdown,
    write_json,
)


@dataclass(frozen=True)
class RunConfig:
    max_invalid_outputs: int = 3
    timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        if self.max_invalid_outputs < 1:
            raise ValueError("max_invalid_outputs must be at least 1")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


def run_episode(
    agent: GuiAgent,
    episode: Episode,
    *,
    config: RunConfig | None = None,
    pricing: PricingConfig | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one episode to completion with the agent's own model."""

    rollout = Rollout(agent, episode, config=config, pricing=pricing, metadata=metadata)
    with activate_model_meter(rollout.meter):
        rollout.start()
        while not rollout.done:
            pending = rollout.pending
            assert pending is not None
            try:
                text, usage = agent.complete(pending)
            except Exception as exc:
                rollout.fail(exc)
                break
            rollout.submit(text, usage)
    assert rollout.result is not None
    return rollout.result


class Rollout:
    """One episode driven one model reply at a time.

    ``start`` resets the environment and prepares the first prompt;
    ``pending`` is the prompt waiting for a reply; ``submit`` parses the
    reply, executes it, records the step, and prepares the next prompt or
    finishes. ``run_episode`` calls the model locally; the environment
    server hands ``pending`` to a remote trainer. Both write the same
    ``trajectory.jsonl`` and ``episode.json``.
    """

    def __init__(
        self,
        agent: GuiAgent,
        episode: Episode,
        *,
        config: RunConfig | None = None,
        pricing: PricingConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.agent = agent
        self.episode = episode
        self.config = config or RunConfig()
        self.meter = EpisodeModelMeter(pricing or PricingConfig())
        self.metadata = dict(metadata or {})
        self.steps: list[dict[str, Any]] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.counters = {"model_calls": 0, "invalid_outputs": 0, "rejected_actions": 0}
        self.termination = TERMINATION_STEP_BUDGET
        self.error = ""
        self.observation: Any = None
        self.pending: PendingCall | None = None
        self.result: dict[str, Any] | None = None
        self.last: dict[str, Any] = {}
        self.started = time.monotonic()
        spec = episode.spec
        self.output_dir = episode.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.writer = TrajectoryWriter(
            self.output_dir, benchmark=spec.benchmark, task_id=spec.task_id, task_type=spec.task_type
        )
        self.partial = self.output_dir / PARTIAL_FILENAME

    @property
    def done(self) -> bool:
        return self.result is not None

    # ------------------------------------------------------------------ driving

    def start(self) -> None:
        episode = self.episode
        try:
            self.observation = episode.reset()
            assert episode.start is not None and episode.action_space is not None
            self.agent.reset(
                instruction=episode.start.instruction,
                action_space=episode.action_space,
                platform=episode.session.device.platform,
                som=episode.config.som and episode.action_space.ui_tree,
                foreground_app=episode.config.foreground_app,
            )
            write_json(self.partial, self.snapshot("running"))
            self._prepare()
        except Exception as exc:
            self.fail(exc)

    def submit(self, text: str, usage: Mapping[str, Any] | None = None) -> bool:
        """Apply one model reply; returns ``done``."""

        if self.done:
            raise RuntimeError("episode already finished")
        assert self.pending is not None
        try:
            self._submit(self.pending, text, dict(usage or {}))
        except Exception as exc:
            self.fail(exc)
        return self.done

    def abort(self, termination: str, error: str = "") -> dict[str, Any]:
        """End now (client closed the episode, idle timeout, ...)."""

        if not self.done:
            self.termination = termination
            self.error = self.error or error
            self._finalize()
        assert self.result is not None
        return self.result

    def fail(self, exc: BaseException) -> None:
        if self.done:
            return
        self.termination = TERMINATION_ERROR
        self.error = f"{type(exc).__name__}: {exc}"
        self._finalize()

    # ------------------------------------------------------------------ internals

    def _prepare(self) -> None:
        if time.monotonic() - self.started >= self.config.timeout_seconds:
            self.termination = TERMINATION_TIMEOUT
            self._finalize()
            return
        self.counters["model_calls"] += 1
        self.pending = self.agent.prepare(self.observation)

    def _add_usage(self, values: Mapping[str, Any]) -> None:
        for key in self.usage:
            self.usage[key] += int(values.get(key, 0) or 0)

    def _submit(self, pending: PendingCall, text: str, usage: dict[str, Any]) -> None:
        episode, agent, writer = self.episode, self.agent, self.writer
        observation = self.observation
        record_step = observation.step + 1
        call = self.counters["model_calls"]
        self.pending = None
        try:
            decision = agent.decide(pending, text, usage)
        except InvalidModelOutput as exc:
            self.counters["invalid_outputs"] += 1
            self._add_usage(exc.usage)
            writer.write(
                step=record_step,
                call=call,
                messages=exc.messages,
                response=exc.raw_response,
                usage=exc.usage,
                render_inputs=exc.render_inputs,
                screenshot=observation.screenshot_path,
                parsed=None,
                error=str(exc),
            )
            self.steps.append({"step": record_step, "call": call, "valid": False, "error": str(exc)[:300]})
            self.last = {"valid": False, "error": str(exc)[:300]}
            agent.observe_invalid(str(exc), record_step)
            if self.counters["invalid_outputs"] >= self.config.max_invalid_outputs:
                self.termination = TERMINATION_INVALID
                self._finalize()
                return
            self.observation = episode.note_feedback(
                "Your previous reply was not one valid JSON action "
                f"({str(exc)[:200]}). Return exactly one JSON object."
            )
            self._prepare()
            return

        self._add_usage(decision.usage)
        outcome = episode.step(decision.action)
        parsed = {
            "thought": decision.thought,
            "action": decision.action.name,
            "args": dict(decision.action.args),
        }
        if decision.memory_update:
            parsed["memory_update"] = dict(decision.memory_update)
        execution = outcome.execution
        if execution is None:  # rejected before reaching the device
            self.counters["rejected_actions"] += 1
            writer.write(
                step=record_step,
                call=call,
                messages=decision.messages,
                response=decision.raw_response,
                usage=decision.usage,
                render_inputs=decision.render_inputs,
                screenshot=observation.screenshot_path,
                parsed=parsed,
                error=f"rejected: {outcome.rejected}",
            )
            self.steps.append(
                {"step": record_step, "call": call, "valid": False, "error": f"rejected: {outcome.rejected}"}
            )
            self.last = {"valid": False, **parsed, "error": f"rejected: {outcome.rejected}"}
            agent.observe_invalid(f"rejected: {outcome.rejected}", record_step)
            if self.counters["invalid_outputs"] + self.counters["rejected_actions"] >= self.config.max_invalid_outputs:
                self.termination = TERMINATION_INVALID
                self._finalize()
                return
            self.observation = outcome.observation
            self._prepare()
            return

        agent.observe(decision, execution, record_step)
        signal = outcome.signal
        executed = {
            "ok": execution.ok,
            "error": execution.error,
            "read_only": execution.read_only,
            "resolved": dict(execution.resolved),
        }
        signal_record = (
            {"done": signal.done, "reason": signal.reason, "info": dict(signal.info)}
            if signal is not None
            else None
        )
        writer.write(
            step=record_step,
            call=call,
            messages=decision.messages,
            response=decision.raw_response,
            usage=decision.usage,
            render_inputs=decision.render_inputs,
            screenshot=observation.screenshot_path,
            parsed=parsed,
            executed=executed,
            env={"done": outcome.done, "termination": outcome.termination, "signal": signal_record},
        )
        self.steps.append(
            _compact_step(record_step, call, observation.screenshot_path, self.output_dir, decision, execution, outcome)
        )
        self.last = {
            "valid": True,
            **parsed,
            "ok": execution.ok,
            "error": execution.error,
            "signal": signal_record,
        }
        write_json(self.partial, self.snapshot("running"))
        if outcome.done:
            self.termination = outcome.termination
            self._finalize()
            return
        self.observation = outcome.observation
        self._prepare()

    def _finalize(self) -> None:
        self.pending = None
        report, score, close_error = (None, None, "")
        try:
            report, score, close_error = self.episode.close(self.termination)
        except Exception as exc:
            close_error = f"close_failed: {type(exc).__name__}: {exc}"
        if close_error and not self.error:
            self.error = close_error
        status = "error" if self.error or score is None else ("success" if score.success else "failure")
        result = self.snapshot(status, score, report)
        write_json(self.output_dir / EPISODE_FILENAME, result)
        try:
            (self.output_dir / "episode.md").write_text(episode_markdown(result), encoding="utf-8")
        except Exception:
            pass
        self.partial.unlink(missing_ok=True)
        self.result = result

    def snapshot(self, status: str, score: Any = None, report: Any = None) -> dict[str, Any]:
        episode = self.episode
        spec = episode.spec
        start = episode.start
        accounting = self.meter.snapshot()
        return {
            "schema": EPISODE_SCHEMA,
            "task": spec.to_dict(),
            "instruction": start.instruction if start else "",
            "notes": list(start.notes) if start else [],
            "task_metadata": dict(start.metadata) if start else {},
            "status": status,
            "success": bool(score.success) if score is not None else False,
            "reward": float(score.reward) if score is not None else 0.0,
            "score": (
                {"reward": score.reward, "success": score.success, "reason": score.reason, "info": dict(score.info)}
                if score is not None
                else None
            ),
            "termination": (
                {
                    "termination": report.termination,
                    "finished_by_agent": report.finished_by_agent,
                    "status": report.status,
                    "answer": report.answer,
                }
                if report is not None
                else {"termination": self.termination}
            ),
            "error": self.error,
            "episode": episode.describe() if episode.start else {},
            "device": episode.session.device.describe(),
            "agent": self.agent.describe(),
            "run": self.metadata,
            "signals": list(episode.signals),
            "capture_log": list(episode.capture_log),
            "steps": self.steps,
            "metrics": {
                "elapsed_seconds": round(time.monotonic() - self.started, 4),
                "steps": episode.steps,
                "action_steps": episode.tracker.state.action_steps,
                "tool_steps": episode.tracker.state.tool_steps,
                **self.counters,
                "model_usage": _usage(accounting, self.usage),
                "model_accounting": accounting,
            },
        }


def _compact_step(step, call, screenshot, output_dir, decision, execution, outcome) -> dict[str, Any]:
    from solvebind.trajectory import relative_path

    item: dict[str, Any] = {
        "step": step,
        "call": call,
        "valid": True,
        "screenshot": relative_path(screenshot, output_dir),
        "action": decision.action.name,
        "args": dict(decision.action.args),
        "resolved": dict(execution.resolved.get("args", {}) or {}),
        "ok": execution.ok,
        "thought": decision.thought,
    }
    if execution.resolved.get("target"):
        item["target"] = execution.resolved["target"]
    if execution.error:
        item["error"] = execution.error
    if outcome.signal is not None and (outcome.signal.done or outcome.signal.reason):
        item["signal"] = outcome.signal.reason or "done"
    repetition = (outcome.observation.state or {}).get("repetition", {}) or {}
    if repetition.get("loop_warning"):
        item["loop_warning"] = True
    if outcome.done:
        item["termination"] = outcome.termination
    return item


def _usage(accounting: Mapping[str, Any], fallback: Mapping[str, int]) -> dict[str, int]:
    tracked = (accounting.get("usage", {}) or {}).get("total", {}) or {}
    if int(tracked.get("request_count", 0) or 0) <= 0:
        return {key: int(value) for key, value in fallback.items()}
    return {
        "prompt_tokens": int(tracked.get("input_tokens", 0) or 0),
        "completion_tokens": int(tracked.get("output_tokens", 0) or 0),
        "total_tokens": int(tracked.get("total_tokens", 0) or 0),
    }


# --------------------------------------------------------------------------
# batches


BATCH_SCHEMA = "solvebind.batch/1"


class BatchRunner:
    def __init__(
        self,
        *,
        session: BenchmarkSession,
        agent_factory: Callable[[], GuiAgent],
        episode_config: EpisodeConfig | None = None,
        run_config: RunConfig | None = None,
        pricing: PricingConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
        on_episode: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.session = session
        self.agent_factory = agent_factory
        self.episode_config = episode_config or EpisodeConfig()
        self.run_config = run_config or RunConfig()
        self.pricing = pricing or PricingConfig()
        self.metadata = dict(metadata or {})
        self.on_episode = on_episode

    def run(self, specs: Sequence[TaskSpec], run_dir: Path, *, resume: bool = False) -> dict[str, Any]:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        if not resume:
            save_tasks(run_dir, specs)
        write_json(run_dir / "run_manifest.json", self.metadata)
        started = time.monotonic()
        items: list[dict[str, Any]] = []
        for spec in specs:
            episode_dir = run_dir / "episodes" / spec.task_id
            previous = _load_episode(episode_dir) if resume else None
            if previous is not None and previous.get("status") != "error":
                items.append(_item(previous, episode_dir, resumed=True))
            else:
                episode = Episode(
                    self.session, spec, output_dir=episode_dir, config=self.episode_config
                )
                result = run_episode(
                    self.agent_factory(),
                    episode,
                    config=self.run_config,
                    pricing=self.pricing,
                    metadata=self.metadata,
                )
                items.append(_item(result, episode_dir))
                if self.on_episode is not None:
                    self.on_episode(result)
            summary = summarize(items, planned=len(specs), metadata=self.metadata)
            summary["elapsed_seconds"] = round(time.monotonic() - started, 4)
            summary["run_dir"] = str(run_dir.resolve())
            write_json(run_dir / "batch.json", summary)
        summary = summarize(items, planned=len(specs), metadata=self.metadata)
        summary["elapsed_seconds"] = round(time.monotonic() - started, 4)
        summary["run_dir"] = str(run_dir.resolve())
        write_json(run_dir / "batch.json", summary)
        return summary


def save_tasks(run_dir: Path, specs: Sequence[TaskSpec]) -> None:
    write_json(
        Path(run_dir) / "tasks.json",
        {"schema": "solvebind.tasks/1", "tasks": [spec.to_dict() for spec in specs]},
    )


def load_tasks(run_dir: Path) -> list[TaskSpec]:
    import json

    path = Path(run_dir) / "tasks.json"
    if not path.is_file():
        raise ValueError(f"cannot resume: {path} does not exist")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [TaskSpec.from_dict(item) for item in payload.get("tasks", [])]


def _load_episode(episode_dir: Path) -> dict[str, Any] | None:
    import json

    path = episode_dir / EPISODE_FILENAME
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _item(result: Mapping[str, Any], episode_dir: Path, *, resumed: bool = False) -> dict[str, Any]:
    task = result.get("task", {}) or {}
    metrics = result.get("metrics", {}) or {}
    item = {
        "task_id": task.get("task_id", episode_dir.name),
        "task_type": task.get("task_type", ""),
        "status": result.get("status", "error"),
        "success": bool(result.get("success")),
        "reward": float(result.get("reward", 0.0) or 0.0),
        "termination": (result.get("termination", {}) or {}).get("termination", ""),
        "steps": int(metrics.get("steps", 0) or 0),
        "elapsed_seconds": float(metrics.get("elapsed_seconds", 0) or 0),
        "model_usage": dict(metrics.get("model_usage", {}) or {}),
        "cost_usd": float(((metrics.get("model_accounting", {}) or {}).get("cost_usd", {}) or {}).get("total", 0) or 0),
        "error": result.get("error", ""),
        "episode_path": str((episode_dir / EPISODE_FILENAME).resolve()),
    }
    if resumed:
        item["resumed"] = True
    return item


def summarize(
    items: Sequence[Mapping[str, Any]],
    *,
    planned: int,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    def block(group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        valid = [item for item in group if item.get("status") != "error"]
        rewards = [float(item.get("reward", 0) or 0) for item in valid]
        tokens = sum(int((item.get("model_usage") or {}).get("total_tokens", 0) or 0) for item in group)
        cost = sum(float(item.get("cost_usd", 0) or 0) for item in group)
        return {
            "completed": len(group),
            "successes": sum(bool(item.get("success")) for item in group),
            "failures": sum(item.get("status") == "failure" for item in group),
            "errors": sum(item.get("status") == "error" for item in group),
            "success_rate": round(sum(bool(item.get("success")) for item in valid) / len(valid), 6) if valid else 0.0,
            "mean_reward": round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
            "mean_steps": round(sum(int(item.get("steps", 0)) for item in valid) / len(valid), 3) if valid else 0.0,
            "total_tokens": tokens,
            "total_cost_usd": round(cost, 8),
        }

    by_type: dict[str, list[Mapping[str, Any]]] = {}
    for item in items:
        by_type.setdefault(str(item.get("task_type", "")), []).append(item)
    summary = {
        "schema": BATCH_SCHEMA,
        "planned": planned,
        **block(items),
        "complete": len(items) >= planned,
        "task_types": {name: block(group) for name, group in sorted(by_type.items())},
        "metadata": dict(metadata or {}),
        "items": [dict(item) for item in items],
    }
    return summary


__all__ = ["BatchRunner", "Rollout", "RunConfig", "load_tasks", "run_episode", "save_tasks", "summarize"]
