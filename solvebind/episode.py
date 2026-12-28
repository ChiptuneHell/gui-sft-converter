"""The environment side of one episode: ``reset`` / ``step`` / ``close``.

``Episode`` composes a benchmark session, the device, the executor, and the
public trajectory tracker. It does not call a model, so the same object can
be driven by the rollout runner (``solvebind.runner``) or, later, by an RL
trainer that samples actions itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from solvebind.actions import ActionError, ActionSpace
from solvebind.benchmark import BenchmarkSession
from solvebind.datatypes import (
    TERMINATION_AGENT_FINISH,
    TERMINATION_ENV_DONE,
    TERMINATION_LOOP,
    TERMINATION_STEP_BUDGET,
    Action,
    ExecutionResult,
    FinishReport,
    Observation,
    Score,
    Signal,
    TaskSpec,
    TaskStart,
)
from solvebind.executor import Executor
from solvebind.observation import filter_elements
from solvebind.tracker import TrackerConfig, TrajectoryTracker


@dataclass(frozen=True)
class EpisodeConfig:
    tools: tuple[str, ...] = ()
    tool_budget: int = 0
    coordinate_space: str = "pixel"
    ui_tree: bool = True
    max_ui_elements: int = 120
    step_budget: int | None = None  # overrides the benchmark's budget
    # Longest side of the image sent to the model (0 keeps the capture size).
    max_image_side: int = 1280
    # Keep the full-resolution capture next to a resized model image (zoom
    # always uses it when available).
    keep_raw_screenshots: bool = False
    # Draw UI element boxes and indexes on the model image (Set-of-Mark).
    som: bool = False
    # Show the foreground app/activity in the observation.
    foreground_app: bool = True
    tracker: TrackerConfig = field(default_factory=TrackerConfig)

    def __post_init__(self) -> None:
        if self.max_image_side and self.max_image_side < 256:
            raise ValueError("max_image_side must be 0 or at least 256")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": list(self.tools),
            "tool_budget": self.tool_budget,
            "coordinate_space": self.coordinate_space,
            "ui_tree": self.ui_tree,
            "max_ui_elements": self.max_ui_elements,
            "step_budget_override": self.step_budget,
            "max_image_side": self.max_image_side,
            "keep_raw_screenshots": self.keep_raw_screenshots,
            "som": self.som,
            "foreground_app": self.foreground_app,
            "stop_on_loop": self.tracker.stop_on_loop,
        }


@dataclass(frozen=True)
class StepOutcome:
    observation: Observation
    execution: ExecutionResult | None
    signal: Signal | None = None
    done: bool = False
    termination: str = ""
    # The action was rejected before reaching the device.
    rejected: str = ""


class Episode:
    def __init__(
        self,
        session: BenchmarkSession,
        spec: TaskSpec,
        *,
        output_dir: Path,
        config: EpisodeConfig | None = None,
    ) -> None:
        self.session = session
        self.spec = spec
        self.output_dir = Path(output_dir)
        self.config = config or EpisodeConfig()
        self.tracker = TrajectoryTracker(self.config.tracker)
        self.start: TaskStart | None = None
        self.action_space: ActionSpace | None = None
        self.executor: Executor | None = None
        self.observation: Observation | None = None
        self.steps = 0
        self.finish_action: Action | None = None
        self.signals: list[dict[str, Any]] = []
        self.capture_log: list[dict[str, Any]] = []
        self._task_started = False
        self._closed = False

    @property
    def step_budget(self) -> int:
        assert self.start is not None
        return int(self.config.step_budget or self.start.step_budget)

    # ------------------------------------------------------------------ reset

    def reset(self) -> Observation:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "screens").mkdir(exist_ok=True)
        self._task_started = True
        self.start = self.session.start_task(self.spec, self.output_dir)
        device = self.session.device
        self.action_space = ActionSpace.build(
            device.actions,
            ui_tree=device.ui_tree and self.config.ui_tree,
            tools=self.config.tools,
            disabled=self.start.disabled_actions,
            coordinate_space=self.config.coordinate_space,
        )
        self.executor = Executor(device, self.action_space)
        self.tracker.reset(
            step_budget=self.step_budget,
            tool_budget=self.config.tool_budget if self.config.tools else None,
        )
        self.steps = 0
        self.observation = self._capture(step=0)
        return self.observation

    # ------------------------------------------------------------------ step

    def step(self, action: Action) -> StepOutcome:
        assert self.action_space is not None and self.executor is not None
        assert self.observation is not None, "call reset() first"
        before = self.observation
        try:
            action = self.action_space.validate(action)
        except ActionError as exc:
            return self._rejected(before, str(exc))
        read_only = self.action_space.is_read_only(action.name)
        budget = self.tracker.context()["budget"]
        if read_only and not (budget.get("tools_remaining") or 0) > 0:
            return self._rejected(before, f"no read-only tool budget left for {action.name}")

        execution = self.executor.execute(action, before)
        self.steps += 1
        if action.name == "finish" and execution.ok:
            self.finish_action = action
            after = replace(before, step=self.steps)
        elif read_only:
            after = replace(
                before,
                step=self.steps,
                tool_result={"tool": action.name, **dict(execution.details)}
                if execution.ok
                else {"tool": action.name, "error": execution.error},
            )
        else:
            after = self._capture(step=self.steps)
        self.tracker.update(execution=execution, before=before, after=after)

        signal = self.session.poll()
        if signal is not None:
            self.signals.append(
                {"step": self.steps, "done": signal.done, "reason": signal.reason, "info": dict(signal.info)}
            )

        termination = ""
        if self.finish_action is not None:
            termination = TERMINATION_AGENT_FINISH
        elif signal is not None and signal.done:
            termination = TERMINATION_ENV_DONE
        elif self.tracker.state.action_steps >= self.step_budget:
            termination = TERMINATION_STEP_BUDGET
        elif self.tracker.stop_reason():
            termination = TERMINATION_LOOP

        after = replace(
            after,
            feedback="" if execution.ok else f"{action.name} failed: {execution.error[:300]}",
            state=self.tracker.context(),
        )
        self.observation = after
        return StepOutcome(
            observation=after,
            execution=execution,
            signal=signal,
            done=bool(termination),
            termination=termination,
        )

    def _rejected(self, before: Observation, reason: str) -> StepOutcome:
        observation = replace(before, feedback=f"Action rejected: {reason}", tool_result={})
        self.observation = observation
        return StepOutcome(observation=observation, execution=None, rejected=reason)

    def note_feedback(self, feedback: str) -> Observation:
        """Show a framework message (e.g. an invalid model reply) next step."""

        assert self.observation is not None
        self.observation = replace(self.observation, feedback=feedback, tool_result={})
        return self.observation

    # ------------------------------------------------------------------ close

    def close(self, termination: str) -> tuple[FinishReport, Score | None, str]:
        """Evaluate and end the task; returns (report, score, error)."""

        if self._closed:
            raise RuntimeError("episode already closed")
        self._closed = True
        args = dict(self.finish_action.args) if self.finish_action else {}
        report = FinishReport(
            termination=termination,
            finished_by_agent=self.finish_action is not None,
            status=str(args.get("status", "")),
            answer=args.get("answer"),
            steps=self.steps,
        )
        score: Score | None = None
        error = ""
        try:
            if self.start is not None:
                score = self.session.evaluate(report)
        except Exception as exc:
            error = f"evaluate_failed: {type(exc).__name__}: {exc}"
        finally:
            if self._task_started:
                try:
                    self.session.end_task()
                except Exception as exc:
                    error = error or f"end_task_failed: {type(exc).__name__}: {exc}"
        return report, score, error

    # ------------------------------------------------------------------ capture

    def _capture(self, *, step: int) -> Observation:
        """Capture, resize to the model image, scale UI boxes, optionally mark."""

        assert self.start is not None
        config = self.config
        device = self.session.device
        screen = device.capture()
        screens = self.output_dir / "screens"
        clean_path = screens / f"step_{step:04d}.png"
        device_size = (int(screen.width), int(screen.height))
        model_size = model_image_size(device_size, config.max_image_side)
        resized = model_size != device_size
        raw_path = ""
        keep_raw = resized and (config.keep_raw_screenshots or "zoom" in config.tools)
        if not resized and not config.som:
            clean_path.write_bytes(screen.png)
            image = None
        else:
            import io

            from PIL import Image

            with Image.open(io.BytesIO(screen.png)) as source:
                image = source.convert("RGB")
            if keep_raw:
                (screens / "raw").mkdir(exist_ok=True)
                raw_file = screens / "raw" / f"step_{step:04d}.png"
                raw_file.write_bytes(screen.png)
                raw_path = str(raw_file.resolve())
            if resized:
                image = image.resize(model_size, Image.LANCZOS)
            image.save(clean_path)

        elements = None
        total = 0
        if self.action_space is not None and self.action_space.ui_tree:
            # A failed UI dump yields an empty list for this frame, so the
            # prompt says so instead of silently dropping the section.
            source_elements = screen.ui_elements or ()
            if resized:
                source_elements = scale_elements(source_elements, device_size, model_size)
            kept, total = filter_elements(source_elements, limit=config.max_ui_elements)
            elements = tuple(kept)

        model_path = clean_path
        if config.som and elements:
            from solvebind.som import draw_marks

            model_path = screens / f"step_{step:04d}_som.png"
            draw_marks(image, elements).save(model_path)

        app = ""
        if config.foreground_app:
            try:
                app = device.foreground()
            except Exception:
                app = ""
        info = dict(screen.info or {})
        if info:
            self.capture_log.append({"step": step, **info})
        return Observation(
            step=step,
            screenshot_path=str(model_path.resolve()),
            width=model_size[0],
            height=model_size[1],
            instruction=self.start.instruction,
            ui_elements=elements,
            ui_elements_total=total,
            state=self.tracker.context(),
            app=app,
            clean_screenshot_path=str(clean_path.resolve()),
            raw_screenshot_path=raw_path,
            device_width=device_size[0],
            device_height=device_size[1],
        )

    def describe(self) -> dict[str, Any]:
        return {
            "action_space": self.action_space.to_dict() if self.action_space else {},
            "step_budget": self.step_budget if self.start else None,
            "config": self.config.to_dict(),
        }


def model_image_size(size: tuple[int, int], max_side: int) -> tuple[int, int]:
    """Scale ``size`` so its longer side is at most ``max_side`` (0 = keep)."""

    width, height = size
    if not max_side or max(width, height) <= max_side:
        return int(width), int(height)
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def scale_elements(
    elements: Any,
    source: tuple[int, int],
    target: tuple[int, int],
) -> list[dict[str, Any]]:
    sx = target[0] / max(1, source[0])
    sy = target[1] / max(1, source[1])
    scaled = []
    for element in elements:
        item = dict(element)
        bbox = item.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            item["bbox"] = [
                round(bbox[0] * sx), round(bbox[1] * sy),
                round(bbox[2] * sx), round(bbox[3] * sy),
            ]
        scaled.append(item)
    return scaled


__all__ = ["Episode", "EpisodeConfig", "StepOutcome", "model_image_size", "scale_elements"]
