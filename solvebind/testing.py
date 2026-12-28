"""Helpers for testing the framework and new benchmarks without a real model.

``ScriptedModel`` replays fixed replies (or calls a function per request).
``check_benchmark_contract`` runs a short batch against a benchmark session
and asserts the invariants every benchmark must keep; use it in a new
benchmark's tests with a fake or real device.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from solvebind.model import ModelMessage, ModelReply


class ScriptedModel:
    """A ``VisionModel`` that answers from a script.

    ``replies`` items are strings (returned verbatim) or dicts (JSON-encoded).
    Alternatively pass ``policy(messages) -> str | dict``.
    """

    def __init__(
        self,
        replies: Iterable[str | dict[str, Any]] = (),
        *,
        policy: Callable[[Sequence[ModelMessage]], str | dict[str, Any]] | None = None,
        usage: dict[str, int] | None = None,
    ) -> None:
        self.replies = list(replies)
        self.policy = policy
        self.usage = usage or {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        self.requests: list[Sequence[ModelMessage]] = []

    def complete(self, messages: Sequence[ModelMessage]) -> ModelReply:
        self.requests.append(list(messages))
        if self.policy is not None:
            value = self.policy(messages)
        elif self.replies:
            value = self.replies.pop(0)
        else:
            value = {"thought": "out of script", "action": "finish", "args": {"status": "infeasible"}}
        text = value if isinstance(value, str) else json.dumps(value)
        return ModelReply(text=text, usage=dict(self.usage))


def check_benchmark_contract(
    benchmark: Any,
    session: Any,
    *,
    policy: Callable[[Sequence[ModelMessage]], str | dict[str, Any]],
    request: Any = None,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Run every task once and verify the benchmark contract. Returns batch.json."""

    from solvebind.agent import GuiAgent
    from solvebind.benchmark import TaskRequest
    from solvebind.datatypes import TaskSpec
    from solvebind.runner import BatchRunner, load_tasks

    request = request or TaskRequest()
    specs = benchmark.build_tasks(request, session)
    assert specs, "build_tasks returned no tasks"
    ids = [spec.task_id for spec in specs]
    assert len(ids) == len(set(ids)), "task ids must be unique"
    for spec in specs:
        assert spec.benchmark == benchmark.name, "TaskSpec.benchmark must be the benchmark name"
        json.dumps(spec.to_dict())  # must be JSON
        assert TaskSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec

    owned_dir = None
    if run_dir is None:
        owned_dir = tempfile.TemporaryDirectory()
        run_dir = Path(owned_dir.name)
    try:
        summary = BatchRunner(
            session=session,
            agent_factory=lambda: GuiAgent(ScriptedModel(policy=policy)),
        ).run(specs, run_dir)
        assert summary["completed"] == len(specs)
        assert [spec.task_id for spec in load_tasks(run_dir)] == ids
        for item in summary["items"]:
            episode = json.loads(Path(item["episode_path"]).read_text(encoding="utf-8"))
            assert episode["status"] in {"success", "failure", "error"}
            assert episode["instruction"], "TaskStart.instruction must be non-empty"
            assert episode["score"] is not None or episode["status"] == "error", episode["error"]
            for row in _jsonl(Path(item["episode_path"]).with_name("trajectory.jsonl")):
                prompt = json.dumps(row["messages"])
                for signal in episode.get("signals", []):
                    for key in (signal.get("info") or {}):
                        assert f'"{key}"' not in prompt or key in {"step"}, (
                            f"hidden signal field {key!r} leaked into the prompt"
                        )
        return summary
    finally:
        if owned_dir is not None:
            owned_dir.cleanup()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


__all__ = ["ScriptedModel", "check_benchmark_contract"]
