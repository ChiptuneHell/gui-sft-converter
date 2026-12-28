"""Benchmark-neutral data types shared by every layer of SolveBind.

Only the standard library is used here, so importing the protocol never starts
a model client, a device connection, or a benchmark environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


# --------------------------------------------------------------------------
# tasks


@dataclass(frozen=True)
class TaskSpec:
    """One reproducible episode request, produced by a benchmark.

    ``config`` must be JSON-serializable: the batch runner stores every spec in
    ``tasks.json`` and a resumed run rebuilds the episode from it alone.
    """

    benchmark: str
    task_id: str
    task_type: str
    seed: int | None = None
    config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.benchmark:
            raise ValueError("TaskSpec.benchmark must be non-empty")
        if not self.task_id:
            raise ValueError("TaskSpec.task_id must be non-empty")
        if not self.task_type:
            raise ValueError("TaskSpec.task_type must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "seed": self.seed,
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskSpec":
        return cls(
            benchmark=str(value["benchmark"]),
            task_id=str(value["task_id"]),
            task_type=str(value["task_type"]),
            seed=value.get("seed"),
            config=dict(value.get("config", {}) or {}),
        )


@dataclass(frozen=True)
class TaskStart:
    """What a benchmark tells the framework once a task is ready on the device.

    ``notes`` are recorded in ``episode.json`` (for example a deviation from the
    benchmark's official protocol) and are never shown to the agent.
    """

    instruction: str
    step_budget: int
    disabled_actions: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.instruction.strip():
            raise ValueError("TaskStart.instruction must be non-empty")
        if self.step_budget < 1:
            raise ValueError("TaskStart.step_budget must be at least 1")


# --------------------------------------------------------------------------
# observation and actions


@dataclass(frozen=True)
class Observation:
    """Everything the agent may see at one step.

    ``screenshot_path`` is the image sent to the model (possibly resized and,
    with Set-of-Mark, annotated); ``width``/``height`` are its size and every
    coordinate the agent sees or emits is in this space. ``clean_screenshot_path``
    is the same frame without annotations; ``raw_screenshot_path`` is the
    full-resolution capture when it was kept. ``device_width``/``device_height``
    is the device capture size used to map actions back.

    ``ui_elements`` is ``None`` when the device exposes no UI tree. Every
    element is a plain dict (see ``solvebind.observation``) whose ``bbox`` is
    in model-image pixels. ``state`` is public trajectory state (budgets,
    repetition diagnostics); benchmark evaluation signals never appear here.
    """

    step: int
    screenshot_path: str
    width: int
    height: int
    instruction: str
    ui_elements: tuple[Mapping[str, Any], ...] | None = None
    ui_elements_total: int = 0
    feedback: str = ""
    tool_result: Mapping[str, Any] = field(default_factory=dict)
    state: Mapping[str, Any] = field(default_factory=dict)
    app: str = ""
    clean_screenshot_path: str = ""
    raw_screenshot_path: str = ""
    device_width: int = 0
    device_height: int = 0

    @property
    def device_size(self) -> tuple[int, int]:
        return (
            int(self.device_width or self.width),
            int(self.device_height or self.height),
        )


@dataclass(frozen=True)
class Action:
    """One action in the unified action space (see ``solvebind.actions``)."""

    name: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.name, "args": dict(self.args)}


@dataclass(frozen=True)
class Decision:
    """A parsed model turn plus the exact input that produced it."""

    action: Action
    thought: str = ""
    raw_response: str = ""
    memory_update: Mapping[str, Any] | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    # Exact messages sent to the model: {"role", "text", "image"?} records.
    messages: tuple[Mapping[str, Any], ...] = field(default=(), repr=False)
    # Structured inputs of the per-step prompt, kept so that exporters can
    # re-render the prompt under another observation format.
    render_inputs: Mapping[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ExecutionResult:
    """What the executor did with an action.

    ``resolved["args"]`` is the action as executed in model-image pixels (an
    element index becomes the element center, normalized coordinates become
    pixels); ``resolved["device_args"]`` is the same in device pixels.
    """

    ok: bool
    action: Action
    resolved: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""
    read_only: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0


# --------------------------------------------------------------------------
# benchmark signals and scores


@dataclass(frozen=True)
class Signal:
    """Hidden per-step information from a benchmark.

    ``done`` lets an environment end the episode by itself (for example a page
    that shows "verified"). ``info`` is written to the trace only.
    """

    done: bool = False
    reason: str = ""
    info: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FinishReport:
    """How an episode ended, handed to ``BenchmarkSession.evaluate``."""

    termination: str
    finished_by_agent: bool = False
    status: str = ""
    answer: str | None = None
    steps: int = 0


@dataclass(frozen=True)
class Score:
    reward: float
    success: bool
    reason: str = ""
    info: Mapping[str, Any] = field(default_factory=dict)


# termination reasons used by the episode loop
TERMINATION_AGENT_FINISH = "agent_finish"
TERMINATION_ENV_DONE = "env_done"
TERMINATION_STEP_BUDGET = "step_budget_exhausted"
TERMINATION_TOOL_BUDGET = "tool_budget_exhausted"
TERMINATION_LOOP = "loop_detected"
TERMINATION_TIMEOUT = "episode_timeout"
TERMINATION_INVALID = "invalid_output_budget_exhausted"
TERMINATION_ERROR = "error"
# The client closed the episode before it ended (e.g. the trainer's own turn limit).
TERMINATION_ABORTED = "aborted"


__all__ = [
    "TERMINATION_ABORTED",
    "Action",
    "Decision",
    "ExecutionResult",
    "FinishReport",
    "Observation",
    "Score",
    "Signal",
    "TaskSpec",
    "TaskStart",
    "TERMINATION_AGENT_FINISH",
    "TERMINATION_ENV_DONE",
    "TERMINATION_ERROR",
    "TERMINATION_INVALID",
    "TERMINATION_LOOP",
    "TERMINATION_STEP_BUDGET",
    "TERMINATION_TIMEOUT",
    "TERMINATION_TOOL_BUDGET",
]
