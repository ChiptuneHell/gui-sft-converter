"""SolveBind: a benchmark-neutral GUI agent framework for rollouts and evaluation.

The framework owns the action space, observation format, prompt, model output
protocol, memory, execution, device backends, and trajectory recording.
Benchmarks under ``benchmarks/<name>`` only build tasks, prepare the device,
and score results. Importing this package never starts a model, a device, or
a benchmark environment.
"""

__version__ = "0.7.0"

from solvebind.datatypes import (
    Action,
    Decision,
    ExecutionResult,
    FinishReport,
    Observation,
    Score,
    Signal,
    TaskSpec,
    TaskStart,
)

__all__ = [
    "Action",
    "Decision",
    "ExecutionResult",
    "FinishReport",
    "Observation",
    "Score",
    "Signal",
    "TaskSpec",
    "TaskStart",
    "__version__",
]
