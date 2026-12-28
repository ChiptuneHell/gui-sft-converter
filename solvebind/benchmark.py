"""The benchmark contract and discovery.

A benchmark answers two questions: *what is the task* and *was it done*. It
does not choose actions, prompts, or observation formats; the framework owns
those. A benchmark lives in ``benchmarks/<name>/`` and exposes a subclass of
``Benchmark`` as ``BENCHMARK`` in its ``__init__.py``. See
``benchmarks/_template`` for a runnable skeleton.

Lifecycle of one run::

    bench = Bench.from_args(args)
    session = bench.open(device_options)          # once per run
    specs = bench.build_tasks(request, session)   # or tasks.json on resume
    for spec in specs:
        start = session.start_task(spec, episode_dir)   # TaskStart
        ...agent steps; session.poll() after each step...
        score = session.evaluate(FinishReport(...))
        session.end_task()
    session.close()

Rules that keep benchmarks interchangeable:

* the agent only ever sees ``TaskStart.instruction`` and the device screen;
* ``poll`` and ``evaluate`` results are recorded but never shown to the agent;
* a benchmark may disable actions (``TaskStart.disabled_actions``) but never
  add task-specific ones;
* ``TaskSpec.config`` must be JSON so a run can resume from ``tasks.json``.
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Mapping, Sequence

from solvebind.datatypes import FinishReport, Score, Signal, TaskSpec, TaskStart
from solvebind.devices.base import Device


@dataclass(frozen=True)
class TaskRequest:
    """Which tasks the user asked for; each benchmark interprets it."""

    task_types: tuple[str, ...] | None = None
    num_per_type: int = 1
    seed: int | None = None


@dataclass(frozen=True)
class DeviceOptions:
    """Generic device settings parsed by the framework CLI."""

    adb_path: str = "adb"
    serial: str = ""
    ui_tree: bool = True
    # After each action: wait ``settle_seconds``, then until the screen is
    # stable for at most ``stable_timeout`` seconds (0 = fixed wait only).
    settle_seconds: float = 0.3
    stable_timeout: float = 2.0
    # Position of this device in the server's device pool (0 for single runs).
    # Benchmarks that bind host resources (ports) offset them by the slot.
    slot: int = 0
    extra: Mapping[str, Any] = field(default_factory=dict)


class BenchmarkSession(ABC):
    """Live connection to a benchmark's environment for one run."""

    device: Device

    @abstractmethod
    def start_task(self, spec: TaskSpec, output_dir: Path) -> TaskStart:
        """Prepare the device for ``spec`` and return its instruction."""

    def poll(self) -> Signal | None:
        """Optional hidden check after every step; may end the episode."""

        return None

    @abstractmethod
    def evaluate(self, report: FinishReport) -> Score:
        """Score the finished episode from the environment's true state."""

    def end_task(self) -> None:
        """Clean up after one task (always called, even after errors)."""

    def close(self) -> None:
        """Release the environment at the end of the run."""

        self.device.close()


class Benchmark(ABC):
    name: ClassVar[str] = ""
    summary: ClassVar[str] = ""

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Register benchmark-specific CLI options (prefix them by name)."""

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "Benchmark":
        return cls()

    def describe(self) -> dict[str, Any]:
        """Benchmark settings recorded in the run manifest."""

        return {}

    @abstractmethod
    def task_types(self) -> list[str]:
        """Names accepted by ``--task-types``."""

    @abstractmethod
    def build_tasks(
        self,
        request: TaskRequest,
        session: BenchmarkSession | None = None,
    ) -> list[TaskSpec]:
        """Materialize serializable task specs (``session`` may be None)."""

    def preflight(self, options: DeviceOptions) -> dict[str, Any]:
        """Read-only environment checks: {"ok", "checks", "errors"}."""

        return {"ok": True, "checks": [], "errors": []}

    @abstractmethod
    def open(self, options: DeviceOptions) -> BenchmarkSession:
        """Connect to the environment and create the device."""


# --------------------------------------------------------------------------
# discovery


def available_benchmarks() -> list[str]:
    try:
        package = importlib.import_module("benchmarks")
    except ModuleNotFoundError:
        return []
    names = []
    for module in pkgutil.iter_modules(package.__path__):
        if module.ispkg and not module.name.startswith("_"):
            names.append(module.name)
    return sorted(names)


def load_benchmark(name: str) -> type[Benchmark]:
    if not name or not name.replace("_", "").isalnum() or name.startswith("_") and name != "_template":
        raise ValueError(f"invalid benchmark name {name!r}")
    try:
        module = importlib.import_module(f"benchmarks.{name}")
    except ModuleNotFoundError as exc:
        if exc.name in {"benchmarks", f"benchmarks.{name}"}:
            raise ValueError(
                f"unknown benchmark {name!r}; available: {', '.join(available_benchmarks())}"
            ) from exc
        raise
    bench = getattr(module, "BENCHMARK", None)
    if not (isinstance(bench, type) and issubclass(bench, Benchmark)):
        raise ValueError(f"benchmarks.{name} does not export a Benchmark subclass as BENCHMARK")
    return bench


def select_task_types(
    requested: Sequence[str] | None,
    available: Sequence[str],
    *,
    default: Sequence[str] | None = None,
) -> list[str]:
    """Validate ``--task-types`` against a benchmark's list."""

    if not requested:
        return list(default if default is not None else available)
    unknown = [name for name in requested if name not in available]
    if unknown:
        raise ValueError(f"unknown task types: {', '.join(unknown)}")
    return list(requested)


__all__ = [
    "Benchmark",
    "BenchmarkSession",
    "DeviceOptions",
    "TaskRequest",
    "available_benchmarks",
    "load_benchmark",
    "select_task_types",
]
