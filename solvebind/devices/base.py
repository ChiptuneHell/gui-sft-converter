"""The device interface every backend implements.

A device knows how to capture the screen and how to inject primitive input.
All coordinates passed to a device are screenshot pixels; mapping them to the
platform's input coordinate system is the backend's job. The executor builds
higher-level semantics (focus-then-type, scroll gestures, element targets) on
top of these primitives, so every backend behaves the same way.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Screen:
    """One captured frame.

    ``ui_elements`` uses the common element format of ``solvebind.observation``
    (unfiltered) or is ``None`` when no UI tree is available for this frame.
    """

    png: bytes
    width: int
    height: int
    ui_elements: Sequence[Mapping[str, Any]] | None = None
    info: Mapping[str, Any] = field(default_factory=dict)


class Device(ABC):
    """Abstract GUI device."""

    platform: str = "generic"

    def __init__(self, *, settle_seconds: float = 0.5) -> None:
        self.settle_seconds = max(0.0, float(settle_seconds))

    # ---------------------------------------------------------------- shape

    @property
    @abstractmethod
    def actions(self) -> frozenset[str]:
        """Primitive action names this device supports."""

    @property
    def ui_tree(self) -> bool:
        """Whether ``capture`` normally returns UI elements."""

        return False

    def describe(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "backend": type(self).__name__,
            "actions": sorted(self.actions),
            "ui_tree": self.ui_tree,
        }

    # ---------------------------------------------------------------- capture

    @abstractmethod
    def capture(self) -> Screen: ...

    # ---------------------------------------------------------------- input

    @abstractmethod
    def tap(self, x: int, y: int) -> None: ...

    def double_tap(self, x: int, y: int) -> None:
        self.tap(x, y)
        time.sleep(0.08)
        self.tap(x, y)

    @abstractmethod
    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None: ...

    @abstractmethod
    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 800) -> None: ...

    def drag_path(self, points: Sequence[tuple[int, int]], duration_ms: int = 800) -> None:
        """Press at ``points[0]``, pass through every point in order, release."""

        raise NotImplementedError(f"{type(self).__name__} cannot drag along a path")

    @abstractmethod
    def type_text(self, text: str) -> None: ...

    @abstractmethod
    def clear_text(self) -> None: ...

    @abstractmethod
    def press_key(self, key: str) -> None: ...

    def open_app(self, name: str) -> None:
        raise NotImplementedError(f"{type(self).__name__} cannot open apps")

    def foreground(self) -> str:
        """Current foreground app/activity (``package/activity``), or ''."""

        return ""

    # ---------------------------------------------------------------- misc

    def settle(self) -> None:
        """Called after every device action before the next capture."""

        if self.settle_seconds:
            from solvebind.metrics import intentional_sleep

            intentional_sleep(self.settle_seconds, "device_settle")

    def close(self) -> None:
        return None


__all__ = ["Device", "Screen"]
