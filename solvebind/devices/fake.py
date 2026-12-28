"""An in-memory device for tests, templates, and dry runs.

The fake device draws its current UI elements onto a PNG and records every
input call. A benchmark (or test) can attach a ``handler`` that reacts to
input, which is enough to model tiny apps without an emulator.
"""

from __future__ import annotations

import io
from typing import Any, Callable, Mapping, Sequence

from solvebind.devices.base import Device, Screen
from solvebind.observation import element_center, element_label


FAKE_ACTIONS = frozenset(
    {"click", "double_tap", "long_press", "type", "drag", "scroll", "key", "open_app"}
)
InputHandler = Callable[["FakeDevice", str, Mapping[str, Any]], None]


class FakeDevice(Device):
    platform = "fake"

    def __init__(
        self,
        *,
        width: int = 540,
        height: int = 960,
        ui_tree: bool = True,
        handler: InputHandler | None = None,
    ) -> None:
        super().__init__(settle_seconds=0.0)
        self.width = int(width)
        self.height = int(height)
        self._ui_tree = bool(ui_tree)
        self.handler = handler
        self.elements: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.text_buffer = ""
        self.foreground_app = ""
        self.closed = False

    @property
    def actions(self) -> frozenset[str]:
        return FAKE_ACTIONS

    @property
    def ui_tree(self) -> bool:
        return self._ui_tree

    def set_elements(self, elements: Sequence[Mapping[str, Any]]) -> None:
        self.elements = [dict(element) for element in elements]

    def element_at(self, x: int, y: int) -> dict[str, Any] | None:
        best = None
        for element in self.elements:
            x1, y1, x2, y2 = element.get("bbox", (0, 0, 0, 0))
            if x1 <= x <= x2 and y1 <= y <= y2:
                best = element
        return best

    # ---------------------------------------------------------------- capture

    def capture(self) -> Screen:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (self.width, self.height), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        for element in self.elements:
            bbox = element.get("bbox")
            if not bbox:
                continue
            draw.rectangle(tuple(bbox), outline=(30, 30, 30), width=2)
            center = element_center(element) or (bbox[0], bbox[1])
            draw.text((bbox[0] + 4, center[1] - 6), element_label(element)[:40], fill=(0, 0, 0))
        if self.text_buffer:
            draw.text((8, self.height - 24), self.text_buffer[:60], fill=(0, 0, 160))
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return Screen(
            png=buffer.getvalue(),
            width=self.width,
            height=self.height,
            ui_elements=[dict(item) for item in self.elements] if self._ui_tree else None,
        )

    # ---------------------------------------------------------------- input

    def _record(self, name: str, **args: Any) -> None:
        self.calls.append((name, args))
        if self.handler is not None:
            self.handler(self, name, args)

    def tap(self, x: int, y: int) -> None:
        self._record("tap", x=x, y=y)

    def double_tap(self, x: int, y: int) -> None:
        self._record("double_tap", x=x, y=y)

    def long_press(self, x: int, y: int, duration_ms: int = 800) -> None:
        self._record("long_press", x=x, y=y, duration_ms=duration_ms)

    def drag(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 800) -> None:
        self._record("drag", x1=x1, y1=y1, x2=x2, y2=y2, duration_ms=duration_ms)

    def drag_path(self, points, duration_ms: int = 800) -> None:
        self._record("drag_path", points=[list(point) for point in points], duration_ms=duration_ms)

    def foreground(self) -> str:
        return self.foreground_app

    def type_text(self, text: str) -> None:
        self.text_buffer += text
        self._record("type_text", text=text)

    def clear_text(self) -> None:
        self.text_buffer = ""
        self._record("clear_text")

    def press_key(self, key: str) -> None:
        self._record("press_key", key=key)

    def open_app(self, name: str) -> None:
        self._record("open_app", name=name)

    def close(self) -> None:
        self.closed = True


__all__ = ["FAKE_ACTIONS", "FakeDevice"]
