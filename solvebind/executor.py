"""Execute unified actions on any device.

The executor owns action semantics: it resolves element indexes and
normalized coordinates into model-image pixels, builds composite gestures
(focus-then-type, scroll, waypoint drags), runs optional read-only tools, and
maps every point to device pixels before calling the device. The executed
action is reported in ``ExecutionResult.resolved``: ``args`` in model-image
pixels (what training data uses) and ``device_args`` in device pixels.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

from solvebind.actions import ActionSpace
from solvebind.devices.base import Device
from solvebind.metrics import intentional_sleep
from solvebind.observation import element_center, element_label, find_element
from solvebind.datatypes import Action, ExecutionResult, Observation


DEFAULT_SCROLL_DISTANCE = 0.4


class ExecutionError(RuntimeError):
    pass


class Executor:
    def __init__(
        self,
        device: Device,
        action_space: ActionSpace,
        *,
        focus_settle_seconds: float = 0.4,
        scroll_duration_ms: int = 500,
        zoom_min_width: int = 800,
    ) -> None:
        self.device = device
        self.action_space = action_space
        self.focus_settle_seconds = max(0.0, float(focus_settle_seconds))
        self.scroll_duration_ms = int(scroll_duration_ms)
        self.zoom_min_width = max(1, int(zoom_min_width))

    def execute(self, action: Action, observation: Observation) -> ExecutionResult:
        started = time.monotonic()
        read_only = self.action_space.is_read_only(action.name)
        resolved: dict[str, Any] = {"action": action.name, "args": {}, "device_args": {}}
        try:
            details = self._dispatch(action, observation, resolved)
            return ExecutionResult(
                ok=True,
                action=action,
                resolved=resolved,
                read_only=read_only,
                details=details,
                elapsed_seconds=round(time.monotonic() - started, 4),
            )
        except Exception as exc:  # report, never crash the episode
            return ExecutionResult(
                ok=False,
                action=action,
                resolved=resolved,
                read_only=read_only,
                error=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=round(time.monotonic() - started, 4),
            )

    # ------------------------------------------------------------------ dispatch

    def _dispatch(
        self,
        action: Action,
        observation: Observation,
        resolved: dict[str, Any],
    ) -> dict[str, Any]:
        name = action.name
        args = action.args
        out = resolved["args"]
        dev = resolved["device_args"]
        device = self.device
        to_device = lambda x, y: self._to_device(x, y, observation)  # noqa: E731

        if name in {"click", "double_tap", "long_press"}:
            x, y, label = self._target(args, observation)
            out.update(x=x, y=y)
            dx, dy = to_device(x, y)
            dev.update(x=dx, y=dy)
            if label:
                resolved["target"] = label
            if name == "click":
                device.tap(dx, dy)
            elif name == "double_tap":
                device.double_tap(dx, dy)
            else:
                duration = int(args.get("duration_ms", 800))
                out["duration_ms"] = duration
                device.long_press(dx, dy, duration)
            device.settle()
            return {}

        if name == "type":
            text = str(args["text"])
            out["text"] = text
            if "index" in args or "x" in args:
                x, y, label = self._target(args, observation)
                out.update(x=x, y=y)
                dx, dy = to_device(x, y)
                dev.update(x=dx, y=dy)
                if label:
                    resolved["target"] = label
                device.tap(dx, dy)
                if self.focus_settle_seconds:
                    intentional_sleep(self.focus_settle_seconds, "focus_settle")
            clear = bool(args.get("clear", True))
            enter = bool(args.get("enter", False))
            out.update(clear=clear, enter=enter)
            if clear:
                device.clear_text()
            device.type_text(text)
            if enter:
                device.press_key("enter")
            device.settle()
            return {}

        if name == "drag":
            x1, y1 = self._point(args["x1"], args["y1"], observation)
            x2, y2 = self._point(args["x2"], args["y2"], observation)
            duration = int(args.get("duration_ms", 800))
            out.update(x1=x1, y1=y1, x2=x2, y2=y2, duration_ms=duration)
            waypoints = [self._point(px, py, observation) for px, py in args.get("path", []) or []]
            if waypoints:
                out["path"] = [list(point) for point in waypoints]
                points = [(x1, y1), *waypoints, (x2, y2)]
                device_points = [to_device(px, py) for px, py in points]
                dev.update(points=[list(point) for point in device_points], duration_ms=duration)
                device.drag_path(device_points, duration)
            else:
                (dx1, dy1), (dx2, dy2) = to_device(x1, y1), to_device(x2, y2)
                dev.update(x1=dx1, y1=dy1, x2=dx2, y2=dy2, duration_ms=duration)
                device.drag(dx1, dy1, dx2, dy2, duration)
            device.settle()
            return {}

        if name == "scroll":
            direction = str(args["direction"])
            distance = float(args.get("distance", DEFAULT_SCROLL_DISTANCE))
            region = self._scroll_region(args, observation, resolved)
            x1, y1, x2, y2 = scroll_path(region, direction, distance)
            out.update(direction=direction, distance=distance, x1=x1, y1=y1, x2=x2, y2=y2,
                       duration_ms=self.scroll_duration_ms)
            (dx1, dy1), (dx2, dy2) = to_device(x1, y1), to_device(x2, y2)
            dev.update(x1=dx1, y1=dy1, x2=dx2, y2=dy2, duration_ms=self.scroll_duration_ms)
            device.drag(dx1, dy1, dx2, dy2, self.scroll_duration_ms)
            device.settle()
            return {}

        if name == "key":
            out["key"] = args["key"]
            device.press_key(str(args["key"]))
            device.settle()
            return {}

        if name == "open_app":
            out["name"] = args["name"]
            device.open_app(str(args["name"]))
            device.settle()
            return {}

        if name == "wait":
            seconds = float(args.get("seconds", 1.0))
            out["seconds"] = seconds
            intentional_sleep(seconds, "agent_wait")
            return {}

        if name == "finish":
            out.update({key: value for key, value in args.items()})
            return {}

        if name == "zoom":
            return self._zoom(args, observation, out)

        raise ExecutionError(f"no executor for action {name!r}")

    # ------------------------------------------------------------------ helpers

    def _point(self, x: Any, y: Any, observation: Observation) -> tuple[int, int]:
        """Model coordinates -> model-image pixels, clamped to the image."""

        width = max(1, int(observation.width))
        height = max(1, int(observation.height))
        x, y = float(x), float(y)
        if self.action_space.coordinate_space == "norm1000":
            x, y = x * width / 1000.0, y * height / 1000.0
        return (
            max(0, min(width - 1, int(round(x)))),
            max(0, min(height - 1, int(round(y)))),
        )

    @staticmethod
    def _to_device(x: int, y: int, observation: Observation) -> tuple[int, int]:
        """Model-image pixels -> device capture pixels."""

        width, height = max(1, observation.width), max(1, observation.height)
        device_width, device_height = observation.device_size
        if (device_width, device_height) == (width, height):
            return int(x), int(y)
        return (
            max(0, min(device_width - 1, int(round((x + 0.5) * device_width / width - 0.5)))),
            max(0, min(device_height - 1, int(round((y + 0.5) * device_height / height - 0.5)))),
        )

    def _target(
        self,
        args: Mapping[str, Any],
        observation: Observation,
    ) -> tuple[int, int, str]:
        if "index" in args:
            element = find_element(observation.ui_elements, index=args["index"])
            if element is None:
                raise ExecutionError(
                    f"UI index {args['index']} is not in the current element list"
                )
            center = element_center(element)
            if center is None:
                raise ExecutionError(f"UI index {args['index']} has no bounds")
            return center[0], center[1], element_label(element)
        x, y = self._point(args["x"], args["y"], observation)
        element = find_element(observation.ui_elements, x=x, y=y)
        return x, y, element_label(element) if element is not None else ""

    def _scroll_region(
        self,
        args: Mapping[str, Any],
        observation: Observation,
        resolved: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        width, height = int(observation.width), int(observation.height)
        if "index" in args:
            element = find_element(observation.ui_elements, index=args["index"])
            bbox = element.get("bbox") if element else None
            if not bbox:
                raise ExecutionError(
                    f"UI index {args['index']} is not in the current element list"
                )
            resolved["target"] = element_label(element)
            x1, y1, x2, y2 = (int(value) for value in bbox)
            return max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if "x" in args:
            x, y = self._point(args["x"], args["y"], observation)
            half_w, half_h = width // 3, height // 3
            return (
                max(0, x - half_w), max(0, y - half_h),
                min(width, x + half_w), min(height, y + half_h),
            )
        return 0, 0, width, height

    def _zoom(
        self,
        args: Mapping[str, Any],
        observation: Observation,
        out: dict[str, Any],
    ) -> dict[str, Any]:
        """Crop from the full-resolution capture when it was kept."""

        from PIL import Image

        x1, y1 = self._point(args["x1"], args["y1"], observation)
        x2, y2 = self._point(args["x2"], args["y2"], observation)
        x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)
        out.update(x1=x1, y1=y1, x2=x2, y2=y2)
        source = Path(
            observation.raw_screenshot_path
            or observation.clean_screenshot_path
            or observation.screenshot_path
        )
        target = Path(observation.screenshot_path).with_name(
            f"zoom_{observation.step:04d}_{x1}_{y1}_{x2}_{y2}.png"
        )
        with Image.open(source) as image:
            image = image.convert("RGB")
            sx, sy = image.width / max(1, observation.width), image.height / max(1, observation.height)
            crop = image.crop((round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)))
        scale = 1
        if crop.width < self.zoom_min_width:
            scale = min(4, max(1, round(self.zoom_min_width / crop.width)))
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        crop.save(target)
        return {"image": str(target.resolve()), "region": [x1, y1, x2, y2], "scale": scale}


def scroll_path(
    region: tuple[int, int, int, int],
    direction: str,
    distance: float = DEFAULT_SCROLL_DISTANCE,
) -> tuple[int, int, int, int]:
    """Finger path that scrolls content in ``direction`` inside ``region``.

    The gesture is centered in the region and the finger travels ``distance``
    of the region's height (vertical) or width (horizontal).
    """

    x1, y1, x2, y2 = region
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    half_x = max(1, round((x2 - x1) * distance / 2))
    half_y = max(1, round((y2 - y1) * distance / 2))
    if direction == "down":  # reveal lower content: finger moves up
        return cx, cy + half_y, cx, cy - half_y
    if direction == "up":
        return cx, cy - half_y, cx, cy + half_y
    if direction == "right":  # reveal content on the right: finger moves left
        return cx + half_x, cy, cx - half_x, cy
    return cx - half_x, cy, cx + half_x, cy


__all__ = ["DEFAULT_SCROLL_DISTANCE", "ExecutionError", "Executor", "scroll_path"]
