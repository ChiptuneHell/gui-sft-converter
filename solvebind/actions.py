"""The unified GUI action space.

Every benchmark runs on the same small set of primitive actions. Which subset
is offered in an episode is decided by the device's capabilities, the tools
enabled for the run, and the (few) actions a benchmark disables. Benchmarks
can only remove actions; they cannot add task-specific ones.

Coordinates are in ``coordinate_space``:

* ``pixel``: absolute pixels of the attached screenshot (default);
* ``norm1000``: 0..1000 on both axes of the screenshot.

The executor converts both to screenshot pixels before acting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Collection, Iterable, Mapping

from solvebind.datatypes import Action


COORDINATE_SPACES = ("pixel", "norm1000")
DIRECTIONS = ("up", "down", "left", "right")
KEYS = ("back", "home", "enter", "recents", "delete")
MAX_DRAG_WAYPOINTS = 20
FINISH_STATUSES = ("complete", "infeasible")

POINT_ACTIONS = frozenset({"click", "double_tap", "long_press"})
COORDINATE_ARGS = frozenset({"x", "y", "x1", "y1", "x2", "y2"})


class ActionError(ValueError):
    """The model proposed an action outside the current action space."""


@dataclass(frozen=True)
class ActionDef:
    name: str
    signature: str
    summary: str
    allowed_args: frozenset[str]
    read_only: bool = False
    terminal: bool = False
    # Optional actions are offered only when explicitly enabled for a run.
    optional: bool = False


_TARGET = '{"index": int} or {"x": int, "y": int}'

DEFINITIONS: dict[str, ActionDef] = {
    definition.name: definition
    for definition in (
        ActionDef(
            "click",
            _TARGET,
            "Tap one UI element (by index) or one screen point.",
            frozenset({"index", "x", "y"}),
        ),
        ActionDef(
            "double_tap",
            _TARGET,
            "Double-tap one UI element or screen point.",
            frozenset({"index", "x", "y"}),
        ),
        ActionDef(
            "long_press",
            _TARGET + ', "duration_ms": int=800',
            "Press and hold one UI element or screen point.",
            frozenset({"index", "x", "y", "duration_ms"}),
        ),
        ActionDef(
            "type",
            '{"text": str, optional target ("index" or "x","y"), '
            '"clear": bool=true, "enter": bool=false}',
            "Type text. With a target it is tapped first to focus it; clear "
            "replaces existing text; enter presses Enter afterwards.",
            frozenset({"text", "index", "x", "y", "clear", "enter"}),
        ),
        ActionDef(
            "drag",
            '{"x1": int, "y1": int, "x2": int, "y2": int, "duration_ms": int=800, '
            '"path": [[x, y], ...] (optional waypoints)}',
            "Press at (x1,y1), move continuously to (x2,y2), release. Use it for "
            "sliders, moving items, and drawing; path adds intermediate points "
            "passed in order (patterns, curves).",
            frozenset({"x1", "y1", "x2", "y2", "duration_ms", "path"}),
        ),
        ActionDef(
            "scroll",
            '{"direction": "up"|"down"|"left"|"right", optional target '
            '("index" or "x","y"), "distance": number=0.4}',
            "Scroll content: down reveals content below. A target confines the "
            "gesture to that element or starts it at that point. distance is "
            "the finger travel as a fraction (0.1-0.9) of the target or screen.",
            frozenset({"direction", "index", "x", "y", "distance"}),
        ),
        ActionDef(
            "key",
            '{"key": "back"|"home"|"enter"|"recents"|"delete"}',
            "Press a system or keyboard key: recents opens the app switcher, "
            "delete removes one character before the cursor.",
            frozenset({"key"}),
        ),
        ActionDef(
            "open_app",
            '{"name": str}',
            "Launch an installed app by its name.",
            frozenset({"name"}),
        ),
        ActionDef(
            "wait",
            '{"seconds": number=1}',
            "Wait for the screen to settle (at most 10 seconds).",
            frozenset({"seconds"}),
        ),
        ActionDef(
            "finish",
            '{"status": "complete"|"infeasible", "answer": str (optional)}',
            "End the episode. Put any requested information in answer. This "
            "does not press any button on screen.",
            frozenset({"status", "answer"}),
            terminal=True,
        ),
        ActionDef(
            "zoom",
            '{"x1": int, "y1": int, "x2": int, "y2": int}',
            "Read-only: return an enlarged crop of a screenshot region with the "
            "next observation. It does not touch the device.",
            frozenset({"x1", "y1", "x2", "y2"}),
            read_only=True,
            optional=True,
        ),
    )
}

# Device-backed primitives; ``wait`` and ``finish`` are always available.
PRIMITIVE_ACTIONS = frozenset(
    {"click", "double_tap", "long_press", "type", "drag", "scroll", "key", "open_app"}
)
ALWAYS_AVAILABLE = frozenset({"wait", "finish"})
OPTIONAL_TOOLS = frozenset(name for name, item in DEFINITIONS.items() if item.optional)


class ActionSpace:
    """The validated set of actions offered in one episode."""

    def __init__(
        self,
        names: Iterable[str],
        *,
        ui_tree: bool,
        coordinate_space: str = "pixel",
    ) -> None:
        ordered = [name for name in DEFINITIONS if name in set(names)]
        unknown = sorted(set(names) - set(DEFINITIONS))
        if unknown:
            raise ValueError(f"unknown actions: {', '.join(unknown)}")
        if "finish" not in ordered:
            raise ValueError("the action space must contain finish")
        if coordinate_space not in COORDINATE_SPACES:
            raise ValueError(f"coordinate_space must be one of {COORDINATE_SPACES}")
        self.names: tuple[str, ...] = tuple(ordered)
        self.ui_tree = bool(ui_tree)
        self.coordinate_space = coordinate_space

    @classmethod
    def build(
        cls,
        device_actions: Collection[str],
        *,
        ui_tree: bool,
        tools: Collection[str] = (),
        disabled: Collection[str] = (),
        coordinate_space: str = "pixel",
    ) -> "ActionSpace":
        unknown_tools = sorted(set(tools) - OPTIONAL_TOOLS)
        if unknown_tools:
            raise ValueError(f"unknown optional tools: {', '.join(unknown_tools)}")
        names = (
            (set(device_actions) & PRIMITIVE_ACTIONS)
            | ALWAYS_AVAILABLE
            | set(tools)
        ) - (set(disabled) - {"finish"})
        return cls(names, ui_tree=ui_tree, coordinate_space=coordinate_space)

    # ------------------------------------------------------------------ queries

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def is_read_only(self, name: str) -> bool:
        definition = DEFINITIONS.get(name)
        return bool(definition and definition.read_only)

    def is_terminal(self, name: str) -> bool:
        definition = DEFINITIONS.get(name)
        return bool(definition and definition.terminal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "actions": list(self.names),
            "ui_tree": self.ui_tree,
            "coordinate_space": self.coordinate_space,
        }

    # ------------------------------------------------------------------ parsing

    def parse(self, payload: Mapping[str, Any]) -> Action:
        """Turn one model JSON object into a validated ``Action``."""

        name = str(payload.get("action", "") or "").strip()
        args = payload.get("args")
        if args is None:
            args = {
                key: value
                for key, value in payload.items()
                if key not in {"action", "thought", "reason", "memory_update"}
            }
        if not isinstance(args, Mapping):
            raise ActionError("args must be a JSON object")
        return self.validate(Action(name, dict(args)))

    def validate(self, action: Action) -> Action:
        """Return a normalized copy of ``action`` or raise ``ActionError``."""

        name = action.name
        if name not in self.names:
            raise ActionError(
                f"unknown action {name!r}; allowed: {', '.join(self.names)}"
            )
        definition = DEFINITIONS[name]
        args = dict(action.args)
        unknown = sorted(set(args) - definition.allowed_args)
        if unknown:
            raise ActionError(f"{name} has unknown arguments: {', '.join(unknown)}")

        for key in COORDINATE_ARGS & set(args):
            args[key] = self._coordinate(key, args[key])
        if "index" in args:
            if not self.ui_tree:
                raise ActionError("index targets need a UI element list; use x/y")
            args["index"] = _integer("index", args["index"])

        if name in POINT_ACTIONS:
            self._target(name, args, required=True)
            if "duration_ms" in args:
                args["duration_ms"] = _duration(args["duration_ms"])
        elif name == "type":
            if not isinstance(args.get("text"), str) or not args["text"]:
                raise ActionError("type requires a non-empty text string")
            self._target(name, args, required=False)
            for flag in ("clear", "enter"):
                if flag in args and not isinstance(args[flag], bool):
                    raise ActionError(f"type {flag} must be true or false")
        elif name == "drag":
            missing = [key for key in ("x1", "y1", "x2", "y2") if key not in args]
            if missing:
                raise ActionError(f"drag is missing {', '.join(missing)}")
            if "duration_ms" in args:
                args["duration_ms"] = _duration(args["duration_ms"])
            if "path" in args:
                args["path"] = self._path(args["path"])
        elif name == "scroll":
            if args.get("direction") not in DIRECTIONS:
                raise ActionError(f"scroll direction must be one of {DIRECTIONS}")
            self._target(name, args, required=False)
            if "distance" in args:
                distance = args["distance"]
                if isinstance(distance, bool) or not isinstance(distance, (int, float)):
                    raise ActionError("scroll distance must be a number")
                if not 0.1 <= float(distance) <= 0.9:
                    raise ActionError("scroll distance must be within 0.1..0.9")
                args["distance"] = round(float(distance), 3)
        elif name == "key":
            if args.get("key") not in KEYS:
                raise ActionError(f"key must be one of {KEYS}")
        elif name == "open_app":
            if not isinstance(args.get("name"), str) or not args["name"].strip():
                raise ActionError("open_app requires a non-empty name")
        elif name == "wait":
            if "seconds" in args:
                seconds = args["seconds"]
                if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                    raise ActionError("wait seconds must be a number")
                if not 0 <= float(seconds) <= 10:
                    raise ActionError("wait seconds must be within 0..10")
        elif name == "finish":
            if args.get("status") not in FINISH_STATUSES:
                raise ActionError(f"finish status must be one of {FINISH_STATUSES}")
            if "answer" in args:
                answer = args["answer"]
                if answer is None:
                    args.pop("answer")
                elif not isinstance(answer, str):
                    args["answer"] = json.dumps(answer, ensure_ascii=False)
        elif name == "zoom":
            missing = [key for key in ("x1", "y1", "x2", "y2") if key not in args]
            if missing:
                raise ActionError(f"zoom is missing {', '.join(missing)}")
            if args["x2"] <= args["x1"] or args["y2"] <= args["y1"]:
                raise ActionError("zoom requires x2>x1 and y2>y1")
        return Action(name, args)

    def _path(self, value: Any) -> list[list[int]]:
        if not isinstance(value, (list, tuple)) or not value:
            raise ActionError("drag path must be a non-empty list of [x, y] points")
        if len(value) > MAX_DRAG_WAYPOINTS:
            raise ActionError(f"drag path accepts at most {MAX_DRAG_WAYPOINTS} points")
        points = []
        for point in value:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ActionError("each drag path point must be [x, y]")
            points.append([self._coordinate("path x", point[0]), self._coordinate("path y", point[1])])
        return points

    def _coordinate(self, key: str, value: Any) -> int:
        number = _integer(key, value)
        if self.coordinate_space == "norm1000" and not 0 <= number <= 1000:
            raise ActionError(f"{key} must be within 0..1000")
        if number < 0:
            raise ActionError(f"{key} must not be negative")
        return number

    @staticmethod
    def _target(name: str, args: Mapping[str, Any], *, required: bool) -> None:
        has_index = "index" in args
        has_x, has_y = "x" in args, "y" in args
        if has_x != has_y:
            raise ActionError(f"{name} needs both x and y")
        if has_index and has_x:
            raise ActionError(f"{name} accepts index or x/y, not both")
        if required and not (has_index or has_x):
            raise ActionError(f"{name} requires index or x/y")

    # ------------------------------------------------------------------ prompt

    def prompt_block(self) -> str:
        lines = ["### Actions ###"]
        for name in self.names:
            definition = DEFINITIONS[name]
            signature = definition.signature
            if not self.ui_tree:
                signature = signature.replace('{"index": int} or ', "").replace(
                    '"index" or ', ""
                )
            lines.append(f"- {name} {signature}: {definition.summary}")
        if self.coordinate_space == "norm1000":
            lines.append(
                "Coordinates are normalized: 0..1000 from the left/top edge to the "
                "right/bottom edge of the screenshot."
            )
        else:
            lines.append("Coordinates are pixels of the attached screenshot.")
        return "\n".join(lines)


def _duration(value: Any) -> int:
    duration = _integer("duration_ms", value)
    if not 100 <= duration <= 5000:
        raise ActionError("duration_ms must be within 100..5000")
    return duration


def _integer(key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError(f"{key} must be a number")
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ActionError(f"{key} must be finite")
        return int(round(value))
    return int(value)


__all__ = [
    "ALWAYS_AVAILABLE",
    "ActionDef",
    "ActionError",
    "ActionSpace",
    "COORDINATE_SPACES",
    "DEFINITIONS",
    "DIRECTIONS",
    "FINISH_STATUSES",
    "KEYS",
    "MAX_DRAG_WAYPOINTS",
    "OPTIONAL_TOOLS",
    "POINT_ACTIONS",
    "PRIMITIVE_ACTIONS",
]
