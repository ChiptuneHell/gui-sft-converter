"""Per-step user prompt rendering.

The renderer works from ``render_inputs``, a JSON-serializable dict that the
agent records in every trajectory step. Exporters can therefore re-render the
exact same step under another observation format (for example without the UI
element list, with all targets expressed as coordinates).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from solvebind.agent.memory import render_memory_lines
from solvebind.observation import render_ui_elements
from solvebind.tracker import render_state_lines


@dataclass(frozen=True)
class RenderConfig:
    """``grounding="coordinates"`` drops the UI list and shows history targets
    as coordinates; ``"native"`` renders what the live agent saw."""

    grounding: str = "native"
    coordinate_space: str = "pixel"
    memory: bool = True
    # The tracker's State section (budget, unchanged screen, loop warning).
    state: bool = True
    # The "Foreground app" line.
    app: bool = True

    def __post_init__(self) -> None:
        if self.grounding not in {"native", "coordinates"}:
            raise ValueError("grounding must be native or coordinates")


_LABEL_LIMIT = 80


def render_prompt(inputs: Mapping[str, Any], config: RenderConfig | None = None) -> str:
    config = config or RenderConfig()
    width, height = int(inputs.get("width", 0) or 0), int(inputs.get("height", 0) or 0)
    sections = [
        f"Task: {inputs.get('instruction', '')}",
        f"Step {int(inputs.get('step', 0) or 0) + 1} · screenshot {width}x{height}",
    ]
    app = str(inputs.get("app", "") or "") if config.app else ""
    if app:
        sections[-1] += f"\nForeground app: {app}"
    history = render_history(
        inputs.get("history", []) or [],
        config=config,
        screen_size=(width, height),
    )
    if history:
        sections.append("Recent actions:\n" + "\n".join(history))
    feedback = str(inputs.get("feedback", "") or "").strip()
    if feedback:
        sections.append(f"Last result: {feedback}")
    state = render_state_lines(inputs.get("state", {}) or {}) if config.state else []
    if state:
        sections.append("State:\n" + "\n".join(state))
    if config.memory:
        memory = render_memory_lines(inputs.get("memory", {}) or {})
        if memory:
            sections.append("Memory:\n" + "\n".join(memory))
    tool = render_tool_result(inputs.get("tool_result", {}) or {})
    if tool:
        sections.append("Tool result:\n" + tool)
    elements = inputs.get("ui_elements")
    if config.grounding == "native" and elements is not None:
        sections.append(
            'UI elements ([index] type "label" @center_x,center_y flags):\n'
            + render_ui_elements(
                elements,
                total=int(inputs.get("ui_elements_total", 0) or 0),
                coordinate_space=config.coordinate_space,
                screen_size=(width, height),
            )
        )
    sections.append("Return exactly one JSON action.")
    return "\n\n".join(sections)


def render_history(
    history: Sequence[Mapping[str, Any]],
    *,
    config: RenderConfig,
    screen_size: tuple[int, int],
) -> list[str]:
    lines = []
    for item in history:
        args = item.get("args", {}) or {}
        if config.grounding == "coordinates":
            args = coordinate_args(item, config.coordinate_space, screen_size)
        line = f"#{item.get('step', '?')} " + render_action(
            str(item.get("action", "")),
            args,
            target=str(item.get("target", "") or ""),
        )
        result = str(item.get("result", "") or "")
        if result:
            line += f" -> {result}"
        lines.append(line)
    return lines


def coordinate_args(
    item: Mapping[str, Any],
    coordinate_space: str,
    screen_size: tuple[int, int],
) -> dict[str, Any]:
    """Model args with every index target replaced by its executed point."""

    args = dict(item.get("args", {}) or {})
    resolved = item.get("resolved_args", {}) or {}
    if "index" in args and "x" in resolved and "y" in resolved:
        args.pop("index")
        args["x"], args["y"] = to_space(
            resolved["x"], resolved["y"], coordinate_space, screen_size
        )
    elif item.get("model_space") and item.get("model_space") != coordinate_space:
        for xkey, ykey in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
            if xkey in resolved and ykey in resolved and xkey in args:
                args[xkey], args[ykey] = to_space(
                    resolved[xkey], resolved[ykey], coordinate_space, screen_size
                )
    return args


def to_space(
    x: Any,
    y: Any,
    coordinate_space: str,
    screen_size: tuple[int, int],
) -> tuple[int, int]:
    """Pixel coordinates -> the requested coordinate space."""

    width, height = screen_size
    if coordinate_space == "norm1000" and width > 0 and height > 0:
        return round(float(x) * 1000 / width), round(float(y) * 1000 / height)
    return int(round(float(x))), int(round(float(y)))


def render_action(action: str, args: Mapping[str, Any], *, target: str = "") -> str:
    parts = [action]
    if "index" in args:
        parts.append(f"[{args['index']}]")
    elif "x" in args and "y" in args:
        parts.append(f"({args['x']},{args['y']})")
    if target:
        parts.append(json.dumps(target[:_LABEL_LIMIT], ensure_ascii=False))
    for key, value in args.items():
        if key in {"index", "x", "y"}:
            continue
        rendered = (
            json.dumps(value[:120], ensure_ascii=False)
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


def render_tool_result(tool_result: Mapping[str, Any]) -> str:
    if not tool_result:
        return ""
    name = str(tool_result.get("tool", "tool"))
    if tool_result.get("error"):
        return f"{name} failed: {tool_result['error']}"
    if tool_result.get("image"):
        return f"{name}: an enlarged crop of region {tool_result.get('region')} is attached above."
    compact = {key: value for key, value in tool_result.items() if key not in {"tool", "image"}}
    return f"{name}: {json.dumps(compact, ensure_ascii=False, default=str)[:600]}"


__all__ = [
    "RenderConfig",
    "coordinate_args",
    "render_action",
    "render_history",
    "render_prompt",
    "render_tool_result",
    "to_space",
]
