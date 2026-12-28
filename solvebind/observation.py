"""The common UI element format and its compact text rendering.

Every device backend converts its native UI tree into plain dicts:

    {"index": 9, "class_name": "android.widget.Button", "text": "Save",
     "content_description": "", "hint_text": "", "resource_name": "...",
     "bbox": [x1, y1, x2, y2], "clickable": True, ...}

``index`` is the element's position in the device's full native list, so an
index stays meaningful even after filtering. ``bbox`` is in screenshot pixels.
Only true flags are stored. The model sees one short line per element:

    [9] Button "Save" @540,732 click
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Mapping, Sequence


TEXT_FIELDS = (
    "text",
    "content_description",
    "hint_text",
    "tooltip",
    "resource_name",
    "class_name",
)
FLAG_FIELDS = (
    "clickable",
    "long_clickable",
    "editable",
    "scrollable",
    "checked",
    "selected",
)
_FLAG_SHORT = {
    "clickable": "click",
    "long_clickable": "long",
    "editable": "edit",
    "scrollable": "scroll",
    "checked": "checked",
    "selected": "selected",
}
_ACTIONABLE = ("clickable", "long_clickable", "editable", "scrollable")
_LABEL_LIMIT = 80
# Soft-keyboard character keys and the IME navigation bar. The IME action key
# (Search/Go/Enter) and the suggestion strip stay visible.
_KEYBOARD_KEY = re.compile(
    r"(inputmethod[^:]*:id/key_pos_(?!ime_action$|header_)\w+$)"
    r"|(^android:id/input_method_nav_\w+$)"
)


def make_element(
    index: int,
    *,
    bbox: Sequence[float] | None,
    texts: Mapping[str, Any],
    flags: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one element dict in the common format."""

    element: dict[str, Any] = {"index": int(index)}
    for key in TEXT_FIELDS:
        value = compact_text(texts.get(key))
        if value:
            element[key] = value
    if bbox is not None:
        element["bbox"] = [int(round(value)) for value in bbox]
    for key in FLAG_FIELDS:
        if flags.get(key):
            element[key] = True
    return element


def filter_elements(
    elements: Iterable[Mapping[str, Any]],
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    """Keep useful visible elements; return (kept, number_of_useful_elements)."""

    kept: list[dict[str, Any]] = []
    useful = 0
    for element in elements:
        bbox = element.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
        has_text = any(element.get(key) for key in TEXT_FIELDS[:4])
        actionable = any(element.get(key) for key in _ACTIONABLE)
        if not (has_text or actionable):
            continue
        useful += 1
        if len(kept) < limit:
            kept.append(dict(element))
    return kept, useful


def compact_text(value: Any, limit: int = 240) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())[:limit]


def element_label(element: Mapping[str, Any]) -> str:
    for key in ("text", "content_description", "hint_text", "tooltip"):
        value = str(element.get(key, "") or "").strip()
        if value:
            return value
    resource = str(element.get("resource_name", "") or "")
    return resource.rsplit("/", 1)[-1] if resource else ""


def element_center(element: Mapping[str, Any]) -> tuple[int, int] | None:
    bbox = element.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (int(value) for value in bbox)
    return (x1 + x2) // 2, (y1 + y2) // 2


def is_keyboard_key(element: Mapping[str, Any]) -> bool:
    return bool(_KEYBOARD_KEY.search(str(element.get("resource_name", "") or "")))


def find_element(
    elements: Sequence[Mapping[str, Any]] | None,
    *,
    index: Any = None,
    x: Any = None,
    y: Any = None,
) -> Mapping[str, Any] | None:
    """Resolve an action target by index, or the smallest labeled box at a point."""

    if not elements:
        return None
    if index is not None:
        for element in elements:
            if element.get("index") == index:
                return element
        return None
    if x is None or y is None:
        return None
    try:
        px, py = int(x), int(y)
    except (TypeError, ValueError):
        return None
    best: Mapping[str, Any] | None = None
    best_area: int | None = None
    for element in elements:
        bbox = element.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = (int(value) for value in bbox)
        if not (x1 <= px <= x2 and y1 <= py <= y2) or not element_label(element):
            continue
        area = max(1, (x2 - x1) * (y2 - y1))
        if best_area is None or area < best_area:
            best, best_area = element, area
    return best


def render_ui_element(element: Mapping[str, Any]) -> str:
    class_name = str(element.get("class_name", "") or "").rsplit(".", 1)[-1]
    label = element_label(element)
    if len(label) > _LABEL_LIMIT:
        label = label[: _LABEL_LIMIT - 1] + "…"
    text_value = str(element.get("text", "") or "").strip()
    hint = str(element.get("hint_text", "") or "").strip()
    parts = [f"[{element.get('index', '?')}]", class_name or "View"]
    if label:
        parts.append(json.dumps(label, ensure_ascii=False))
    if hint and hint != label and not text_value:
        parts.append(f"hint={json.dumps(hint[:_LABEL_LIMIT], ensure_ascii=False)}")
    center = element_center(element)
    if center is not None:
        parts.append(f"@{center[0]},{center[1]}")
    flags = [short for key, short in _FLAG_SHORT.items() if element.get(key)]
    if flags:
        parts.append(" ".join(flags))
    return " ".join(parts)


def render_ui_elements(
    elements: Sequence[Mapping[str, Any]] | None,
    *,
    total: int = 0,
    coordinate_space: str = "pixel",
    screen_size: tuple[int, int] | None = None,
) -> str:
    """Render the element list; centers follow the action coordinate space."""

    if not elements:
        return "(no UI elements)"
    lines: list[str] = []
    hidden_keys = 0
    for element in elements:
        if is_keyboard_key(element):
            hidden_keys += 1
            continue
        if coordinate_space == "norm1000" and screen_size:
            element = to_norm1000_element(element, screen_size)
        lines.append(render_ui_element(element))
    if hidden_keys:
        lines.append(
            f"(on-screen keyboard open; {hidden_keys} keyboard keys hidden; "
            "use type to enter text)"
        )
    omitted = max(0, int(total or 0) - len(elements))
    if omitted:
        lines.append(f"({omitted} more elements not listed; scroll or use the screenshot)")
    return "\n".join(lines)


def to_norm1000_element(
    element: Mapping[str, Any],
    screen_size: tuple[int, int],
) -> dict[str, Any]:
    width, height = screen_size
    bbox = element.get("bbox")
    converted = dict(element)
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and width > 0 and height > 0:
        converted["bbox"] = [
            round(bbox[0] * 1000 / width),
            round(bbox[1] * 1000 / height),
            round(bbox[2] * 1000 / width),
            round(bbox[3] * 1000 / height),
        ]
    return converted


__all__ = [
    "FLAG_FIELDS",
    "TEXT_FIELDS",
    "compact_text",
    "element_center",
    "element_label",
    "filter_elements",
    "find_element",
    "is_keyboard_key",
    "make_element",
    "render_ui_element",
    "render_ui_elements",
    "to_norm1000_element",
]
