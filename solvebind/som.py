"""Set-of-Mark: draw UI element boxes and their indexes on the screenshot.

The annotated image is what the model sees when ``--som`` is on; the clean
frame is always saved next to it so exports can produce unannotated data.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from solvebind.observation import is_keyboard_key


_COLORS = (
    (230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
    (70, 190, 190), (240, 50, 230), (128, 128, 0), (0, 0, 128), (170, 110, 40),
)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_marks(image: Any, elements: Sequence[Mapping[str, Any]]) -> Any:
    """Return a copy of ``image`` with one labeled box per element."""

    from PIL import ImageDraw

    marked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(marked)
    size = max(10, round(min(marked.width, marked.height) / 36))
    font = _font(size)
    line = max(1, round(size / 8))
    for position, element in enumerate(elements):
        bbox = element.get("bbox")
        if not bbox or is_keyboard_key(element):
            continue
        color = _COLORS[position % len(_COLORS)]
        x1, y1, x2, y2 = (int(value) for value in bbox)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line)
        label = str(element.get("index", position))
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        width, height = right - left + 4, bottom - top + 4
        tx = max(0, min(x1, marked.width - width))
        ty = max(0, y1 - height) if y1 - height >= 0 else y1
        draw.rectangle((tx, ty, tx + width, ty + height), fill=color)
        draw.text((tx + 2 - left, ty + 2 - top), label, fill=(255, 255, 255), font=font)
    return marked


__all__ = ["draw_marks"]
