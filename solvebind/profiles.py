"""Named observation/prompt profiles.

``harness`` (default) is the full agent: UI element list, model memory, the
tracker's State section, the foreground app, optional tools.

``train`` is the format a trained policy sees, kept identical for SFT export,
RL rollouts, and evaluation of the trained model: screenshot(s), task, recent
actions, last result, and coordinates only; no UI list, memory, State,
foreground app, Set-of-Mark, or tools. It matches what public GUI trajectory
datasets can be converted to, and it keeps model gains separate from harness
gains.

``run --profile train`` / ``serve --profile train`` apply it live;
``export sft --profile train`` re-renders rollouts collected under any
profile into it.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping


PROFILES: dict[str, Mapping[str, Any]] = {
    "harness": {},
    "train": {
        "ui_tree": False,
        "memory": False,
        "state": False,
        "foreground_app": False,
        "som": False,
        "tools": [],
    },
}

# What ``export sft --profile train`` re-renders with.
EXPORT_PROFILES: dict[str, Mapping[str, Any]] = {
    "native": {},
    "train": {"grounding": "coordinates", "memory": False, "state": False, "app": False},
}


def apply_profile(args: argparse.Namespace) -> None:
    """Overwrite the parsed options a profile fixes (the profile wins)."""

    for key, value in PROFILES[args.profile].items():
        if hasattr(args, key):
            setattr(args, key, list(value) if isinstance(value, list) else value)


__all__ = ["EXPORT_PROFILES", "PROFILES", "apply_profile"]
