"""Public trajectory diagnostics shared by every benchmark.

The tracker sees only what the agent sees (observations, actions, execution
results) and never benchmark evaluation signals. It reports budgets, whether
the screen changed, repetition, and a revisit-based loop warning. It never
changes an action; it can only ask the episode to stop when ``stop_on_loop``
is enabled.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from solvebind.observation import element_label, find_element, is_keyboard_key
from solvebind.datatypes import Action, ExecutionResult, Observation


@dataclass(frozen=True)
class TrackerConfig:
    recent_limit: int = 12
    max_cycle_length: int = 4
    # Revisit-based loop detection: an action "revisits" when the same
    # semantic action was already taken from the same screen. The defaults
    # were calibrated on 580 AndroidWorld episodes (warn: 3/305 successful
    # episodes flagged; stop: 0/305 successful, 44/275 failures cut short).
    loop_warn_window: int = 8
    loop_warn_revisits: int = 5
    loop_stop_window: int = 12
    loop_stop_revisits: int = 8
    loop_stop_grace: int = 4
    stop_on_loop: bool = False

    def __post_init__(self) -> None:
        for window, count in (
            (self.loop_warn_window, self.loop_warn_revisits),
            (self.loop_stop_window, self.loop_stop_revisits),
        ):
            if window < 1 or not 1 <= count <= window:
                raise ValueError("loop revisit counts must be within 1..window")


@dataclass
class TrackerState:
    action_steps: int = 0
    tool_steps: int = 0
    failures: int = 0
    last_ok: bool = True
    last_error: str = ""
    unchanged_steps: int = 0
    state_changes: int = 0
    consecutive_same_action: int = 0
    recent_signatures: list[str] = field(default_factory=list)
    recent_transitions: list[str] = field(default_factory=list)
    cycle_length: int = 0
    cycle_repetitions: int = 0
    loop_keys: set[str] = field(default_factory=set)
    loop_flags: list[bool] = field(default_factory=list)
    loop_revisits_total: int = 0
    loop_warning: bool = False
    loop_warning_since: int | None = None
    stop_reason: str = ""


class TrajectoryTracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self.state = TrackerState()
        self.step_budget: int | None = None
        self.tool_budget: int | None = None

    def reset(self, *, step_budget: int | None, tool_budget: int | None) -> None:
        self.state = TrackerState()
        self.step_budget = step_budget
        self.tool_budget = tool_budget

    # ------------------------------------------------------------------ update

    def update(
        self,
        *,
        execution: ExecutionResult,
        before: Observation,
        after: Observation,
    ) -> None:
        state = self.state
        action = execution.action
        if execution.read_only:
            state.tool_steps += 1
        else:
            state.action_steps += 1
        state.last_ok = bool(execution.ok)
        state.last_error = execution.error if not execution.ok else ""
        if not execution.ok:
            state.failures += 1

        signature = _action_signature(action)
        state.recent_signatures = (state.recent_signatures + [signature])[
            -self.config.recent_limit :
        ]
        signatures = state.recent_signatures
        if len(signatures) >= 2 and signatures[-1] == signatures[-2]:
            state.consecutive_same_action += 1
        else:
            state.consecutive_same_action = 0

        transition = _hash([signature, observation_fingerprint(before), observation_fingerprint(after)])
        state.recent_transitions = (state.recent_transitions + [transition])[
            -self.config.recent_limit :
        ]
        state.cycle_length, state.cycle_repetitions = _detect_cycle(
            state.recent_transitions, self.config.max_cycle_length
        )
        self._update_loop(execution, before)

        if execution.read_only:
            return
        if observations_differ(before, after):
            state.state_changes += 1
            state.unchanged_steps = 0
        else:
            state.unchanged_steps += 1

    def _update_loop(self, execution: ExecutionResult, before: Observation) -> None:
        semantic = semantic_signature(execution, before)
        if semantic is None:
            return
        state = self.state
        config = self.config
        key = _hash([semantic, ui_state_fingerprint(before)])
        revisit = key in state.loop_keys
        state.loop_keys.add(key)
        state.loop_revisits_total += int(revisit)
        flags = state.loop_flags
        flags.append(revisit)
        del flags[: max(0, len(flags) - max(config.loop_warn_window, config.loop_stop_window))]
        counted = state.action_steps + state.tool_steps
        warn = (
            len(flags) >= config.loop_warn_window
            and sum(flags[-config.loop_warn_window :]) >= config.loop_warn_revisits
        )
        state.loop_warning = warn
        if warn and state.loop_warning_since is None:
            state.loop_warning_since = counted
        elif not warn and not any(flags[-config.loop_warn_window :]):
            state.loop_warning_since = None
        if (
            config.stop_on_loop
            and not state.stop_reason
            and state.loop_warning_since is not None
            and counted - state.loop_warning_since >= config.loop_stop_grace
            and len(flags) >= config.loop_stop_window
            and sum(flags[-config.loop_stop_window :]) >= config.loop_stop_revisits
        ):
            state.stop_reason = "loop_detected"

    # ------------------------------------------------------------------ views

    def context(self) -> dict[str, Any]:
        state = self.state
        window = self.config.loop_warn_window
        return {
            "budget": {
                "steps_used": state.action_steps,
                "steps_remaining": (
                    None if self.step_budget is None
                    else max(0, self.step_budget - state.action_steps)
                ),
                "tools_used": state.tool_steps,
                "tools_remaining": (
                    None if self.tool_budget is None
                    else max(0, self.tool_budget - state.tool_steps)
                ),
            },
            "progress": {
                "unchanged_steps": state.unchanged_steps,
                "state_changes": state.state_changes,
            },
            "execution": {
                "last_ok": state.last_ok,
                "last_error": state.last_error,
                "failures": state.failures,
            },
            "repetition": {
                "consecutive_same_action": state.consecutive_same_action,
                "cycle_detected": (
                    state.cycle_repetitions >= 3
                    if state.cycle_length == 1
                    else state.cycle_repetitions >= 2
                ),
                "cycle_length": state.cycle_length,
                "loop_warning": state.loop_warning,
                "loop_revisits_in_window": sum(state.loop_flags[-window:]),
                "loop_window": window,
                "loop_revisits_total": state.loop_revisits_total,
            },
        }

    def stop_reason(self) -> str:
        return self.state.stop_reason


# --------------------------------------------------------------------------
# rendering


def render_state_lines(context: Mapping[str, Any]) -> list[str]:
    """Short sentences for the prompt; all-zero facts are omitted."""

    lines: list[str] = []
    budget = context.get("budget", {}) or {}
    used = int(budget.get("steps_used", 0) or 0)
    remaining = budget.get("steps_remaining")
    if remaining is not None:
        lines.append(f"Budget: {used} of {used + int(remaining)} actions used, {int(remaining)} left.")
        if int(remaining) <= 2:
            lines.append("Budget is almost exhausted: finish now if the task is visibly done.")
    tools_remaining = budget.get("tools_remaining")
    tools_used = int(budget.get("tools_used", 0) or 0)
    if tools_used or (tools_remaining is not None and tools_remaining > 0):
        lines.append(
            f"Read-only tools: {tools_used} used"
            + (f", {int(tools_remaining)} left." if tools_remaining is not None else ".")
        )
    execution = context.get("execution", {}) or {}
    if execution.get("last_ok") is False:
        error = str(execution.get("last_error", "") or "unknown error")
        lines.append(f"Last action failed: {error[:200]}")
    progress = context.get("progress", {}) or {}
    unchanged = int(progress.get("unchanged_steps", 0) or 0)
    if used and unchanged:
        lines.append(
            "The screen did not change after the last action."
            if unchanged == 1
            else f"The screen has not changed for the last {unchanged} actions."
        )
    repetition = context.get("repetition", {}) or {}
    if repetition.get("loop_warning"):
        lines.append(
            f"Loop warning: {repetition.get('loop_revisits_in_window')} of your last "
            f"{repetition.get('loop_window')} actions repeated an action already taken "
            "from the same screen. Change the target or the approach."
        )
    elif repetition.get("cycle_detected"):
        lines.append("Your recent actions are cycling between the same screens.")
    elif int(repetition.get("consecutive_same_action", 0) or 0) >= 2 and unchanged:
        count = int(repetition["consecutive_same_action"]) + 1
        lines.append(f"The same action was issued {count} times in a row.")
    return lines


# --------------------------------------------------------------------------
# fingerprints (public evidence only)


def observations_differ(before: Observation, after: Observation) -> bool:
    """UI tree or visual change; pixels are compared even when the tree is equal."""

    if _normalized_ui(before.ui_elements) != _normalized_ui(after.ui_elements):
        return True
    return _screenshots_differ(_clean(before), _clean(after))


def observation_fingerprint(observation: Observation) -> str:
    return _hash(
        {
            "ui": _normalized_ui(observation.ui_elements),
            "visual": _visual_fingerprint(_clean(observation)),
        }
    )


def ui_state_fingerprint(observation: Observation) -> str:
    """Screen identity for loop detection; ignores status bar and keyboard keys."""

    if observation.ui_elements is None:
        return "visual:" + _visual_fingerprint(_clean(observation))
    items = []
    for element in observation.ui_elements:
        if str(element.get("resource_name", "")).startswith("com.android.systemui"):
            continue
        if is_keyboard_key(element):
            continue
        items.append(
            [
                str(element.get("class_name", "") or "").rsplit(".", 1)[-1],
                element_label(element)[:80],
                bool(element.get("checked")),
                bool(element.get("selected")),
            ]
        )
    items.sort()
    return _hash(items)


def semantic_signature(execution: ExecutionResult, before: Observation) -> str | None:
    """What an action targets, not how it addresses it; ``wait`` is ignored."""

    action = execution.action
    if action.name in {"wait", "zoom"}:
        return None
    args = dict(execution.resolved.get("args", {}) or action.args)
    parts = [action.name]
    element = find_element(
        before.ui_elements,
        index=action.args.get("index"),
        x=args.get("x"),
        y=args.get("y"),
    )
    if element is not None:
        parts.append(_loop_text(element_label(element)))
    elif "x" in args and "y" in args:
        parts.append(f"p{int(args['x']) // 50},{int(args['y']) // 50}")
    if "x1" in args and "x2" in args:
        parts.append(
            f"d{int(args['x1']) // 50},{int(args['y1']) // 50}"
            f"-{int(args['x2']) // 50},{int(args['y2']) // 50}"
        )
    for key in ("text", "direction", "key", "name", "status"):
        if key in action.args:
            parts.append(_loop_text(action.args[key]))
    return "|".join(parts)


def _clean(observation: Observation) -> str:
    """The unannotated frame (Set-of-Mark boxes must not count as changes)."""

    return observation.clean_screenshot_path or observation.screenshot_path


def _action_signature(action: Action) -> str:
    return json.dumps(
        {"action": action.name, "args": dict(sorted(action.args.items()))},
        ensure_ascii=True,
        sort_keys=True,
        default=str,
    )


def _loop_text(value: Any) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", str(value).lower()).split())[:60]


def _normalized_ui(elements: Any) -> list[Mapping[str, Any]]:
    if not elements:
        return []
    return [
        dict(item)
        for item in elements
        if not str(item.get("resource_name", "")).startswith("com.android.systemui")
    ]


def _normalized_image(path: str):
    from PIL import Image

    with Image.open(Path(path)) as source:
        image = source.convert("RGB")
        top = min(image.height - 1, round(image.height * 0.07))
        image = image.crop((0, top, image.width, image.height))
        return image.resize((96, 160))


def _screenshots_differ(before_path: str, after_path: str) -> bool:
    if not before_path or not after_path or before_path == after_path:
        return False
    try:
        from PIL import ImageChops

        before = _normalized_image(before_path)
        after = _normalized_image(after_path)
    except (OSError, ValueError, ImportError):
        return False
    histogram = ImageChops.difference(before, after).convert("L").histogram()
    pixels = max(1, before.width * before.height)
    changed = sum(histogram[12:]) / pixels
    mean = sum(level * count for level, count in enumerate(histogram)) / pixels
    return changed >= 0.0015 and mean >= 0.35


def _visual_fingerprint(path: str) -> str:
    if not path:
        return ""
    try:
        image = _normalized_image(path)
    except (OSError, ValueError, ImportError):
        return ""
    quantized = image.point(lambda value: (value // 16) * 16)
    return hashlib.blake2b(quantized.tobytes(), digest_size=16).hexdigest()


def _detect_cycle(signatures: list[str], max_length: int) -> tuple[int, int]:
    maximum = min(max_length, len(signatures) // 2)
    for length in range(1, maximum + 1):
        pattern = signatures[-length:]
        repetitions = 1
        cursor = len(signatures) - length
        while cursor >= length and signatures[cursor - length : cursor] == pattern:
            repetitions += 1
            cursor -= length
        if repetitions >= 2:
            return length, repetitions
    return 0, 0


def _hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.blake2b(encoded.encode("utf-8"), digest_size=16).hexdigest()


__all__ = [
    "TrackerConfig",
    "TrajectoryTracker",
    "observation_fingerprint",
    "observations_differ",
    "render_state_lines",
    "semantic_signature",
    "ui_state_fingerprint",
]
