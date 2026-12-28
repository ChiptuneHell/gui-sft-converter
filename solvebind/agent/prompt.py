"""The single system prompt used for every benchmark.

It describes the output protocol, the observation format, generic GUI
working habits, and the current action space. It never mentions a benchmark,
an app, or a task family.
"""

from __future__ import annotations

from solvebind.actions import ActionSpace


PROMPT_VERSION = "1.2"

_PLATFORM_NAMES = {"android": "an Android phone", "fake": "a test device"}


def build_system_prompt(
    action_space: ActionSpace,
    *,
    platform: str = "android",
    memory: bool = True,
    history_images: int = 0,
    som: bool = False,
    state: bool = True,
    foreground_app: bool = True,
) -> str:
    device = _PLATFORM_NAMES.get(platform, f"a {platform} device")
    received = ["the task", "a screenshot of the current screen", "your recent actions"]
    if state:
        received.append("a short State section")
    if memory:
        received.append("your Memory")
    if action_space.ui_tree:
        received.append("the visible UI elements")
    observation_lines = [
        "Each step you receive " + ", ".join(received[:-1]) + ", and " + received[-1] + "."
    ]
    if action_space.ui_tree:
        observation_lines.append(
            "UI element lines read `[index] Type \"label\" @center_x,center_y flags`. "
            "The list can be incomplete: anything visible only in the screenshot can "
            "still be targeted by coordinates."
        )
    if som and action_space.ui_tree:
        observation_lines.append(
            "Numbered boxes are drawn on the current screenshot; each number is the "
            "index of that UI element."
        )
    if history_images:
        observation_lines.append(
            f"Up to {history_images} earlier screenshot(s) come before the current one, "
            "oldest first. Compare them with the current screen to check whether your "
            "last action had the intended effect. Coordinates always refer to the "
            "current (last) screenshot."
        )
    if foreground_app:
        observation_lines.append(
            "When shown, Foreground app names the app/activity currently in front."
        )
    protocol = [
        "Return exactly one JSON object and nothing else:",
        '{"thought": "one short sentence", "action": "<name>", "args": {...}}',
    ]
    if memory:
        protocol += [
            "",
            'Add "memory_update" only when your task memory changed. It is a delta:',
            '{"memory_update": {"summary": "...", "subgoals": [{"id": "save", '
            '"description": "...", "status": "confirmed", "evidence": "..."}], '
            '"facts": {"key": "value"}}}',
            "- Include only changed fields. Subgoals are matched by a stable id; give "
            'a description when creating one; {"id": "x", "remove": true} deletes one.',
            "- Status is pending|attempted|confirmed|uncertain. Confirm only with "
            "evidence visible on the current screen.",
            "- facts merge by key (null deletes). Keep exact values, lists, and "
            "counters there.",
        ]
    habits = [
        "### How to work",
        "1. Read the whole task and the current screen before acting.",
        "2. Take one grounded action per step, then check its visible effect in the "
        "next screenshot. Never assume an action worked.",
        "3. Prefer an unambiguous UI element index when one exists; otherwise use "
        "coordinates from the screenshot."
        if action_space.ui_tree
        else "3. Target things by their coordinates in the screenshot.",
        "4. If the screen did not change or you are repeating yourself, change the "
        "target or the approach instead of repeating the same action.",
        "5. Respect the remaining budget shown in State." if state else "5. Do not waste actions.",
        "6. Call finish with status complete only after the result is visible. Use "
        "status infeasible only after genuinely different attempts failed. If the "
        "task asks for information, put it in finish.answer.",
    ]
    return "\n\n".join(
        (
            f"You operate {device} to complete a task for a user.",
            "\n".join(observation_lines),
            "\n".join(protocol),
            "\n".join(habits),
            action_space.prompt_block(),
        )
    )


__all__ = ["PROMPT_VERSION", "build_system_prompt"]
