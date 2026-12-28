"""Trajectory files written for every episode.

``trajectory.jsonl``  one line per model call: exact chat messages (image
                      paths relative to the episode directory), raw response,
                      parsed action, executed action, and the structured
                      ``render_inputs`` needed to re-render the prompt.
``episode.json``      the episode summary: task, score, termination, compact
                      steps, metrics, and run metadata.
``episode.md``        a one-line-per-step human summary.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


STEP_SCHEMA = "solvebind.step/1"
EPISODE_SCHEMA = "solvebind.episode/1"
TRAJECTORY_FILENAME = "trajectory.jsonl"
EPISODE_FILENAME = "episode.json"
PARTIAL_FILENAME = "episode.partial.json"


def relative_path(path: str, base_dir: Path) -> str:
    if not path:
        return path
    try:
        resolved = Path(path).resolve()
        base = base_dir.resolve()
    except OSError:
        return path
    if base in resolved.parents:
        return os.path.relpath(resolved, base)
    return path


def chat_messages(
    records: Sequence[Mapping[str, Any]],
    base_dir: Path,
) -> list[dict[str, Any]]:
    """``{"role","text","image"}`` records -> chat-format training messages."""

    messages: list[dict[str, Any]] = []
    for record in records:
        text = str(record.get("text", ""))
        image = str(record.get("image", "") or "")
        if image:
            content: Any = [
                {"type": "image", "image": relative_path(image, base_dir)},
                {"type": "text", "text": text},
            ]
        else:
            content = text
        messages.append({"role": str(record.get("role", "user")), "content": content})
    return messages


def _relative_inputs(inputs: Mapping[str, Any], base_dir: Path) -> dict[str, Any]:
    value = dict(inputs)
    tool = dict(value.get("tool_result", {}) or {})
    if tool.get("image"):
        tool["image"] = relative_path(str(tool["image"]), base_dir)
        value["tool_result"] = tool
    return value


class TrajectoryWriter:
    """Append-only ``trajectory.jsonl`` writer; truncates on creation."""

    def __init__(self, episode_dir: Path, *, benchmark: str, task_id: str, task_type: str) -> None:
        self.episode_dir = Path(episode_dir)
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.episode_dir / TRAJECTORY_FILENAME
        self.path.write_text("", encoding="utf-8")
        self.header = {"benchmark": benchmark, "task_id": task_id, "task_type": task_type}

    def write(
        self,
        *,
        step: int,
        call: int,
        messages: Sequence[Mapping[str, Any]],
        response: str,
        usage: Mapping[str, Any],
        render_inputs: Mapping[str, Any],
        screenshot: str,
        parsed: Mapping[str, Any] | None,
        error: str = "",
        executed: Mapping[str, Any] | None = None,
        env: Mapping[str, Any] | None = None,
    ) -> None:
        line = {
            "schema": STEP_SCHEMA,
            **self.header,
            "step": step,
            "call": call,
            "messages": chat_messages(messages, self.episode_dir),
            "response": response,
            "valid": parsed is not None and not error,
            "error": error,
            "parsed": dict(parsed) if parsed is not None else None,
            "executed": dict(executed) if executed is not None else None,
            "env": dict(env or {}),
            "screenshot": relative_path(screenshot, self.episode_dir),
            "render_inputs": _relative_inputs(render_inputs, self.episode_dir),
            "usage": dict(usage),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False, default=str))
            handle.write("\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


# --------------------------------------------------------------------------
# episode.md


_QUIET_RESULTS = {"", "ok"}


def episode_markdown(episode: Mapping[str, Any]) -> str:
    task = episode.get("task", {}) or {}
    run = episode.get("run", {}) or {}
    verdict = "success" if episode.get("success") else f"{episode.get('status', 'failure')}"
    termination = (episode.get("termination", {}) or {}).get("termination", "")
    lines = [
        f"# {task.get('benchmark', '')}/{task.get('task_type', '')} — {verdict}",
        "",
        f"- task_id: {task.get('task_id', '')} · reward: {episode.get('reward', 0)} · "
        f"termination: {termination} · steps: {len(episode.get('steps', []) or [])}"
        + (f" · model: {run['model']}" if run.get("model") else ""),
    ]
    for note in episode.get("notes", []) or []:
        lines.append(f"- note: {note}")
    if episode.get("error"):
        lines.append(f"- error: {episode['error']}")
    lines += ["", f"> {episode.get('instruction', '')}", "", "## Steps", ""]
    for step in episode.get("steps", []) or []:
        line = f"{int(step.get('step', 0)):>4}. "
        if not step.get("valid", True):
            line += f"(invalid output) {str(step.get('error', ''))[:120]}"
            lines.append(line)
            continue
        line += _render(step.get("action", ""), step.get("args", {}) or {})
        if step.get("target"):
            line += f" {json.dumps(str(step['target'])[:60], ensure_ascii=False)}"
        thought = " ".join(str(step.get("thought", "") or "").split())
        if thought:
            line += f" — {thought[:160]}"
        if step.get("error"):
            line += f"  ✗ {str(step['error'])[:120]}"
        if step.get("signal"):
            line += f"  [env: {step['signal']}]"
        if step.get("loop_warning"):
            line += "  ⚠ loop"
        lines.append(line)
    score = episode.get("score") or {}
    if score:
        lines += ["", "## Result", "", f"- reward: {score.get('reward')}", f"- reason: {score.get('reason', '')}"]
    return "\n".join(lines) + "\n"


def _render(action: str, args: Mapping[str, Any]) -> str:
    parts = [str(action)]
    if "index" in args:
        parts.append(f"[{args['index']}]")
    elif "x" in args and "y" in args:
        parts.append(f"({args['x']},{args['y']})")
    for key, value in args.items():
        if key in {"index", "x", "y"}:
            continue
        rendered = (
            json.dumps(value[:80], ensure_ascii=False)
            if isinstance(value, str)
            else json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        )
        parts.append(f"{key}={rendered}")
    return " ".join(parts)


__all__ = [
    "EPISODE_FILENAME",
    "EPISODE_SCHEMA",
    "PARTIAL_FILENAME",
    "STEP_SCHEMA",
    "TRAJECTORY_FILENAME",
    "TrajectoryWriter",
    "chat_messages",
    "episode_markdown",
    "read_jsonl",
    "relative_path",
    "write_json",
]
