"""Export rollouts as SFT data and print episode summaries.

    python -m solvebind.export sft RUN_DIR [RUN_DIR ...] -o data/sft.jsonl --only-success
    python -m solvebind.export sft RUN_DIR -o data/vision.jsonl --grounding coordinates \
        --coordinate-space norm1000
    python -m solvebind.export sft RUN_DIR -o data/train.jsonl --profile train \
        --only-success --require-finish
    python -m solvebind.export view RUN_DIR/episodes/<task_id>/episode.json

Grounding modes:

* ``native`` (default): the prompt exactly as the live agent saw it,
  including the UI element list; the response is the parsed action.
* ``coordinates``: the prompt is re-rendered without the UI element list,
  Set-of-Mark images are replaced by the clean frames, and every element-index
  target in the response and history becomes the point the executor actually
  tapped. Use it to train pure-vision policies from the same rollouts. Steps
  whose index target never resolved are dropped, and so are steps whose
  thought cites an element index (``[12]``, ``index 12``): the student never
  sees those numbers.

``--profile train`` is coordinates grounding plus the ``train`` prompt
format (no Memory, State, or foreground-app line; ``memory_update`` removed
from responses), the same format ``run``/``serve --profile train`` use live.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from solvebind.actions import ActionSpace
from solvebind.agent.prompt import build_system_prompt
from solvebind.agent.render import RenderConfig, render_prompt, to_space
from solvebind.trajectory import (
    EPISODE_FILENAME,
    TRAJECTORY_FILENAME,
    episode_markdown,
    read_jsonl,
)


def find_episodes(paths: Iterable[str | Path]) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_file() and path.name == EPISODE_FILENAME:
            found.append(path)
        elif path.is_dir():
            found.extend(sorted(path.rglob(EPISODE_FILENAME)))
    return found


INDEX_MENTION = re.compile(r"\[\d+\]|\b(?:index|element)\s*#?\d+", re.IGNORECASE)


def samples_for_episode(
    episode_path: Path,
    *,
    grounding: str = "native",
    coordinate_space: str | None = None,
    raw_response: bool = False,
    keep_invalid: bool = False,
    absolute_images: bool = True,
    memory: bool | None = None,
    state: bool | None = None,
    app: bool | None = None,
    stats: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """SFT samples for one episode.

    ``memory``/``state``/``app`` only apply to ``coordinates`` grounding (the
    prompt is re-rendered there); ``None`` keeps the episode's own setting.
    """

    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    episode_dir = episode_path.parent
    trajectory = episode_dir / TRAJECTORY_FILENAME
    if not trajectory.is_file():
        return []
    task = episode.get("task", {}) or {}
    space_info = ((episode.get("episode", {}) or {}).get("action_space", {}) or {})
    live_space = str(space_info.get("coordinate_space", "pixel"))
    target_space = coordinate_space or live_space
    platform = str((episode.get("device", {}) or {}).get("platform", "android"))
    agent_info = episode.get("agent", {}) or {}
    memory_enabled = bool(agent_info.get("memory", True)) if memory is None else bool(memory)
    state = bool(agent_info.get("state", True)) if state is None else bool(state)
    app = bool(agent_info.get("foreground_app", True)) if app is None else bool(app)
    suffix = str((episode.get("agent", {}) or {}).get("system_prompt_suffix", "") or "")

    if grounding == "native" and target_space != live_space:
        raise ValueError("--coordinate-space conversion requires --grounding coordinates")
    system_prompt = None
    if grounding == "coordinates":
        names = space_info.get("actions") or []
        if not names:
            return []
        system_prompt = build_system_prompt(
            ActionSpace(names, ui_tree=False, coordinate_space=target_space),
            platform=platform,
            memory=memory_enabled,
            history_images=int(agent_info.get("history_images", 0) or 0),
            som=False,
            state=state,
            foreground_app=app,
        ) + suffix

    samples = []
    for row in read_jsonl(trajectory):
        if not row.get("valid") and not keep_invalid:
            continue
        messages = [dict(message) for message in row.get("messages", [])]
        response = row.get("response", "")
        parsed = row.get("parsed")
        if system_prompt is not None:
            if not row.get("valid") or parsed is None:
                continue
            converted = convert_response(
                parsed,
                (row.get("executed") or {}).get("resolved", {}) or {},
                source_space=live_space,
                target_space=target_space,
                screen_size=_screen_size(row),
                grounding=grounding,
            )
            if converted is None:
                continue
            if INDEX_MENTION.search(str(converted.get("thought", "") or "")):
                if stats is not None:
                    stats["index_thoughts_dropped"] = stats.get("index_thoughts_dropped", 0) + 1
                continue
            if not memory_enabled:
                converted.pop("memory_update", None)
            parsed = converted
            messages = _rerender(
                messages,
                row.get("render_inputs", {}) or {},
                system_prompt,
                RenderConfig(
                    grounding="coordinates",
                    coordinate_space=target_space,
                    memory=memory_enabled,
                    state=state,
                    app=app,
                ),
            )
            response = canonical_response(parsed)
        elif row.get("valid") and parsed is not None and not raw_response:
            response = canonical_response(parsed)
        if absolute_images:
            messages = _absolute_images(messages, episode_dir)
        messages.append({"role": "assistant", "content": response})
        samples.append(
            {
                "id": f"{task.get('benchmark', '')}/{task.get('task_id', episode_dir.name)}/{row.get('call', row.get('step'))}",
                "benchmark": task.get("benchmark", ""),
                "task_type": task.get("task_type", ""),
                "task_id": task.get("task_id", ""),
                "step": row.get("step"),
                "messages": messages,
                "images": _images(messages),
                "grounding": grounding,
                "coordinate_space": target_space,
                "episode_success": bool(episode.get("success")),
                "episode_reward": float(episode.get("reward", 0.0) or 0.0),
                "episode_status": episode.get("status", ""),
            }
        )
    return samples


def canonical_response(parsed: Mapping[str, Any]) -> str:
    value: dict[str, Any] = {
        "thought": parsed.get("thought", ""),
        "action": parsed.get("action", ""),
        "args": dict(parsed.get("args", {}) or {}),
    }
    if parsed.get("memory_update"):
        value["memory_update"] = parsed["memory_update"]
    return json.dumps(value, ensure_ascii=False)


def convert_response(
    parsed: Mapping[str, Any],
    resolved: Mapping[str, Any],
    *,
    source_space: str,
    target_space: str,
    screen_size: tuple[int, int],
    grounding: str,
) -> dict[str, Any] | None:
    """Rewrite targets as executed points in ``target_space``."""

    args = dict(parsed.get("args", {}) or {})
    executed = dict(resolved.get("args", {}) or {})
    if grounding == "coordinates" and "index" in args:
        if "x" not in executed or "y" not in executed:
            return None
        args.pop("index")
        args["x"], args["y"] = to_space(executed["x"], executed["y"], target_space, screen_size)
    if source_space != target_space:
        for xkey, ykey in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
            if xkey in args and ykey in args:
                if xkey not in executed or ykey not in executed:
                    return None
                args[xkey], args[ykey] = to_space(
                    executed[xkey], executed[ykey], target_space, screen_size
                )
    converted = dict(parsed)
    converted["args"] = args
    return converted


def _screen_size(row: Mapping[str, Any]) -> tuple[int, int]:
    inputs = row.get("render_inputs", {}) or {}
    return int(inputs.get("width", 0) or 0), int(inputs.get("height", 0) or 0)


def _rerender(
    messages: list[dict[str, Any]],
    render_inputs: Mapping[str, Any],
    system_prompt: str,
    config: RenderConfig,
) -> list[dict[str, Any]]:
    prompt = render_prompt(render_inputs, config)
    rebuilt = [{"role": "system", "content": system_prompt}]
    for message in messages[1:-1]:  # earlier screenshots, an attached zoom crop
        rebuilt.append(message)
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, list):
        content = [
            {**part, "text": prompt}
            if isinstance(part, Mapping) and part.get("type") == "text"
            else ({**part, "image": unmarked_image(str(part.get("image", "")))}
                  if isinstance(part, Mapping) and part.get("type") == "image"
                  else part)
            for part in content
        ]
    else:
        content = prompt
    rebuilt.append({"role": last.get("role", "user"), "content": content})
    return rebuilt


def unmarked_image(path: str) -> str:
    """The clean frame saved next to a Set-of-Mark image."""

    return path[: -len("_som.png")] + ".png" if path.endswith("_som.png") else path


def _absolute_images(messages: list[dict[str, Any]], base: Path) -> list[dict[str, Any]]:
    fixed = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "image":
                    image = Path(str(part.get("image", "")))
                    if not image.is_absolute():
                        image = (base / image).resolve()
                    part = {**part, "image": str(image)}
                parts.append(part)
            message = {**message, "content": parts}
        fixed.append(message)
    return fixed


def _images(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    images = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            images.extend(
                str(part["image"])
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "image"
            )
    return images


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m solvebind.export")
    commands = parser.add_subparsers(dest="command", required=True)

    sft = commands.add_parser("sft", help="write SFT jsonl")
    sft.add_argument("paths", nargs="+", help="run directories or episode.json files")
    sft.add_argument("-o", "--output", required=True)
    sft.add_argument("--profile", choices=("native", "train"), default="native",
                     help="train = coordinates grounding + the train prompt format")
    sft.add_argument("--only-success", action="store_true")
    sft.add_argument("--require-finish", action="store_true",
                     help="keep only episodes the agent ended with finish")
    sft.add_argument("--min-reward", type=float, default=None)
    sft.add_argument("--benchmark", default="", help="keep only this benchmark")
    sft.add_argument("--grounding", choices=("native", "coordinates"), default="native")
    sft.add_argument("--coordinate-space", choices=("pixel", "norm1000"), default=None)
    sft.add_argument("--raw-response", action="store_true",
                     help="keep the model's raw reply instead of the canonical JSON action")
    sft.add_argument("--keep-invalid", action="store_true")
    sft.add_argument("--relative-images", action="store_true")

    view = commands.add_parser("view", help="print an episode summary")
    view.add_argument("episode")

    args = parser.parse_args(argv)
    if args.command == "sft" and args.profile == "train":
        args.grounding = "coordinates"
    if args.command == "sft" and args.coordinate_space and args.grounding == "native":
        parser.error("--coordinate-space requires --grounding coordinates")
    if args.command == "view":
        payload = json.loads(Path(args.episode).read_text(encoding="utf-8"))
        sys.stdout.write(episode_markdown(payload))
        return 0

    episodes = find_episodes(args.paths)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    from solvebind.profiles import EXPORT_PROFILES

    render = dict(EXPORT_PROFILES[args.profile])
    stats = {
        "episodes": len(episodes),
        "exported_episodes": 0,
        "samples": 0,
        "filtered": 0,
        "errors": 0,
        "index_thoughts_dropped": 0,
    }
    with output.open("w", encoding="utf-8") as handle:
        for path in episodes:
            try:
                episode = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stats["errors"] += 1
                continue
            task = episode.get("task", {}) or {}
            if args.benchmark and task.get("benchmark") != args.benchmark:
                stats["filtered"] += 1
                continue
            if args.only_success and not episode.get("success"):
                stats["filtered"] += 1
                continue
            if args.require_finish and not (episode.get("termination", {}) or {}).get("finished_by_agent"):
                stats["filtered"] += 1
                continue
            if args.min_reward is not None and float(episode.get("reward", 0) or 0) < args.min_reward:
                stats["filtered"] += 1
                continue
            try:
                samples = samples_for_episode(
                    path,
                    grounding=args.grounding,
                    coordinate_space=args.coordinate_space,
                    raw_response=args.raw_response,
                    keep_invalid=args.keep_invalid,
                    absolute_images=not args.relative_images,
                    memory=render.get("memory"),
                    state=render.get("state"),
                    app=render.get("app"),
                    stats=stats,
                )
            except Exception as exc:
                stats["errors"] += 1
                print(f"[export] {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            if samples:
                stats["exported_episodes"] += 1
            for sample in samples:
                handle.write(json.dumps(sample, ensure_ascii=False))
                handle.write("\n")
            stats["samples"] += len(samples)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["canonical_response", "convert_response", "find_episodes", "main", "samples_for_episode"]
