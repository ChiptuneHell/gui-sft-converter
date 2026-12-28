"""Command line entry point.

    python -m solvebind list
    python -m solvebind tasks     --benchmark <name>
    python -m solvebind preflight --benchmark <name>
    python -m solvebind run       --benchmark <name> --num-tasks 5 --seed 1 [options]
    python -m solvebind serve     --benchmark <name> --device-serials S1 S2 --port 8765 [options]

Framework options (model, agent, observation, episode, device, output) are
the same for every benchmark; each benchmark adds its own options, shown by
``python -m solvebind run --benchmark <name> --help``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from solvebind.benchmark import (
    Benchmark,
    DeviceOptions,
    TaskRequest,
    available_benchmarks,
    load_benchmark,
)
from solvebind.runtime_env import load_dotenv_for_cli


COMMANDS = ("list", "tasks", "preflight", "run", "serve")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _main(argv)
    except (ValueError, RuntimeError, TimeoutError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _main(argv: Sequence[str] | None = None) -> int:
    load_dotenv_for_cli()
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return 0
    command = argv[0]
    if command not in COMMANDS:
        print(f"unknown command {command!r}; expected one of: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    if command == "list":
        for name in available_benchmarks():
            bench = load_benchmark(name)
            print(f"{name}\t{bench.summary}")
        return 0

    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--benchmark")
    known, _ = selector.parse_known_args(argv[1:])
    if not known.benchmark:
        print(
            f"--benchmark is required; available: {', '.join(available_benchmarks())}",
            file=sys.stderr,
        )
        return 2
    bench_cls = load_benchmark(known.benchmark)
    parser = build_parser(command, bench_cls)
    args = parser.parse_args(argv[1:])
    if command in ("run", "serve"):
        from solvebind.profiles import apply_profile

        apply_profile(args)
    bench = bench_cls.from_args(args)

    if command == "tasks":
        print("\n".join(bench.task_types()))
        return 0
    options = device_options(args)
    if command == "preflight":
        result = bench.preflight(options)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok") else 2
    if command == "serve":
        return serve(args, bench)
    return run(args, bench, options)


# --------------------------------------------------------------------------
# parser


def build_parser(command: str, bench_cls: type[Benchmark]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m solvebind {command}",
        description=f"{command} for benchmark {bench_cls.name}: {bench_cls.summary}",
    )
    parser.add_argument("--benchmark", required=True)

    tasks = parser.add_argument_group("tasks")
    tasks.add_argument("--task-types", nargs="*", default=None,
                       help="task types (space or comma separated); default: the benchmark's set")
    tasks.add_argument("--num-tasks", type=_positive_int, default=1, help="episodes per task type")
    tasks.add_argument("--seed", type=int, default=None, help="task generation seed")

    device = parser.add_argument_group("device")
    device.add_argument("--adb-path", default=os.getenv("ADB_PATH", "adb"))
    device.add_argument("--device-serial", default=os.getenv("ANDROID_SERIAL", ""))
    device.add_argument("--settle-seconds", type=float, default=0.3,
                        help="minimum pause after each device action")
    device.add_argument("--stable-timeout", type=float, default=2.0,
                        help="then wait until two consecutive frames match, at most this long "
                             "(0 = fixed pause only; devices with their own stabilization ignore it)")
    device.add_argument("--no-ui-tree", action="store_false", dest="ui_tree", default=True,
                        help="screenshot-only observations (coordinates only)")

    if command == "run":
        model = parser.add_argument_group("model")
        model.add_argument("--model", default="")
        model.add_argument("--base-url", default="")
        model.add_argument("--api-key", default="")
        model.add_argument("--model-timeout", type=float, default=180.0)
        model.add_argument("--max-output-tokens", type=_positive_int, default=4096)
        from solvebind.model import TOKEN_LIMIT_PARAMETERS

        model.add_argument("--token-limit-parameter", choices=TOKEN_LIMIT_PARAMETERS, default="auto")
        model.add_argument("--temperature", type=float, default=None)

    if command == "serve":
        serve = parser.add_argument_group("server")
        serve.add_argument("--host", default="127.0.0.1",
                           help="bind address (0.0.0.0 to accept remote trainers; set --token)")
        serve.add_argument("--port", type=int, default=8765)
        serve.add_argument("--device-serials", nargs="*", default=None,
                           help="device pool, one episode per device at a time (default: --device-serial)")
        serve.add_argument("--token", default=os.getenv("SOLVEBIND_SERVER_TOKEN", ""),
                           help="require 'Authorization: Bearer <token>' (env SOLVEBIND_SERVER_TOKEN)")
        serve.add_argument("--idle-timeout", type=float, default=600.0,
                           help="abort an episode after this many seconds without a client request")

    if command in ("run", "serve"):
        from solvebind.profiles import PROFILES

        agent = parser.add_argument_group("agent")
        agent.add_argument("--profile", choices=tuple(PROFILES), default="harness",
                           help="train = the trained-policy format: screenshot + coordinates only "
                                "(no UI list, memory, State, foreground app, SoM, tools); "
                                "overrides those options")
        agent.add_argument("--history-limit", type=_non_negative_int, default=8)
        agent.add_argument("--history-images", type=_non_negative_int, default=1,
                           help="earlier screenshots attached before the current one (0-8)")
        agent.add_argument("--no-memory", action="store_false", dest="memory", default=True)
        agent.add_argument("--no-state", action="store_false", dest="state", default=True,
                           help="hide the State section (budget, unchanged screen, loop warning)")
        agent.add_argument("--system-prompt-suffix", default="")

        observation = parser.add_argument_group("observation and actions")
        observation.add_argument("--max-ui-elements", type=_positive_int, default=120)
        observation.add_argument("--max-image-side", type=_non_negative_int, default=1280,
                                 help="resize screenshots so the longer side is at most this (0 = keep)")
        observation.add_argument("--keep-raw-screenshots", action="store_true",
                                 help="also save full-resolution captures when resizing")
        observation.add_argument("--som", action="store_true",
                                 help="draw numbered UI element boxes on the screenshot (Set-of-Mark)")
        observation.add_argument("--no-foreground-app", action="store_false", dest="foreground_app",
                                 default=True, help="do not show the foreground app/activity")
        observation.add_argument("--coordinate-space", choices=("pixel", "norm1000"), default="pixel")
        observation.add_argument("--tools", nargs="*", default=[], choices=("zoom",),
                                 help="optional read-only tools (separate experiment profile)")
        observation.add_argument("--tool-budget", type=_non_negative_int, default=4)

        episode = parser.add_argument_group("episode")
        episode.add_argument("--step-budget", type=_positive_int, default=None,
                             help="override the benchmark's per-task step budget")
        episode.add_argument("--max-invalid-outputs", type=_positive_int, default=5)
        episode.add_argument("--timeout", type=float, default=900.0, help="seconds per episode")
        episode.add_argument("--stop-on-loop", action="store_true",
                             help="end an episode early when the agent keeps revisiting the same screen/action")

        output = parser.add_argument_group("output")
        output.add_argument("--output-dir", default="outputs")
        output.add_argument("--run-dir", default="", help="exact run directory"
                            + (" (required for --resume)" if command == "run" else ""))
        output.add_argument("--no-preflight", action="store_true")
        if command == "run":
            output.add_argument("--resume", action="store_true")
            output.add_argument("--fail-on-unsolved", action="store_true")

    bench_group = parser.add_argument_group(f"benchmark: {bench_cls.name}")
    bench_cls.add_arguments(bench_group)  # type: ignore[arg-type]
    return parser


def build_configs(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    """(AgentConfig, EpisodeConfig, RunConfig) from run/serve options."""

    from solvebind.agent import AgentConfig
    from solvebind.episode import EpisodeConfig
    from solvebind.runner import RunConfig
    from solvebind.tracker import TrackerConfig

    agent_config = AgentConfig(
        history_limit=args.history_limit,
        history_images=args.history_images,
        memory=args.memory,
        state=args.state,
        system_prompt_suffix=args.system_prompt_suffix,
    )
    episode_config = EpisodeConfig(
        tools=tuple(args.tools or ()),
        tool_budget=args.tool_budget if args.tools else 0,
        coordinate_space=args.coordinate_space,
        ui_tree=args.ui_tree,
        max_ui_elements=args.max_ui_elements,
        step_budget=args.step_budget,
        max_image_side=args.max_image_side,
        keep_raw_screenshots=args.keep_raw_screenshots,
        som=args.som,
        foreground_app=args.foreground_app,
        tracker=TrackerConfig(stop_on_loop=args.stop_on_loop),
    )
    run_config = RunConfig(max_invalid_outputs=args.max_invalid_outputs, timeout_seconds=args.timeout)
    return agent_config, episode_config, run_config


def run_directory(args: argparse.Namespace, bench: Benchmark, label: str = "") -> Path:
    if args.run_dir:
        return Path(args.run_dir).expanduser().resolve()
    suffix = f"_{label}" if label else ""
    return (
        Path(args.output_dir).expanduser() / f"{datetime.now():%Y%m%d_%H%M%S}_{bench.name}{suffix}"
    ).resolve()


def device_options(args: argparse.Namespace) -> DeviceOptions:
    return DeviceOptions(
        adb_path=args.adb_path,
        serial=args.device_serial,
        ui_tree=args.ui_tree,
        settle_seconds=args.settle_seconds,
        stable_timeout=args.stable_timeout,
    )


def task_request(args: argparse.Namespace) -> TaskRequest:
    types: list[str] = []
    for value in args.task_types or []:
        types.extend(part.strip() for part in value.split(",") if part.strip())
    return TaskRequest(
        task_types=tuple(types) or None,
        num_per_type=args.num_tasks,
        seed=args.seed,
    )


# --------------------------------------------------------------------------
# run


def run(args: argparse.Namespace, bench: Benchmark, options: DeviceOptions) -> int:
    from solvebind.agent import GuiAgent
    from solvebind.metrics import PricingConfig
    from solvebind.model import OpenAICompatibleVisionModel, resolve_model_name
    from solvebind.runner import BatchRunner, load_tasks

    if not args.no_preflight:
        result = bench.preflight(options)
        if not result.get("ok"):
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2

    model_name = resolve_model_name(args.model)
    api_key = args.api_key or os.getenv("OPENAI_API_KEY", "")
    base_url = (
        args.base_url
        or os.getenv("OPENAI_BASE_URL", "")
        or os.getenv("OPENAI_API_URL", "")
        or "https://api.openai.com/v1"
    )
    if not api_key:
        print("missing API key: pass --api-key, export OPENAI_API_KEY, or set it in .env", file=sys.stderr)
        return 2
    if args.resume and not args.run_dir:
        print("--resume requires --run-dir", file=sys.stderr)
        return 2
    run_dir = run_directory(args, bench)

    model = OpenAICompatibleVisionModel(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        timeout_seconds=args.model_timeout,
        max_tokens=args.max_output_tokens,
        token_limit_parameter=args.token_limit_parameter,
        temperature=args.temperature,
        billing_category="agent",
    )
    agent_config, episode_config, run_config = build_configs(args)
    pricing = PricingConfig.from_environment()
    metadata = run_metadata(args, bench, model_name, base_url, agent_config, episode_config, pricing)

    session = bench.open(options)
    try:
        specs = load_tasks(run_dir) if args.resume else bench.build_tasks(task_request(args), session)
        summary = BatchRunner(
            session=session,
            agent_factory=lambda: GuiAgent(model, agent_config),
            episode_config=episode_config,
            run_config=run_config,
            pricing=pricing,
            metadata=metadata,
            on_episode=_print_episode,
        ).run(specs, run_dir, resume=args.resume)
    finally:
        session.close()

    print(
        json.dumps(
            {
                key: summary[key]
                for key in ("planned", "completed", "successes", "failures", "errors",
                            "success_rate", "mean_reward", "run_dir")
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if summary["errors"]:
        return 1
    if args.fail_on_unsolved and summary["failures"]:
        return 1
    return 0


def serve(args: argparse.Namespace, bench: Benchmark) -> int:
    from dataclasses import replace

    from solvebind.metrics import PricingConfig
    from solvebind.server import EnvService, serve_forever

    serials = [value for item in (args.device_serials or []) for value in item.split(",") if value]
    base = device_options(args)
    devices = [replace(base, serial=serial) for serial in serials] or [base]
    if not args.no_preflight:
        for index, options in enumerate(devices):
            result = bench.preflight(replace(options, slot=index))
            if not result.get("ok"):
                print(json.dumps({"device": options.serial, **result}, ensure_ascii=False, indent=2))
                return 2
    agent_config, episode_config, run_config = build_configs(args)
    metadata = run_metadata(
        args, bench, "(remote client)", "", agent_config, episode_config, PricingConfig()
    )
    metadata["server"] = {
        "devices": [options.serial for options in devices],
        "idle_timeout": args.idle_timeout,
        "auth": bool(args.token),
    }
    service = EnvService(
        bench,
        devices,
        run_dir=run_directory(args, bench, "serve"),
        episode_config=episode_config,
        agent_config=agent_config,
        run_config=run_config,
        metadata=metadata,
        idle_timeout=args.idle_timeout,
    )
    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.token:
        print("[solvebind] warning: listening on a non-local address without --token", file=sys.stderr)
    serve_forever(service, host=args.host, port=args.port, token=args.token)
    return 0


def run_metadata(args, bench, model_name, base_url, agent_config, episode_config, pricing) -> dict[str, Any]:
    from solvebind import __version__

    cli_args = {
        key: ("<redacted>" if ("key" in key or key == "token") and value else value)
        for key, value in vars(args).items()
    }
    return {
        "schema": "solvebind.run/1",
        "framework_version": __version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "profile": getattr(args, "profile", "harness"),
        "benchmark": bench.name,
        "benchmark_config": bench.describe(),
        "model": model_name,
        "base_url": base_url,
        "model_config": {
            "timeout_seconds": getattr(args, "model_timeout", None),
            "max_output_tokens": getattr(args, "max_output_tokens", None),
            "token_limit_parameter": getattr(args, "token_limit_parameter", None),
            "temperature": getattr(args, "temperature", None),
        },
        "agent_config": {
            "history_limit": agent_config.history_limit,
            "history_images": agent_config.history_images,
            "memory": agent_config.memory,
            "state": agent_config.state,
            "system_prompt_suffix": agent_config.system_prompt_suffix,
        },
        "episode_config": episode_config.to_dict(),
        "pricing": pricing.to_dict(),
        "cli_args": cli_args,
    }


def _print_episode(result: dict[str, Any]) -> None:
    task = result.get("task", {}) or {}
    termination = (result.get("termination", {}) or {}).get("termination", "")
    print(
        f"[solvebind] {task.get('task_id')}: {result.get('status')} "
        f"reward={result.get('reward')} steps={result.get('metrics', {}).get('steps')} "
        f"termination={termination}"
        + (f" error={result.get('error')}" if result.get("error") else ""),
        flush=True,
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value cannot be negative")
    return parsed


__all__ = ["build_parser", "main"]
