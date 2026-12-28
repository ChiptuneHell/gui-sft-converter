"""Environment server: any benchmark as a network environment.

    python -m solvebind serve --benchmark <name> \\
        --device-serials emulator-5554 emulator-5556 \\
        --host 0.0.0.0 --port 8765 --profile train --run-dir outputs/env_server

The server owns the devices, the prompt format, action parsing, execution,
scoring, and trajectory recording. A client (an RL trainer, a remote rollout
script) only turns prompts into model replies:

    POST /v1/envs                  {"task_type": "...", "seed": 7}  or  {"task": {TaskSpec}}
      -> {"env_id", "messages", "observation", "done": false, ...}
    POST /v1/envs/<id>/step        {"response": "<model reply text>", "usage": {...}}
      -> next {"messages", ...}  or  {"done": true, "result": {"reward", "success", ...}}
    POST /v1/envs/<id>/close       end early (termination "aborted")
    GET  /v1/health | /v1/tasks | /v1/envs

``messages`` is the OpenAI chat format with base64 images, produced by the
same code the local rollout model is called with, so SFT exports and RL
rollouts never drift apart. Every episode is written exactly as ``run``
writes it (``<run-dir>/episodes/...``, ``batch.json``), so served rollouts
export with ``python -m solvebind.export`` too.

Each device in the pool serves one episode at a time. Reward is given once,
at the end (``result.reward``); per-step environment signals are in
``last.signal``. ``result.status`` is ``error`` when the environment, not the
policy, failed (device, page load, evaluation, idle client); trainers should
drop those episodes instead of treating them as reward 0. After an error the
device's session is reopened before its next episode.

The standard library HTTP server is used (no extra dependency). Bind to a
private network and set ``--token``; the API executes actions on real
devices.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

from solvebind.agent.agent import AgentConfig, GuiAgent
from solvebind.benchmark import Benchmark, BenchmarkSession, DeviceOptions, TaskRequest
from solvebind.datatypes import TERMINATION_ABORTED, TaskSpec
from solvebind.episode import Episode, EpisodeConfig
from solvebind.metrics import activate_model_meter
from solvebind.model import ModelReply, serialize_message
from solvebind.runner import Rollout, RunConfig, _item, summarize
from solvebind.trajectory import EPISODE_FILENAME, write_json


API_PREFIX = "/v1"
MAX_BODY_BYTES = 8 * 1024 * 1024


class ServiceError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message


class RemoteModel:
    """Placeholder model: on the server the reply always comes from the client."""

    def complete(self, messages: Any) -> ModelReply:
        raise RuntimeError("the environment server never calls a model itself")


@dataclass
class Slot:
    index: int
    options: DeviceOptions
    session: BenchmarkSession | None = None
    env_id: str = ""
    healthy: bool = True
    last_error: str = ""
    episodes: int = 0

    def describe(self) -> dict[str, Any]:
        return {
            "slot": self.index,
            "serial": self.options.serial,
            "busy": bool(self.env_id),
            "env_id": self.env_id,
            "healthy": self.healthy,
            "open": self.session is not None,
            "episodes": self.episodes,
            "last_error": self.last_error,
        }


@dataclass
class EnvHandle:
    env_id: str
    slot: Slot
    spec: TaskSpec
    rollout: Rollout
    created: float = field(default_factory=time.monotonic)
    last_active: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)


class EnvService:
    """Transport-independent core of the server (tests drive it directly)."""

    def __init__(
        self,
        benchmark: Benchmark,
        devices: Sequence[DeviceOptions],
        *,
        run_dir: Path,
        episode_config: EpisodeConfig | None = None,
        agent_config: AgentConfig | None = None,
        run_config: RunConfig | None = None,
        metadata: Mapping[str, Any] | None = None,
        idle_timeout: float = 600.0,
    ) -> None:
        if not devices:
            raise ValueError("the server needs at least one device")
        self.benchmark = benchmark
        self.slots = [Slot(index, replace(options, slot=index)) for index, options in enumerate(devices)]
        self.run_dir = Path(run_dir)
        self.episode_config = episode_config or EpisodeConfig()
        self.agent_config = agent_config or AgentConfig()
        self.run_config = run_config or RunConfig()
        self.metadata = dict(metadata or {})
        self.idle_timeout = float(idle_timeout)
        self.envs: dict[str, EnvHandle] = {}
        self.items: list[dict[str, Any]] = []
        self.started = time.monotonic()
        self._lock = threading.Lock()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.run_dir / "run_manifest.json", self.metadata)

    # ------------------------------------------------------------------ queries

    def health(self) -> dict[str, Any]:
        from solvebind import __version__

        with self._lock:
            slots = [slot.describe() for slot in self.slots]
        return {
            "ok": any(slot["healthy"] for slot in slots),
            "framework_version": __version__,
            "benchmark": self.benchmark.name,
            "devices": len(slots),
            "free": sum(1 for slot in slots if slot["healthy"] and not slot["busy"]),
            "slots": slots,
            "episodes_finished": len(self.items),
            "run_dir": str(self.run_dir.resolve()),
            "profile": self.metadata.get("profile", ""),
            "idle_timeout": self.idle_timeout,
        }

    def tasks(self) -> dict[str, Any]:
        return {"benchmark": self.benchmark.name, "task_types": list(self.benchmark.task_types())}

    def list_envs(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            handles = list(self.envs.values())
        return {
            "envs": [
                {
                    "env_id": handle.env_id,
                    "task_id": handle.spec.task_id,
                    "slot": handle.slot.index,
                    "step": self._step_of(handle.rollout),
                    "idle_seconds": round(now - handle.last_active, 1),
                }
                for handle in handles
            ]
        }

    # ------------------------------------------------------------------ episodes

    def create(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        slot = self._acquire()
        try:
            session = self._session(slot)
            spec = self._spec(payload, session)
        except BaseException:
            self._release(slot)
            raise
        env_id = uuid.uuid4().hex[:12]
        output_dir = self.run_dir / "episodes" / f"{spec.task_id}__{env_id}"
        episode = Episode(session, spec, output_dir=output_dir, config=self.episode_config)
        rollout = Rollout(
            GuiAgent(RemoteModel(), self.agent_config),  # type: ignore[arg-type]
            episode,
            config=self.run_config,
            metadata={**self.metadata, "env_id": env_id, "device_slot": slot.index},
        )
        handle = EnvHandle(env_id=env_id, slot=slot, spec=spec, rollout=rollout)
        with self._lock:
            slot.env_id = env_id
            self.envs[env_id] = handle
        with handle.lock:
            with activate_model_meter(rollout.meter):
                rollout.start()
            return self._respond(handle)

    def step(self, env_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        response = payload.get("response")
        if not isinstance(response, str):
            raise ServiceError(HTTPStatus.BAD_REQUEST, '"response" must be the model reply text')
        usage = payload.get("usage") if isinstance(payload.get("usage"), Mapping) else None
        handle = self._handle(env_id)
        if not handle.lock.acquire(blocking=False):
            raise ServiceError(HTTPStatus.CONFLICT, f"env {env_id} is busy with another request")
        try:
            rollout = handle.rollout
            if not rollout.done:
                with activate_model_meter(rollout.meter):
                    rollout.submit(response, usage)
            handle.last_active = time.monotonic()
            return self._respond(handle)
        finally:
            handle.lock.release()

    def close(self, env_id: str, *, error: str = "") -> dict[str, Any]:
        handle = self._handle(env_id)
        with handle.lock:
            with activate_model_meter(handle.rollout.meter):
                handle.rollout.abort(TERMINATION_ABORTED, error)
            return self._respond(handle)

    def reap(self, now: float | None = None) -> list[str]:
        """Abort episodes whose client has been silent for ``idle_timeout``."""

        now = time.monotonic() if now is None else now
        with self._lock:
            stale = [
                handle for handle in self.envs.values()
                if now - handle.last_active > self.idle_timeout
            ]
        reaped = []
        for handle in stale:
            if not handle.lock.acquire(blocking=False):
                continue  # a request is running right now
            try:
                with activate_model_meter(handle.rollout.meter):
                    handle.rollout.abort(
                        TERMINATION_ABORTED,
                        f"idle_timeout: no request for more than {self.idle_timeout:g}s",
                    )
                self._respond(handle)
                reaped.append(handle.env_id)
            finally:
                handle.lock.release()
        return reaped

    def shutdown(self) -> None:
        with self._lock:
            open_ids = list(self.envs)
        for env_id in open_ids:
            try:
                self.close(env_id, error="server_shutdown")
            except ServiceError:
                pass
        for slot in self.slots:
            self._close_session(slot)

    # ------------------------------------------------------------------ internals

    def _acquire(self) -> Slot:
        with self._lock:
            for slot in self.slots:
                if slot.healthy and not slot.env_id:
                    slot.env_id = "(starting)"
                    return slot
            healthy = sum(1 for slot in self.slots if slot.healthy)
        if not healthy:
            raise ServiceError(HTTPStatus.SERVICE_UNAVAILABLE, "no healthy device; see /v1/health")
        raise ServiceError(HTTPStatus.SERVICE_UNAVAILABLE, "all devices are busy; retry later")

    def _release(self, slot: Slot) -> None:
        with self._lock:
            slot.env_id = ""

    def _session(self, slot: Slot) -> BenchmarkSession:
        if slot.session is None:
            try:
                slot.session = self.benchmark.open(slot.options)
            except Exception as exc:
                slot.healthy = False
                slot.last_error = f"open failed: {type(exc).__name__}: {exc}"
                raise ServiceError(
                    HTTPStatus.SERVICE_UNAVAILABLE, f"device slot {slot.index}: {slot.last_error}"
                ) from exc
        return slot.session

    def _close_session(self, slot: Slot) -> None:
        session, slot.session = slot.session, None
        if session is not None:
            try:
                session.close()
            except Exception as exc:
                slot.last_error = f"close failed: {type(exc).__name__}: {exc}"

    def _spec(self, payload: Mapping[str, Any], session: BenchmarkSession) -> TaskSpec:
        task = payload.get("task")
        if isinstance(task, Mapping):
            spec = TaskSpec.from_dict(dict(task))
            if spec.benchmark and spec.benchmark != self.benchmark.name:
                raise ServiceError(
                    HTTPStatus.BAD_REQUEST,
                    f"task is for benchmark {spec.benchmark!r}, this server runs {self.benchmark.name!r}",
                )
            return replace(spec, benchmark=self.benchmark.name)
        task_type = payload.get("task_type")
        seed = payload.get("seed")
        if seed is None:
            # Benchmarks default to a fixed seed for reproducible runs; a
            # server request without a seed should get a fresh task instead.
            seed = secrets.randbelow(2**31)
        try:
            specs = self.benchmark.build_tasks(
                TaskRequest(
                    task_types=(str(task_type),) if task_type else None,
                    num_per_type=1,
                    seed=int(seed),
                ),
                session,
            )
        except (ValueError, KeyError) as exc:
            raise ServiceError(HTTPStatus.BAD_REQUEST, f"cannot build the task: {exc}") from exc
        if not specs:
            raise ServiceError(HTTPStatus.BAD_REQUEST, "the benchmark built no task for this request")
        return specs[0]

    def _handle(self, env_id: str) -> EnvHandle:
        with self._lock:
            handle = self.envs.get(env_id)
        if handle is None:
            raise ServiceError(HTTPStatus.NOT_FOUND, f"unknown or finished env {env_id!r}")
        return handle

    @staticmethod
    def _step_of(rollout: Rollout) -> int:
        observation = rollout.observation
        return int(observation.step) if observation is not None else 0

    def _respond(self, handle: EnvHandle) -> dict[str, Any]:
        rollout = handle.rollout
        out: dict[str, Any] = {
            "env_id": handle.env_id,
            "task": handle.spec.to_dict(),
            "step": self._step_of(rollout),
            "done": rollout.done,
            "last": dict(rollout.last) if rollout.last else None,
        }
        if not rollout.done:
            pending = rollout.pending
            assert pending is not None
            observation = rollout.observation
            action_space = rollout.episode.action_space
            out["messages"] = [serialize_message(message) for message in pending.messages]
            out["observation"] = {
                "step": observation.step,
                "instruction": observation.instruction,
                "width": observation.width,
                "height": observation.height,
                "app": observation.app,
                "action_space": action_space.to_dict() if action_space else {},
            }
            return out
        result = rollout.result or {}
        out["result"] = _result_summary(result, rollout.output_dir)
        self._finish(handle, result)
        return out

    def _finish(self, handle: EnvHandle, result: Mapping[str, Any]) -> None:
        """Release the device once; reopen its session after an environment error."""

        with self._lock:
            if self.envs.pop(handle.env_id, None) is None:
                return
            slot = handle.slot
            slot.episodes += 1
            self.items.append(_item(result, handle.rollout.output_dir))
            items = list(self.items)
        if result.get("status") == "error":
            slot.last_error = str(result.get("error", ""))[:300]
            self._close_session(slot)
        summary = summarize(items, planned=len(items), metadata=self.metadata)
        summary["elapsed_seconds"] = round(time.monotonic() - self.started, 4)
        summary["run_dir"] = str(self.run_dir.resolve())
        write_json(self.run_dir / "batch.json", summary)
        self._release(slot)


def _result_summary(result: Mapping[str, Any], output_dir: Path) -> dict[str, Any]:
    termination = result.get("termination", {}) or {}
    score = result.get("score") or {}
    metrics = result.get("metrics", {}) or {}
    return {
        "status": result.get("status", "error"),
        "success": bool(result.get("success")),
        "reward": float(result.get("reward", 0.0) or 0.0),
        "reason": score.get("reason", ""),
        "score_info": score.get("info", {}),
        "termination": termination.get("termination", ""),
        "finished_by_agent": bool(termination.get("finished_by_agent")),
        "answer": termination.get("answer"),
        "error": result.get("error", ""),
        "steps": int(metrics.get("steps", 0) or 0),
        "invalid_outputs": int(metrics.get("invalid_outputs", 0) or 0),
        "elapsed_seconds": metrics.get("elapsed_seconds"),
        "episode_path": str((Path(output_dir) / EPISODE_FILENAME).resolve()),
    }


# --------------------------------------------------------------------------
# HTTP


def make_handler(service: EnvService, token: str = "") -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "solvebind-env"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # one line per request is noise at RL request rates

        def _send(self, status: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if not token:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {token}"

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length > MAX_BODY_BYTES:
                raise ServiceError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                value = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                raise ServiceError(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ServiceError(HTTPStatus.BAD_REQUEST, "the body must be a JSON object")
            return value

        def _dispatch(self, method: str) -> None:
            if not self._authorized():
                self._send(HTTPStatus.UNAUTHORIZED, {"error": "missing or wrong bearer token"})
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            parts = path[len(API_PREFIX):].strip("/").split("/") if path.startswith(API_PREFIX) else None
            try:
                body = self._body() if method == "POST" else {}
                if parts is None:
                    raise ServiceError(HTTPStatus.NOT_FOUND, f"unknown path {self.path}")
                if method == "GET" and parts == ["health"]:
                    result = service.health()
                elif method == "GET" and parts == ["tasks"]:
                    result = service.tasks()
                elif method == "GET" and parts == ["envs"]:
                    result = service.list_envs()
                elif method == "POST" and parts == ["envs"]:
                    result = service.create(body)
                elif method == "POST" and len(parts) == 3 and parts[0] == "envs" and parts[2] == "step":
                    result = service.step(parts[1], body)
                elif method == "POST" and len(parts) == 3 and parts[0] == "envs" and parts[2] == "close":
                    result = service.close(parts[1])
                else:
                    raise ServiceError(HTTPStatus.NOT_FOUND, f"unknown route {method} {self.path}")
            except ServiceError as exc:
                self._send(exc.status, {"error": exc.message})
                return
            except Exception as exc:  # never kill the server thread
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(exc).__name__}: {exc}"})
                return
            self._send(HTTPStatus.OK, result)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch("POST")

    return Handler


class EnvHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_server(
    service: EnvService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str = "",
) -> tuple[EnvHTTPServer, threading.Thread]:
    """Start serving in background threads (HTTP + idle reaper)."""

    server = EnvHTTPServer((host, port), make_handler(service, token))
    stop = threading.Event()
    server.reaper_stop = stop  # type: ignore[attr-defined]
    interval = max(1.0, min(30.0, service.idle_timeout / 4))

    def reaper() -> None:
        while not stop.wait(interval):
            try:
                service.reap()
            except Exception:
                pass

    threading.Thread(target=reaper, name="solvebind-reaper", daemon=True).start()
    thread = threading.Thread(target=server.serve_forever, name="solvebind-http", daemon=True)
    thread.start()
    return server, thread


def stop_server(server: EnvHTTPServer, service: EnvService) -> None:
    server.reaper_stop.set()  # type: ignore[attr-defined]
    server.shutdown()
    server.server_close()
    service.shutdown()


def serve_forever(service: EnvService, *, host: str, port: int, token: str = "") -> None:
    server, thread = start_server(service, host=host, port=port, token=token)
    print(
        f"[solvebind] serving {service.benchmark.name} on http://{host}:{server.server_address[1]}{API_PREFIX} "
        f"with {len(service.slots)} device(s); run dir {service.run_dir.resolve()}",
        flush=True,
    )
    try:
        while thread.is_alive():
            thread.join(1.0)
    except KeyboardInterrupt:
        print("[solvebind] shutting down", flush=True)
    finally:
        stop_server(server, service)


__all__ = [
    "API_PREFIX",
    "EnvService",
    "RemoteModel",
    "ServiceError",
    "make_handler",
    "serve_forever",
    "start_server",
    "stop_server",
]
