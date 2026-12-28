"""Client for the environment server (standard library only).

    from solvebind.client import EnvClient, rollout

    client = EnvClient("http://env-host:8765", token="...")
    def policy(messages, state):
        return my_model.chat(messages)          # reply text (or (text, usage))
    final = rollout(client, policy, task_type="<type>", seed=7)
    print(final["result"]["reward"], final["result"]["status"])

``messages`` is the OpenAI chat format with base64 images. Episodes whose
``result.status`` is ``"error"`` failed on the environment side; drop them
rather than counting them as reward 0.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping


class EnvServerError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class EnvClient:
    def __init__(self, base_url: str, *, token: str = "", timeout: float = 600.0) -> None:
        base = base_url.rstrip("/")
        self.base_url = base if base.endswith("/v1") else f"{base}/v1"
        self.token = token
        self.timeout = float(timeout)

    # ------------------------------------------------------------------ API

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def tasks(self) -> dict[str, Any]:
        return self._request("GET", "/tasks")

    def envs(self) -> dict[str, Any]:
        return self._request("GET", "/envs")

    def create(
        self,
        *,
        task_type: str | None = None,
        seed: int | None = None,
        task: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if task is not None:
            body["task"] = dict(task)
        if task_type is not None:
            body["task_type"] = task_type
        if seed is not None:
            body["seed"] = int(seed)
        return self._request("POST", "/envs", body)

    def step(self, env_id: str, response: str, usage: Mapping[str, Any] | None = None) -> dict[str, Any]:
        body: dict[str, Any] = {"response": response}
        if usage:
            body["usage"] = dict(usage)
        return self._request("POST", f"/envs/{env_id}/step", body)

    def close(self, env_id: str) -> dict[str, Any]:
        return self._request("POST", f"/envs/{env_id}/close", {})

    # ------------------------------------------------------------------ transport

    def _request(self, method: str, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base_url + path, data=data, method=method)
        request.add_header("Content-Type", "application/json")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                message = exc.reason
            raise EnvServerError(exc.code, str(message)) from None


Policy = Callable[[list, Mapping[str, Any]], Any]


def rollout(client: EnvClient, policy: Policy, **create_kwargs: Any) -> dict[str, Any]:
    """Run one episode; ``policy(messages, state)`` returns text or (text, usage).

    Returns the final server response (``done`` true, with ``result``). The
    episode is closed on the server if the policy raises.
    """

    state = client.create(**create_kwargs)
    try:
        while not state["done"]:
            reply = policy(state["messages"], state)
            text, usage = reply if isinstance(reply, tuple) else (reply, None)
            state = client.step(state["env_id"], text, usage)
    except BaseException:
        try:
            client.close(state["env_id"])
        except Exception:
            pass
        raise
    return state


__all__ = ["EnvClient", "EnvServerError", "rollout"]
