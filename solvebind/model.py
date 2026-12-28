"""Minimal OpenAI-compatible vision model client."""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from solvebind.metrics import intentional_sleep, normalize_usage, record_model_request


TOKEN_LIMIT_PARAMETERS = ("auto", "max_tokens", "max_completion_tokens")
# Rate limits and request timeouts are retried like 5xx errors.
_RETRYABLE_STATUS = frozenset({408, 409, 429})
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelMessage:
    role: str
    text: str
    image_path: str = ""


@dataclass(frozen=True)
class ModelReply:
    text: str
    usage: Mapping[str, int] = field(default_factory=dict)


class VisionModel(Protocol):
    def complete(self, messages: Sequence[ModelMessage]) -> ModelReply: ...


class ModelRequestError(RuntimeError):
    def __init__(
        self, message: str, *, status_code: int | None = None, error_detail: str = ""
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_detail = error_detail


def resolve_model_name(
    value: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    default: str = "gpt-4o",
) -> str:
    """Resolve a CLI model value after the command environment has been loaded.

    A quoted, unset shell variable such as ``--model "$OPENAI_MODEL"`` reaches
    Python as an explicit empty string.  Treat that the same as an omitted CLI
    value so a subsequently loaded ``.env`` value can still take effect.
    """

    explicit = str(value or "").strip()
    if explicit:
        return explicit
    environment = os.environ if environ is None else environ
    configured = str(environment.get("OPENAI_MODEL", "") or "").strip()
    return configured or default


class OpenAICompatibleVisionModel:
    """Call a Chat Completions compatible endpoint without an SDK dependency."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 120.0,
        temperature: float | None = None,
        max_tokens: int = 4096,
        token_limit_parameter: str = "auto",
        billing_category: str = "agent",
        max_attempts: int = 3,
        retry_delay_seconds: float = 2.0,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        if not model:
            raise ValueError("model is required")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if token_limit_parameter not in TOKEN_LIMIT_PARAMETERS:
            raise ValueError(
                f"token_limit_parameter must be one of {TOKEN_LIMIT_PARAMETERS}"
            )
        self.url = self._chat_completions_url(base_url)
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = int(max_tokens)
        self.token_limit_parameter = token_limit_parameter
        # Instance-local: never share provider capabilities between endpoints,
        # models, API credentials, or separate runs. Preserve legacy defaults.
        self._active_token_limit_parameter = (
            "max_tokens" if token_limit_parameter == "auto" else token_limit_parameter
        )
        self.billing_category = billing_category
        self.max_attempts = max(1, int(max_attempts))
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))

    def complete(self, messages: Sequence[ModelMessage]) -> ModelReply:
        body = {
            "model": self.model,
            "messages": [self._serialize_message(message) for message in messages],
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        payload, started, finished, token_parameter = self._request_with_token_limit(body)

        finished = time.monotonic()
        raw_usage = (payload.get("usage") or {}) if isinstance(payload, Mapping) else {}

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            record_model_request(
                category=self.billing_category,
                started_at=started,
                finished_at=finished,
                usage=raw_usage,
                success=False,
            )
            raise ModelRequestError(f"invalid model response: {str(payload)[:1000]}") from exc

        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, Mapping)
            )
        normalized_usage = normalize_usage(raw_usage)
        usage = {
            "prompt_tokens": normalized_usage["input_tokens"],
            "completion_tokens": normalized_usage["output_tokens"],
            "total_tokens": normalized_usage["total_tokens"],
        }
        record_model_request(
            category=self.billing_category,
            started_at=started,
            finished_at=finished,
            usage=raw_usage,
            success=True,
        )
        self._active_token_limit_parameter = token_parameter
        return ModelReply(
            text=str(content),
            usage=usage,
        )

    def _request_with_token_limit(
        self, body: Mapping[str, Any]
    ) -> tuple[Mapping[str, Any], float, float, str]:
        parameter = self._active_token_limit_parameter
        # One alternate schema per logical call, independently of transient
        # transport retries. Even an inconsistent gateway cannot cause a loop.
        for compatibility_attempt in range(2):
            request = urllib.request.Request(
                self.url,
                data=json.dumps({**body, parameter: self.max_tokens}).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                payload, started, finished = self._request(request)
                return payload, started, finished, parameter
            except ModelRequestError as exc:
                if (
                    self.token_limit_parameter != "auto"
                    or compatibility_attempt > 0
                    or not _unsupported_token_parameter(exc, parameter)
                ):
                    raise
                alternate = (
                    "max_completion_tokens" if parameter == "max_tokens" else "max_tokens"
                )
                _LOGGER.warning(
                    "Model %s rejected %s; retrying once with %s (same limit: %s).",
                    self.model, parameter, alternate, self.max_tokens,
                )
                parameter = alternate
        raise AssertionError("token-parameter negotiation must return or raise")

    def _request(
        self,
        request: urllib.request.Request,
    ) -> tuple[Mapping[str, Any], float, float]:
        for attempt in range(self.max_attempts):
            started = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                return payload, started, time.monotonic()
            except urllib.error.HTTPError as exc:
                finished = time.monotonic()
                record_model_request(
                    category=self.billing_category,
                    started_at=started,
                    finished_at=finished,
                    usage={},
                    success=False,
                )
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:4096]
                except Exception:
                    detail = str(exc.reason or exc)[:1000]
                retryable = exc.code >= 500 or exc.code in _RETRYABLE_STATUS
                if not retryable or attempt == self.max_attempts - 1:
                    raise ModelRequestError(
                        f"model returned HTTP {exc.code}: {detail[:1000]}",
                        status_code=exc.code,
                        error_detail=detail,
                    ) from exc
            except (OSError, ValueError) as exc:
                finished = time.monotonic()
                record_model_request(
                    category=self.billing_category,
                    started_at=started,
                    finished_at=finished,
                    usage={},
                    success=False,
                )
                if attempt == self.max_attempts - 1:
                    raise ModelRequestError(f"model request failed: {exc}") from exc
            intentional_sleep(
                self.retry_delay_seconds * (2 ** attempt), "model_retry_backoff"
            )
        raise ModelRequestError("model request failed")

    @staticmethod
    def _chat_completions_url(base_url: str) -> str:
        value = base_url.rstrip("/")
        if value.endswith("/chat/completions"):
            return value
        return f"{value}/chat/completions"

    @staticmethod
    def _serialize_message(message: ModelMessage) -> dict[str, Any]:
        return serialize_message(message)


def serialize_message(message: ModelMessage) -> dict[str, Any]:
    """OpenAI chat format; images become base64 data URLs.

    The environment server sends prompts in exactly this format, so a remote
    trainer sees the same bytes the rollout model saw.
    """

    if not message.image_path:
        return {"role": message.role, "content": message.text}

    path = Path(message.image_path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {
        "role": message.role,
        "content": [
            {"type": "text", "text": message.text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}"},
            },
        ],
    }


def _unsupported_token_parameter(error: ModelRequestError, parameter: str) -> bool:
    """Recognize a rejected field, not a bad value, quota or context limit.

    Supports OpenAI-shaped errors and explicit plain-text gateway equivalents.
    Never follow arbitrary replacement names suggested by a remote response.
    """

    if error.status_code not in {400, 422}:
        return False
    message = error.error_detail
    try:
        payload = json.loads(message)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, Mapping):
        detail = payload.get("error", payload)
        if isinstance(detail, Mapping):
            rejected = detail.get("param")
            if rejected is not None and rejected != parameter:
                return False
            code = detail.get("code")
            if code is not None and not isinstance(code, str):
                return False
            if rejected == parameter and code in {
                "unsupported_parameter", "unknown_parameter", "unrecognized_parameter"
            }:
                return True
            if code not in {
                None, "", "unsupported_parameter", "unknown_parameter",
                "unrecognized_parameter", "invalid_request_error",
            }:
                return False
            message = str(detail.get("message", ""))
        elif isinstance(detail, str):
            message = detail
        else:
            return False
    name = rf"['\"`]?\b{re.escape(parameter)}\b['\"`]?"
    return any(re.search(pattern, message, flags=re.IGNORECASE) for pattern in (
        rf"(?:unsupported|unknown|unrecognized)\s+(?:request\s+)?"
        rf"(?:parameter|argument)(?:\s+supplied)?\s*:?\s*{name}",
        rf"{name}\s+(?:is\s+)?(?:not supported|unsupported|not recognized|unrecognized)",
    ))
