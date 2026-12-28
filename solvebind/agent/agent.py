"""The single GUI agent (policy) used for every benchmark.

``GuiAgent.act`` turns one observation into one parsed ``Decision``. It owns
the model-facing format: system prompt, per-step prompt, JSON protocol,
action history, and model-reported memory. It knows nothing about the
benchmark beyond the task instruction and the action space it was given.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from solvebind.actions import ActionError, ActionSpace
from solvebind.agent.memory import ModelMemory
from solvebind.agent.prompt import build_system_prompt
from solvebind.agent.render import RenderConfig, render_prompt
from solvebind.model import ModelMessage, VisionModel
from solvebind.datatypes import Decision, ExecutionResult, Observation


@dataclass(frozen=True)
class AgentConfig:
    history_limit: int = 8
    # Earlier screenshots attached before the current one (0 = current only).
    history_images: int = 1
    memory: bool = True
    # Show the tracker's State section (budget, unchanged screen, loop warning).
    state: bool = True
    system_prompt_suffix: str = ""
    empty_response_retries: int = 1

    def __post_init__(self) -> None:
        if self.history_limit < 0:
            raise ValueError("history_limit cannot be negative")
        if not 0 <= self.history_images <= 8:
            raise ValueError("history_images must be within 0..8")


@dataclass(frozen=True)
class PendingCall:
    """A prepared model call: messages plus what is recorded with the step."""

    messages: tuple[ModelMessage, ...]
    records: tuple[Mapping[str, Any], ...]
    render_inputs: Mapping[str, Any]


class InvalidModelOutput(ValueError):
    """The model reply was not exactly one valid action."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: str = "",
        usage: Mapping[str, int] | None = None,
        messages: tuple[Mapping[str, Any], ...] = (),
        render_inputs: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        self.usage = dict(usage or {})
        self.messages = tuple(messages)
        self.render_inputs = dict(render_inputs or {})


class GuiAgent:
    def __init__(self, model: VisionModel, config: AgentConfig | None = None) -> None:
        self.model = model
        self.config = config or AgentConfig()
        self.action_space: ActionSpace | None = None
        self.platform = "android"
        self.instruction = ""
        self.system_prompt = ""
        self.history: list[dict[str, Any]] = []
        self.frames: list[dict[str, Any]] = []
        self.memory = ModelMemory()
        self.som = False
        self.foreground_app = True
        self._last_observation: Observation | None = None

    # ------------------------------------------------------------------ lifecycle

    def reset(
        self,
        *,
        instruction: str,
        action_space: ActionSpace,
        platform: str,
        som: bool = False,
        foreground_app: bool = True,
    ) -> None:
        self.instruction = instruction
        self.action_space = action_space
        self.platform = platform
        self.som = bool(som)
        self.foreground_app = bool(foreground_app)
        self.history = []
        self.frames = []
        self.memory = ModelMemory()
        self._last_observation = None
        self.system_prompt = (
            build_system_prompt(
                action_space,
                platform=platform,
                memory=self.config.memory,
                history_images=self.config.history_images,
                som=self.som,
                state=self.config.state,
                foreground_app=foreground_app,
            )
            + self.config.system_prompt_suffix
        )

    def describe(self) -> dict[str, Any]:
        from solvebind.agent.prompt import PROMPT_VERSION

        return {
            "prompt_version": PROMPT_VERSION,
            "history_limit": self.config.history_limit,
            "history_images": self.config.history_images,
            "som": self.som,
            "foreground_app": self.foreground_app,
            "memory": self.config.memory,
            "state": self.config.state,
            "system_prompt_suffix": self.config.system_prompt_suffix,
        }

    # ------------------------------------------------------------------ prompt

    def render_inputs(self, observation: Observation) -> dict[str, Any]:
        assert self.action_space is not None, "call reset() first"
        limit = self.config.history_limit
        return {
            "instruction": observation.instruction or self.instruction,
            "step": observation.step,
            "width": observation.width,
            "height": observation.height,
            "history": [dict(item) for item in self.history[-limit:]] if limit else [],
            "feedback": observation.feedback,
            "state": dict(observation.state),
            "memory": self.memory.to_dict() if self.config.memory else {},
            "tool_result": dict(observation.tool_result),
            "ui_elements": (
                [dict(item) for item in observation.ui_elements]
                if observation.ui_elements is not None and self.action_space.ui_tree
                else None
            ),
            "ui_elements_total": observation.ui_elements_total,
            "app": observation.app,
        }

    def build_messages(
        self,
        observation: Observation,
    ) -> tuple[list[ModelMessage], dict[str, Any]]:
        assert self.action_space is not None, "call reset() first"
        inputs = self.render_inputs(observation)
        prompt = render_prompt(
            inputs,
            RenderConfig(
                grounding="native",
                coordinate_space=self.action_space.coordinate_space,
                memory=self.config.memory,
                state=self.config.state,
            ),
        )
        messages = [ModelMessage(role="system", text=self.system_prompt)]
        current = observation.clean_screenshot_path or observation.screenshot_path
        for frame in self.earlier_frames(current):
            messages.append(
                ModelMessage(
                    role="user",
                    text=f"Earlier screenshot from step {frame['step']}, before your action #{frame['step']}.",
                    image_path=frame["image"],
                )
            )
        tool_image = str(observation.tool_result.get("image", "") or "")
        if tool_image and Path(tool_image).is_file():
            messages.append(
                ModelMessage(
                    role="user",
                    text="Enlarged crop requested with the previous zoom action.",
                    image_path=tool_image,
                )
            )
        messages.append(
            ModelMessage(role="user", text=prompt, image_path=observation.screenshot_path)
        )
        return messages, inputs

    # ------------------------------------------------------------------ act
    #
    # ``act`` = ``prepare`` + model call + ``decide``. The halves are public so
    # the model can be called elsewhere (the environment server sends the
    # prepared messages to a remote trainer and receives the reply text).

    def prepare(self, observation: Observation) -> "PendingCall":
        assert self.action_space is not None, "call reset() first"
        self._last_observation = observation
        messages, inputs = self.build_messages(observation)
        return PendingCall(
            messages=tuple(messages),
            records=tuple(message_record(message) for message in messages),
            render_inputs=inputs,
        )

    def complete(self, pending: "PendingCall") -> tuple[str, dict[str, int]]:
        """Call the local model, retrying empty replies."""

        reply = self.model.complete(list(pending.messages))
        usage = dict(reply.usage)
        retries = 0
        while not reply.text.strip() and retries < self.config.empty_response_retries:
            retries += 1
            reply = self.model.complete(list(pending.messages))
            usage = merge_usage(usage, reply.usage)
        return reply.text, usage

    def decide(
        self,
        pending: "PendingCall",
        text: str,
        usage: Mapping[str, int] | None = None,
    ) -> Decision:
        """Parse one reply; raises ``InvalidModelOutput``."""

        assert self.action_space is not None, "call reset() first"
        usage = dict(usage or {})
        if not str(text or "").strip():
            raise InvalidModelOutput(
                "the model returned an empty response",
                raw_response=str(text or ""),
                usage=usage,
                messages=pending.records,
                render_inputs=pending.render_inputs,
            )
        try:
            payload = extract_json_object(text)
            action = self.action_space.parse(payload)
        except (ActionError, ValueError, TypeError) as exc:
            raise InvalidModelOutput(
                str(exc),
                raw_response=text,
                usage=usage,
                messages=pending.records,
                render_inputs=pending.render_inputs,
            ) from exc
        memory_update = payload.get("memory_update") if self.config.memory else None
        thought = payload.get("thought", payload.get("reason", ""))
        return Decision(
            action=action,
            thought=str(thought or ""),
            raw_response=text,
            memory_update=dict(memory_update) if isinstance(memory_update, Mapping) else None,
            usage=usage,
            messages=pending.records,
            render_inputs=pending.render_inputs,
        )

    def act(self, observation: Observation) -> Decision:
        pending = self.prepare(observation)
        text, usage = self.complete(pending)
        return self.decide(pending, text, usage)

    # ------------------------------------------------------------------ update

    def earlier_frames(self, current_image: str) -> list[dict[str, Any]]:
        """The last ``history_images`` distinct earlier frames, oldest first."""

        count = self.config.history_images
        if not count:
            return []
        chosen: list[dict[str, Any]] = []
        seen = {current_image}
        for frame in reversed(self.frames):
            if frame["image"] in seen or not Path(frame["image"]).is_file():
                continue
            seen.add(frame["image"])
            chosen.append(frame)
            if len(chosen) >= count:
                break
        return list(reversed(chosen))

    def observe(self, decision: Decision, execution: ExecutionResult, step: int) -> None:
        assert self.action_space is not None
        if self._last_observation is not None:
            observation = self._last_observation
            self.frames.append(
                {
                    "step": step,
                    "image": observation.clean_screenshot_path or observation.screenshot_path,
                }
            )
            self.frames = self.frames[-8:]
        if self.config.memory:
            self.memory.apply(decision.memory_update)
        if execution.ok:
            result = "zoom attached" if execution.read_only and execution.details.get("image") else ""
        else:
            result = f"failed: {execution.error[:160]}"
        self.history.append(
            {
                "step": step,
                "action": decision.action.name,
                "args": dict(decision.action.args),
                "resolved_args": dict(execution.resolved.get("args", {}) or {}),
                "target": str(execution.resolved.get("target", "") or ""),
                "result": result,
                "model_space": self.action_space.coordinate_space,
            }
        )

    def observe_invalid(self, error: str, step: int) -> None:
        self.history.append(
            {
                "step": step,
                "action": "(invalid output)",
                "args": {},
                "result": error[:160],
            }
        )


def message_record(message: ModelMessage) -> dict[str, Any]:
    record: dict[str, Any] = {"role": message.role, "text": message.text}
    if message.image_path:
        record["image"] = message.image_path
    return record


def merge_usage(left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, int]:
    return {
        key: int(left.get(key, 0) or 0) + int(right.get(key, 0) or 0)
        for key in set(left) | set(right)
    }


def extract_json_object(text: str) -> Mapping[str, Any]:
    """Find the first JSON object in a reply (tolerates prose and fences)."""

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            return value
    raise ValueError(f"no JSON object in the model reply ({len(text)} chars)")


__all__ = [
    "AgentConfig",
    "GuiAgent",
    "InvalidModelOutput",
    "PendingCall",
    "extract_json_object",
    "merge_usage",
    "message_record",
]
