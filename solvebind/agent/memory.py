"""Model-reported task memory carried across steps.

The model updates its memory with an optional ``memory_update`` delta in each
response. Memory is the model's own report: it is shown back in the prompt
and recorded in traces, but it is never treated as evaluation evidence.

Delta format::

    {"summary": "...",
     "subgoals": [{"id": "save", "description": "...", "status": "confirmed",
                   "evidence": "Saved toast visible"}],
     "facts": {"key": "value", "stale_key": null}}

* ``summary`` replaces the summary.
* ``subgoals`` lists only changed subgoals, matched by ``id``;
  ``{"id": "x", "remove": true}`` deletes one. A subgoal becomes ``confirmed``
  only when the same update carries evidence.
* ``facts`` merge by key; ``null`` deletes a key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping


SUBGOAL_STATUSES = ("pending", "attempted", "confirmed", "uncertain")
MAX_SUBGOALS = 8
MAX_FACTS = 12


@dataclass
class ModelMemory:
    summary: str = ""
    subgoals: dict[str, dict[str, str]] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)

    def apply(self, update: Mapping[str, Any] | None) -> None:
        if not isinstance(update, Mapping):
            return
        if "summary" in update:
            summary = update.get("summary")
            self.summary = " ".join(summary.split())[:400] if isinstance(summary, str) else ""
        subgoals = update.get("subgoals")
        if isinstance(subgoals, list):
            for item in subgoals[: MAX_SUBGOALS * 2]:
                self._merge_subgoal(item)
        facts = update.get("facts")
        if isinstance(facts, Mapping):
            merged = dict(self.facts)
            for raw_key, raw_value in facts.items():
                key = "_".join(str(raw_key).strip().split())[:64]
                if not key:
                    continue
                if raw_value is None:
                    merged.pop(key, None)
                    continue
                if key not in merged and len(merged) >= MAX_FACTS:
                    continue
                merged[key] = _bounded(raw_value, depth=0)
            self.facts = merged

    def _merge_subgoal(self, item: Any) -> None:
        if not isinstance(item, Mapping):
            return
        raw_id = item.get("id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return
        key = "_".join(raw_id.strip().split())[:64]
        if item.get("remove") is True:
            self.subgoals.pop(key, None)
            return
        previous = self.subgoals.get(key)
        if previous is None and len(self.subgoals) >= MAX_SUBGOALS:
            return
        previous = previous or {}
        description = item.get("description")
        description_text = (
            " ".join(description.split())[:140]
            if isinstance(description, str) and description.strip()
            else previous.get("description", "") or key.replace("_", " ")
        )
        status = item.get("status", previous.get("status", "pending"))
        if status not in SUBGOAL_STATUSES:
            status = previous.get("status", "pending")
        evidence = item.get("evidence")
        has_evidence = isinstance(evidence, str) and bool(evidence.strip())
        evidence_text = " ".join(evidence.split())[:200] if has_evidence else previous.get("evidence", "")
        if status == "confirmed" and not has_evidence and previous.get("status") != "confirmed":
            status = "uncertain"
        self.subgoals[key] = {
            "description": description_text,
            "status": str(status),
            "evidence": evidence_text,
        }

    @property
    def all_confirmed(self) -> bool:
        return bool(self.subgoals) and all(
            item["status"] == "confirmed" for item in self.subgoals.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "subgoals": [{"id": key, **value} for key, value in self.subgoals.items()],
            "facts": dict(self.facts),
            "authority": "model_report_only",
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> "ModelMemory":
        memory = cls()
        if not value:
            return memory
        memory.summary = str(value.get("summary", "") or "")
        for item in value.get("subgoals", []) or []:
            if isinstance(item, Mapping) and item.get("id"):
                memory.subgoals[str(item["id"])] = {
                    "description": str(item.get("description", "")),
                    "status": str(item.get("status", "pending")),
                    "evidence": str(item.get("evidence", "")),
                }
        memory.facts = dict(value.get("facts", {}) or {})
        return memory


def render_memory_lines(memory: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    summary = str(memory.get("summary", "") or "").strip()
    if summary:
        lines.append(f"Summary: {summary}")
    for subgoal in memory.get("subgoals", []) or []:
        line = f"- [{subgoal.get('status', '?')}] {subgoal.get('id', '?')}: {subgoal.get('description', '')}"
        evidence = str(subgoal.get("evidence", "") or "").strip()
        if evidence:
            line += f" (evidence: {evidence})"
        lines.append(line)
    facts = memory.get("facts", {}) or {}
    if facts:
        lines.append(
            "Facts: "
            + "; ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in facts.items())
        )
    return lines


def _bounded(value: Any, *, depth: int) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return " ".join(value.split())[:200]
    if depth >= 2:
        return str(value)[:200]
    if isinstance(value, (list, tuple)):
        return [_bounded(item, depth=depth + 1) for item in value[:20]]
    if isinstance(value, Mapping):
        return {str(key)[:64]: _bounded(item, depth=depth + 1) for key, item in list(value.items())[:12]}
    return str(value)[:200]


__all__ = ["MAX_FACTS", "MAX_SUBGOALS", "ModelMemory", "SUBGOAL_STATUSES", "render_memory_lines"]
