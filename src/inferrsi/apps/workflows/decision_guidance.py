"""Deterministic optional guidance on a canonical, session-bound Record Read."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING

from ...knowledge.atomic.json import stable_json

if TYPE_CHECKING:
    from ...optimization import MethodEvidence


def delivered_method(result: dict) -> MethodEvidence | None:
    """Knowledge owns eligibility. Never use the Find list or infer scope from prose."""
    from ...optimization import MethodEvidence

    receipt = result.get("decision_receipt") or {}
    view = result.get("decision_view")
    if (not view or result.get("status") != "delivered" or receipt["omitted"]
            or view["binding"] != receipt["binding"] or view["binding"]["purpose"] != "action"
            or view["binding"]["generation"] != result["knowledge_generation"]
            or view["binding"]["ref"] != result["ref"]
            or view["binding"]["revision"] != result["revision"]):
        return None
    warned = {(w["ref"], w["id"]) for w in view["warnings"]}
    delivered = {item["id"]: item["item_revision"] for item in receipt["delivered"]}
    chosen = None
    scope = set()
    for item in view["items"]:
        if (delivered.get(item["id"]) != item["item_revision"] or item["restrictions"]
                or (item["ref"], item["id"]) in warned
                or not item["requires"] or any(r["use"] != "mechanism" for r in item["requires"])):
            continue
        # Keep delivery order unless a later mechanism preserves every declared
        # constraint and adds a dimension to check. Never infer implication from text.
        constraints = {(key, stable_json(value)) for record in (item, *item["requires"])
                       for group in record["when"] for key, value in group.items()}
        fields = {key for key, _ in constraints}
        if scope < constraints and (not chosen or fields.difference(chosen.declared_fields)):
            chosen = MethodEvidence(item["item_revision"], tuple(sorted(fields)))
            scope = constraints
    return chosen


def guided_read(result: dict, evidence: MethodEvidence) -> dict:
    """Include the complete additional field only when the existing byte budget allows."""
    from ...optimization import verify_method

    hint = {"schema_version": 1, "item_revision": evidence.item_revision,
            "advice": asdict(verify_method(evidence))}
    receipt = result["decision_receipt"]
    extra = len(stable_json({"agent_guidance": hint})) - 1  # Two braces replaced by a comma.
    limit = receipt["max_bytes"]
    if limit is not None and receipt["bytes"] + extra > limit:
        return result
    return {**result, "agent_guidance": hint}


def original_decision_read(line: str) -> str:
    """Recover only an exact guided return. The original still has to match retained bytes."""
    if not line.startswith('{"agent_guidance":') or '"decision_receipt":' not in line:
        return line
    try:
        value = json.loads(line)
        del value["agent_guidance"]
        evidence = delivered_method(value)
        if evidence and stable_json(guided_read(value, evidence)).decode() == line:
            return stable_json(value).decode()
    except (KeyError, TypeError, AttributeError, ValueError, RecursionError, ImportError):
        pass
    return line
