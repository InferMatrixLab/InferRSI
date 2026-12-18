"""Versioned CLI presentation only. No planning, dispatch, or changes to a receipt."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ...harness.records.evidence import bounded_record_bytes
from .plugin import SKILL_REFERENCE


def _profiles(root: Path, latest: dict) -> tuple[str, str] | None:
    """Trust only existing capture receipts. Two files alone don't make a pair."""
    from ...harness.records import load_profile_receipt

    capture = (latest.get("profiling") or {}).get("capture_id")
    if not isinstance(capture, str) or not capture:
        return None
    manifest, _ = bounded_record_bytes(root, "profile-evidence/comparison.json", 65536)
    if manifest:
        from ...harness.analyzer.profile_diagnostics import compare_manifest

        try:
            doc = json.loads(manifest)
            # A verified pair from a previous round is not evidence for this one.
            if not isinstance(doc, dict) or not any(
                isinstance(item, dict) and item.get("capture_id") == capture
                for item in doc.get("candidate", [])
            ):
                raise ValueError("No comparison for this capture")
            digest = os.getenv("INFERRSI_PROFILE_BINDINGS_SHA256")
            result = compare_manifest(root, doc, bindings_sha256=digest)
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            pass
        else:
            if result["evidence"].get("status") == "available":
                return "compare_profiles", "profile-evidence/comparison.json"
    try:
        load_profile_receipt(root, capture)
    except (OSError, TypeError, ValueError):
        return None
    return "summarize_profile", "profile-evidence/receipt"


def guidance(root: Path, receipt: dict, plan: dict) -> dict | None:
    """Offer optional evidence checks only for known, unambiguous session states."""
    if plan.get("task_source") not in {"benchmark", "project"}:
        return None
    if (receipt.get("pending") is not None or receipt.get("read_only")
            or receipt.get("cleanup_unconfirmed") or receipt.get("blocked_action")
            or "progress" in receipt):
        return None
    hints = []
    view = {"schema_version": 1, "skill_reference": SKILL_REFERENCE,
            "device_availability": "unknown", "sources": ["plan", "receipt"],
            "suggestions": hints}
    if receipt.get("state") == "needs_baseline":
        hints.append("establish_baseline")
        return view
    if receipt.get("state") != "active":
        return None
    action = receipt.get("next_action")
    if receipt.get("can_finalize") is True:
        hints.append("consider_independent_final")
    if (action not in {"record_bottleneck_diagnosis", "edit_candidate_and_submit_round"}
            or receipt.get("remaining_search_seconds", 0) <= 0
            or receipt.get("completed_rounds", 0) >= receipt.get("round_limit", 0)):
        return view if hints else None

    latest = receipt.get("latest_observation") or {}
    profile = _profiles(root, latest)
    if profile:
        hints.append(profile[0])
        view["sources"].append(profile[1])
        view["capture_id"] = latest["profiling"]["capture_id"]
    elif not receipt.get("diagnosis"):
        hints.append("inspect_existing_measurements_before_editing")
    assessment = latest.get("assessment") or {}
    if assessment.get("quality_passed") is False:
        hints.append("investigate_quality_before_speed")
    elif assessment.get("target_met") is True and receipt.get("can_finalize"):
        hints.append("verify_target_independently")
    elif assessment:
        hints.append("check_critical_path_and_offsetting_costs")

    if action == "record_bottleneck_diagnosis":
        hints.append("record_measured_bottleneck")
    elif (plan.get("knowledge_allowed") is True
          and (receipt.get("diagnosis") or not plan.get("diagnosis_required"))
          and receipt.get("evaluation_mode") != "service_reuse"
          and plan.get("evaluation_mode") != "service_reuse"):
        view["knowledge"] = {"scope": "session", "actions": ["knowledge.directory"]}
        hints.append("knowledge_available")
    return view if hints else None


def present(session: Path, receipt: dict) -> dict:
    """Keep the normal status response when an optional hint cannot be computed."""
    try:
        root = session.resolve()
        raw, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        hint = guidance(root, receipt, json.loads(raw)) if raw else None
    except Exception:
        # Guidance must not turn a successful status query into a failed operation.
        return receipt
    return {"receipt": receipt, "agent_guidance": hint} if hint else receipt
