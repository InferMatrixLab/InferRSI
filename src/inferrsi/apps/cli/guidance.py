"""Versioned CLI presentation only. No planning, dispatch, or changes to a receipt."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ...harness.records import service_io
from ...harness.records.evidence import bounded_record_bytes
from .plugin import SKILL_REFERENCE

_BINDINGS_ENV = "INFERRSI_PROFILE_BINDINGS_SHA256"


def _profiles(root: Path, latest: dict) -> tuple[str, tuple[str, ...]] | None:
    """Trust only existing capture receipts. Two files alone don't make a pair."""
    from ...harness.analyzer import replay_profile
    from ...harness.records import load_profile_receipt

    capture = (latest.get("profiling") or {}).get("capture_id")
    if not isinstance(capture, str) or not capture:
        return None
    comparison = "profile-evidence/comparison.json"
    manifest, _ = bounded_record_bytes(root, comparison, 65536)
    if manifest:
        from ...harness.analyzer.profile_diagnostics import compare_manifest

        try:
            doc = json.loads(manifest)
            if not isinstance(doc, dict) or not any(
                isinstance(item, dict) and item.get("capture_id") == capture
                for item in doc.get("candidate", [])
            ):
                raise ValueError("No comparison for this capture")
            digest = os.getenv(_BINDINGS_ENV)
            result = compare_manifest(root, doc, bindings_sha256=digest)
        except (OSError, KeyError, TypeError, ValueError, RecursionError):
            pass
        else:
            if result["evidence"].get("status") == "available":
                return "compare_profiles", (comparison, f"env:{_BINDINGS_ENV}")
    try:
        replay_profile(root, load_profile_receipt(root, capture))
    except (OSError, TypeError, ValueError):
        return None
    return "summarize_profile", ("profile-evidence/receipt+raw",)


def search_available(receipt: dict, *, settled_service: bool = False) -> bool:
    """Count a retry under refreshed conditions only for verified service feedback."""
    action = receipt.get("next_action")
    retry = (settled_service and receipt.get("requires_current_conditions_acceptance") is True
             and action == "submit_current_conditions_candidate")
    allocated = receipt.get("allocated_rounds")
    if retry:
        budget_available = True
    elif settled_service and isinstance(allocated, int):
        budget_available = allocated < receipt.get("round_limit", 0)
    else:
        budget_available = receipt.get("completed_rounds", 0) < receipt.get("round_limit", 0)
    return (receipt.get("state") == "active"
            and (retry or action in {
                "record_bottleneck_diagnosis", "edit_candidate_and_submit_round",
            })
            and receipt.get("remaining_search_seconds", 0) > 0
            and budget_available)


def _eligible(receipt: dict, plan: dict) -> bool:
    return (plan.get("task_source") in {"benchmark", "project"}
            and receipt.get("pending") is None and not receipt.get("read_only")
            and not receipt.get("cleanup_unconfirmed") and not receipt.get("blocked_action")
            and "progress" not in receipt)


def _view() -> dict:
    return {"schema_version": 1, "skill_reference": SKILL_REFERENCE,
            "device_availability": "unknown", "sources": ["plan", "receipt"],
            "suggestions": []}


def guidance(root: Path, receipt: dict, plan: dict) -> dict | None:
    """Offer optional evidence checks only for known, unambiguous session states."""
    if not _eligible(receipt, plan):
        return None
    view = _view()
    hints = view["suggestions"]
    if receipt.get("state") == "needs_baseline":
        hints.append("establish_baseline")
        return view
    if receipt.get("state") != "active":
        return None
    action = receipt.get("next_action")
    if receipt.get("can_finalize") is True:
        hints.append("consider_independent_final")
    if not search_available(receipt):
        return view if hints else None

    latest = receipt.get("latest_observation") or {}
    profile = _profiles(root, latest)
    if profile:
        suggestion, sources = profile
        hints.append(suggestion)
        view["sources"].extend(sources)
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
          and not service_io.is_service_record(plan)
          and not service_io.is_service_record(receipt)):
        view["knowledge"] = {"scope": "session", "actions": ["knowledge.directory"]}
        hints.append("knowledge_available")
    return view if hints else None


def with_baseline(action: str, receipt: dict, plan: dict, hint: dict | None) -> dict | None:
    """An unavailable diagnostic must preserve any existing orchestration guidance."""
    if action not in {"start", "baseline"}:
        return hint
    try:
        if not _eligible(receipt, plan) or not search_available(receipt):
            return hint
        from .performance import baseline_diagnostics

        report = baseline_diagnostics(receipt, plan)
    except Exception:
        return hint
    if not report:
        return hint
    return {**(hint or _view()), "performance_diagnostics": report}


def present(session: Path, receipt: dict, *, action: str = "status") -> dict:
    """Keep the normal command response when an optional hint cannot be computed."""
    try:
        root = session.resolve()
        raw, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        if not raw:
            return receipt
        plan = json.loads(raw)
        if action == "round":
            from .settlement import offer

            hint = offer(root, plan, action, receipt)
            return {**receipt, "agent_guidance": hint} if hint else receipt
        if action == "diagnose":
            from .pre_edit import diagnosis_hint

            hint = diagnosis_hint(root, plan, receipt)
            return {**receipt, "agent_guidance": hint} if hint else receipt
        if action != "status":
            # Component-only callers already consume start/baseline keys at the top level.
            hint = with_baseline(action, receipt, plan, None)
            return {**receipt, "agent_guidance": hint} if hint else receipt
        hint = guidance(root, receipt, plan)
    except Exception:
        return receipt
    return {"receipt": receipt, "agent_guidance": hint} if hint else receipt
