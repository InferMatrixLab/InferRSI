"""Versioned CLI presentation only. No planning, dispatch, or changes to a receipt."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ...harness.records import agent_trace
from ...harness.records.evidence import bounded_record_bytes

SKILL_REFERENCE = "references/agent-trace.md"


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


def _can_delegate(plan: dict) -> bool:
    # Both facts must come from the invoking host. A mode switch grants no rights.
    return (plan.get("task_source") == "project"
            and os.getenv("INFERRSI_AGENT_TASK_DELEGATION") == "1"
            and os.getenv("INFERRSI_AGENT_ISOLATED") == "1")


def _before_wait(plan: dict) -> dict:
    options = ["review_delivered_evidence", "prepare_isolated_draft"]
    if _can_delegate(plan):
        options.append("consider_independent_subtask")
    return {
        "suggestions": options,
        "while_evaluating": {
            "device_work": "blocked", "managed_find_read": "blocked",
            "new_indexer_ticket": "blocked", "submitted_files": "read_only",
            "materials": ("delivered_only" if plan.get("knowledge_allowed") is True
                          else "target_and_run_only"),
        },
        "question": "Which check or draft would still be useful if this candidate failed? "
                    "Do independent low-CPU work away from the measurement. Otherwise wait.",
    }


def _bound_wait(receipt: dict, expected: str | None) -> dict:
    """A status for a newer round cannot answer a wait bound to an older round."""
    pending = receipt.get("pending") or {}
    progress = receipt.get("progress") or {}
    attempt = pending.get("attempt_id") or receipt.get("attempt_id")
    submitted = receipt.get("status") == "submitted"
    number = pending.get("round_number", receipt.get("round_number"))
    stages = ("admitted", *agent_trace.BOX_STAGES[1:])
    if (not isinstance(attempt, str) or not re.fullmatch("[0-9a-f]{32}", attempt)
            or (expected is not None and expected != attempt)
            or (pending and pending.get("attempt_id") != attempt)
            or ("attempt_id" in receipt and receipt["attempt_id"] != attempt)
            or (submitted and (receipt.get("snapshot_committed") is not True
                               or receipt.get("authoritative") is not False
                               or receipt.get("verdict") is not None))
            or (not submitted and not progress)
            or (progress and (progress.get("attempt_id") != attempt
                              or progress.get("stage") not in stages
                              or type(number) is not int or number < 1
                              or progress.get("round_number") != number
                              or progress.get("authoritative") is not False
                              or progress.get("verdict") is not None
                              or progress.get("clock") != "time.time"
                              or progress.get("schema_version") != 1))):
        return {"progress": "unknown", "suggestions": ["check_original_attempt"]}
    return {"attempt_id": attempt, "progress": "submitted" if submitted else "provisional",
            **({"stage": progress["stage"]} if progress else {}),
            "suggestions": ["wait_for_settlement"],
            "wait": f"session wait --attempt {attempt} --until settled"}


def guidance(root: Path, action: str, receipt: dict, plan: dict,
             expected: str | None = None) -> dict | None:
    """Project only established facts. The manager remains the sole authority."""
    if action not in {"start", "status", "baseline", "diagnose", "round", "wait", "profile",
                      "recover", "resume", "refresh-references", "screen-candidates"}:
        return None
    if plan.get("task_source") not in {"benchmark", "project"}:
        return None
    common = {"schema_version": 1, "device_availability": "unknown",
              "sources": ["plan", "receipt"]}
    if action in {"start", "status", "resume"}:
        common["skill_reference"] = SKILL_REFERENCE
    next_action = receipt.get("next_action")
    if next_action in {"switch_evaluation_stage", "restore_frozen_runtime",
                       "recover_pending_round", "confirm_interrupted_process_cleanup"}:
        return {**common, "suggestions": [next_action]}
    if receipt.get("state") == "worker_exited_unsettled":
        return {**common, "suggestions": ["check_recovery_and_cleanup"]}
    if receipt.get("read_only") or receipt.get("cleanup_unconfirmed") or (
            receipt.get("state") == "blocked"):
        return {**common, "suggestions": ["check_recovery_and_cleanup"]}
    pending = receipt.get("pending") or {}
    if (receipt.get("status") == "submitted" or pending.get("async_round")
            or (action == "wait" and receipt.get("authoritative") is not True)
            or (action == "status" and "progress" in receipt)):
        if action == "status" and not expected:
            return {**common, "progress": "unknown", "suggestions": ["check_original_attempt"]}
        wait = _bound_wait(receipt, expected)
        if wait.get("attempt_id"):
            wait["before_wait"] = _before_wait(plan)
        return {**common, **wait}
    if (action == "status" and expected and not pending
            and expected != (receipt.get("latest_observation") or {}).get("attempt_id")):
        return {**common, "progress": "unknown", "suggestions": ["check_original_attempt"]}
    if action == "wait" and (not receipt.get("attempt_id")
                              or expected and expected != receipt["attempt_id"]):
        return {**common, "progress": "unknown", "suggestions": ["check_original_attempt"]}
    if pending:
        return {**common, "suggestions": ["retain_original_handle_check_cleanup"]}
    if receipt.get("state") not in {"active", "needs_baseline"}:
        return None
    if receipt.get("state") == "needs_baseline":
        return {**common, "suggestions": ["establish_baseline"],
                "discovery": "plugin capabilities --json", "skill_reference": SKILL_REFERENCE}
    view = {**common, "suggestions": []}
    suggestions = view["suggestions"]
    if action == "start":
        view.update(discovery="plugin capabilities --json", trace="trace decision / trace report")
    latest = receipt.get("latest_observation") or {}
    # Only bind a receipt to an actual retained ID. Ordinary sessions encode
    # their ID in the manager's attempt directory rather than an extra field.
    attempt = receipt.get("attempt_id") or latest.get("attempt_id")
    if not attempt and isinstance(latest.get("path"), str):
        match = re.fullmatch(r"rounds/round-[0-9]+/attempt-([0-9a-f]{32})", latest["path"])
        if match:
            attempt = match[1]
    if isinstance(attempt, str) and re.fullmatch("[0-9a-f]{32}", attempt):
        view["attempt_id"] = attempt
    if receipt.get("can_finalize"):
        suggestions.append("consider_independent_final")
    if (receipt.get("remaining_search_seconds", 1) <= 0
            or receipt.get("completed_rounds", 0) >= receipt.get("round_limit", 1)
            or receipt.get("next_action") == "independently_retest_selected_candidate_with_final"):
        return view if suggestions else None

    rounds = receipt.get("rounds") or []
    evidence = receipt.get("observation") or (rounds[-1] if rounds else latest)
    profile = None
    if not latest.get("attempt_id") or latest["attempt_id"] == evidence.get("attempt_id"):
        profile = _profiles(root, evidence)
    if profile:
        suggestions.append(profile[0])
        view["sources"].append(profile[1])
        if profile[0] == "summarize_profile":
            view["capture_id"] = evidence["profiling"]["capture_id"]
    elif (receipt.get("evaluation_mode") == "service_reuse"
          and (plan.get("profiler") or plan.get("evaluation_settings", {})
               .get("commands", {}).get("profile"))
          and latest.get("kind") == "round"
          and (latest.get("assessment") or {}).get("verdict") in ("PASS", "FAIL")):
        suggestions.append("check_capture_authorization_and_reproducibility")
    elif not receipt.get("diagnosis"):
        suggestions.append("inspect_existing_measurements_before_editing")
    assessment = latest.get("assessment") or {}
    if assessment.get("quality_passed") is False:
        suggestions.append("investigate_quality_before_speed")
    elif assessment.get("target_met") is True and receipt.get("can_finalize"):
        suggestions.append("verify_target_independently")
    elif assessment:
        suggestions.append("check_critical_path_and_offsetting_costs")
    if receipt.get("next_action") == "record_bottleneck_diagnosis":
        suggestions.append("record_measured_bottleneck")
    elif receipt.get("diagnosis") or not plan.get("diagnosis_required"):
        if plan.get("knowledge_allowed") is True:
            # Describe the corpus and tools without planning a query or calling a model.
            view["knowledge"] = {
                "scope": "session", "actions": ["knowledge.find", "knowledge.read"],
                "researchers": ["agent", "subagent"] if _can_delegate(plan) else ["agent"],
                "guidance": "Choose whether and how to search within the frozen requirements. "
                            "Use --no-external in this session for local searches. "
                            "Return read references.",
            }
            suggestions.append("knowledge_available")
        view["before_wait"] = _before_wait(plan)
        async_ok = (receipt.get("evaluation_mode") == "service_reuse" and plan.get("box_round")
                    and not plan.get("candidate_pre_check")
                    and not plan.get("candidate_static_check"))
        view["round"] = ("session round --async" if async_ok else
                         "session round (retain original handle if run in background)")
    return view if suggestions or "before_wait" in view else None


def present(args, receipt: dict) -> dict:
    """Opt-in only at the CLI boundary, after normal validation and final handling."""
    if not agent_trace.enabled() or getattr(args, "round_receipt", None) is not None:
        return receipt
    try:
        root = Path(args.session).resolve()
        data, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        if not data:
            return receipt
        hint = guidance(root, args.session_action, receipt, json.loads(data),
                        getattr(args, "attempt", None))
    except Exception:
        # An unavailable optional view must never turn a completed command into a retry.
        return receipt
    if not hint:
        return receipt
    agent_trace.observe_guidance(root, args.session_action, hint)
    return {"receipt": receipt, "agent_guidance": hint}
