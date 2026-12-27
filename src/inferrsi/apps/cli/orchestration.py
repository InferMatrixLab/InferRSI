"""Versioned CLI presentation only. No planning, dispatch, or changes to a receipt."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ...harness.records import agent_trace, service_io
from ...harness.records.evidence import bounded_record_bytes
from . import evaluation_window
from .guidance import guidance as component_guidance
from .guidance import search_available
from .plugin import TRACE_REFERENCE


def _before_wait(plan: dict) -> dict:
    """Describe the execution boundary. The agent chooses whether to use the time."""
    from ...harness.manager import delegation_host_available, draft_host_available

    source = plan.get("task_source")
    available = delegation_host_available(benchmark=source == "benchmark")
    before = {
        "delegation_allowed": source == "project" and available,
        "while_evaluating": {
            "device_work": "blocked", "managed_find_read": "blocked",
            "new_indexer_ticket": "blocked", "submitted_files": "read_only",
            "materials": ("delivered_only" if plan.get("knowledge_allowed") is True
                          else "target_and_run_only"),
        },
    }
    if (source == "benchmark" and plan.get("research_subagents") is True
            and available and not plan.get("grading_job")
            and not service_io.is_service_record(plan)):
        tasks = ["performance_analysis"]
        if plan.get("knowledge_allowed") is True:
            tasks.append("knowledge_research")
        before["delegation_allowed"] = True
        before["delegation"] = {
            "scope": "read_only_research", "tasks": tasks, "inputs": "delivered_only",
            "may_delegate_again": False, "owner_only": ["edit", "cite", "submit", "finalize"],
        }
    if (source == "benchmark" and plan.get("candidate_subagents") is True
            and not plan.get("grading_job") and not service_io.is_service_record(plan)
            and plan.get("candidate_kind") == "file"
            and plan.get("working_candidate") == "work/candidate.py"):
        if draft_host_available():
            before["delegation_allowed"] = True
            before["candidate_draft"] = {
                "scope": "isolated_candidate", "task": "candidate_implementation",
                "write": "private_candidate_copy_only", "may_delegate_again": False,
                "owner_only": ["prepare", "review", "accept", "discard", "cite", "submit",
                               "finalize"],
                "accept_after": "settlement", "command": "session draft prepare",
            }
    return before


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


def _guidance(root: Path, action: str, receipt: dict, plan: dict,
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
        common["skill_reference"] = TRACE_REFERENCE
    next_action = receipt.get("next_action")
    if next_action in {"switch_evaluation_stage", "restore_frozen_runtime",
                       "recover_pending_round", "confirm_interrupted_process_cleanup"}:
        return {**common, "suggestions": [next_action]}
    if receipt.get("state") == "worker_exited_unsettled":
        return {**common, "suggestions": ["check_recovery_and_cleanup"]}
    if receipt.get("blocked_action") or receipt.get("read_only") or (
            receipt.get("cleanup_unconfirmed") or
            receipt.get("state") == "blocked"):
        return {**common, "suggestions": ["check_recovery_and_cleanup"]}
    pending = receipt.get("pending") or {}
    if (receipt.get("status") == "submitted" or pending.get("async_round")
            or (action == "wait" and receipt.get("authoritative") is not True)
            or (action == "status" and "progress" in receipt)):
        if action == "status" and not expected:
            return {**common, "progress": "unknown", "suggestions": ["check_original_attempt"]}
        wait = _bound_wait(receipt, expected)
        if wait.get("attempt_id") and wait.get("stage") not in evaluation_window.ENDING:
            wait["before_wait"] = _before_wait(plan)
        return {**common, **wait}
    latest = receipt.get("latest_observation") or {}
    if (action == "status" and expected and not pending
            and expected != (latest.get("attempt_id") or evaluation_window.round_id(latest))):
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
                "discovery": "plugin capabilities --json", "skill_reference": TRACE_REFERENCE}
    view = component_guidance(root, receipt, plan) or {**common, "suggestions": []}
    view["skill_reference"] = TRACE_REFERENCE
    suggestions = view["suggestions"]
    if action == "start":
        view.update(discovery="plugin capabilities --json", trace="trace decision / trace report")
    attempt = receipt.get("attempt_id") or latest.get("attempt_id")
    if not attempt:
        attempt = evaluation_window.round_id(latest)
    if isinstance(attempt, str) and re.fullmatch("[0-9a-f]{32}", attempt):
        view["attempt_id"] = attempt
    if not search_available(receipt):
        return view if suggestions else None
    if (next_action == "edit_candidate_and_submit_round"
            and (receipt.get("diagnosis") or not plan.get("diagnosis_required"))):
        view["before_wait"] = _before_wait(plan)
        check = plan.get("candidate_pre_check") or plan.get("candidate_static_check")
        async_ok = (receipt.get("evaluation_mode") == "service_reuse" and plan.get("box_round")
                    and (not check or check == "multistage"))
        view["round"] = "session round --async" if async_ok else "session round"
        if async_ok and check == "multistage":
            view["before_wait"]["multistage"] = (
                "Box accepts --async with the multistage candidate_static_check. "
                "Wait for S0–S3 to finish. Overlap draft work only after S4 returns submitted."
            )
    return view if suggestions or "before_wait" in view else None


def _performance_options(hint: dict, receipt: dict, analysis: dict) -> None:
    """Suggest questions only while there is room for another candidate."""
    if not analysis["remaining_gap_ms"]:
        return
    if analysis["phase"] == "provisional":
        if (receipt.get("round_limit", 0) <= receipt["completed_rounds"] + 1
                or receipt.get("remaining_search_seconds", 0) <= 0):
            return
    elif not search_available(receipt):
        return
    budget = analysis["target_budget"]
    options = hint["suggestions"]
    options.append("estimate_net_candidate_impact")
    if budget.get("residual_only_sufficient") is False:
        options.append("investigate_engine_critical_path")
    if "engine_ms" not in analysis["history"][-1] or budget["change_pattern"] in (
            "engine_down_residual_up", "residual_down_engine_up"):
        options.append("check_attribution_before_editing")


def guidance(root: Path, action: str, receipt: dict, plan: dict,
             expected: str | None = None) -> dict | None:
    hint = _guidance(root, action, receipt, plan, expected)
    if hint and agent_trace.autonomous() and action in {"round", "status"}:
        try:
            from .performance_feedback import feedback

            analysis = feedback(root, plan, receipt, expected)
        except Exception:
            analysis = None
        if analysis:
            hint["performance_analysis"] = analysis
            if analysis["phase"] == "provisional":
                before = _before_wait(plan)
                choices = ["analyze_locally", "wait_for_original_round"]
                if "delegation" in before:
                    choices.append("consider_hosted_research")
                if "candidate_draft" in before and receipt.get("round_limit", 0) > (
                        receipt["completed_rounds"] + 1):
                    choices.append("consider_private_draft")
                before["suggestions"] = choices
                hint.update(attempt_id=expected, progress="provisional", authoritative=False,
                            verdict=None, before_wait=before)
                hint["suggestions"].append("await_quality_before_adoption")
            else:
                hint["suggestions"].append("compare_latency_changes")
            _performance_options(hint, receipt, analysis)
            hint["sources"].append("measurement")
    if hint and "before_wait" in hint:
        try:
            evaluation_window.add_estimate(root, plan, receipt, hint)
        except Exception:
            pass
    return hint


def present_work_end(root: Path, event: dict, receipt: dict) -> dict:
    """Return timing facts only for work paired with an active evaluation."""
    try:
        if not agent_trace.enabled():
            return receipt
        root = root.resolve()
        data, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        plan = json.loads(data) if data else {}
        if plan.get("task_source") not in {"project", "benchmark"}:
            return receipt
        checkpoint = evaluation_window.work_end(root, plan, event)
        if not checkpoint:
            return receipt
        attempt, window = checkpoint
        hint = {"schema_version": 1, "device_availability": "unknown", "attempt_id": attempt,
                "sources": ["plan", "state.json", agent_trace.FILENAME],
                "before_wait": {**_before_wait(plan), "evaluation_window": window}}
        agent_trace.observe_guidance(root, "span_end", hint)
        return {"receipt": receipt, "agent_guidance": hint}
    except Exception:
        return receipt


def present(args, receipt: dict) -> dict:
    """Opt-in only at the CLI boundary, after normal validation and final handling."""
    try:
        if not agent_trace.enabled() or getattr(args, "round_receipt", None) is not None:
            return receipt
        root = Path(args.session).resolve()
        data, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        if not data:
            return receipt
        hint = guidance(root, args.session_action, receipt, json.loads(data),
                        getattr(args, "attempt", None))
        impact = getattr(args, "candidate_impact_ms", None)
        if impact is not None and hint and "performance_analysis" in hint:
            from ...harness.analyzer.performance import candidate_impact

            try:
                hint["candidate_impact"] = candidate_impact(hint["performance_analysis"], *impact)
            except ValueError:
                hint["candidate_impact"] = {"unavailable": "invalid_scenario"}
    except Exception:
        return receipt
    if not hint:
        return receipt
    # Do not turn a what-if query into a second preview timing sample.
    action = "candidate_impact" if impact is not None else args.session_action
    agent_trace.observe_guidance(root, action, hint)
    return {"receipt": receipt, "agent_guidance": hint}
