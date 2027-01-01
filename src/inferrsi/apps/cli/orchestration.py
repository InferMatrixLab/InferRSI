"""Versioned CLI presentation only. No planning, dispatch, or changes to a receipt."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ...harness.records import agent_trace, service_io
from ...harness.records.evidence import bounded_record_bytes
from . import evaluation_window
from .guidance import guidance as component_guidance
from .guidance import search_available, with_baseline
from .plugin import TRACE_REFERENCE


def _before_wait(plan: dict, receipt: dict | None = None) -> dict:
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
        round_number = (receipt or {}).get("round_number")
        final_round = (type(round_number) is int
                       and round_number >= plan.get("round_limit", round_number + 1))
        if draft_host_available() and not final_round:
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
            wait["before_wait"] = _before_wait(plan, receipt)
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
        view["before_wait"] = _before_wait(plan, receipt)
        check = plan.get("candidate_pre_check") or plan.get("candidate_static_check")
        async_ok = (plan.get("round_execution", {}).get("async_overlap")
                    or (receipt.get("evaluation_mode") == "service_reuse" and plan.get("box_round")
                        and (not check or check == "multistage")))
        view["round"] = "session round --async" if async_ok else "session round"
        if async_ok and check == "multistage":
            view["before_wait"]["multistage"] = (
                "Box accepts --async with the multistage candidate_static_check. "
                "Wait for S0–S3 to finish. Overlap draft work only after S4 returns submitted."
            )
    return view if suggestions or "before_wait" in view else None


def guidance(root: Path, action: str, receipt: dict, plan: dict,
             expected: str | None = None) -> dict | None:
    hint = _guidance(root, action, receipt, plan, expected)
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


def _round_or_wait(root, action, receipt, plan, expected, hint,
                   checked_runtime_identity=None):
    from .settlement import SearchWindow, offer, retired

    window = SearchWindow()

    def current_hint(available):
        if available or not search_available(receipt):
            return hint
        closed = {**receipt, "remaining_search_seconds": 0}
        return guidance(root, action, closed, plan, expected)

    try:
        update = offer(
            root, plan, action, receipt, expected, current_hint, window=window,
            checked_runtime_identity=checked_runtime_identity,
        )
        if window.changed():
            return retired(update) if update else None
        if update:
            # The last snapshot may itself have crossed the cutoff.
            return retired(update, current_hint) if window.expired() else update
        # Either the reservation or the ordinary guidance write can wait for a lock.
        available = not window.expired()
        ordinary = current_hint(available)
        if ordinary:
            agent_trace.observe_guidance(root, action, ordinary,
                                         expires_at=window.cutoff if available else None,
                                         is_current=window.is_current)
            if window.changed():
                return None
            if available and window.expired():
                return current_hint(False)
        return ordinary
    finally:
        # Keep the handoff out of any caller-visible receipt even on a fallback path.
        try:
            delattr(receipt, "_wait_runtime_identity")
        except AttributeError:
            pass


def present(args, receipt: dict) -> dict:
    """Opt-in only at the CLI boundary, after normal validation and final handling."""
    checked_runtime_identity = getattr(receipt, "_wait_runtime_identity", None)
    try:
        delattr(receipt, "_wait_runtime_identity")
    except AttributeError:
        pass
    try:
        if not agent_trace.enabled() or getattr(args, "round_receipt", None) is not None:
            return receipt
        root = Path(args.session).resolve()
        data, _ = bounded_record_bytes(root, "plan.json", 8 << 20)
        if not data:
            return receipt
        plan = json.loads(data)
        if args.session_action == "diagnose" and getattr(args, "command", None) == "session":
            from .pre_edit import diagnosis_hint

            hint = diagnosis_hint(root, plan, receipt)
            if hint:
                agent_trace.observe_guidance(root, args.session_action, hint)
                return {**receipt, "agent_guidance": hint}
            return receipt
        hint = guidance(root, args.session_action, receipt, plan, getattr(args, "attempt", None))
        if getattr(args, "command", None) == "session":
            hint = with_baseline(args.session_action, receipt, plan, hint)
            if args.session_action in {"round", "wait"}:
                try:
                    update = _round_or_wait(root, args.session_action, receipt, plan,
                                            getattr(args, "attempt", None), hint,
                                            checked_runtime_identity)
                except Exception:
                    # A missing optional module must preserve existing progress guidance.
                    pass
                else:
                    return {"receipt": receipt, "agent_guidance": update} if update else receipt
    except Exception:
        return receipt
    if not hint:
        return receipt
    agent_trace.observe_guidance(root, args.session_action, hint)
    return {"receipt": receipt, "agent_guidance": hint}
