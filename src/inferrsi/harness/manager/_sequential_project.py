"""Sequential project sessions retain measurements without holding a service open."""

import json
import time
import uuid
from functools import cache
from pathlib import Path

from ..evaluator import _screening
from ..evaluator.project import assess_project_baseline, assess_project_sequential
from ..evaluator.reference_guard import (
    REFERENCE_BLOCK_REASONS,
    REFERENCE_CHECK_UNAVAILABLE,
    STALE_REFERENCES,
    evaluate_reference_guard_precheck,
)
from ..executor import candidates
from ..executor._ordinary import (
    RECEIPT_VERSION,
    execute_project_single_side,
    inspect_short_reference_check,
    receipt_mismatches,
)
from ..profiler import search as profiling
from ..records import agent_trace, knowledge_capture
from ..records.artifact_primitives import digest, sha256
from ..records.atomic_json import atomic_write_json, durable_write_json
from ..records.service_io import execution_plan_view, positive_number, safe_path
from . import _attempt_recovery as attempt_recovery
from . import _diagnosis_trace as diagnosis_trace
from . import _search_profile
from . import _static_round as static_round
from ._retrieval_guidance import SettledRound, build_retrieval_guidance


def initialize(root: Path, plan: dict) -> dict:
    if (root / "state.json").exists():
        raise ValueError("Session already initialized")
    plan["diagnosis_required"] = True
    plan["baseline_sha256"] = candidates.identity(root / plan["baseline_path"])
    started = time.time()
    plan_digest = digest(plan)
    state = {"schema_version": 3, "state": "needs_baseline", "plan_digest": plan_digest,
             "started_at": started, "deadline": started + plan["max_seconds"],
             "attempts": [], "rounds": [], "contexts": [], "pending": None, "final": None,
             "reference_epoch": 0, "reference_guard_state": None, "reference_block_reason": None,
             "initial_reference": None, "comparison_parent": None, "best": None,
             "accepted_attempt_ids": [], "requires_current_conditions_acceptance": False}
    manifest = {"campaign_id": root.name, "managed_optimization": True, "task": plan["task"],
                "comparison": plan["comparison"], "service_lifetime": plan["service_lifetime"],
                "plan_digest": plan_digest}
    atomic_write_json(root / "plan.json", plan)
    atomic_write_json(root / "campaign.json", manifest)
    atomic_write_json(root / "state.json", state)
    return _status(root, plan, state)


def control(root, plan, state, manifest):
    if (
        plan.get("schema_version") != 4 or state.get("schema_version") != 3
        or plan.get("task_source") != "project" or "evaluation_mode" in plan
        or plan["comparison"].get("protocol") != "reference_then_candidate"
        or "reference_guard" not in plan["comparison"]
        or plan.get("service_lifetime") != {"scope": "task_protocol"}
        or manifest.get("managed_optimization") is not True
        or manifest.get("campaign_id") != root.name
        or any(manifest.get(key) != plan[key] for key in ("comparison", "service_lifetime"))
        or digest(plan) != state.get("plan_digest")
        or manifest.get("plan_digest") != state.get("plan_digest")
    ):
        raise ValueError("Incompatible or changed frozen sequential project records")
    return plan, state


def _verify_file(root, relative, expected):
    path = safe_path(root, relative)
    if sha256(path) != expected:
        raise ValueError(f"Retained evidence changed: {path.name}")
    return path


def _verify_snapshot(root, plan, attempt, identity):
    directory = attempt["path"]
    expected = {plan["candidate_name"]: attempt["candidate_sha256"]}
    if attempt.get("parent_sha256") is not None:
        expected["parent"] = attempt["parent_sha256"]
    for name, fingerprint in expected.items():
        if identity(safe_path(root, f"{directory}/{name}")) != fingerprint:
            raise ValueError("Retained project snapshot changed")


def load(root, *, read_only=False, records=None):
    from ..indexer import ranking as indexer_ranking
    from . import _state

    plan, state = _state._control(root) if records is None else records
    if state.get("integrity_error"):
        raise ValueError(state["integrity_error"])
    if "search_profiling" in plan:
        _search_profile.check(root, plan, state, read_only=read_only)
    identity = cache(candidates.identity)
    _state._validate_frozen(root, plan, identity)
    diagnoses = _state._diagnosis_index(state)
    contexts = {}
    for context in state["contexts"]:
        retained = knowledge_capture.read_retained(root, context)
        if context.get("kind") not in ("external_search", "external_read"):
            _state._check_context_diagnosis(plan, diagnoses, context, retained)
            indexer_ranking.check_context_ranking(plan, retained)
        contexts[context["path"]] = context
    for attempt in state["attempts"]:
        directory = attempt["path"]
        observation = _verify_file(
            root, f"{directory}/observation.json", attempt["observation_sha256"],
        )
        if json.loads(observation.read_bytes()) != {
            key: item for key, item in attempt.items() if key != "observation_sha256"
        }:
            raise ValueError("Attempt differs from the retained observation")
        _verify_snapshot(root, plan, attempt, identity)
        if attempt["kind"] == "round":
            _state._check_activity_diagnosis(plan, diagnoses, attempt)
        if attempt.get("knowledge_refs"):
            submitted = {ref["path"]: ref for ref in attempt["contexts"]}
            for citation in attempt["knowledge_refs"]:
                path = citation.partition("#")[0]
                if path not in submitted or submitted[path] != contexts.get(path):
                    raise ValueError("Cited knowledge differs from the submitted snapshot")
        if attempt["execution"] is not None:
            _verify_file(root, f"{directory}/execution/execution.json", attempt["execution_sha256"])
        if attempt.get("recovery"):
            attempt_recovery.retained(root, attempt["recovery"], directory)
        if source := attempt["observations"]["usage_source"]:
            _verify_file(root, f"{directory}/agent-usage.json", source["sha256"])
        for name, expected in attempt["assessment"].get("evidence_files", {}).items():
            _verify_file(root, f"{directory}/{name}", expected)
    for attempt in state.get("unrun_attempts", ()):
        directory = attempt["path"]
        observation = _verify_file(
            root, f"{directory}/observation.json", attempt["observation_sha256"],
        )
        if json.loads(observation.read_bytes()) != {
            key: item for key, item in attempt.items() if key != "observation_sha256"
        }:
            raise ValueError("Unrun attempt differs from the retained observation")
        _verify_snapshot(root, plan, attempt, identity)
    _verify_selection(plan, state)
    if gate := state.get("cleanup_unconfirmed"):
        _state._recovery_snapshot(root, gate)
    for reference in state.get("recovery_confirmations", ()):
        attempt_recovery.retained(root, reference, reference["attempt"])
    return plan, state


def completed_rounds(state):
    return sum(item["terminal"] for item in state["rounds"])


def _open_round(state):
    rounds = state["rounds"]
    return rounds[-1] if rounds and not rounds[-1]["terminal"] else None


def next_round_number(state):
    if slot := _open_round(state):
        last = next(a for a in reversed(state["attempts"]) if a["kind"] == "round")
        if last["reference_epoch"] < state["reference_epoch"]:
            return slot["number"]
    return len(state["rounds"]) + 1


def _final_reason(plan, state, now, *, retrying_probe=False):
    if state.get("terminal_inconclusive"):
        return state["terminal_inconclusive"]
    if state["state"] == "completed":
        return None
    if state["reference_block_reason"] and not (
        retrying_probe and state["reference_block_reason"] == REFERENCE_CHECK_UNAVAILABLE
    ):
        return state["reference_block_reason"]
    if state["initial_reference"] is None:
        return "missing_baseline"
    if state["requires_current_conditions_acceptance"]:
        return "missing_current_conditions_acceptance"
    if state["pending"] or (
        state["state"] != "active" and not (retrying_probe and state["state"] == "blocked")
    ):
        return "unresolved_attempt_or_pause"
    count = completed_rounds(state)
    if not count or (plan["round_mode"] == "exact" and count != plan["round_limit"]):
        return "incomplete_round_policy"
    if now >= state["deadline"]:
        return "deadline_exhausted"
    from ..evaluator.project_runtime import fits

    if not fits(plan, state["deadline"] - now):
        return "insufficient_final_validation_budget"
    return None


def _final_attempts(state):
    return [{"attempt_id": item["attempt_id"], "candidate_id": item["candidate_id"],
             "verdict": item["assessment"]["verdict"], "reason": item["assessment"]["reason"],
             "observation": item["path"] + "/observation.json",
             "reference_epoch": item["reference_epoch"]}
            for item in state["attempts"] if item["kind"] == "final"]


def _attempt_comparable(attempt):
    execution = attempt.get("execution")
    assessment = attempt.get("assessment") or {}
    if (
        not isinstance(execution, dict)
        or execution.get("qualification") == "search_only"
        or attempt.get("kind") == "search"
    ):
        return False
    # Sequential assessments pair a positive score with a structured performance comparison dict.
    return (
        execution.get("status") == "completed"
        and assessment.get("status") == "completed"
        and assessment.get("verdict") in ("PASS", "FAIL")
        and assessment.get("quality_passed") is not False
        and positive_number(assessment.get("score"))
        and isinstance(assessment.get("performance"), dict)
    )


def _settled_rounds(state):
    attempts_by_id = {
        item["attempt_id"]: item
        for item in state.get("attempts", ())
        if item.get("kind") == "round"
    }
    settled = []
    for slot in state.get("rounds", ()):
        if not slot.get("terminal"):
            continue
        number = slot.get("round_number", slot["number"])
        round_attempts = [
            attempts_by_id[aid] for aid in slot.get("attempt_ids", ()) if aid in attempts_by_id
        ]
        if not round_attempts:
            round_attempts = [
                item
                for item in state.get("attempts", ())
                if item.get("kind") == "round" and item.get("round_number") == number
            ]
        if not round_attempts:
            continue
        last = round_attempts[-1]
        search_only = all(
            (
                isinstance(item.get("execution"), dict)
                and item["execution"].get("qualification") == "search_only"
            )
            or item.get("kind") == "search"
            for item in round_attempts
        )
        promoted = any(
            bool(item.get("selected"))
            or (item.get("selection") or {}).get("outcome") == "adopted"
            for item in round_attempts
        )
        settled.append(
            SettledRound(
                round_number=number,
                diagnosis_id=last.get("diagnosis_id"),
                reference_epoch=last.get("reference_epoch"),
                comparable=any(_attempt_comparable(item) for item in round_attempts),
                promoted=promoted,
                search_only=search_only,
            )
        )
    return settled


def _status(root, plan, state):
    from ..evaluator.project_runtime import fits
    from ._state import _diagnosis

    now = time.time()
    reason = _final_reason(plan, state, now)
    remaining = max(0, state["deadline"] - now)
    search = max(0, remaining - plan["final_reserve_seconds"])
    gate = state.get("cleanup_unconfirmed")
    blocked = None
    if gate:
        blocked = "confirm_interrupted_process_cleanup"
    elif state["pending"]:
        blocked = static_round.recovery_action(state["pending"])
    elif state["state"] == "blocked":
        if state["reference_block_reason"] in STALE_REFERENCES:
            blocked = "refresh_stale_references"
        elif state["reference_block_reason"] == REFERENCE_CHECK_UNAVAILABLE:
            blocked = "retry_reference_check_or_refresh"
        else:
            blocked = "investigate_then_explicit_retry_or_resume"
    diagnosis = _diagnosis(state)
    guidance = build_retrieval_guidance(
        _settled_rounds(state),
        knowledge_allowed=plan.get("knowledge_allowed") is not False,
        state=state["state"],
        pending=state["pending"],
        blocked=blocked is not None or not remaining,
        diagnosis_required=bool(plan.get("diagnosis_required")),
        active_diagnosis_id=diagnosis["id"] if diagnosis else None,
        reference_epoch=state.get("reference_epoch"),
        has_external_knowledge="external_knowledge" in plan,
    )
    result = {
        "session": str(root), "state": state["state"], **execution_plan_view(plan),
        "can_finalize": reason is None and state["state"] == "active",
        "final_block_reason": reason,
        "completed_rounds": completed_rounds(state), "allocated_rounds": len(state["rounds"]),
        "round_limit": plan["round_limit"], "round_mode": plan["round_mode"],
        "remaining_seconds": remaining, "remaining_search_seconds": search,
        **({"validation_budget": plan["validation_budget"]} if "validation_budget" in plan
           else {}),
        "task_instructions": str(root / "frozen/TASK.md"),
        "working_candidate": plan["working_candidate"], "diagnosis": diagnosis,
        **({"retrieval_guidance": guidance} if guidance is not None else {}),
        "no_candidate_selected": bool(state["best"] and state["best"]["kind"] == "baseline"),
        **profiling.feedback(state),
        "latest_observation": static_round.latest(state, "attempts"),
        "summary": str(root / "summary.json") if state["attempts"]
        or state.get("unrun_attempts") or state.get("terminal_inconclusive") else None,
        "final_attempts": _final_attempts(state), "blocked_action": blocked,
        "pending": static_round.public(state["pending"]),
        **{key: state[key] for key in (
            "best", "final", "reference_epoch", "initial_reference",
            "comparison_parent", "reference_guard_state", "reference_block_reason",
            "accepted_attempt_ids", "requires_current_conditions_acceptance",
        )},
        **({"cleanup_unconfirmed": gate, "recovery_command": "recover --confirm-domain-empty"}
           if gate else {}),
        **({"terminal_inconclusive": state["terminal_inconclusive"]}
           if state.get("terminal_inconclusive") else {}),
        **({"stop_reason": state["stop_reason"]} if "stop_reason" in state else {}),
        **({"external_knowledge": plan["external_knowledge"]} if "external_knowledge" in plan
           else {}),
    }
    if blocked:
        action = blocked
    elif state["state"] == "completed":
        action = "completed"
    elif not remaining:
        action = "deadline_exhausted_incomplete_session"
    elif not fits(plan, remaining):
        action = "insufficient_final_validation_budget"
    elif state["state"] == "needs_baseline":
        action = ("campaign_baseline" if fits(plan, search)
                  else "insufficient_search_validation_budget")
    elif not search or not fits(plan, search) or next_round_number(state) > plan["round_limit"]:
        action = ("independently_retest_selected_candidate_with_final" if reason is None
                  else "search_budget_exhausted_incomplete_session")
    elif diagnosis is None:
        action = "record_bottleneck_diagnosis"
    else:
        action = "edit_candidate_and_submit_round"
    return {**result, "next_action": action}


def status(root, *, records=None):
    from . import _state

    plan, state = _state._control(root) if records is None else records
    if blocked := _state._integrity_status(root, state):
        return blocked
    load(root, read_only=True, records=(plan, state))
    return _status(root, plan, state)


def inspect_session_status(root, *, records=None):
    from . import _state
    from ._runtime import session_runtime_identity

    plan, state = _state._control(root) if records is None else records
    result = status(root, records=(plan, state))
    if plan["runtime_identity"] != session_runtime_identity():
        result.pop("recovery_command", None)
        result.pop("retrieval_guidance", None)
        result.update(read_only=True, can_finalize=False, next_action="restore_frozen_runtime")
    return result


def summary(root, plan, state):
    from ._state import _knowledge_summary, _token_totals

    result = _status(root, plan, state)
    retained_final = state["final"]
    final = (retained_final if retained_final and not state.get("terminal_inconclusive")
             and retained_final["reference_epoch"] == state["reference_epoch"] else None)
    final_assessment = final["assessment"] if final else None
    speedup = final_assessment.get("speedup") if final_assessment else None
    if speedup is not None:
        if state["best"]["kind"] == "baseline":
            speedup = 1.0
        elif final_assessment["verdict"] != "PASS" or speedup <= 1.0:
            speedup = None
    curve = []
    usage = _token_totals([])
    for item in state["attempts"]:
        if item["kind"] != "round":
            continue
        observed = _token_totals([item])
        usage = observed if not curve else {
            field: value + usage[field] if value is not None and usage[field] is not None else None
            for field, value in observed.items()
        }
        curve.append({"round": item["round_number"], "reference_epoch": item["reference_epoch"],
                      "hypothesis": item["hypothesis"], "assessment": item["assessment"],
                      "best_score": item["best_after"]["score"], "cumulative_usage": usage})
    return {
        "schema_version": 3, "task": plan["task"], "condition": plan["condition"],
        "planned_rounds": plan["round_limit"], "selected_candidate": state["best"],
        "final_assessment": final_assessment,
        "current_final_attempt_id": final["attempt_id"] if final else None,
        "retained_final_attempt_id": retained_final["attempt_id"] if retained_final else None,
        "optimization_speedup": speedup,
        "selection": plan["selection"], "stop_reason": state.get("stop_reason"),
        "wall_elapsed_seconds": state.get("settled_at", time.time()) - state["started_at"],
        "usage": usage, "usage_scope": "caller_round_attempt_exports",
        "session_usage_export": final.get("observations") if final else None,
        "knowledge_deliveries": _knowledge_summary(
            state["contexts"], lambda ref: knowledge_capture.read_retained(root, ref)),
        "attempts": [static_round.public(item) for item in state["attempts"]],
        "curve": curve,
        **{key: result[key] for key in (
            "state", "comparison", "service_lifetime", "completed_rounds", "reference_epoch",
            "initial_reference", "comparison_parent", "reference_guard_state", "blocked_action",
            "reference_block_reason", "final_block_reason", "final_attempts",
            "accepted_attempt_ids", "next_action",
        )},
        **({"terminal_inconclusive": state["terminal_inconclusive"]}
           if state.get("terminal_inconclusive") else {}),
    }


def _inconclusive(reason, *, status="infrastructure_failure"):
    return {"status": status, "verdict": "INCONCLUSIVE", "reason": reason, "score": None,
            "quality_passed": None, "evidence_files": {}}


def _assessment(root, plan, pending, execution):
    directory = root / pending["path"]
    kind = pending["kind"]
    if execution is None:
        return _inconclusive("interrupted_execution_requires_full_retry", status="interrupted")
    guard_reason = pending.get("reference_block_reason")
    check = plan["comparison"]["reference_guard"].get("short_check")
    probe = None
    if not guard_reason and check is not None:
        recorded = execution.get("short_check")
        if recorded is not None:
            probe = inspect_short_reference_check(
                root, directory, check, recorded, anchor=pending.get("short_check_anchor"),
            )
        guard_reason = (probe["reason"] if probe is not None and probe == recorded
                        else REFERENCE_CHECK_UNAVAILABLE)
    if guard_reason:
        result = _inconclusive(guard_reason)
    elif kind in ("baseline", "refresh"):
        result = assess_project_baseline(directory, plan["evaluation_settings"], execution)
        if result["verdict"] == "PASS" and pending.get("parent_sha256") is not None:
            parent = assess_project_baseline(directory, plan["evaluation_settings"], execution,
                                             side="candidate", prefix="parent-")
            verdict = "PASS" if parent["verdict"] == "PASS" else "INCONCLUSIVE"
            result.update(verdict=verdict, reason=parent["reason"], parent_assessment=parent)
            result["evidence_files"].update(parent["evidence_files"])
    else:
        settings = plan["evaluation_settings"]
        result = assess_project_sequential(
            directory, settings, execution,
            parent_value=pending["parent"]["score"] if pending["parent"] else None,
            initial_value=pending["initial"]["score"],
            cumulative_regression_limit=settings["cumulative_regression_limit"],
            final_target=plan.get("performance_target") if kind == "final" else None,
        )
    if probe is not None:
        result["reference_guard"] = probe
        if probe["receipt_sha256"] is not None:
            result["evidence_files"]["execution/short-check/result.json"] = probe["receipt_sha256"]
    return result


def _reference_snapshot(reference):
    return ({key: item for key, item in reference.items()
             if key != "parent_reference_at_acceptance"} if reference else None)


def _choice(plan, record, *, parent=False):
    assessment = record["assessment"]
    return {"kind": "baseline" if record["kind"] in ("baseline", "refresh") and not parent
            else "candidate",
            "candidate_id": record["parent"]["candidate_id"] if parent else record["candidate_id"],
            "attempt_id": record["attempt_id"], "reference_epoch": record["reference_epoch"],
            "path": record["path"] + "/" + ("parent" if parent else plan["candidate_name"]),
            "observation": record["path"] + "/observation.json",
            "sha256": record["parent_sha256"] if parent else record["candidate_sha256"],
            "score": assessment["parent_assessment"]["score"] if parent else assessment["score"]}


def _guard_epoch(plan, record, rounds):
    if plan["comparison"]["reference_guard"].get("disabled"):
        return None
    probe = record["assessment"].get("reference_guard")
    return {"epoch": record["reference_epoch"], "established_at": record["settled_at"],
            "settled_rounds_in_epoch": rounds,
            "short_check_anchor": {key: probe[key] for key in (
                "value", "unit", "metric_key", "measured_at", "receipt_path", "receipt_sha256",
            )} if probe else None}


def _post_final_refresh_attempt(attempts):
    """Return the reference-blocked final a refresh may recover, else None.

    Only the first accepted refresh after the last round gets this exemption, so a spent
    round budget cannot cycle through further refreshes and final retries.
    """
    blocked = None
    for item in reversed(attempts):
        kind, assessment = item["kind"], item["assessment"]
        if kind == "round":
            break
        if kind == "refresh":
            if assessment["verdict"] == "PASS":
                return None
            continue
        if blocked is None:
            if (
                kind != "final"
                or assessment["verdict"] != "INCONCLUSIVE"
                or assessment["reason"] not in REFERENCE_BLOCK_REASONS
            ):
                return None
            blocked = item
    return blocked


def _verify_selection(plan, state):
    initial = parent = guard = final = None
    epoch, accepted, count = 0, [], 0
    rounds, requires_acceptance = [], False
    for index, attempt in enumerate(state["attempts"]):
        verdict = attempt["assessment"]["verdict"]
        if attempt["kind"] in ("baseline", "refresh") and verdict == "PASS":
            post_final = (
                attempt["kind"] == "refresh"
                and _post_final_refresh_attempt(state["attempts"][:index]) is not None
            )
            epoch, accepted, count = attempt["reference_epoch"], [], 0
            initial = _choice(plan, attempt)
            parent = (_choice(plan, attempt, parent=True)
                      if attempt.get("parent_sha256") else initial)
            guard = _guard_epoch(plan, attempt, 0)
            requires_acceptance = attempt["kind"] == "refresh" and not post_final
        elif attempt["kind"] == "round":
            if attempt["selected"]:
                parent = {**_choice(plan, attempt), "parent_reference_at_acceptance":
                          attempt["parent"]}
                requires_acceptance = False
            if verdict == "PASS":
                accepted.append(attempt["attempt_id"])
            number = attempt["round_number"]
            if len(rounds) < number:
                rounds.append({"number": number, "round_number": number, "attempt_ids": []})
            slot = rounds[number - 1]
            slot["attempt_ids"].append(attempt["attempt_id"])
            slot["terminal"] = verdict != "INCONCLUSIVE"
            count += slot["terminal"]
        elif attempt["kind"] == "final":
            final = attempt
    if guard is not None:
        guard["settled_rounds_in_epoch"] = count
    if any(state[key] != expected for key, expected in {
        "initial_reference": initial, "comparison_parent": parent, "best": parent,
        "reference_epoch": epoch, "reference_guard_state": guard,
        "rounds": rounds, "accepted_attempt_ids": accepted, "final": final,
        "requires_current_conditions_acceptance": requires_acceptance,
    }.items()):
        raise ValueError("Sequential selection differs from retained attempts")


def _establish_references(plan, state, record):
    initial = _choice(plan, record)
    parent = _choice(plan, record, parent=True) if record.get("parent_sha256") else initial
    post_final = (
        record["kind"] == "refresh"
        and _post_final_refresh_attempt(state["attempts"]) is not None
    )
    refresh = record["kind"] == "refresh" and not post_final
    state.update(initial_reference=initial, comparison_parent=parent, best=parent,
                 state="active", reference_epoch=record["reference_epoch"], accepted_attempt_ids=[],
                 requires_current_conditions_acceptance=refresh, reference_block_reason=None,
                 reference_guard_state=_guard_epoch(plan, record, 0))


def _publish(root, plan, state):
    if state["state"] in ("completed", "blocked"):
        state["settled_at"] = time.time()
    else:
        state.pop("settled_at", None)
    durable_write_json(root / "state.json", state)
    if state.get("integrity_error"):
        return status(root, records=(plan, state))
    atomic_write_json(root / "summary.json", summary(root, plan, state))
    return _status(root, plan, state)


def _repair_summary(root, plan, state):
    """Finish an interrupted publication without committing or settling again."""
    path = safe_path(root, "summary.json")
    try:
        saved = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        saved = None
    current = summary(root, plan, state)
    if isinstance(saved, dict):
        # A deadline can pass between reads of the same committed state.
        for key in ("wall_elapsed_seconds", "next_action", "final_block_reason"):
            if key in saved:
                saved[key] = current[key]
        if saved == current:
            return
    atomic_write_json(path, current)


def _settle(root, plan, state, execution, *, recovery=None, static_rejection=None):
    pending = state["pending"]
    directory = root / pending["path"]
    try:
        _, persisted = load(root)
        if persisted["pending"] != pending:
            raise ValueError("Pending submission changed during evaluation")
        _verify_snapshot(root, plan, pending, candidates.identity)
    except (OSError, ValueError, KeyError, TypeError) as error:
        state["integrity_error"] = str(error)
    try:
        if state.get("integrity_error"):
            assessment = _inconclusive("frozen_evidence_changed")
        elif static_rejection is not None:
            assessment = static_rejection
        else:
            assessment = _assessment(root, plan, pending, execution)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        assessment = _inconclusive("missing_or_invalid_result")
    assessment = _screening.finalize(
        pending, assessment, sequential=True,
        task_checks=(pending.get("pre_check") or {}).get("task_checks"),
    )
    verdict = assessment["verdict"]
    record = static_round.sanitize_record({
        **pending, "assessment": assessment, "execution": execution,
        "settled_at": time.time(),
        "execution_sha256": sha256(directory / "execution/execution.json")
        if execution is not None else None,
        "elapsed_seconds": execution.get("elapsed_seconds") if execution else None,
    })
    if recovery is not None:
        record["recovery"] = recovery
    state["state"] = "blocked" if verdict == "INCONCLUSIVE" else "active"
    reason = assessment["reason"]
    if reason in REFERENCE_BLOCK_REASONS:
        state["reference_block_reason"] = reason
    if pending["kind"] in ("baseline", "refresh"):
        if verdict == "PASS":
            _establish_references(plan, state, record)
    elif pending["kind"] == "round":
        score, before = assessment["score"], state["best"]["score"]
        minimize = plan["selection"]["direction"] == "minimize"
        selected = verdict == "PASS" and (score < before if minimize else score > before)
        if reason not in REFERENCE_BLOCK_REASONS:
            state["reference_block_reason"] = None
        if verdict != "INCONCLUSIVE":
            if guard_state := state["reference_guard_state"]:
                guard_state["settled_rounds_in_epoch"] += 1
        if selected:
            choice = {**_choice(plan, record), "parent_reference_at_acceptance": pending["parent"]}
            state.update(best=choice, comparison_parent=choice,
                         requires_current_conditions_acceptance=False)
        if verdict == "PASS":
            state["accepted_attempt_ids"].append(record["attempt_id"])
        record.update(selected=selected, best_after=state["best"], selection={
            "outcome": "adopted" if selected else "not_better_than_best" if verdict == "PASS"
            else "not_eligible",
            "metric": plan["selection"]["metric"], "score": score, "best_score_before": before,
        })
        number = record["round_number"]
        if len(state["rounds"]) < number:
            state["rounds"].append({"number": number, "round_number": number, "attempt_ids": []})
        slot = state["rounds"][number - 1]
        slot["attempt_ids"].append(record["attempt_id"])
        slot["terminal"] = verdict != "INCONCLUSIVE"
    else:
        if reason not in REFERENCE_BLOCK_REASONS:
            state["reference_block_reason"] = None
        if verdict != "INCONCLUSIVE":
            state["state"] = "completed"
        state["stop_reason"] = pending["stop_reason"]
    observation = directory / "observation.json"
    durable_write_json(observation, record)
    record["observation_sha256"] = sha256(observation)
    state["attempts"].append(record)
    if pending["kind"] == "final":
        state["final"] = record
    state["pending"] = None
    result = _publish(root, plan, state)
    if "search_profiling" in plan and pending["kind"] != "final":
        _search_profile.capture(root, plan, state)
        return _status(root, plan, state)
    return result


def _read_execution(root, pending):
    try:
        path = safe_path(root, pending["path"] + "/execution/execution.json")
        execution = json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(execution, dict) or execution.get("status") not in (
        "completed", "failed", "skipped",
    ):
        return None
    steps, checks = execution.get("steps"), execution.get("source_checks")
    if (not isinstance(steps, list) or not isinstance(checks, list) or len(steps) != len(checks)
            or any(not isinstance(step, dict) or not isinstance(step.get("id"), str)
                   or not step["id"].replace("-", "").isalnum() for step in steps)
            or ("short_check" in execution and not isinstance(execution["short_check"], dict))):
        return None
    if not steps:
        reason = execution.get("reference_block_reason")
        if not isinstance(reason, str) or reason not in REFERENCE_BLOCK_REASONS:
            return None
    return execution


def _receipt_bound(root, plan, pending, execution, launches):
    if execution is None:
        return True
    if "execution_receipt_version" not in pending and "execution_receipt" not in execution:
        return True
    mismatches = receipt_mismatches(root / pending["path"], plan, pending, execution, launches)
    if mismatches is None:
        launches.append({"path": None, "stage": "execution-receipt", "sha256": None,
                         "observation": "receipt_mismatch"})
        return False
    for entry in launches:
        if entry["path"] in mismatches and entry["observation"] in attempt_recovery._CLEAR:
            entry["observation"] = "receipt_mismatch"
    return not mismatches


def _recover(
    root, plan, state, *, manual=False, execution=None,
    cancel_static_check=None, from_runtime=False,
):
    from . import _state

    if static_round.enabled(plan):
        static_round.reap_abandoned(root)
    pending = state["pending"]
    gate = state.get("cleanup_unconfirmed")
    if cancel_static_check is not None and not static_round.has_check(pending):
        raise ValueError("No waiting static check to cancel")
    if manual and gate is None:
        raise ValueError("No interrupted cleanup is awaiting confirmation")
    if gate is not None and gate.get("stage") == "l1_probe":
        return _state._confirm_l1_cleanup(root, plan, state, pending, gate, manual=manual)
    if pending is None:
        static_round.repair_reports(root, plan, state)
        result = status(root, records=(plan, state))
        if result["summary"] and gate is None:
            _repair_summary(root, plan, state)
        return result
    if static_round.has_check(pending) and gate is None and execution is None and not from_runtime:
        return _status(root, plan, state)
    attempt = pending["path"]
    persisted = _read_execution(root, pending)
    if execution is not None and persisted != execution:
        state["integrity_error"] = "Execution receipt changed during evaluation"
    earlier = list(_state._recovery_snapshot(root, gate)["launches"]) if gate else []
    for retained in state.get("recovery_confirmations", ()):
        if retained["attempt"] == attempt:
            earlier.extend(attempt_recovery.retained(root, retained, attempt)["launches"])
    if persisted is not None:
        stages = [step["id"] for step in persisted.get("steps", ())]
        if persisted.get("short_check") is not None:
            stages.append("short-check")
        earlier.extend({"path": f"{attempt}/execution/launch-{stage}.json"} for stage in stages)
    launches = attempt_recovery.scan(root, attempt, receipt_present=persisted is not None,
                                     earlier=earlier)
    receipt_bound = _receipt_bound(root, plan, pending, persisted, launches)
    blocked = attempt_recovery.unconfirmed(root, state, attempt, launches)
    reference = None
    if gate is None and (blocked or persisted is None):
        reference = _state._record_recovery_snapshot(
            root, state, attempt, launches, blocked, receipt_present=persisted is not None,
        )
        if blocked:
            durable_write_json(root / "state.json", state)
            return _status(root, plan, state)
    elif gate is not None:
        if blocked and not manual:
            return _status(root, plan, state)
        if any(entry["observation"] == "unreadable_directory" for entry in blocked):
            raise ValueError("Cannot confirm cleanup until the launch directory is readable")
        attempt_recovery.confirm(root, state, gate, launches, blocked, manual=manual)
        reference = {"path": gate["path"], "sha256": gate["recovery_sha256"]}
        del state["cleanup_unconfirmed"]
        durable_write_json(root / "state.json", state)
    return _settle(root, plan, state, persisted if receipt_bound else None, recovery=reference)


def _require_reason(value, message):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(message)
    return value.strip()


def _retry_attempt(state, request, kind):
    if request.repair_protocol is not None or request.cleanup_receipt is not None:
        raise ValueError("One-shot attempts must use frozen scripts and recover cleanup locally")
    if request.retry_of is None:
        if request.repair_reason is not None:
            raise ValueError("Repair reasons require --retry-of")
        return None
    previous = state["attempts"][-1] if state["attempts"] else None
    if (previous is None or previous["attempt_id"] != request.retry_of
            or previous["kind"] != kind or previous["assessment"]["verdict"] != "INCONCLUSIVE"):
        raise ValueError("Retry must name the latest inconclusive attempt of the same operation")
    if kind in ("round", "final") and state["reference_block_reason"] in STALE_REFERENCES:
        raise ValueError("Stale references must be refreshed before another comparison")
    if request.repair_reason is not None:
        _require_reason(request.repair_reason, "Record a nonempty repair reason")
    return previous


def _round_submission(root, plan, state, request):
    from . import _state

    _require_reason(request.hypothesis, "Declare the round hypothesis before execution")
    for field in (request.strategy, request.selection_reason):
        if field is not None:
            _require_reason(field, "Round declarations cannot be empty")
    if request.alternative is not None and (
        not isinstance(request.alternative, list)
        or any(not isinstance(option, str) or not option.strip() for option in request.alternative)
    ):
        raise ValueError("Each round alternative must be a nonempty declaration")
    if request.knowledge_ref is not None:
        _state._validate_knowledge_refs(root, state["contexts"], request.knowledge_ref)
    if (request.mechanism_file is not None or request.continue_after_final is not None
            or request.continuation_reason is not None):
        raise ValueError("Paired mechanism evidence and post-final continuation are not supported")
    return {**_state._diagnosis_reference(plan, state), "hypothesis": request.hypothesis,
            "strategy": request.strategy, "alternatives": request.alternative,
            "selection_reason": request.selection_reason, "knowledge_refs": request.knowledge_ref}


def _attempt(root, plan, state, request, kind, *, deadline, previous):
    from ._state import _usage_record

    initial = _reference_snapshot(state["initial_reference"])
    parent = _reference_snapshot(state["comparison_parent"])
    epoch = state["reference_epoch"]
    source = safe_path(root, plan["baseline_path"])
    candidate_id, parent_source, extra = "baseline", None, {}
    number, includes, usage = None, None, None
    prefix = kind
    if kind == "round":
        if initial is None or parent is None:
            raise ValueError("Complete baseline before candidate comparison")
        number = previous["round_number"] if previous else next_round_number(state)
        if number > plan["round_limit"]:
            raise ValueError("Round budget consumed, run independent final evaluation")
        source, includes = request.candidate, plan["candidate_includes"]
        usage = request.usage_export
        candidate_id = f"candidate-{number:03d}"
        prefix = f"rounds/round-{number:02d}"
        extra = _round_submission(root, plan, state, request)
    elif kind == "baseline":
        if initial is not None:
            raise ValueError("Initial baseline is already measured")
        extra["hypothesis"] = "Initial baseline"
    elif kind == "refresh":
        if not request.drift or request.conditions or request.next_stage or request.stage_config:
            raise ValueError("One-shot projects only support --drift refresh")
        allocated = len(state["rounds"]) - bool(_open_round(state))
        post_final_refresh = _post_final_refresh_attempt(state["attempts"]) is not None
        if (
            initial is None
            or parent is None
            or (allocated >= plan["round_limit"] and not post_final_refresh)
        ):
            raise ValueError("Refresh needs references and a remaining round for acceptance")
        extra["hypothesis"] = _require_reason(request.reason, "Record why references are refreshed")
        epoch += 1
        prefix = f"references/epoch-{epoch}"
        if parent["sha256"] != plan["baseline_sha256"]:
            parent_source = safe_path(root, parent["path"])
    else:
        selected = state["best"]
        source = safe_path(root, selected["path"])
        candidate_id = selected["candidate_id"]
        parent = selected.get("parent_reference_at_acceptance")
        if parent is None and selected["kind"] == "candidate":
            # A post-final refresh re-measured the selected candidate as the parent, so gate
            # the final against the refreshed initial reference instead of skipping the gate.
            parent = initial
        usage = request.usage_export
        reason = (
            request.reason
            if request.reason is not None
            else (previous["stop_reason"] if previous else None)
        )
        if plan["round_mode"] == "up_to":
            reason = _require_reason(reason, "Record why search stopped before final evaluation")
        extra = {"hypothesis": "Independent final of the selected candidate",
                 "stop_reason": reason or "fixed_round_budget_completed"}
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Candidate does not match the frozen directory input format")
    fingerprint = candidates.identity(source, includes)
    if previous and fingerprint != previous["candidate_sha256"]:
        raise ValueError("Retry must retain the earlier candidate source")
    observations, raw = _usage_record(usage)
    ident = uuid.uuid4().hex
    relative = f"{prefix}/attempt-{ident}"
    directory = safe_path(root, relative)
    directory.mkdir(parents=True)
    if candidates.retain(source, directory / plan["candidate_name"], includes) != fingerprint:
        raise ValueError("Candidate changed while taking its snapshot")
    if raw is not None:
        (directory / "agent-usage.json").write_bytes(raw)
    if parent_source is not None:
        extra["parent_sha256"] = candidates.retain(parent_source, directory / "parent")
        if extra["parent_sha256"] != parent["sha256"]:
            raise ValueError("Selected parent changed while taking its snapshot")
    started = time.time()
    if started >= deadline:
        raise ValueError("Optimization deadline exhausted during snapshot preparation")
    pending = {"kind": kind, "attempt_id": ident, "reference_epoch": epoch, "path": relative,
               "execution_receipt_version": RECEIPT_VERSION,
               "candidate_id": candidate_id, "candidate_sha256": fingerprint,
               "round_number": number, "started_at": started, "initial": initial,
               "parent": parent, "observations": observations, "contexts": list(state["contexts"]),
               **extra}
    if previous:
        pending.update(retry_of=previous["attempt_id"], repair_reason=request.repair_reason)
    if kind in ("round", "final"):
        guard = plan["comparison"]["reference_guard"]
        guard_state = state["reference_guard_state"]
        guard_reason = evaluate_reference_guard_precheck(
            guard, guard_state, now=started, check_rounds=(kind == "round"),
        )
        if not guard_reason and guard.get("short_check") is not None:
            anchor = guard_state.get("short_check_anchor") if guard_state else None
            if anchor is None:
                guard_reason = REFERENCE_CHECK_UNAVAILABLE
            else:
                pending["short_check_anchor"] = anchor["value"]
        if guard_reason is not None:
            pending["reference_block_reason"] = guard_reason
    static_round.begin(root, plan, pending, deadline)
    state["pending"] = pending
    diagnosis_trace.save_state(root, state, durable_write_json)
    if static_round.has_check(pending):
        static_round.retain_record(root, pending)
        return _status(root, plan, state)
    if kind == "round" and not pending.get("reference_block_reason"):
        agent_trace.observe_evaluation_start(root, ident)
    try:
        execution = execute_project_single_side(root, directory, plan, deadline, pending)
    except (Exception, SystemExit) as error:
        atomic_write_json(directory / "coordinator-error.json", {
            "type": type(error).__name__, "error": str(error),
        })
        execution = None
    return _recover(root, plan, state, execution=execution, from_runtime=True)


def run_command(root, request, *, ranking_policy_for=None):
    from ..indexer import ranking as indexer_ranking
    from . import _state
    from ._runtime import session_runtime_identity

    action = request.action
    plan, state = _state._control(root)
    if action == "status":
        result = inspect_session_status(root, records=(plan, state))
        if not result.get("read_only"):
            indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for, read_only=True)
            from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

            resolve_frozen_analysis_policy(plan, service_mode=False)
        return result
    if plan["runtime_identity"] != session_runtime_identity():
        raise ValueError("Optimization runtime changed, use its frozen runtime to resume")
    with _state._locked(root):
        plan, state = _state._control(root)
        indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

        resolve_frozen_analysis_policy(plan, service_mode=False)
        if action == "recover":
            if request.cleanup_receipt is not None:
                raise ValueError("One-shot cleanup uses --confirm-domain-empty")
            return _recover(
                root, plan, state, manual=request.confirm_domain_empty,
                cancel_static_check=getattr(request, "cancel_static_check", None),
            )
        load(root, records=(plan, state))
        if state["pending"] or state.get("cleanup_unconfirmed"):
            raise ValueError("Recover pending execution and confirm cleanup before continuing")
        if action == "final" and request.end_search and state.get("terminal_inconclusive"):
            return _status(root, plan, state)
        if state["state"] == "completed":
            raise ValueError("Campaign already completed")
        if action == "resume":
            if request.cleanup_receipt is not None:
                raise ValueError("One-shot cleanup uses --confirm-domain-empty")
            if state["reference_block_reason"] in STALE_REFERENCES:
                raise ValueError("Cannot resume past stale or drifted references; run "
                                 "refresh-references --drift or final --end-search")
            if state["reference_block_reason"] == REFERENCE_CHECK_UNAVAILABLE:
                raise ValueError("Explicitly retry the missing reference check or refresh")
            _require_reason(request.reason, "Record investigation before resume")
            last = state["attempts"][-1] if state["attempts"] else None
            if state["state"] != "blocked" or not last or last["kind"] not in ("round", "final"):
                raise ValueError("Cannot resume without verified cleanup and usable references")
            state.update(state="active")
            state.setdefault("recovery_events", []).append({
                "kind": "resume", "attempt_id": last["attempt_id"], "reason": request.reason,
            })
            return _publish(root, plan, state)
        if action == "final" and request.end_search:
            if any(
                getattr(request, name, None) is not None
                for name in ("retry_of", "repair_protocol", "repair_reason", "cleanup_receipt")
            ):
                raise ValueError("Cannot combine --end-search with retry options")
            _require_reason(request.reason, "Ending search requires a reason")
            now = time.time()
            reason = _final_reason(plan, state, now) or "search_ended"
            state.setdefault("recovery_events", []).append({
                "kind": "end_search", "reason": request.reason, "final_block_reason": reason,
                "recorded_at": now, "reference_epoch": state["reference_epoch"],
            })
            state.update(state="completed", terminal_inconclusive=reason,
                         stop_reason=request.reason)
            return _publish(root, plan, state)
        kind = {"baseline": "baseline", "round": "round", "refresh-references": "refresh",
                "final": "final"}.get(action)
        if kind is None:
            raise ValueError("Unsupported one-shot project operation")
        if kind == "final":
            previous = _retry_attempt(state, request, kind)
            if previous is not None:
                if state["reference_block_reason"] != REFERENCE_CHECK_UNAVAILABLE:
                    raise ValueError(
                        "Final --retry-of applies only after reference_check_unavailable"
                    )
                if reason := _final_reason(plan, state, time.time(), retrying_probe=True):
                    raise ValueError(f"Cannot finalize campaign ({reason})")
            elif reason := _final_reason(plan, state, time.time()):
                raise ValueError(f"Cannot finalize campaign ({reason})")
        else:
            previous = _retry_attempt(state, request, kind)
            refresh_stale = False
            if kind == "refresh" and state["state"] == "blocked" and previous is None:
                last = state["attempts"][-1]
                if last["kind"] == "refresh":
                    raise ValueError("Retry the failed reference refresh with --retry-of")
                refresh_stale = state["reference_block_reason"] in REFERENCE_BLOCK_REASONS
            if state["state"] == "blocked" and previous is None and not refresh_stale:
                raise ValueError("Investigate and explicitly retry or resume before continuing")
        deadline = state["deadline"] - (0 if kind == "final" else plan["final_reserve_seconds"])
        if time.time() >= deadline:
            raise ValueError("Optimization deadline exhausted")
        from ..evaluator.project_runtime import admit

        parent = state.get("comparison_parent")
        sides = 2 if (kind == "refresh" and parent
                      and parent["sha256"] != plan["baseline_sha256"]) else 1
        admit(plan, deadline - time.time(), sides=sides)
        return _attempt(root, plan, state, request, kind, deadline=deadline, previous=previous)
