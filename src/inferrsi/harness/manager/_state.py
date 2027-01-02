"""Shared, Agent-driven optimization lifecycle for project and packaged tasks."""

import hashlib
import json
import math
import os
import shutil
import time
import uuid
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

from inferrsi import __version__

from .. import analyzer, evaluator
from ..analyzer.diagnosis_trace import read_step_results
from ..evaluator import _l1_gate as l1_gate
from ..evaluator import _l1_timing as timing
from ..evaluator import _screening, reference_guard
from ..evaluator.service_evidence import service_final_source, service_round_choice
from ..executor import TaskProtocolError, _service_snapshot_git, candidates
from ..executor._ordinary import validate_frozen_files
from ..indexer import find as indexer_find
from ..indexer import ranking as indexer_ranking
from ..indexer import read as indexer_read
from ..indexer import refs as indexer_refs
from ..profiler import search as profiling
from ..records import agent_trace, decision_capture, knowledge_capture, service_io
from ..records.artifact_primitives import digest, file_lock, sha256
from ..records.atomic_json import atomic_write_json, durable_write_json
from ..records.box_transactions import AttemptTransactions
from ..records.evidence import bounded_record_bytes
from ..records.usage import normalize_usage, usage_totals
from . import _async_round as async_round
from . import _attempt_recovery as attempt_recovery
from . import _diagnosis_trace as diagnosis_trace
from . import _direction_policy as direction_policy
from . import _l1_manifest, _round_worker, _search_profile, _service_controller
from . import _l1_round as l1_round
from . import _l1_worker as l1_worker
from . import _service_stages as stages
from . import _static_round as static_round
from ._retrieval_guidance import SettledRound, build_retrieval_guidance

_PRECHECK_INTEGRITY_ERRORS = {
    "input_changed": "Retained pre-check inputs changed",
    "version_changed": "Static check worker does not match the frozen rule version",
}


@contextmanager
def _locked(root):
    with file_lock(root / ".session.lock"):
        diagnosis_trace.recover(root)
        yield


@contextmanager
def _reacquire_session(root, deadline):
    """Finish an admitted submission even when another command briefly owns the lock."""
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_locked(root))
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(.05, remaining))
        yield


def _baseline_candidate(plan):
    return {"path": plan["baseline_path"], "sha256": plan["baseline_sha256"],
            "score": plan["selection"]["initial_score"], "kind": "baseline"}


def initialize(root: Path, plan: dict) -> dict:
    plan["diagnosis_required"] = True
    if plan.get(static_round.LEVEL_KEY) == "multistage":
        config = plan[static_round.CONFIG]
        static_round.freeze_precision(root, plan)
        config["s2"] = "device" if "l1_manifest_id" in config else "task"
        if plan.get("task_source") == "project" and not service_io.is_service_record(plan):
            plan["evaluation_settings"]["multistage"] = True
        if service_io.is_service_record(plan):
            settings = plan["evaluation_settings"]
            plan["mindie_history_by_epoch"] = True
            if settings.get("mindie_screening"):
                plan["mindie_source_comparison"] = True
            if (settings.get("verify_cold_operator") is True
                    and settings["protocol_id"] == "ascend-hotspot-cold-v2"):
                config["s2"] = "cold_operator"
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.initialize(root, plan)
    if service_io.is_service_record(plan):
        if (plan.get("schema_version") != service_io.ATTEMPT_PLAN_SCHEMA
                or not service_io.is_attempt_execution(plan) or "evaluation_mode" in plan):
            raise ValueError("Incompatible frozen service execution policy")
        return _service_initialize(root, plan)
    if type(plan["round_limit"]) is not int or plan["round_limit"] < 1:
        raise ValueError("rounds must be a positive integer")
    if (type(plan["max_seconds"]) not in (int, float)
            or not math.isfinite(plan["max_seconds"]) or plan["max_seconds"] <= 0):
        raise ValueError("max-minutes must be finite and positive")
    if (root / "state.json").exists():
        raise ValueError("Session already initialized")
    if plan["round_mode"] not in ("exact", "up_to"):
        raise ValueError("Unknown round policy")
    if plan["selection"]["direction"] not in ("minimize", "maximize"):
        raise ValueError("Unknown selection direction")
    reserve = plan["final_reserve_seconds"]
    if type(reserve) not in (int, float) or not 0 < reserve < plan["max_seconds"]:
        raise ValueError("Final reserve must fit within the total time budget")
    policy = direction_policy.frozen(plan)
    started = time.time()
    plan["baseline_sha256"] = candidates.identity(root / plan["baseline_path"])
    atomic_write_json(root / "plan.json", plan)
    state = {
        "schema_version": 1, "plan_digest": digest(plan), "started_at": started,
        "deadline": started + plan["max_seconds"], "state": "active", "rounds": [],
        "contexts": [], "pending": None, "final": None,
        "best": _baseline_candidate(plan),
    }
    if policy is not None:
        state[direction_policy.STATE_KEY] = direction_policy.initial(
            policy, state, direction_policy.ARMED)
    atomic_write_json(root / "campaign.json", {
        "campaign_id": root.name, "managed_optimization": True,
        "plan_digest": digest(plan), "task": plan["task"],
    })
    atomic_write_json(root / "state.json", state)
    return status(root)


def _control(root):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    manifest_header = json.loads((root / "campaign.json").read_text(encoding="utf-8"))
    if service_io.is_service_record(plan) or service_io.is_service_record(manifest_header):
        manifest = service_io.read(root / "campaign.json")
        if plan.get("schema_version") == service_io.ATTEMPT_PLAN_SCHEMA:
            service_io.require_frozen_ranking_configuration(plan, manifest)
        elif "ranking_policy" in manifest or "ranking_policy" in plan:
            indexer_ranking.require_ranking_policy(
                manifest.get("ranking_policy"), plan.get("ranking_policy")
            )
        if (
            not service_io.service_record_versions_match(plan, state, manifest)
            or (
                manifest.get("protocol_id") != plan["evaluation_settings"]["protocol_id"]
                or (not state.get("stage_index") and
                    state.get("protocol_id") != manifest["protocol_id"])
                or manifest.get("profiler") != plan.get("profiler")
                or plan.get("profiler") != plan["evaluation_settings"].get("profiler")
                or manifest.get("diagnosis_required", False)
                != plan.get("diagnosis_required", False)
                or manifest.get("allow_final_continuation") != plan.get("allow_final_continuation")
                or manifest.get(static_round.CONFIG) != plan.get(static_round.CONFIG)
                or manifest.get(static_round.LEVEL_KEY) != plan.get(static_round.LEVEL_KEY)
            )
        ):
            raise ValueError("Incompatible service campaign records")
        if manifest.get("ranking_policy_source") != plan.get("ranking_policy_source"):
            raise ValueError("Frozen ranking policy source differs between campaign records")
        if any(
            key in manifest or key in plan
            for key in ("analysis_policy", "analysis_policy_source")
        ):
            if (
                manifest.get("analysis_policy") != plan.get("analysis_policy")
                or manifest.get("analysis_policy_source") != plan.get("analysis_policy_source")
            ):
                raise ValueError("Frozen analysis policy differs between campaign records")
            from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

            resolve_frozen_analysis_policy(plan, service_mode=True)
        service_io.require_frozen_execution_policy(plan, manifest)
        service_io.no_fingerprints(plan)
        service_io.no_fingerprints(state)
        return plan, state
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.control(root, plan, state, manifest_header)
    if plan.get("schema_version") not in (1, 2) or state.get("schema_version") != 1:
        raise ValueError("Unsupported optimization session schema")
    if digest(plan) != state["plan_digest"]:
        raise ValueError("Frozen optimization plan changed")
    if manifest_header.get("plan_digest") != state["plan_digest"]:
        raise ValueError("Campaign and optimization plan disagree")
    return plan, state


class _FrozenInputError(ValueError):
    pass


def _validate_frozen(root, plan, identity):
    try:
        validate_frozen_files(root / "frozen", plan["frozen_files"])
        if identity(root / plan["baseline_path"]) != plan["baseline_sha256"]:
            raise ValueError("Frozen baseline changed")
    except (OSError, ValueError) as error:
        raise _FrozenInputError(str(error)) from error


def _load(root, *, read_only=False):
    plan, state = _control(root)
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.load(root, read_only=read_only, records=(plan, state))
    if "search_profiling" in plan:
        _search_profile.check(root, plan, state, read_only=read_only)
    if service_io.is_service_record(plan):
        return _service_load(root, plan, state, read_only=read_only)
    # The selected path also appears as the baseline or a retained round. Verify
    # its bytes once per load, while comparing every stored digest independently.
    identity = cache(candidates.identity)
    _validate_frozen(root, plan, identity)
    if direction_policy.POLICY_KEY in plan:
        rounds = state["rounds"]
        incumbent = rounds[-1].get("best_after") if rounds else _baseline_candidate(plan)
        if not incumbent or digest(state.get("best")) != digest(incumbent):
            raise ValueError("Direction incumbent differs from the retained result")
    if identity(root / state["best"]["path"]) != state["best"]["sha256"]:
        raise ValueError("Selected candidate changed")
    diagnoses = _diagnosis_index(state)
    contexts = {}
    for context in state["contexts"]:
        retained = knowledge_capture.read_retained(root, context)
        if context.get("kind") not in ("external_search", "external_read"):
            _check_context_diagnosis(plan, diagnoses, context, retained)
            indexer_ranking.check_context_ranking(plan, retained)
        contexts[context["path"]] = context
    finals = list(state.get("final_attempts", ()))
    if state["final"] is not None and state["final"] not in finals:
        finals.append(state["final"])
    for record in [*state["rounds"], *state.get("unrun_attempts", ()), *finals]:
        directory = root / record["path"]
        raw = (directory / "observation.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["observation_sha256"]:
            raise ValueError("Retained assessment record changed")
        observation = json.loads(raw)
        if any(observation.get(key) != record.get(key)
               for key in ("candidate_id", "hypothesis", "strategy", "alternatives",
                           "selection_reason", "static_check", "pre_check",
                           "continuation", "selected_at_final", direction_policy.STATE_KEY)):
            raise ValueError("Round submission differs from the retained observation")
        if direction_policy.POLICY_KEY in plan and any(
                observation.get(key) != record.get(key)
                for key in ("assessment", "selection", "best_after")):
            raise ValueError("Direction feedback differs from the retained observation")
        if any(observation.get(key) != record.get(key)
               for key in ("knowledge_refs", "knowledge_selection", "contexts")):
            raise ValueError("Round knowledge attribution differs from the retained observation")
        if observation.get("knowledge_refs"):
            submitted = {ref["path"]: ref for ref in observation["contexts"]}
            for ref in observation["knowledge_refs"]:
                path = ref.partition("#")[0]
                if path not in submitted or submitted[path] != contexts.get(path):
                    raise ValueError("Cited knowledge context differs from the submitted snapshot")
        if record["kind"] == "round" and (
            plan.get("diagnosis_required") or diagnoses or record.get("diagnosis_id")
        ):
            if observation.get("diagnosis_id") != record.get("diagnosis_id"):
                raise ValueError("Round diagnosis differs from the retained observation")
            _check_activity_diagnosis(plan, diagnoses, observation)
        if identity(directory / plan["candidate_name"]) != record["candidate_sha256"]:
            raise ValueError("Retained round candidate changed")
        if record["assessment"]["status"] == "interrupted":
            if (record["execution"] is not None or observation.get("execution") is not None
                    or observation.get("recovery") != record.get("recovery")):
                raise ValueError("Interrupted attempt differs from its retained observation")
            attempt_recovery.retained(root, record["recovery"], record["path"])
        elif (
            (record.get("static_check") or record.get("pre_check"))
            and record["execution"] is None
        ):
            if observation.get("execution") is not None or record["execution_sha256"] is not None:
                raise ValueError("Static-only attempt has unexpected execution evidence")
        elif sha256(directory / "execution/execution.json") != record["execution_sha256"]:
            raise ValueError("Retained execution record changed")
        source = record["observations"]["usage_source"]
        if source and sha256(directory / "agent-usage.json") != source["sha256"]:
            raise ValueError("Retained usage export changed")
        for name, expected in record["assessment"].get("evidence_files", {}).items():
            if sha256(directory / name) != expected:
                raise ValueError("Retained task evidence changed")
    if gate := state.get("cleanup_unconfirmed"):
        _recovery_snapshot(root, gate)
    for reference in state.get("recovery_confirmations", ()):
        attempt_recovery.retained(root, reference, reference["attempt"])
    if (direction_policy.STATE_KEY in state or direction_policy.POLICY_KEY in plan):
        direction_policy.verify(state, plan)
    return plan, state


def status(root: Path) -> dict:
    plan, control = _control(root)
    if blocked := _integrity_status(root, control):
        return blocked
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.status(root, records=(plan, control))
    if service_io.is_service_record(plan):
        plan, control = _service_load(root, plan, control, read_only=True)
        return _service_status(root, plan, control)
    try:
        plan, state = _load(root)
    except _FrozenInputError:
        if control["pending"] is None:
            raise
        with _locked(root):
            plan, control = _control(root)
            try:
                _validate_frozen(root, plan, candidates.identity)
            except _FrozenInputError as error:
                if control["pending"] is not None:
                    return _reject_frozen_attempt(root, plan, control, error)
                if not control.get("integrity_error"):
                    raise
        return status(root)
    return _ordinary_status(root, plan, state)


def inspect_session_status(root: Path) -> dict:
    """Read retained status and distinguish a live search from unverified retirement."""
    from ._runtime import session_runtime_identity
    from ._service_search import cleanup_status

    plan, control = _control(root)
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.inspect_session_status(root, records=(plan, control))
    recovery = "restore_frozen_runtime"
    if blocked := _integrity_status(root, control):
        return blocked
    if service_io.is_service_record(plan):
        plan, state = _service_load(root, plan, control, read_only=True)
        result = _service_status_with_rounds(root, plan, state)
        if cleanup := cleanup_status(root, result):
            return cleanup
        if result["final_block_reason"] not in _SERVICE_RUNTIME_ERRORS:
            return result
        result["can_continue"] = False
        if result["final_block_reason"] == "runtime_version_mismatch":
            recovery = "use_recorded_runtime_version"
    else:
        plan, state = _load(root, read_only=True)
        result = _ordinary_status(root, plan, state)
        if plan["runtime_identity"] == session_runtime_identity():
            return result
    result.pop("recovery_command", None)
    result.pop("retrieval_guidance", None)
    return {**result, "read_only": True, "can_finalize": False, "next_action": recovery}


def _ordinary_settled_rounds(state):
    settled = []
    for index, record in enumerate(state["rounds"], 1):
        execution = record.get("execution")
        assessment = record.get("assessment") or {}
        selection = record.get("selection") or {}
        search_only = (
            (isinstance(execution, dict) and execution.get("qualification") == "search_only")
            or record.get("kind") == "search"
        )
        promoted = selection.get("outcome") == "adopted" or bool(record.get("selected"))
        # Ordinary assessments omit performance dicts and enforce score > 0 on completion.
        comparable = (
            not search_only
            and isinstance(execution, dict)
            and execution.get("status") == "completed"
            and assessment.get("status") == "completed"
            and assessment.get("quality_passed") is not False
            and service_io.positive_number(assessment.get("score"))
        )
        settled.append(
            SettledRound(
                round_number=record.get("round_number") or index,
                diagnosis_id=record.get("diagnosis_id"),
                reference_epoch=record.get("reference_epoch"),
                comparable=comparable,
                promoted=promoted,
                search_only=search_only,
            )
        )
    return settled


def _integrity_status(root, control):
    if not control.get("integrity_error"):
        return None
    gate = control.get("cleanup_unconfirmed")
    pending = control["pending"]
    action = static_round.recovery_action(pending) if pending else "blocked"
    return {"session": str(root), "state": "blocked", "next_action": action,
            "can_finalize": False, "pending": static_round.public(pending),
            "integrity_error": control["integrity_error"], "summary": None,
            **({"cleanup_unconfirmed": gate} if gate is not None else {})}


def _ordinary_status(root, plan, state):
    next_action = (
        "record_bottleneck_diagnosis" if plan.get("diagnosis_required") and not _diagnosis(state)
        else "edit_candidate_and_submit_round"
    )
    final_eligible = bool(state["rounds"]) and (
        plan["round_mode"] == "up_to" or len(state["rounds"]) == plan["round_limit"]
    )
    if len(state["rounds"]) == plan["round_limit"] or (
        final_eligible and any(record["assessment"]["status"] == "interrupted"
                               for record in state.get("final_attempts", ()))
    ):
        next_action = "independently_retest_selected_candidate_with_final"
    now = time.time()
    remaining = state["deadline"] - now
    search_remaining = state["deadline"] - plan["final_reserve_seconds"] - now
    if search_remaining <= 0 and state["state"] == "active":
        next_action = ("independently_retest_selected_candidate_with_final"
                       if final_eligible
                       else "search_budget_exhausted_incomplete_session")
    if remaining <= 0 and state["state"] == "active":
        next_action = "deadline_exhausted_incomplete_session"
    policy, direction = _direction(plan, state)
    if (direction is not None and direction["phase"] == direction_policy.EXHAUSTED
            and final_eligible and remaining > 0):
        # The attempt cap ends the search early; an expired deadline still wins.
        next_action = "independently_retest_selected_candidate_with_final"
    progress = {}
    if state["pending"] is not None:
        pending = state["pending"]
        next_action = static_round.recovery_action(pending)
        if pending.get("async_round"):
            progress["progress"] = async_round.read_progress(
                root, pending["path"], pending["attempt_id"],
            )
            if async_round.worker_state(root, pending) == "running":
                next_action = "wait_for_pending_round"
    if state["state"] in ("completed", "blocked"):
        next_action = state["state"]
    gate = state.get("cleanup_unconfirmed")
    if gate is not None:
        next_action = "confirm_interrupted_process_cleanup"
    project_continuation = {}
    if plan.get("task_source") == "project":
        block = _ordinary_continuation_block_reason(root, plan, state, search_remaining)
        project_continuation = {"can_continue": block is None, "continuation_block_reason": block}
        if block is None:
            next_action = "continue_search_after_failed_final"
    history = _ordinary_final_history(state) if plan.get("allow_final_continuation") else (
        {"final_attempts": state["final_attempts"]} if state.get("final_attempts") else {}
    )
    diagnosis = _diagnosis(state)
    guidance = build_retrieval_guidance(
        _ordinary_settled_rounds(state),
        knowledge_allowed=plan.get("knowledge_allowed") is not False,
        state=state["state"],
        pending=state["pending"],
        blocked=gate is not None or remaining <= 0,
        diagnosis_required=bool(plan.get("diagnosis_required")),
        active_diagnosis_id=diagnosis["id"] if diagnosis else None,
        reference_epoch=state.get("reference_epoch"),
        has_external_knowledge="external_knowledge" in plan,
    )
    return {
        "session": str(root), "state": state["state"], "next_action": next_action,
        **service_io.execution_plan_view(plan),
        "completed_rounds": len(state["rounds"]), "round_limit": plan["round_limit"],
        "remaining_seconds": max(0, remaining),
        "remaining_search_seconds": max(0, search_remaining),
        "round_mode": plan["round_mode"],
        **({"round_execution": plan["round_execution"]} if "round_execution" in plan else {}),
        **progress,
        "can_finalize": (state["state"] == "active" and state["pending"] is None
                         and remaining > 0 and final_eligible),
        "task_instructions": str(root / "frozen/TASK.md"),
        "working_candidate": str(root / plan["working_candidate"]),
        "best": state["best"], "pending": static_round.public(state["pending"]),
        **({"cleanup_unconfirmed": gate, "recovery_command": "recover --confirm-domain-empty"}
           if gate is not None else {}),
        **project_continuation, **history,
        **({"external_knowledge": plan["external_knowledge"]} if "external_knowledge" in plan
           else {}),
        **({direction_policy.STATE_KEY: direction_policy.view(
            direction, policy, state, plan["selection"]["direction"])}
           if direction is not None else {}),
        **profiling.feedback(state),
        "latest_observation": static_round.latest(state, "rounds"),
        "diagnosis": diagnosis,
        **({"retrieval_guidance": guidance} if guidance is not None else {}),
        "summary": str(root / "summary.json") if state["final"] is not None else None,
    }


def _direction(plan, state):
    """The policy and statistics already verified at initialization or load."""
    return plan.get(direction_policy.POLICY_KEY), state.get(direction_policy.STATE_KEY)


def _advance_direction(plan, state):
    """Re-evaluate the direction policy after the session state changed in memory."""
    policy, direction = _direction(plan, state)
    if direction is not None:
        diagnosis = _diagnosis(state)
        direction_policy.advance(direction, policy, state, plan,
                                 diagnosis["id"] if diagnosis else None)


def _admit_direction(plan, state, mechanism_id, receipt_id):
    """Bind one submission to the outstanding decision before anything is retained or run."""
    policy, direction = _direction(plan, state)
    declared = mechanism_id is not None or receipt_id is not None
    if policy is None:
        if declared:
            raise ValueError("Direction declarations require a session with a direction policy")
        return None
    if direction["phase"] != direction_policy.ACTIVE:
        if direction["phase"] == direction_policy.EXHAUSTED:
            raise ValueError(f"Direction policy stopped: {direction['stop']['reason']}; run "
                             "session final")
        if declared:
            raise ValueError("The direction policy is not active for this round")
        return None
    if any(not isinstance(value, str) or not value.strip() for value in (mechanism_id, receipt_id)):
        raise ValueError("Declare the selected mechanism with --mechanism-id and cite the "
                         "current decision with --direction-receipt")
    receipt = _check_direction(direction, mechanism_id, receipt_id)
    direction["attempts"] += 1
    direction["receipt"] = None  # One decision admits one attempt.
    return {"receipt": receipt_id, "epoch": direction["epoch"], "kind": receipt["kind"],
            "mechanism_id": mechanism_id, "available": list(receipt["available"]),
            "excluded": list(receipt["excluded"])}


def _check_direction(direction, mechanism_id, receipt_id):
    """Match the caller's declaration to the decision verified by _load under the lock."""
    receipt = direction["receipt"]
    if receipt is None or receipt["id"] != receipt_id:
        raise ValueError("Stale direction receipt; read session status for the current decision")
    if mechanism_id != receipt["mechanism_id"]:
        raise ValueError(f"Declared mechanism {mechanism_id} is not the direction of receipt "
                         f"{receipt_id}")
    return receipt


def exclude_mechanism(root: Path, mechanism_id: str, receipt_id: str, reason: str) -> dict:
    """Record a verified infeasible direction; the policy reselects within the same budgets."""
    with _locked(root):
        plan, state = _load(root)
        policy, direction = _direction(plan, state)
        if policy is None:
            raise ValueError("Mechanism exclusions require a session with a direction policy")
        _active(state, reserve=plan["final_reserve_seconds"])
        if direction["receipt"] is None:
            raise ValueError("No outstanding direction decision; read session status")
        _check_direction(direction, mechanism_id, receipt_id)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Record the evidence that makes the direction infeasible")
        direction_policy.exclude(direction, mechanism_id, reason, time.time())
        # The replacement decision is issued in the same state write; no attempt is spent.
        _advance_direction(plan, state)
        atomic_write_json(root / "state.json", state)
        atomic_write_json(root / "summary.json", _summary(root, plan, state))
        return status(root)


def _active(state, *, reserve=0):
    if state["state"] != "active" or state["pending"] is not None:
        raise ValueError("Session is complete, blocked or has an unresolved attempt")
    if time.time() >= state["deadline"] - reserve:
        raise ValueError("Optimization deadline exhausted, final evaluation is incomplete")


def _ordinary_continuation_block_reason(root, plan, state, search_remaining):
    if (plan.get("task_source") != "project" or plan.get("allow_final_continuation") is not True
            or plan["round_mode"] != "up_to"):
        return "continuation_not_enabled"
    if state["pending"] is not None or state.get("cleanup_unconfirmed") is not None:
        return "unresolved_attempt_or_pause"
    if any(record.get("continuation")
           for records in (state["rounds"], state.get("unrun_attempts", ()))
           for record in records):
        return "continuation_already_used"
    final = state["final"]
    if (state["state"] != "completed" or final is None or final["kind"] != "final"
            or final["assessment"]["status"] != "completed"
            or final["assessment"]["verdict"] != "FAIL"):
        return "completed_failed_final_required"
    if len(state["rounds"]) >= plan["round_limit"]:
        return "round_budget_exhausted"
    if search_remaining <= 0:
        return "search_time_exhausted"
    observation = root / final["path"] / "observation.json"
    if json.loads(observation.read_bytes()) != {
        key: value for key, value in final.items() if key != "observation_sha256"
    }:
        return "failed_final_observation_mismatch"
    execution = final["execution"]
    steps = {f"launch-{step['id']}": step for step in execution["steps"]}
    launches = attempt_recovery.scan(root, final["path"], receipt_present=True)
    if (not steps or {launch["stage"] for launch in launches} != steps.keys()
            or any(launch["observation"] != "recorded_empty"
                   or launch["record"]["pid"] != steps[launch["stage"]].get("pid")
                   or launch["record"].get("argv_sha256") != digest(steps[launch["stage"]]["argv"])
                   for launch in launches)):
        return "failed_final_cleanup_unverified"
    return None


def _ordinary_final_history(state):
    final = state["final"]
    current = (Path(final["path"]).name
               if final and final["assessment"]["verdict"] in ("PASS", "FAIL") else None)
    return {
        "current_final_attempt_id": current,
        "final_attempts": [
            {"attempt_id": Path(record["path"]).name, "candidate_id": record["candidate_id"],
             "candidate_sha256": record["candidate_sha256"],
             "verdict": record["assessment"]["verdict"], "reason": record["assessment"]["reason"],
             "observation": record["path"] + "/observation.json"}
            for record in state.get("final_attempts", ())
        ],
    }


def _diagnosis(state):
    records = state.get("diagnoses", [])
    if records and records[-1]["reference_epoch"] == state.get("reference_epoch"):
        return records[-1]
    return None


def _diagnosis_index(state):
    index = {}
    records = state.get("diagnoses", [])
    if not isinstance(records, list):
        raise ValueError("Invalid retained bottleneck diagnoses")
    for record in records:
        if (
            not isinstance(record, dict)
            or any(not isinstance(record.get(key), str) or not record[key].strip()
                   for key in ("id", "bottleneck", "measurement_summary"))
            or record["id"] in index
            or "reference_epoch" not in record
            or type(record.get("recorded_at")) not in (int, float)
            or not 0 <= record["recorded_at"] < math.inf
        ):
            raise ValueError("Incomplete or duplicate retained bottleneck diagnosis")
        index[record["id"]] = record
    return index


def _check_activity_diagnosis(plan, diagnoses, activity):
    reference = activity.get("diagnosis_id")
    if reference is None and not plan.get("diagnosis_required"):
        return
    if not isinstance(reference, str) or reference not in diagnoses:
        raise ValueError("Campaign activity lacks a retained bottleneck diagnosis")
    diagnosis = diagnoses[reference]
    if (
        type(activity.get("started_at")) not in (int, float)
        or not 0 <= activity["started_at"] < math.inf
        or diagnosis["recorded_at"] > activity["started_at"]
        or diagnosis["reference_epoch"] != activity.get("reference_epoch")
    ):
        raise ValueError("Diagnosis must precede the activity under the same conditions")


def _check_context_diagnosis(plan, diagnoses, reference, capture):
    if not isinstance(capture, dict):
        raise ValueError("Invalid retained knowledge capture")
    binding = capture.get("diagnosis_binding")
    if binding is None and not plan.get("diagnosis_required") and not reference.get("diagnosis_id"):
        return
    if (
        not isinstance(binding, dict)
        or not isinstance(binding.get("diagnosis_id"), str)
        or binding["diagnosis_id"] != reference.get("diagnosis_id")
        or "reference_epoch" not in binding
    ):
        raise ValueError("Knowledge diagnosis differs from the retained capture")
    _check_activity_diagnosis(plan, diagnoses, binding)


def _diagnosis_reference(plan, state):
    diagnosis = _diagnosis(state)
    if diagnosis:
        return {"diagnosis_id": diagnosis["id"]}
    if plan.get("diagnosis_required"):
        raise ValueError("Record measured bottleneck evidence with diagnose first")
    return {}


def _retain_diagnosis(root, plan, state, bottleneck, evidence, step_results):
    if plan.get("schema_version") == 4 and state["initial_reference"] is None:
        raise ValueError("Complete the initial baseline before diagnosing the project")
    deadline = (_service_deadline(state) if service_io.is_service_record(plan)
                else state["deadline"])
    _active(
        {**state, "deadline": deadline,
         "state": "active" if state["state"] == "needs_baseline" else state["state"]},
        reserve=plan["final_reserve_seconds"],
    )
    draft = analyzer.diagnosis_draft(bottleneck, evidence)
    diagnosis = {"id": "diagnosis-" + uuid.uuid4().hex, **draft,
                 "reference_epoch": state.get("reference_epoch"), "recorded_at": time.time()}
    if step_results is not None:
        diagnosis.update(trace_paths={}, step_results=read_step_results(step_results))
    state.setdefault("diagnoses", []).append(diagnosis)
    _advance_direction(plan, state)
    diagnosis_trace.save_state(root, state, atomic_write_json)
    if direction_policy.POLICY_KEY in plan and state["rounds"]:
        atomic_write_json(root / "summary.json", _summary(root, plan, state))
    return {"diagnosis": diagnosis}


def record_diagnosis(root: Path, bottleneck: str, evidence: Path,
                     step_results: Path | None = None) -> dict:
    with _locked(root):
        plan, state = _load(root)
        return _retain_diagnosis(root, plan, state, bottleneck, evidence, step_results)


def _knowledge_round(plan, state):
    _active(state, reserve=plan["final_reserve_seconds"])
    if plan.get("knowledge_allowed") is False:
        raise ValueError("Knowledge delivery is disabled by the frozen condition")
    number = _next_knowledge_round(plan, state)
    return number if number <= plan["round_limit"] else None


def _next_knowledge_round(plan, state):
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.next_round_number(state)
    if service_io.is_service_record(plan):
        reusable = _service_reusable_round(state)
        if reusable:
            return reusable["number"]
    return len(state["rounds"]) + 1


def _knowledge_time(plan, state):
    return state["deadline"] - time.time() - plan["final_reserve_seconds"]


def _prepare_scoped_knowledge(
    campaign, step, *, context_id, action, request, items, display,
    assemble_context, contexts=(), service=False,
):
    binding = step[1] if step else None
    captured_by = f"inferrsi {action} {__version__}"
    selection = {"method": request["relevance_method"], "ranking_applied": action == "find",
                 "state": "applied" if action == "find" else "explicit_ids",
                 "ranking_policy": request["ranking_policy"]}
    if action == "find" and request.get("search_mode") == "ripgrep":
        selection.update(ranking_applied=False, state="unranked")
    observation = {"schema_version": 1, "entrypoint": action, "calls": [action],
                   "request": request, "selection": selection, "display": display,
                   "counts": {"matched": display.get("matched"), "returned": len(items)},
                   "items": [{k: row[k] for k in ("ref", "revision") if k in row} for row in items]}
    facts = {
        "request": request, "selection": selection, "items": items, "omissions": [],
        "context_omissions": [], "context_budget": request.get("max_bytes"),
        "context_bytes_used": sum(c["content_bytes"] for c in contexts),
        "contexts": list(contexts), "retrieval": observation,
    }
    kind = "knowledge_search" if action == "find" else (
        "delivered_context" if facts["context_bytes_used"] else "empty_context"
    )
    if kind == "empty_context":
        observation["receipt_kind"] = kind
        reason = "context_limit" if request.get("mode") == "decision_view" else "empty_resource"
        facts["context_omissions"] = [{"ref": items[0]["ref"], "reason": reason}]
    path = f"knowledge/{context_id}.json"
    reference = {"path": path, "kind": kind}
    if service:
        document = {**facts, "kind": "service_knowledge_context", "context_id": context_id,
                    "captured_by": captured_by, "prepared_not_consumed": True}
        if action == "find":
            document["source_snapshot"] = f"knowledge/sources/{context_id}"
        if binding:
            document["diagnosis_binding"] = binding
    else:
        text = assemble_context(list(contexts))
        document = knowledge_capture.prepare_capture(
            campaign_id=campaign["campaign_id"], context_id=context_id,
            captured_by=captured_by, diagnosis_binding=binding,
            assembled_text=text,
            **facts,
        )
        reference["sha256"] = hashlib.sha256(knowledge_capture.capture_bytes(document)).hexdigest()
    return {"reference": reference, "context": document}


def _registered_knowledge_search(state, ticket, location, kind):
    return next((entry for entry in state["contexts"] if entry["path"] == location
                 and entry["kind"] == kind
                 and entry.get("diagnosis_id") == ticket.diagnosis_id
                 and entry.get("reference_epoch") == ticket.reference_epoch
                 and entry.get("stage_id") == state.get("stage_id")), None)


def _open_knowledge_search(root, campaign, state, ticket, location, *, service):
    path = Path(location)
    if path.parent.as_posix() != "knowledge" or path.suffix != ".json":
        raise ValueError("Supply a search reference from this campaign")
    if state is not None:
        ref = _registered_knowledge_search(state, ticket, location, "knowledge_search")
        if ref is None:
            raise ValueError("Supply a Find reference from the current diagnosis and condition")
        search = (service_io.read(service_io.safe_path(root, location)) if service else
                  knowledge_capture.read_retained(root, ref))
        if service:
            decision_capture.check_service(ref, search)
    else:
        raw, _ = bounded_record_bytes(root, location, knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES)
        search = knowledge_capture.verify_capture(raw)[0] if raw else None
        if not search or search["campaign_id"] != campaign["campaign_id"]:
            raise ValueError("Supply a verified Find reference from this campaign")
    if search.get("retrieval", {}).get("entrypoint") != "find":
        raise ValueError("The reference must identify a Find result")
    return search


def _snapshot_root(root: Path) -> Path:
    """Use extended paths for snapshot I/O only, starting at the resolved campaign root."""
    if os.name != "nt":
        return root
    name = str(root)
    if name.startswith(("\\\\?\\", "\\\\.\\")):
        return root
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def knowledge_operation(root: Path, reader, action: str, options: dict, *,
                        default_policy, ranking_policy_for, assemble_context,
                        external_provider_for, sealed_source_for=None) -> dict:
    """Run a Find or pinned Read and register its actual receipts under the session lock."""
    from ._runtime import session_runtime_identity

    root = root.resolve()
    context_id = f"{action}-{uuid.uuid4().hex}"
    campaign = knowledge_capture.capture_campaign(root, context_id)
    managed = campaign.get("managed_optimization")
    service_campaign = service_io.is_service_record(campaign)
    plan_path = root / "plan.json"
    # A damaged service manifest must not turn a managed capture into a standalone write.
    if (not managed and not service_campaign and plan_path.is_file()
            and (root / "state.json").is_file()):
        service_campaign = service_io.is_service_record(json.loads(plan_path.read_bytes()))
    if service_campaign:
        plan, _ = _control(root)
        _require_writable_service(plan)
    with _locked(root), ExitStack() as scratch:
        plan, state, step, policy = {}, None, None, default_policy
        ticket = None
        retained_source = None
        sealed = None
        service = False
        if managed or service_campaign:
            plan, state = _load(root)
            service = service_io.is_service_record(plan)
            active = state if not service else {
                **state, "deadline": _service_deadline(state),
                "state": "active" if state["state"] == "needs_baseline" else state["state"],
            }
            number = _knowledge_round(plan, active)
            ticket = _knowledge_request(plan, state, action=action, round_number=number)
            step, context_id = (number, ticket.binding), ticket.context_id
            if not service and plan["runtime_identity"] != session_runtime_identity():
                raise ValueError("Optimization runtime changed, use its frozen runtime to resume")
            policy = indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        if action == "find":
            alternate = (reader.skill_root is not None or reader.store is not None
                         or options.get("revisions"))
            if alternate and (managed or service_campaign):
                raise ValueError("Managed Find uses the session's installed corpus")
            if not alternate and sealed_source_for is not None:
                sealed = sealed_source_for()
            if service:
                # Only Record decisions have a by-value receipt for a sealed service search.
                if sealed is not None and "decision" not in options:
                    raise ValueError("Service Find on a sealed release requires --purpose")
                retained_source = Path(scratch.enter_context(
                    TemporaryDirectory(prefix=".find-", dir=_snapshot_root(root))
                )) / context_id
        if ticket is None:
            ticket = _KnowledgeRequest(context_id, None, None, time.time(), None)
        external = None
        if action == "find":
            delivery, external = indexer_find.prepare_find(
                ticket, options, options["query"], reader=reader,
                campaign_backend=campaign.get("backend"), plan=plan, policy=policy,
                prepare_delivery=partial(
                    _prepare_scoped_knowledge, campaign, step, context_id=ticket.context_id,
                    action="find", assemble_context=assemble_context, service=service,
                ),
                external_provider_for=external_provider_for,
                remaining_time=lambda: _knowledge_time(plan, state),
                retained_source=retained_source, sealed=sealed,
            )
        else:
            registered_find = _open_knowledge_search(
                root, campaign, state, ticket, options["search_ref"], service=service,
            )
            retained_source_for = (
                (lambda snapshot, hit_id: service_io.safe_path(
                    _snapshot_root(root), snapshot + "/" + hit_id,
                ))
                if service else None
            )
            delivery, = indexer_read.prepare_read(
                ticket, registered_find, options, reader=reader, plan=plan,
                prepare_delivery=partial(
                    _prepare_scoped_knowledge, campaign, step, context_id=ticket.context_id,
                    action="read", assemble_context=assemble_context, service=service,
                ),
                prepare_pinned=partial(
                    indexer_read.pinned_delivery, root, plan, context_id=ticket.context_id,
                    binding=ticket.binding, assemble_text=assemble_context,
                ),
                retained_source_for=retained_source_for, sealed_source_for=sealed_source_for,
            )
        if state is None:
            knowledge_capture.store_capture(root, delivery["context"])
            return delivery
        _active(active, reserve=plan["final_reserve_seconds"])
        return _commit_knowledge(
            root, ticket, delivery, external_search=external, retained_source=retained_source,
        )


def _store_knowledge(root, kind, number, record, *, request_id=None):
    directory = root / "knowledge"
    if directory.is_symlink():
        raise ValueError("Knowledge directory must not be a symbolic link")
    directory.mkdir(exist_ok=True)
    path = directory / f"{kind}-{request_id or uuid.uuid4().hex}.json"
    atomic_write_json(path, record)
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path),
            "kind": kind, "round": number}


@dataclass(frozen=True)
class _KnowledgeRequest:
    context_id: str
    diagnosis_id: str | None
    reference_epoch: int | None
    started_at: float
    round_number: int | None

    @property
    def binding(self):
        if self.diagnosis_id is None:
            return None
        return {"diagnosis_id": self.diagnosis_id, "reference_epoch": self.reference_epoch,
                "started_at": self.started_at}


def _knowledge_request(plan, state, *, action, round_number=None):
    diagnosis_id = _diagnosis_reference(plan, state).get("diagnosis_id")
    return _KnowledgeRequest(f"{action}-{uuid.uuid4().hex}", diagnosis_id,
                             state.get("reference_epoch"), time.time(), round_number)


def _check_knowledge_scope(state, ticket):
    diagnosis = _diagnosis(state)
    if (ticket.reference_epoch != state.get("reference_epoch")
            or ticket.diagnosis_id != (diagnosis["id"] if diagnosis else None)):
        raise ValueError("Knowledge delivery belongs to a different diagnosis or condition epoch")


def _commit_knowledge(root, ticket, delivery, *, external_search=None, retained_source=None):
    """Register a checked delivery while the caller holds the session lock."""
    plan, state = _control(root)
    _check_knowledge_scope(state, ticket)
    reference, context = delivery["reference"], delivery["context"]
    if context.get("diagnosis_binding") != ticket.binding:
        raise ValueError("Knowledge delivery belongs to a different diagnosis or condition epoch")
    if (reference["path"] != f"knowledge/{ticket.context_id}.json"
            or context.get("context_id") != ticket.context_id):
        raise ValueError("Knowledge capture differs from its dispatched request")
    retained = {**reference, "round": ticket.round_number}
    if ticket.diagnosis_id is not None:
        retained["diagnosis_id"] = ticket.diagnosis_id
    request = context["request"]
    if (context.get("retrieval", {}).get("entrypoint") == "read"
            or (request.get("mode") == "pinned_selection" and "search_ref" in request)):
        retained["search_ref"] = request["search_ref"]
    service_mode = service_io.is_service_record(plan)
    if "stage_id" in state:
        retained.update(reference_epoch=ticket.reference_epoch, stage_id=state["stage_id"])
    elif service_mode or "reference_epoch" in state:
        # Sequential projects also bind reads to the dispatched epoch, including zero.
        retained["reference_epoch"] = ticket.reference_epoch
    if service_mode:
        service_io.no_fingerprints(context)
        if "decision" in request:
            retained["decision_registration"] = decision_capture.service_registration(
                context, publishing=True,
            )
        path = service_io.safe_path(root, reference["path"])
    previous = next((item for item in state["contexts"] if item["path"] == reference["path"]), None)
    if previous is not None:
        recorded = (service_io.read(path) if service_mode
                    else knowledge_capture.read_retained(root, previous))
        if previous != retained or recorded != context:
            raise ValueError("Conflicting knowledge delivery for a registered request")
        if external_search is not None:
            for item in state["contexts"]:
                if item.get("kind") == "external_search" and item["round"] == ticket.round_number:
                    search = knowledge_capture.read_retained(root, item)
                    if search["context_ref"] == reference["path"]:
                        return {**delivery, "external": {**search, "reference": item},
                                "task_source": plan["task_source"]}
        return delivery
    if (ticket.round_number is not None
            and ticket.round_number != _next_knowledge_round(plan, state)):
        raise ValueError("Knowledge delivery belongs to an earlier round")
    if service_mode:
        if snapshot := context.get("source_snapshot"):
            target = service_io.safe_path(_snapshot_root(root), snapshot)
            if not target.is_dir():
                if retained_source is None:
                    raise ValueError("Find is missing its retained sources")
                target.parent.mkdir(parents=True, exist_ok=True)
                retained_source.rename(target)
        path.parent.mkdir(exist_ok=True)
        atomic_write_json(path, context)
    else:
        knowledge_capture.store_capture(root, context, expected_sha256=reference["sha256"])
    state["contexts"].append(retained)
    if external_search is not None:
        search = {**external_search, "context_ref": reference["path"]}
        search_ref = _store_knowledge(
            root, "external_search", ticket.round_number, search,
            request_id=ticket.context_id.removeprefix("find-"),
        )
        state["contexts"].append(search_ref)
        delivery = {**delivery, "external": {**search, "reference": search_ref},
                    "task_source": plan["task_source"]}
    atomic_write_json(root / "state.json", state)
    return delivery


def capture_selection(root: Path, reader, *, assemble_text, **request) -> dict:
    """Commit an explicit Reader selection against the active round and diagnosis."""
    with _locked(root):
        plan, state = _load(root)
        if service_io.is_service_record(plan):
            raise ValueError("Service instance evaluations require fingerprint-free captures")
        ticket = _knowledge_request(
            plan, state, action="select", round_number=_knowledge_round(plan, state),
        )
        delivery = indexer_read.pinned_delivery(
            root, plan, context_id=ticket.context_id, binding=ticket.binding, reader=reader,
            assemble_text=assemble_text, **request,
        )
        return _commit_knowledge(root, ticket, delivery)


def read_external_context(root: Path, provider, *, search_ref, locator, page,
                          external_provider_for=None):
    with _locked(root):
        plan, state = _load(root)
        number = _knowledge_round(plan, state)
        settings = plan.get("external_knowledge")
        project = plan.get("external_knowledge_project")
        if (not settings or service_io.is_service_record(plan)
                or (provider is None and external_provider_for is None)):
            raise ValueError("External knowledge is disabled or unavailable for this session")
        ticket = _knowledge_request(plan, state, action="external-read", round_number=number)
        stage_id = state.get("stage_id")
        reference = next((
            entry for entry in state["contexts"]
            if entry["path"] == search_ref and entry["kind"] == "external_search"
        ), None)
        if reference is None:
            raise ValueError("Supply an external Find reference from this session")
        search = knowledge_capture.read_retained(root, reference)
        if (search.get("channel") != settings.get("channel")
                or search.get("backend") != settings.get("backend")
                or search.get("platform") != settings.get("platform")):
            raise ValueError("External Find belongs to a different source")
        local_search = _open_knowledge_search(
            root, plan, state, ticket, search["context_ref"], service=False,
        )
        if local_search.get("request", {}).get("knowledge_generation") is not None:
            raise ValueError("External knowledge is disabled for a sealed Find")
        _active(state, reserve=plan["final_reserve_seconds"])
    if external_provider_for is not None:
        provider = external_provider_for(plan)
    receipt, body = indexer_read.prepare_external_read(
        provider, search, search_ref=search_ref, locator=locator, page=page,
        timeout=_knowledge_time(plan, state),
    )
    with _locked(root):
        current_plan, state = _load(root)
        _check_knowledge_scope(state, ticket)
        number = _knowledge_round(current_plan, state)
        if (current_plan.get("external_knowledge") != settings
                or current_plan.get("external_knowledge_project") != project
                or state.get("stage_id") != stage_id or reference not in state["contexts"]
                or knowledge_capture.read_retained(root, reference) != search):
            raise ValueError("External Find changed while reading its hit")
        _open_knowledge_search(
            root, current_plan, state, ticket, search["context_ref"], service=False
        )
        assert_current = getattr(provider, "assert_current", None)
        if assert_current is not None:
            assert_current()
        _active(state, reserve=current_plan["final_reserve_seconds"])
        delivered = _store_knowledge(root, "external_read", number, receipt,
                                     request_id=ticket.context_id.removeprefix("external-read-"))
        state["contexts"].append(delivered)
        atomic_write_json(root / "state.json", state)
        return {"reference": delivered, "receipt": receipt, "context": body}


def _validate_knowledge_refs(root, contexts, refs):
    indexer_refs.verify_knowledge_refs(
        contexts, refs, read_retained=partial(knowledge_capture.read_retained, root),
    )


def _validate_service_round_refs(root, state, refs):
    """Accept only local Read receipts of this session and reference epoch.

    The registered context path is the whole same-session check: another
    session's receipt, an unknown path or a traversal attempt never resolves.
    """
    stage = {"stage_id": state["stage_id"]} if "stage_id" in state else {}
    return indexer_refs.verify_service_round_refs(
        state["contexts"],
        refs,
        reference_epoch=state.get("reference_epoch"),
        read_capture=lambda path: service_io.read(service_io.safe_path(root, path)),
        **stage,
    )


def _usage_record(source, *, fingerprint=True):
    if source is None:
        return {"usage": None, "tool_calls": None, "usage_source": None}, None
    raw = Path(source).read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("Usage export must be a JSON object")
    if not fingerprint:
        service_io.no_fingerprints(payload)
    usage = normalize_usage(payload)
    if not usage or usage.get("input_tokens") is None or usage.get("output_tokens") is None:
        raise ValueError("Usage export requires nonnegative input_tokens and output_tokens")
    return ({"usage": usage, "tool_calls": None,
             "usage_source": {"kind": "caller_export", **(
                 {"sha256": hashlib.sha256(raw).hexdigest()} if fingerprint else {})}},
            raw)


def _token_totals(records):
    totals = usage_totals(records)
    fields = ("input_tokens", "output_tokens", "cached_input_tokens", "total_tokens", "cost")
    return {name: totals[name] for name in fields}


def _knowledge_summary(contexts, read_capture):
    """Summarize search and read receipts without altering historical records."""
    summary = []
    for ref in contexts:
        if "decision_registration" in ref:
            ref = {key: value for key, value in ref.items() if key != "decision_registration"}
            ref.update(prepared_not_consumed=True, source_recheck="unavailable_in_observation")
        if ref["kind"] == "knowledge_search":
            capture = read_capture(ref)
            summary.append({**ref, "hits": len(capture["items"]), "context_bytes_used": 0})
        elif ref["kind"] == "empty_context":
            summary.append({**ref, "context_bytes_used": 0})
        elif (ref["kind"] == "delivered_context" and ref.get("search_ref") is None
              and not any(knowledge_capture.delivered_contexts(read_capture(ref)))):
            summary.append({**ref, "kind": "empty_context"})
        else:
            summary.append(ref)
    return summary


def _summary(root, plan, state):
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential.summary(root, plan, state)
    if service_io.is_service_record(plan):
        return _service_summary(root, plan, state)
    rounds = state["rounds"]
    final = state["final"]
    selected = final.get("selected_at_final", state["best"]) if final else state["best"]
    policy, direction = _direction(plan, state)
    return {
        "schema_version": 1, "task": plan["task"], "condition": plan["condition"],
        "state": state["state"], "planned_rounds": plan["round_limit"],
        "completed_rounds": len(rounds), "selected_candidate": selected,
        **({"round_execution": plan["round_execution"]} if "round_execution" in plan else {}),
        "final_assessment": final["assessment"] if final else None,
        **(_ordinary_final_history(state) if plan.get("allow_final_continuation") else {}),
        "optimization_speedup": (
            1.0 if final and final["assessment"]["status"] == "completed"
            and final["assessment"].get("score") is not None
            and selected["kind"] == "baseline"
            else (final["assessment"].get("speedup")
                  if final["assessment"].get("speedup") is not None
                  else (final["assessment"]["score"] if plan["selection"]["metric"] == "speedup"
                        else None)) if final else None
        ),
        "selection": plan["selection"], "stop_reason": state.get("stop_reason"),
        "wall_elapsed_seconds": state.get("settled_at", time.time()) - state["started_at"],
        "usage": _token_totals(rounds), "usage_scope": "caller_round_exports",
        "session_usage_export": final.get("observations") if final else None,
        "knowledge_deliveries": _knowledge_summary(
            state["contexts"], lambda ref: knowledge_capture.read_retained(root, ref)),
        **({direction_policy.STATE_KEY: direction_policy.report(direction, policy, state)}
           if direction is not None else {}),
        "curve": [
            {"round": index + 1, "hypothesis": item["hypothesis"],
             "assessment": item["assessment"], "best_score": item["best_after"]["score"],
             "cumulative_usage": _token_totals(rounds[:index + 1])}
            for index, item in enumerate(rounds)
        ],
    }


def _type_name(error):
    # A task protocol that raised is recorded under its own exception type across the
    # child transport (#412 R3); any other error under its own Python type.
    return error.type_name if isinstance(error, TaskProtocolError) else type(error).__name__


def _failure(error):
    return {"status": "infrastructure_failure", "score": None,
            "verdict": "INCONCLUSIVE", "reason": f"{_type_name(error)}: {error}"}


def _settle(root, plan, state, pending, execution, assess, *, static_rejection=None):
    directory = root / pending["path"]
    # Re-check integrity before accepting a score. Drift is terminal, but must
    # leave a recorded rejection rather than an attempt permanently in pending.
    try:
        _load(root)
        if candidates.identity(directory / plan["candidate_name"]) != pending["candidate_sha256"]:
            raise ValueError("Submitted candidate changed during evaluation")
        bound = pending.get("mechanism_sha256")
        if bound is not None and not (
            digest(pending.get("mechanism")) == bound
            and (directory / "mechanism.json").is_file()
            and not (directory / "mechanism.json").is_symlink()
            and digest(json.loads((directory / "mechanism.json").read_text(encoding="utf-8")))
            == bound
        ):
            raise ValueError("Declared mechanism changed during evaluation")
    except (OSError, ValueError, TypeError, KeyError) as error:
        state["integrity_error"] = str(error)
    try:
        if state.get("integrity_error"):
            raise ValueError(state["integrity_error"])
        if static_rejection:
            assessment = static_rejection
        else:
            assessment = _assess_execution(root, directory, plan, pending, execution, assess)
        if not isinstance(assessment, dict) or assessment.get("status") not in (
            "completed", "candidate_failure", "infrastructure_failure"
        ):
            raise ValueError("Unknown task assessment status")
        score = assessment.get("score")
        if assessment["status"] == "completed":
            if execution["status"] != "completed" or execution["returncode"] != 0:
                raise ValueError("Completed assessment requires successful execution")
            # Only a project's frozen paired decision may leave an ineligible round scoreless
            # (its paired statistics can be unavailable); every other assessor must score.
            scoreless = (score is None and assessment.get("eligible") is False
                         and plan.get("task_source") == "project"
                         and plan["evaluation_settings"].get("decision") == "paired")
            if not scoreless and (
                    type(score) not in (int, float) or not math.isfinite(score) or score <= 0):
                raise ValueError("Completed assessment requires a finite positive score")
            if pending["kind"] == "round" and state["best"]["score"] is None:
                baseline_score = assessment.get("baseline_score")
                if (type(baseline_score) not in (int, float)
                        or not math.isfinite(baseline_score) or baseline_score <= 0):
                    raise ValueError("The task must supply the measured baseline objective")
    except (Exception, SystemExit) as error:
        assessment = _failure(error)
    assessment = _screening.finalize(
        pending, assessment, task_checks=(pending.get("pre_check") or {}).get("task_checks"),
    )
    score = assessment.get("score")
    # Normalized so every record carries the key, even for a scoreless ineligible round.
    assessment["score"] = score if assessment["status"] == "completed" else None
    record = static_round.sanitize_record({
        **pending, "assessment": assessment, "execution": execution,
        "execution_sha256": (sha256(directory / "execution/execution.json")
                             if execution is not None else None),
        "elapsed_seconds": (execution or {}).get("elapsed_seconds"),
    })
    if pending["kind"] == "round":
        incumbent = state["best"]
        best_score = incumbent["score"]
        if best_score is None and assessment["status"] == "completed":
            best_score = assessment["baseline_score"]
            state["best"]["score"] = best_score
        improved = (score is not None and best_score is not None and (
            score < best_score if plan["selection"]["direction"] == "minimize"
            else score > best_score))
        eligible = assessment["status"] == "completed" and assessment.get("eligible", True)
        if direction_policy.POLICY_KEY in plan:
            eligible = (eligible and direction_policy.is_conclusive(assessment)
                        and assessment.get("quality_passed", True) is True)
        outcome = ("not_eligible" if not eligible
                   else "not_better_than_best" if not improved
                   else "baseline_identity" if pending["candidate_sha256"] == candidates.identity(
                       root / plan["baseline_path"])
                   else "adopted")
        if outcome == "adopted":
            state["best"] = {"kind": "candidate",
                             "candidate_id": pending["candidate_id"],
                             "path": pending["path"] + "/" + plan["candidate_name"],
                             "sha256": pending["candidate_sha256"], "score": score}
        # Why this round was or was not selected, compared on the frozen selection metric.
        record["selection"] = {"outcome": outcome, "metric": plan["selection"]["metric"],
                               "score": assessment["score"], "best_score_before": best_score}
        if direction_policy.POLICY_KEY in plan:
            record["selection"]["best_sha256_before"] = incumbent["sha256"]
        record["best_after"] = dict(state["best"])
        state["rounds"].append(record)
    else:
        if plan.get("allow_final_continuation"):
            state.setdefault("final_attempts", []).append(record)
        if (not plan.get("allow_final_continuation") or state["final"] is None
                or assessment["verdict"] in ("PASS", "FAIL")):
            state["final"] = record
        state["state"] = "completed" if assessment["status"] == "completed" else "blocked"
    if assessment["status"] == "infrastructure_failure":
        state["state"] = "blocked"
    return _publish_attempt(root, plan, state, record)


def _assess_execution(root, directory, plan, pending, execution, assess):
    if execution.get("coordinator_error"):
        message = execution["coordinator_error"]
        if error_type := execution.get("coordinator_error_type"):
            raise TaskProtocolError("protocol_exception", message, error_type=error_type)
        raise ValueError(message)
    # A normal nonzero exit may carry a deliberate candidate rejection.
    if (execution.get("status") not in ("completed", "failed")
            or type(execution.get("returncode")) is not int or execution["returncode"] < 0):
        raise ValueError("Execution did not finish normally; candidate result cannot resume search")
    if plan.get("round_execution", {}).get("box", "off") != "off":
        from ..executor.serving.packaged_runtime import assess_packaged_task

        return evaluator.assess_ordinary(
            root, directory, plan, execution, assess_packaged=assess_packaged_task,
        )
    mechanism = pending.get("mechanism")
    return (assess(root, directory, plan, execution, mechanism=mechanism) if mechanism is not None
            else assess(root, directory, plan, execution))


def _publish_attempt(root, plan, state, record):
    if state["state"] in ("completed", "blocked"):
        state["settled_at"] = time.time()
    state["pending"] = None
    if record.get(direction_policy.STATE_KEY) is not None:
        direction_policy.settle(state[direction_policy.STATE_KEY], record,
                                plan["selection"]["direction"])
    # The round records are final, so the next decision is issued in the same state write.
    _advance_direction(plan, state)
    observation = root / record["path"] / "observation.json"
    durable_write_json(observation, record)
    if not service_io.is_service_record(plan):
        record["observation_sha256"] = sha256(observation)
    durable_write_json(root / "state.json", state)
    summary = _summary(root, plan, state)
    if state.get("integrity_error"):
        summary.update(integrity_error=state["integrity_error"], optimization_speedup=None,
                       selected_candidate=None)
    atomic_write_json(root / "summary.json", summary)
    if record["kind"] == "round":
        _search_profile.capture(root, plan, state)
    return status(root)


def _stop_static_round(root, plan, state, pending):
    check = static_round.binding(pending)
    reason = check["feedback"]
    allowed = (
        check.get("allow_downstream", False)
        if static_round.PRE_CHECK in pending
        else check["status"] in static_round.ALLOW
    )
    if allowed:
        budget = "Stage" if "evaluation_deadline" in pending else "Search"
        reason = f"{budget} deadline reached before runtime evaluation"
    record = static_round.sanitize_record({
        **pending, "execution": None, "elapsed_seconds": None,
        "assessment": {"status": "not_started", "score": None, "reason": reason},
    })
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        record["execution_sha256"] = None
        observation = root / record["path"] / "observation.json"
        durable_write_json(observation, record)
        record["observation_sha256"] = sha256(observation)
        state.setdefault("unrun_attempts", []).append(record)
        state["pending"] = None
        return sequential._publish(root, plan, state)
    if service_io.is_service_record(plan):
        state["last_profiling_error"] = None
        if not state["rounds"][-1]["attempt_ids"]:
            state["rounds"].pop()
        if pending.get("continuation") and not state.get("integrity_error"):
            state["state"] = "completed"
    else:
        record["execution_sha256"] = None
    state.setdefault("unrun_attempts", []).append(record)
    return _publish_attempt(root, plan, state, record)


def _settle_pre_check_rejection(root, plan, state, pending, assess, feedback):
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        rejection = {
            "status": "candidate_failure",
            "verdict": "FAIL",
            "reason": feedback,
            "score": None,
            "quality_passed": None,
            "evidence_files": {},
        }
        return sequential._settle(root, plan, state, None, static_rejection=rejection)
    service = service_io.is_service_record(plan)
    if service:
        _require_writable_service(plan)
        plan = _retained_service_plan(root, plan, state)
        result = {
            "status": "not_started",
            "cleanup_verified": True,
            "elapsed_seconds": 0,
            "assessment": evaluator.service_assessment("FAIL", feedback, eligible=False),
        }
        return _service_settle(root, plan, state, pending, result)
    rejection = {
        "status": "candidate_failure",
        "score": None,
        "verdict": "FAIL",
        "reason": feedback,
    }
    return _settle(root, plan, state, pending, None, assess, static_rejection=rejection)


def _dispatch_downstream_after_precheck(root, plan, state, pending, assess, deadline):
    from . import _round_worker as worker

    relative = pending["path"]
    service = service_io.is_service_record(plan)
    sequential = plan.get("schema_version") == 4
    if service:
        _require_writable_service(plan)
        plan = _retained_service_plan(root, plan, state)
    else:
        try:
            validate_frozen_files(root / "frozen", plan["frozen_files"])
        except (OSError, ValueError) as error:
            return _reject_frozen_attempt(root, plan, state, error)
    if pending.get("async_round"):
        directory = service_io.safe_path(root, relative)
        dispatch = worker._dispatch_state(directory, pending["attempt_id"], deadline)
        if dispatch is None:
            return async_round.submit(root, pending)
    else:
        dispatch = worker.dispatch(root, pending, deadline)
    if dispatch == worker.EXPIRED:
        return _stop_static_round(root, plan, state, pending)
    if dispatch == "running":
        return status(root)
    if service:
        return _service_recover_execution(root, plan, state, pending)
    if sequential:
        from . import _sequential_project as sequential_mod

        return sequential_mod._recover(root, plan, state, manual=False, from_runtime=True)
    if dispatch == "recover":
        return _recover_attempt(root, plan, state, assess, manual=False)
    execution = service_io.safe_path(root, relative + "/execution/execution.json")
    return _settle(
        root, plan, state, pending, json.loads(execution.read_text(encoding="utf-8")), assess
    )


def _advance_static_round(root, plan, state, pending, assess, *, report=None, cancel=None):
    if state.get("integrity_error"):
        return _reject_frozen_attempt(root, plan, state, state["integrity_error"])
    check = pending["static_check"]
    now = time.time()
    relative = pending["path"]
    cand_files = static_round.candidate_files_for(root, plan, pending)
    if cancel and check["status"] != "waiting":
        raise ValueError("No waiting static check to cancel")
    if report and report.get("cancel"):
        cancel = "Static check interrupted by operator"
        report = None
    cancellation = service_io.safe_path(root, relative + "/static-cancellation.json")
    if cancellation.is_file() and check["status"] == "waiting":
        receipt = service_io.read(cancellation)
        if receipt["attempt_id"] != pending["attempt_id"] or receipt["at"] >= check["deadline"]:
            raise ValueError("Static cancellation receipt does not match the pending attempt")
        cancel = receipt["reason"]
        now = receipt["at"]
        # A recorded cancellation was accepted under this same session lock.
        decision = "cancelled"
    else:
        decision = static_round.outcome(
            check, now, report, cancel, evaluation_deadline=pending.get("evaluation_deadline"),
        )
    if decision == "input_changed":
        raise ValueError("Retained static check inputs changed")
    if decision == "version_changed":
        raise ValueError("Static check worker does not match the frozen rule version")
    if decision != check["status"] or report:
        static_round.persist(
            root, state, pending, decision, now, report=report,
            cancel=cancel if decision == "cancelled" else None,
            candidate_files=cand_files,
        )
    if decision == "waiting":
        return None
    static_round.retain_record(root, pending, candidate_files=cand_files)
    if decision == "rejected":
        return _settle_pre_check_rejection(
            root, plan, state, pending, assess, pending["static_check"]["feedback"]
        )
    if decision not in static_round.ALLOW:
        return _stop_static_round(root, plan, state, pending)
    deadline = pending.get("evaluation_deadline", check["search_deadline"])
    return _dispatch_downstream_after_precheck(root, plan, state, pending, assess, deadline)


def _has_l1_cleanup_confirmation(state, pending) -> bool:
    attempt_id = pending.get("attempt_id")
    path = pending.get("path")
    if any(
        event.get("kind") == "cleanup_inspection" and event.get("attempt_id") == attempt_id
        and event.get("stage") == "l1"
        for event in state.get("recovery_events", ())
    ):
        return True
    return any(
        ref.get("attempt") == path for ref in state.get("recovery_confirmations", ())
    )


def _block_for_l1_cleanup(root, plan, state, pending):
    if service_io.is_service_record(plan):
        state["state"] = "blocked"
        atomic_write_json(root / "state.json", state)
        return _service_status(root, plan, state)
    if state.get("cleanup_unconfirmed"):
        return status(root)
    reference = attempt_recovery.capture(root, pending["path"], [], False)
    state["state"] = "blocked"
    state["cleanup_unconfirmed"] = {
        "attempt": pending["path"],
        "path": reference["path"],
        "recovery_sha256": reference["sha256"],
        "stage": "l1_probe",
        "stages": ["l1_probe"],
    }
    durable_write_json(root / "state.json", state)
    return status(root)


def _confirm_l1_cleanup(root, plan, state, pending, gate, *, manual):
    if not manual:
        return status(root)
    if pending:
        pc = pending[static_round.PRE_CHECK]
        directory = service_io.safe_path(root, pending["path"])
        probe_status, _ = l1_worker.probe_state(
            directory, pending["attempt_id"], pc["l1_deadline"],
            min(pc["evaluation_deadline"], pc["search_deadline"]), snapshot_id=pc["snapshot_id"],
            root=root,
        )
        if probe_status == "running":
            raise ValueError("L1 probe worker is still running; confirm cleanup after it stops")
        pc["probe_cleanup_verified"] = True
    attempt_recovery.confirm(root, state, gate, [], [], manual=True)
    del state["cleanup_unconfirmed"]
    state.pop("settled_at", None)
    state["state"] = "active"
    durable_write_json(root / "state.json", state)
    return status(root)


def _stop_l1_integrity_error(root, plan, state, pending, refusal, now):
    state.update(state="blocked", integrity_error=_PRECHECK_INTEGRITY_ERRORS[refusal])
    static_round.persist_pre_check(
        root, state, pending, now=now, phase="settled",
        verdict="INCONCLUSIVE", feedback=l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
        basis=refusal, private_reason=refusal, device_executed=False,
        probe_cleanup_verified=True, allow_downstream=False,
    )
    return _stop_static_round(root, plan, state, pending)


def _recover_l1_input_refusal(root, plan, state):
    # A rejected baseline may itself prevent normal session loading after a crash.
    pending = state["pending"]
    pc = (pending or {}).get(static_round.PRE_CHECK)
    if pc and pc["phase"] in ("l0_committed", "l1_running"):
        status, _ = l1_worker.probe_state(
            service_io.safe_path(root, pending["path"]), pending["attempt_id"],
            pc["l1_deadline"], min(pc["evaluation_deadline"], pc["search_deadline"]),
            snapshot_id=pc["snapshot_id"], root=root,
        )
        if status == l1_worker.INPUT_CHANGED:
            if timing.versioned(plan[static_round.CONFIG]):
                return _advance_l1_round(root, plan, state, pending, None)
            return _stop_l1_integrity_error(root, plan, state, pending, status, time.time())
    return None


def _advance_l1_round(root, plan, state, pending, assess, **options):
    try:
        return _advance_pre_check(root, plan, state, pending, assess, **options)
    except timing.Refusal as error:
        pc = pending[static_round.PRE_CHECK]
        # Rechecking a committed settlement must never replace its original evidence.
        if pc["phase"] == "settled":
            raise
        state["state"] = "blocked"
        pc.update(allow_downstream=False, verdict=None, timing_refusal=str(error))
        static_round.write_private_audit(root, pending["attempt_id"], {
            "attempt_id": pending["attempt_id"], "snapshot_id": pc["snapshot_id"],
            "basis": str(error), "private_reason": str(error),
        })
        durable_write_json(root / "state.json", state)
        return status(root)


def _advance_pre_check(
    root, plan, state, pending, assess, *, handoff=None, cancel=None, owns_scan_lock=False
):
    pc = pending[static_round.PRE_CHECK]
    if pc.get("timing_refusal"):
        return status(root)
    config = plan[static_round.CONFIG]
    modern = timing.versioned(config)
    if plan.get(static_round.LEVEL_KEY) == _screening.LEVEL and (
        not modern or pc.get("candidate_pre_check") != _screening.LEVEL
        or config["level"] != _screening.LEVEL or pc.get("s2") != config["s2"]
        or pc.get("s2_policy") != config.get("s2_policy")
    ):
        raise timing.Refusal("conflicting_screening_plan")
    frozen = l1_round.load(root, plan, pending) if modern else None
    if state.get("integrity_error") and not frozen:
        return _reject_frozen_attempt(root, plan, state, state["integrity_error"])
    now = time.time()
    relative = pending["path"]
    directory = service_io.safe_path(root, relative)
    outer_deadline = min(pc["evaluation_deadline"], pc["search_deadline"])

    if not frozen and pc["phase"] == "l0_waiting" and isinstance(handoff, dict):
        refusal = handoff.get("status")
        if isinstance(refusal, str) and refusal in _PRECHECK_INTEGRITY_ERRORS:
            return _stop_l1_integrity_error(root, plan, state, pending, refusal, now)
    cand_files = None
    if pc["phase"] in ("l0_waiting", "settled"):
        cand_files = static_round.candidate_files_for(root, plan, pending)

    if cancel and pc["phase"] == "settled":
        raise ValueError("No waiting static check to cancel")
    if handoff and handoff.get("cancel"):
        cancel = "Static check interrupted by operator"
        handoff = None

    cancelled_at = (
        static_round.cancellation_at(directory, pending["attempt_id"])
        if frozen or pc["phase"] != "settled" else None
    )
    if cancelled_at is not None:
        if cancelled_at >= outer_deadline:
            cancelled_at = None
    elif cancel and now < outer_deadline:
        static_round.persist_pre_check(root, state, pending, now=now, cancel=cancel,
                                       candidate_files=cand_files)
        cancelled_at = now

    if pc["phase"] == "l0_waiting" and frozen is None:
        if handoff is None:
            handoff = static_round.read_l0_handoff(root, pending)
        if (
            handoff is None
            and not owns_scan_lock
            and cancelled_at is None
            and (pc.get("scan_started") or pc["deadline"] <= now < outer_deadline)
        ):
            try:
                with file_lock(service_io.safe_path(directory, static_round.SCAN_LOCK)):
                    handoff = static_round.read_l0_handoff(root, pending)
            except BlockingIOError:
                return status(root)
        if handoff is None and pc.get("scan_started"):
            handoff = {"status": "cleanup_unverified"}
        admitted = None
        completed_at = None
        if handoff is not None:
            if not owns_scan_lock:
                static_round.persist_l0_handoff(root, pending, handoff)
            admitted = static_round.admit_handoff(
                pending, handoff, now=now, retained_files=cand_files,
            )
            completed_at = admitted.get("completed_at")
        handoff_audit = {}
        if handoff is not None:
            handoff_audit["handoff"] = handoff
        if completed_at is not None:
            handoff_audit["scan_completed_at"] = completed_at

        timely_block = (
            admitted is not None
            and admitted["action"] == "settle"
            and admitted["verdict"] == "FAIL"
            and admitted["basis"] == "l0_reject"
            and completed_at is not None
            and completed_at < pc["deadline"]
            and completed_at < outer_deadline
            and (cancelled_at is None or completed_at < cancelled_at)
        )
        if (modern and admitted and admitted.get("l1_plan") is not None
                and cancelled_at is None and now < pc["deadline"]):
            frozen = l1_round.freeze(root, plan, pending, handoff, now)
        elif timely_block:
            pc = static_round.persist_pre_check(
                root, state, pending, now=now, phase="settled",
                verdict=admitted["verdict"], feedback=admitted["feedback"],
                basis=admitted["basis"], device_executed=admitted["device_executed"],
                allow_downstream=False, private_reason=admitted["private_reason"],
                candidate_files=cand_files, **handoff_audit,
            )
        elif cancelled_at is not None:
            static_round.persist_pre_check(
                root, state, pending, now=now, phase="settled",
                verdict="INCONCLUSIVE", feedback=l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                basis="cancelled", device_executed=False, allow_downstream=False,
                private_reason="cancelled", candidate_files=cand_files, **handoff_audit,
            )
            return _stop_static_round(root, plan, state, pending)
        elif now >= outer_deadline:
            static_round.persist_pre_check(
                root, state, pending, now=now, phase="settled",
                verdict="INCONCLUSIVE", feedback=l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                basis="session_ended", device_executed=False, allow_downstream=False,
                private_reason="session_ended", candidate_files=cand_files, **handoff_audit,
            )
            return _stop_static_round(root, plan, state, pending)
        elif now >= pc["deadline"]:
            if admitted is None or admitted["action"] in ("expired", "wait"):
                reason = (
                    admitted.get("private_reason", "l0_timeout") if admitted else "l0_timeout"
                )
                pc = static_round.persist_pre_check(
                    root, state, pending, now=now, phase="settled",
                    verdict="timeout", feedback=l1_gate.L1_FEEDBACK["TIMEOUT_L0"],
                    basis="l0_timeout", device_executed=False, allow_downstream=True,
                    private_reason=reason, candidate_files=cand_files, **handoff_audit,
                )
            else:
                pc = static_round.persist_pre_check(
                    root, state, pending, now=now, phase="settled",
                    verdict=admitted["verdict"], feedback=admitted["feedback"],
                    basis=admitted["basis"], device_executed=admitted["device_executed"],
                    allow_downstream=admitted["allow_downstream"],
                    private_reason=admitted["private_reason"],
                    l1_plan=admitted.get("l1_plan"),
                    candidate_files=cand_files, **handoff_audit,
                )
        elif admitted is None or admitted["action"] == "wait":
            return None
        elif admitted["action"] == "settle":
            pc = static_round.persist_pre_check(
                root, state, pending, now=now, phase="settled",
                verdict=admitted["verdict"], feedback=admitted["feedback"],
                basis=admitted["basis"], device_executed=admitted["device_executed"],
                allow_downstream=admitted["allow_downstream"],
                private_reason=admitted["private_reason"],
                l1_plan=admitted.get("l1_plan"),
                candidate_files=cand_files, **handoff_audit,
            )
        else:
            l1_deadline = min(now + pc["l1_timeout_seconds"], outer_deadline)
            pc = static_round.persist_pre_check(
                root, state, pending, phase="l0_committed",
                l1_plan=admitted["l1_plan"], l1_deadline=l1_deadline,
                candidate_files=cand_files, **handoff_audit,
            )

    if frozen:
        if cand_files is None:
            cand_files = static_round.candidate_files_for(root, plan, pending)
        action = l1_round.advance(
            root, plan, state, pending, frozen, now, cancelled_at, cand_files,
            _PRECHECK_INTEGRITY_ERRORS,
        )
        if action == "dispatch":
            return None
        if action == "running":
            return status(root)
        if action == "cleanup":
            return _block_for_l1_cleanup(root, plan, state, pending)
        pc = pending[static_round.PRE_CHECK]
    elif pc["phase"] in ("l0_committed", "l1_running"):
        probe_status, receipt = l1_worker.probe_state(
            directory, pending["attempt_id"], pc["l1_deadline"], outer_deadline,
            snapshot_id=pc["snapshot_id"], root=root,
        )
        if probe_status == l1_worker.INPUT_CHANGED:
            return _stop_l1_integrity_error(root, plan, state, pending, probe_status, now)
        if probe_status == "running":
            if pc["phase"] != "l1_running":
                static_round.persist_pre_check(root, state, pending, phase="l1_running")
            return status(root)
        if cand_files is None:
            cand_files = static_round.candidate_files_for(root, plan, pending)
        confirmed = _has_l1_cleanup_confirmation(state, pending)
        if probe_status == "unconfirmed_cleanup" and not confirmed:
            static_round.persist_pre_check(
                root, state, pending, phase="l1_running", probe_cleanup_verified=False,
            )
            return _block_for_l1_cleanup(root, plan, state, pending)
        cleanup_ok = confirmed or receipt is None or receipt.get("cleanup_verified") is True
        audit_receipt = receipt
        if receipt and "measurement_id" in receipt:
            audit_receipt = {key: value for key, value in receipt.items() if key != "evidence"}
        l1_plan = static_round.committed_probe_plan(root, pending)
        if l1_plan is None:
            static_round.persist_pre_check(
                root, state, pending, now=now, phase="settled", verdict="INCONCLUSIVE",
                feedback=l1_gate.L1_FEEDBACK["INCONCLUSIVE"], basis="untrusted_handoff",
                allow_downstream=False, private_reason="invalid_committed_plan",
                device_executed=(receipt or {}).get("evidence", {}).get("device_executed") is True,
                probe_cleanup_verified=cleanup_ok, probe_receipt=audit_receipt,
                candidate_files=cand_files,
            )
            if not cleanup_ok:
                return _block_for_l1_cleanup(root, plan, state, pending)
            return _stop_static_round(root, plan, state, pending)
        if probe_status is None and cancelled_at is None:
            static_round.persist_pre_check(root, state, pending, phase="l1_running")
            return None

        finished_at = receipt["finished_at"] if receipt else now
        # Only a hard failure established before cancellation and both deadlines can reject.
        if (receipt and finished_at >= outer_deadline) or (
            receipt is None and probe_status == l1_worker.EXPIRED
        ):
            evidence = {"status": "expired"}
        elif (receipt and finished_at >= pc["l1_deadline"]) or (
            receipt is None and probe_status == l1_worker.TIMEOUT
        ):
            evidence = {"status": "timeout"}
        elif receipt:
            evidence = dict(receipt["evidence"])
            if probe_status in (l1_worker.TIMEOUT, l1_worker.EXPIRED):
                evidence["status"] = probe_status
        else:
            evidence = {
                "status": "inconclusive", "reason": "l1_probe_interrupted_cleanup_confirmed",
            }
        try:
            thresholds = _l1_manifest.thresholds(root, plan)
        except ValueError:
            if not cleanup_ok:
                return _block_for_l1_cleanup(root, plan, state, pending)
            return _stop_l1_integrity_error(
                root, plan, state, pending, l1_worker.INPUT_CHANGED, now,
            )
        verdict = l1_gate.evaluate_probe_evidence(
            l1_plan, evidence, candidate_files=cand_files,
            candidate_root=directory / plan["candidate_name"],
            thresholds=thresholds,
        )
        timely_failure = verdict["verdict"] == "FAIL" and (
            cancelled_at is None or finished_at < cancelled_at
        )
        if not timely_failure and (cancelled_at is not None or now >= outer_deadline):
            reason = "cancelled" if cancelled_at is not None else "session_ended"
            verdict = {
                "verdict": "INCONCLUSIVE", "feedback": l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                "basis": reason, "private_reason": reason, "allow_downstream": False,
                "device_executed": evidence.get("device_executed") is True,
            }
        pc = static_round.persist_pre_check(
            root, state, pending, now=now, phase="settled",
            verdict=verdict["verdict"], feedback=verdict["feedback"],
            basis=verdict["basis"], device_executed=verdict["device_executed"],
            allow_downstream=verdict["allow_downstream"], private_reason=verdict["private_reason"],
            hard_gate_reasons=verdict.get("hard_gate_reasons"),
            probe_cleanup_verified=cleanup_ok, probe_receipt=audit_receipt,
            candidate_files=cand_files,
        )

    static_round.retain_record(root, pending, candidate_files=cand_files)
    if not pc["probe_cleanup_verified"]:
        return _block_for_l1_cleanup(root, plan, state, pending)
    if pc["verdict"] == "FAIL":
        return _settle_pre_check_rejection(root, plan, state, pending, assess, pc["feedback"])
    if not pc["allow_downstream"]:
        return _stop_static_round(root, plan, state, pending)
    if owns_scan_lock and frozen and _predict_after_scan(plan, pc):
        return None
    return _dispatch_downstream_after_precheck(
        root, plan, state, pending, assess, outer_deadline
    )


def _predict_after_scan(plan, pc):
    return (pc.get("candidate_pre_check") == _screening.LEVEL
            and "mindie_screening" in plan.get("evaluation_settings", {})
            and not plan.get("box_round") and pc.get("s2") != "device")


def _wait_for_l1_static_deadline(root, relative, deadline, lock_deadline, assess):
    try:
        while (remaining := deadline - time.time()) > 0:
            time.sleep(min(remaining, 0.25))
            _, state = _control(root)
            pending = state["pending"] or {}
            pc = pending.get(static_round.PRE_CHECK) or {}
            if pending.get("path") != relative or pc.get("phase") != "l0_waiting":
                return status(root)
    except KeyboardInterrupt:
        reason = "Static check interrupted by operator"
    else:
        reason = None
    with _reacquire_session(root, lock_deadline):
        plan, state = _control(root)
        pending = state["pending"]
        if not pending or pending["path"] != relative:
            return status(root)
        result = _advance_l1_round(root, plan, state, pending, assess, cancel=reason)
        if result is not None:
            return result
    return status(root)


def _continue_l1_round(root, view, assess=None, *, cancel=None):
    observed = view["pending"]
    lock_deadline = time.monotonic() + view["remaining_seconds"]
    dispatch_args = None
    wait_l0_deadline = None
    with ExitStack() as scanner:
        with _reacquire_session(root, lock_deadline):
            plan, state = _control(root)
            pending = state["pending"]
            if not pending or pending["path"] != observed["path"]:
                return status(root)
            result = _advance_l1_round(root, plan, state, pending, assess, cancel=cancel)
            if result is not None:
                return result
            pc = pending[static_round.PRE_CHECK]
            if pc["phase"] == "l0_waiting":
                try:
                    directory = service_io.safe_path(root, pending["path"])
                    lock = service_io.safe_path(directory, static_round.SCAN_LOCK)
                    scanner.enter_context(file_lock(lock))
                except BlockingIOError:
                    return status(root)
                static_round.require_version(plan)
                inputs = static_round.inputs(root, plan, pending)
                options = static_round.scan_options(plan, pending)
                l0_deadline = pc["deadline"]
                if options.get("require_cleanup"):
                    pc = static_round.persist_pre_check(root, state, pending, scan_started=True)
                scan_pending = {**pending, static_round.PRE_CHECK: dict(pc)}
            elif pc["phase"] == "l1_running":
                dispatch_args = (
                    dict(pending),
                    pc["l1_deadline"],
                    min(pc["evaluation_deadline"], pc["search_deadline"]),
                )
        if dispatch_args is None:
            handoff = static_round.scan_handoff(
                inputs, l0_deadline, root / observed["path"] / "static-cancellation.json",
                options=options,
            )
            static_round.persist_l0_handoff(root, scan_pending, handoff)
            with _reacquire_session(root, lock_deadline):
                plan, state = _control(root)
                pending = state["pending"]
                if not pending or pending["path"] != observed["path"]:
                    return status(root)
                pc = pending[static_round.PRE_CHECK]
                handoff = handoff if pc["phase"] == "l0_waiting" else None
                result = _advance_l1_round(
                    root, plan, state, pending, assess, handoff=handoff, owns_scan_lock=True
                )
                if result is not None:
                    return result
                pc = pending[static_round.PRE_CHECK]
                if pc["phase"] == "l0_waiting":
                    wait_l0_deadline = l0_deadline
                elif pc["phase"] == "l1_running":
                    dispatch_args = (
                        dict(pending),
                        pc["l1_deadline"],
                        min(pc["evaluation_deadline"], pc["search_deadline"]),
                    )
            if pc["phase"] in ("settled", "l1_running") and _predict_after_scan(plan, pc):
                from ..executor.serving import _mindie

                _mindie.predict(root, plan, pending)

        if not observed.get("async_round"):
            scanner.close()
        if dispatch_args is not None:
            l1_worker.dispatch(root, *dispatch_args)
        if dispatch_args is not None or pc["phase"] == "settled":
            with _reacquire_session(root, lock_deadline):
                plan, state = _control(root)
                pending = state["pending"]
                if not pending or pending["path"] != observed["path"]:
                    return status(root)
                result = _advance_l1_round(root, plan, state, pending, assess)
                if result is not None:
                    return result
    if wait_l0_deadline is not None:
        return _wait_for_l1_static_deadline(
            root, observed["path"], wait_l0_deadline, lock_deadline, assess
        )
    return status(root)


def continue_static_round(root, view, assess=None, *, cancel=None):
    """Continue the submitted attempt, with the scan outside the Manager's lock."""
    observed = view.get("pending") or {}
    has_static = bool(observed.get("static_check"))
    has_l1 = bool(observed.get(static_round.PRE_CHECK)) and not has_static
    if (has_static or has_l1) and view.get("integrity_error"):
        return view
    if not has_static and not has_l1:
        if cancel is not None:
            raise ValueError("No waiting static check to cancel")
        return view
    if cancel is not None and not cancel.strip():
        raise ValueError("Record a reason to cancel the static check")
    if has_l1:
        result = _continue_l1_round(root, view, assess, cancel=cancel)
        if result.get("status") == "submitted":
            return async_round.wait_service_round(
                root, attempt_id=result["attempt_id"], submission=result,
            )
        return result
    lock_deadline = time.monotonic() + view["remaining_seconds"]
    with ExitStack() as scanner:
        with _reacquire_session(root, lock_deadline):
            plan, state = _control(root)
            pending = state["pending"]
            if not pending or pending["path"] != observed["path"]:
                return status(root)
            result = _advance_static_round(root, plan, state, pending, assess, cancel=cancel)
            if result is not None:
                return result
            try:
                directory = service_io.safe_path(root, pending["path"])
                lock = service_io.safe_path(directory, static_round.SCAN_LOCK)
                scanner.enter_context(file_lock(lock))
            except BlockingIOError:
                return status(root)
            static_round.require_version(plan)
            cand_files = static_round.candidate_files_for(root, plan, pending)
            static_round.retain_record(root, pending, candidate_files=cand_files)
            inputs = static_round.inputs(root, plan, pending)
            options = static_round.scan_options(plan, pending)
            deadline = pending["static_check"]["deadline"]
        report = static_round.scan_l0(
            inputs, deadline, root / observed["path"] / "static-cancellation.json",
            options=options, candidate_files=cand_files,
        )
        # The scanner lock binds this receipt to its original attempt even if recovery settled it.
        durable_write_json(directory / f"static-report-{uuid.uuid4().hex}.json", {
            "attempt_id": pending["attempt_id"],
            "snapshot_id": pending["static_check"]["snapshot_id"],
            "received_at": time.time(), "report": report,
        }, exclusive=True)
        with _reacquire_session(root, lock_deadline):
            plan, state = _control(root)
            pending = state["pending"]
            if not pending or pending["path"] != observed["path"]:
                return status(root)
            # A timer or cancellation may have committed while the scan was outside the lock.
            report = report if pending["static_check"]["status"] == "waiting" else None
            result = _advance_static_round(root, plan, state, pending, assess, report=report)
            if result is not None:
                return result
    return _wait_for_static_deadline(root, observed["path"], deadline, lock_deadline, assess)


def _wait_for_static_deadline(root, relative, deadline, lock_deadline, assess):
    # An incomplete report can be retried by recover while this caller waits for the same cutoff.
    try:
        while (remaining := deadline - time.time()) > 0:
            time.sleep(min(remaining, 0.25))
            _, state = _control(root)
            if (state["pending"] or {}).get("path") != relative:
                return status(root)
    except KeyboardInterrupt:
        reason = "Static check interrupted by operator"
    else:
        reason = None
    with _reacquire_session(root, lock_deadline):
        plan, state = _control(root)
        pending = state["pending"]
        if not pending or pending["path"] != relative:
            return status(root)
        return _advance_static_round(root, plan, state, pending, assess, cancel=reason)


def evaluate_round(root: Path, *, candidate: Path | None, hypothesis: str,
                   usage: Path | None, execute, assess, final=False, reason=None,
                   strategy=None, knowledge_refs=None, knowledge_abstain=False,
                   alternatives=None, selection_reason=None,
                   mechanism: dict | None = None, continue_after_final: str | None = None,
                   continuation_reason: str | None = None, mechanism_id=None,
                   direction_receipt=None) -> dict:
    with _locked(root):
        plan, state = _load(root)
        reserve = 0 if final else plan["final_reserve_seconds"]
        deadline = state["deadline"] - reserve
        continuation = None
        if continue_after_final is not None or continuation_reason is not None:
            if (final or not isinstance(continue_after_final, str) or not continue_after_final
                    or not isinstance(continuation_reason, str) or not continuation_reason.strip()):
                raise ValueError("Continuation requires a failed final ID and a separate reason")
            block = _ordinary_continuation_block_reason(root, plan, state, deadline - time.time())
            if block is not None:
                raise ValueError(f"Cannot continue campaign ({block})")
            if continue_after_final != Path(state["final"]["path"]).name:
                raise ValueError("Continuation must name the current failed final")
            continuation = {
                "after_final": continue_after_final, "reason": continuation_reason.strip(),
            }
        else:
            _active(state, reserve=reserve)
        count = len(state["rounds"])
        if final and (not count or (plan["round_mode"] == "exact"
                                   and count != plan["round_limit"])):
            raise ValueError("Finish every planned round before independent final evaluation")
        if final and plan["round_mode"] == "up_to" and not (reason or "").strip():
            raise ValueError("Record why search stopped before final evaluation")
        if not final and count >= plan["round_limit"]:
            raise ValueError("Round budget consumed, run independent final evaluation")
        diagnosis = {} if final else _diagnosis_reference(plan, state)
        if not final and (not isinstance(hypothesis, str) or not hypothesis.strip()):
            raise ValueError("Declare the round hypothesis before execution")
        if strategy is not None and (not isinstance(strategy, str) or not strategy.strip()):
            raise ValueError("Strategy must be a nonempty declaration")
        if alternatives is not None and (
            not isinstance(alternatives, list)
            or any(not isinstance(option, str) or not option.strip() for option in alternatives)
        ):
            raise ValueError("Each round alternative must be a nonempty declaration")
        if selection_reason is not None and (
            not isinstance(selection_reason, str) or not selection_reason.strip()
        ):
            raise ValueError("Selection reason must be a nonempty declaration")
        if knowledge_abstain and knowledge_refs is not None:
            raise ValueError("Declare --knowledge-ref or --no-knowledge-ref, not both")
        selection = None
        if knowledge_abstain:
            knowledge_refs, selection = [], "abstained"
        elif knowledge_refs is not None:
            selection = "selected" if knowledge_refs else "abstained"
        if knowledge_refs is not None:
            _validate_knowledge_refs(root, state["contexts"], knowledge_refs)
        # An opt-in direction policy binds the submission before anything is retained or run.
        direction = None if final else _admit_direction(
            plan, state, mechanism_id, direction_receipt)
        source = root / state["best"]["path"] if final else Path(candidate)
        if (source.is_symlink() or (plan["candidate_kind"] == "file"
                and (not source.is_file() or source.suffix != ".py"))
                or (plan["candidate_kind"] == "directory" and not source.is_dir())):
            raise ValueError("Candidate does not match the frozen input format")
        observations, usage_bytes = _usage_record(usage)
        parent = "final" if final else f"rounds/round-{count + 1:02d}"
        attempt_id = uuid.uuid4().hex
        relative = parent + "/attempt-" + attempt_id
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=False)
        if usage_bytes is not None:
            (directory / "agent-usage.json").write_bytes(usage_bytes)
        if final and state["best"]["kind"] == "candidate":
            # The independent final rechecks the mechanism bound to the selected round.
            mechanism = next((r.get("mechanism") for r in state["rounds"]
                              if r["candidate_id"] == state["best"]["candidate_id"]), None)
        mechanism_sha256 = None
        if mechanism is not None:
            atomic_write_json(directory / "mechanism.json", mechanism)
            mechanism_sha256 = digest(mechanism)
        fingerprint = candidates.retain(source, directory / plan["candidate_name"],
                                        plan.get("candidate_includes"))
        pending = {"kind": "final" if final else "round", "path": relative,
                   "candidate_id": state["best"].get("candidate_id", "baseline") if final
                   else f"candidate-{count + 1:03d}",
                   "hypothesis": hypothesis, "strategy": strategy,
                   "knowledge_refs": knowledge_refs,
                   **({"knowledge_selection": selection} if selection else {}),
                   "observations": observations,
                   **diagnosis,
                   "mechanism": mechanism, "mechanism_sha256": mechanism_sha256,
                   "candidate_sha256": fingerprint,
                   "contexts": list(state["contexts"]), "started_at": time.time()}
        if direction is not None:
            pending[direction_policy.STATE_KEY] = direction
        if alternatives:
            pending["alternatives"] = list(alternatives)
        if selection_reason is not None:
            pending["selection_reason"] = selection_reason
        if not final and static_round.enabled(plan):
            pending["attempt_id"] = attempt_id
        policy = plan.get("round_execution", {})
        if not final and (policy.get("async_overlap") or policy.get("box", "off") != "off"):
            pending.update(
                attempt_id=attempt_id, round_number=count + 1,
                async_round=policy["async_overlap"],
                parent_sha256=state["best"]["sha256"],
                evaluation_deadline=min(deadline, time.time() + plan["evaluation_timeout_seconds"]),
            )
        static_round.begin(root, plan, pending, deadline)
        if continuation is not None:
            if time.time() >= deadline:
                shutil.rmtree(directory)
                raise ValueError("Cannot continue campaign (search_time_exhausted)")
            pending["continuation"] = continuation
            state["state"] = "active"
            state.pop("settled_at", None)
            state.pop("stop_reason", None)
        state["pending"] = pending
        if final:
            _advance_direction(plan, state)
            state["stop_reason"] = reason or "fixed_round_budget_completed"
            if plan.get("allow_final_continuation"):
                pending["selected_at_final"] = dict(state["best"])
        diagnosis_trace.save_state(root, state, durable_write_json)
        if static_round.has_check(pending):
            static_round.retain_record(root, pending)
            return status(root)
        if pending.get("async_round"):
            return async_round.submit(root, pending)
        if not final:
            agent_trace.observe_evaluation_start(root, attempt_id)
        execution = _ordinary_execution(root, directory, plan, deadline, execute)
        return _settle(root, plan, state, pending, execution, assess)


def _ordinary_execution(root, directory, plan, deadline, execute):
    """Collect exactly one execution receipt, including after coordinator interruption."""
    try:
        from ..executor.serving import packaged_runtime

        execution = packaged_runtime.execute_ordinary(root, directory, plan, deadline, execute)
    except (Exception, SystemExit) as error:
        # A completed child may have persisted its receipt before the caller
        # failed. Collect it without launching the same candidate again.
        path = directory / "execution/execution.json"
        atomic_write_json(directory / "coordinator-error.json", {
            "type": _type_name(error), "error": str(error)})
        if path.is_file():
            execution = json.loads(path.read_text(encoding="utf-8"))
        else:
            execution = {"status": "error", "returncode": None,
                         "coordinator_error": str(error), "cleanup_verified": None}
            if _type_name(error) == "SystemExit":
                execution["coordinator_error_type"] = "SystemExit"
            # No receipt does not prove termination. The resulting blocked
            # session cannot launch more work or claim device cleanup.
            path.parent.mkdir(exist_ok=True)
            atomic_write_json(path, execution)
    return execution


def read_session_records(root: Path) -> tuple[dict, dict, dict]:
    """Read one validated state for status, dashboard and reconstructable summaries."""
    plan, state = _load(root, read_only=True)
    summary = _summary(root, plan, state)
    if service_io.is_service_record(plan):
        from ..records import service_observations

        state = service_observations.selection_view(state, state["attempts"])
    return plan, state, summary


def observe_service_records(
    root: Path, *, search_only: bool = False,
) -> tuple[dict, dict, dict, dict[str, dict | None]]:
    """Read validated service records. Search-only summaries omit profiling and admission."""
    plan, state = _control(root)
    if not service_io.is_service_record(plan):
        raise ValueError("Expected service instance campaign records")
    captures: dict[str, dict | None] = {}
    active, state = _service_load(root, plan, state, read_only=True, observed_contexts=captures)
    if search_only:
        # Capturing search history must not revalidate backfills or run a final-admission check.
        stage = stages.report(active, state, _service_deadline(state) - time.time())
        summary = {"planned_rounds": active["round_limit"], **_service_final_view(state, stage)}
        return plan, state, summary, captures
    summary = _service_summary(root, active, state)
    if state["state"] == "blocked":
        summary["blocked_action"] = _blocked_service_action(state)
    return plan, state, summary, captures


def _recovery_snapshot(root, gate):
    return attempt_recovery.retained(
        root, {"path": gate["path"], "sha256": gate["recovery_sha256"]}, gate["attempt"]
    )


def _record_recovery_snapshot(root, state, attempt, launches, blocked, *, receipt_present):
    reference = attempt_recovery.capture(root, attempt, launches, receipt_present)
    if blocked:
        state["state"] = "blocked"
        state["cleanup_unconfirmed"] = {
            "attempt": attempt, "path": reference["path"],
            "recovery_sha256": reference["sha256"],
            "stages": [entry["stage"] for entry in blocked],
        }
    return reference


def _reject_frozen_attempt(root, plan, state, error):
    pending = state["pending"]
    if (result := _recover_l1_input_refusal(root, plan, state)) is not None:
        return result
    state["integrity_error"] = str(error)
    with ExitStack() as owner:
        if check := pending.get("static_check"):
            from ._round_worker import LOCK

            state["state"] = "blocked"
            if check["status"] == "waiting":
                static_round.persist(root, state, pending, "input_changed", time.time())
            try:
                lock = service_io.safe_path(root, pending["path"] + "/" + LOCK)
                owner.enter_context(file_lock(lock))
            except BlockingIOError:
                # The worker can still publish execution or launch evidence.
                durable_write_json(root / "state.json", state)
                return status(root)
        elif pc := pending.get(static_round.PRE_CHECK):
            from ._round_worker import LOCK

            state["state"] = "blocked"
            if (pc["phase"] == "settled" and pc["verdict"] == "INCONCLUSIVE"
                    and not pc["allow_downstream"] and pc["probe_cleanup_verified"]):
                static_round.retain_record(root, pending)
                return _stop_static_round(root, plan, state, pending)
            if pc["phase"] == "l0_waiting":
                static_round.persist_pre_check(
                    root, state, pending, now=time.time(), phase="settled",
                    verdict="INCONCLUSIVE", feedback=l1_gate.L1_FEEDBACK["INCONCLUSIVE"],
                    basis="input_changed", device_executed=False,
                    allow_downstream=False, private_reason="input_changed",
                )
            directory = service_io.safe_path(root, pending["path"])
            try:
                owner.enter_context(l1_worker.stopped(directory))
                owner.enter_context(file_lock(service_io.safe_path(directory, LOCK)))
            except BlockingIOError:
                durable_write_json(root / "state.json", state)
                return status(root)
        return _settle_frozen_attempt(root, plan, state, pending)


def _settle_frozen_attempt(root, plan, state, pending):
    attempt = pending["path"]
    path = root / attempt / "execution/execution.json"
    try:
        execution = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        execution = None
    if not isinstance(execution, dict):
        execution = None
    if state.get("cleanup_unconfirmed") is None:
        receipt_present = execution is not None
        launches = attempt_recovery.scan(root, attempt, receipt_present=receipt_present)
        blocked = attempt_recovery.unconfirmed(root, state, attempt, launches)
        if blocked:
            _record_recovery_snapshot(
                root, state, attempt, launches, blocked, receipt_present=receipt_present
            )
    if plan.get("schema_version") == 4:
        from . import _sequential_project as sequential

        return sequential._settle(root, plan, state, execution)
    return _settle(root, plan, state, pending, execution, None)


def _interrupted(root, plan, state, pending, reference):
    record = static_round.sanitize_record({
        **pending, "execution": None, "execution_sha256": None, "elapsed_seconds": None,
        "assessment": {"status": "interrupted", "verdict": "INCONCLUSIVE", "score": None,
                       "reason": "Coordinator stopped before retaining an execution receipt"},
        "recovery": reference,
        "selection": {"outcome": "interrupted", "metric": plan["selection"]["metric"],
                      "score": None, "best_score_before": state["best"]["score"]},
        "best_after": dict(state["best"]),
    })
    if pending["kind"] == "round":
        state["rounds"].append(record)
    else:
        state.setdefault("final_attempts", []).append(record)
    return _publish_attempt(root, plan, state, record)


def _recover_attempt(root, plan, state, assess, *, manual):
    pending = state["pending"]
    gate = state.get("cleanup_unconfirmed")
    if gate is not None and gate.get("stage") == "l1_probe":
        return _confirm_l1_cleanup(root, plan, state, pending, gate, manual=manual)
    attempt = gate["attempt"] if gate else pending["path"]
    path = root / attempt / "execution/execution.json"
    receipt_present = pending is not None and path.is_file()
    earlier = list(_recovery_snapshot(root, gate)["launches"]) if gate else []
    for reference in state.get("recovery_confirmations", ()):
        if reference["attempt"] == attempt:
            earlier.extend(attempt_recovery.retained(root, reference, attempt)["launches"])
    launches = attempt_recovery.scan(
        root, attempt, receipt_present=receipt_present, earlier=earlier,
    )
    blocked = attempt_recovery.unconfirmed(root, state, attempt, launches)
    policy = plan.get("round_execution", {})
    if policy.get("box", "off") != "off":
        if any(entry["observation"] == "live" for entry in launches):
            raise ValueError("A packaged evaluation is still running")
        from ..executor.serving.packaged import recover_attempt

        recover_attempt(root, attempt, policy)
    if gate is None and (blocked or not receipt_present):
        reference = _record_recovery_snapshot(
            root, state, attempt, launches, blocked, receipt_present=receipt_present
        )
        if not receipt_present:
            return _interrupted(root, plan, state, pending, reference)
        durable_write_json(root / "state.json", state)
        return status(root)
    if gate is not None:
        if blocked and not manual:
            return status(root)
        if any(entry["observation"] == "unreadable_directory" for entry in blocked):
            raise ValueError("Cannot confirm cleanup until the launch directory is readable")
        attempt_recovery.confirm(root, state, gate, launches, blocked, manual=manual)
        del state["cleanup_unconfirmed"]
        state.pop("settled_at", None)
        state["state"] = "active"
        # Persist the release before assessment can create a new launch record.
        durable_write_json(root / "state.json", state)
        if pending is None:
            atomic_write_json(root / "summary.json", _summary(root, plan, state))
            return status(root)
        if not receipt_present:
            return _interrupted(root, plan, state, pending, {
                "path": gate["path"], "sha256": gate["recovery_sha256"],
            })
    execution = json.loads(path.read_text(encoding="utf-8"))
    if pending.get("mechanism") is not None or pending.get("mechanism_sha256") is not None:
        # An interrupted attempt cannot prove which declaration was bound to execution.
        pending = {**pending, "mechanism": None, "mechanism_sha256": None,
                   "mechanism_unverified_after_recovery": True}
    return _settle(root, plan, state, pending, execution, assess)


def recover(root: Path, assess, *, confirm_domain_empty=False, cancel_static_check=None,
            cleanup_receipt=None) -> dict:
    with _locked(root):
        control_plan, control = _control(root)
        if async_round.live_async_pending(root, control):
            raise ValueError("An async round is running. Wait for it to settle before recovery.")
        if cleanup_receipt is not None:
            from ._service_search import reconcile_resident_owner

            if reconcile_resident_owner(root, cleanup_receipt) is None:
                raise ValueError("No packaged Box owner needs reconciliation")
        if static_round.enabled(control_plan):
            static_round.reap_abandoned(root)
        if control["state"] == "blocked" and (error := control.get("integrity_error")):
            if static_round.has_check(control["pending"]):
                return _reject_frozen_attempt(root, control_plan, control, error)
            return status(root)
        try:
            plan, state = _load(root)
        except _FrozenInputError as error:
            if control["pending"] is None:
                raise
            return _reject_frozen_attempt(root, control_plan, control, error)
        if cancel_static_check is not None and not static_round.has_check(state["pending"]):
            raise ValueError("No waiting static check to cancel")
        if confirm_domain_empty and not state.get("cleanup_unconfirmed"):
            raise ValueError("No interrupted cleanup is awaiting confirmation")
        if state["pending"] is None and not state.get("cleanup_unconfirmed"):
            policy = plan.get("round_execution", {})
            if policy.get("box", "off") != "off" and state["state"] == "blocked":
                from ..executor.serving.packaged import retire

                if not retire(root, policy):
                    raise ValueError("Packaged service retirement is unconfirmed")
            static_round.repair_reports(root, plan, state)
            atomic_write_json(root / "summary.json", _summary(root, plan, state))
            return status(root)
        if static_round.has_check(state["pending"]) and not state.get("cleanup_unconfirmed"):
            return status(root)
        return _recover_attempt(root, plan, state, assess, manual=confirm_domain_empty)


def _service_initialize(root, plan):
    from .. import executor

    executor.validate_service_settings(plan["evaluation_settings"])
    if (
        type(plan["round_limit"]) is not int
        or plan["round_limit"] < 1
        or (
            plan["round_mode"] not in ("up_to", "exact")
            or not service_io.positive_number(plan["max_seconds"])
            or not service_io.positive_number(plan["evaluation_timeout_seconds"])
            or not service_io.positive_number(plan["final_reserve_seconds"])
            or plan["final_reserve_seconds"] >= plan["max_seconds"]
        )
    ):
        raise ValueError("Invalid service campaign round/time budget")
    started = time.time()
    if config := plan.get(static_round.CONFIG):
        config["baseline_id"] = candidates.identity(root / plan["baseline_path"])
    state = {
        **(stages.initialize(plan) if plan.get("stage_transitions") else {}),
        "schema_version": 2,
        "protocol_id": plan["evaluation_settings"]["protocol_id"],
        "state": "needs_baseline",
        "started_at": started,
        "deadline": started + plan["max_seconds"],
        "pending": None,
        "rounds": [],
        "attempts": [],
        "contexts": [],
        "recovery_events": [],
        "reference_epoch": 0,
        "protocol_path": "frozen/protocol",
        "conditions": plan["evaluation_settings"]["conditions"],
        "requires_current_conditions_acceptance": False,
        "accepted_attempt_ids": [],
        "initial_reference": None,
        "comparison_parent": None,
        "best": None,
        "final": None,
        "stop_reason": None,
        "stagnation": {"consecutive": 0, "notified": False, "events": []},
    }
    if "reference_guard" in plan.get("comparison", {}):
        state.update(reference_guard_state=None, reference_block_reason=None)
    atomic_write_json(root / "plan.json", plan)
    atomic_write_json(
        root / "campaign.json",
        {
            "campaign_id": root.name,
            "managed_optimization": True,
            "protocol_id": state["protocol_id"],
            **({"profiler": plan["profiler"]} if "profiler" in plan else {}),
            "diagnosis_required": plan.get("diagnosis_required", False),
            **({"box_round": plan["box_round"]} if "box_round" in plan else {}),
            **service_io.execution_plan_view(plan),
            **({"ranking_policy": plan["ranking_policy"]} if "ranking_policy" in plan else {}),
            **({"ranking_policy_source": plan["ranking_policy_source"]}
               if "ranking_policy_source" in plan else {}),
            **({"analysis_policy": plan["analysis_policy"]} if "analysis_policy" in plan else {}),
            **({"analysis_policy_source": plan["analysis_policy_source"]}
               if "analysis_policy_source" in plan else {}),
            **({"allow_final_continuation": True} if plan.get("allow_final_continuation") else {}),
            **({static_round.CONFIG: config} if config else {}),
            **({static_round.LEVEL_KEY: plan[static_round.LEVEL_KEY]}
               if static_round.LEVEL_KEY in plan else {}),
        },
    )
    atomic_write_json(root / "state.json", state)
    return _service_status(root, plan, state)


_SERVICE_RUNTIME_ERRORS = {
    "runtime_version_mismatch": (
        "Runtime package version changed; use the recorded version to resume"
    ),
    "runtime_identity_missing": (
        "Service session has no recorded runtime identity; use its verified original deployment"
    ),
    "runtime_identity_mismatch": "Service runtime build changed; use its frozen runtime to resume",
}


def _service_runtime_reason(plan):
    from inferrsi import __version__

    from ._runtime import session_runtime_digest

    if plan.get("runtime_version") != __version__:
        return "runtime_version_mismatch"
    if "runtime_identity" not in plan:
        return "runtime_identity_missing"
    if plan["runtime_identity"] != session_runtime_digest():
        return "runtime_identity_mismatch"
    return None


_LEGACY_PARENT_ONLY = "legacy_parent_only_plan"


def _service_read_only_reason(plan):
    if plan.get("stage_parent_only"):
        return _LEGACY_PARENT_ONLY
    return _service_runtime_reason(plan)


def _require_writable_service(plan):
    reason = _service_read_only_reason(plan)
    if reason == _LEGACY_PARENT_ONLY:
        raise ValueError(
            "Cannot continue a frozen stage_parent_only plan; "
            "start a new campaign with dual references"
        )
    if reason is not None:
        raise ValueError(_SERVICE_RUNTIME_ERRORS[reason])


def _retained_service_plan(root, plan, state):
    from ..executor.serving._plan import validate_retained_service_protocol

    validate_retained_service_protocol(root, plan, state["protocol_path"])
    return stages.active_plan(root, plan, state)


def _service_load(root, plan, state, *, read_only=False, observed_contexts=None):
    from .. import executor
    from ..records import service_observations

    if not read_only:
        _require_writable_service(plan)
    executor.validate_service_settings(plan["evaluation_settings"])
    active_plan = _retained_service_plan(root, plan, state)
    if plan.get(static_round.LEVEL_KEY) == "multistage":
        stages.validate_screening(active_plan["evaluation_settings"])
    executor.validate_service_conditions(
        state["conditions"], adapter=active_plan["evaluation_settings"].get("box_adapter")
    )
    candidates.members(service_io.safe_path(root, plan["baseline_path"]))
    diagnoses = _diagnosis_index(state)
    for attempt in state["attempts"]:
        if not service_observations.matches_control(root, attempt):
            raise ValueError("Retained attempt and control record disagree")
        if reference := attempt.get("box_recovery"):
            attempt_recovery.retained_box(root, reference, attempt["path"], attempt["attempt_id"])
        if attempt["kind"] == "round":
            _check_activity_diagnosis(plan, diagnoses, attempt)
        if attempt.get("knowledge_refs"):
            submitted = {ref["path"]: ref for ref in attempt.get("contexts", ())}
            known = {context["path"]: context for context in state["contexts"]}
            for citation in attempt["knowledge_refs"]:
                path = citation.partition("#")[0]
                if path not in submitted or submitted[path] != known.get(path):
                    raise ValueError(
                        "Cited knowledge receipt is absent from the attempt snapshot"
                    )
    for attempt in state.get("unrun_attempts", ()):
        if not service_observations.matches_control(root, attempt):
            raise ValueError("Retained static-only attempt and control record disagree")
    for context in state["contexts"]:
        path = context["path"]
        try:
            retained = service_io.read(service_io.safe_path(root, path))
            decision_capture.check_service(context, retained)
            indexer_ranking.check_context_ranking(plan, retained)
            _check_context_diagnosis(plan, diagnoses, context, retained)
        except (OSError, ValueError):
            if observed_contexts is None:
                raise
            retained = None
        if observed_contexts is not None:
            observed_contexts[path] = retained
    level = static_round.effective_level(plan)
    default_cleanup_stage = None if level in ("l1", _screening.LEVEL) else "runtime"
    for event in state["recovery_events"]:
        if event["kind"] == "cleanup_inspection":
            proof = service_io.read(service_io.safe_path(root, event["path"]))
            if (
                proof["attempt_id"] != event["attempt_id"]
                or proof.get("cleanup_complete") is not True
                or event.get("stage", default_cleanup_stage) not in ("l1", "runtime")
            ):
                raise ValueError("Retained cleanup inspection is incomplete")
            if "box_recovery" in event:
                attempt_recovery.retained_box(
                    root, event["box_recovery"], event["attempt_path"], event["attempt_id"],
                )
    if state["best"] is not None:
        candidates.members(service_io.safe_path(root, state["best"]["path"]))
    guard = plan.get("comparison", {}).get("reference_guard")
    if guard and not guard.get("disabled") and state["initial_reference"] is not None:
        ledger = state.get("reference_guard_state") or {}
        initial = state["initial_reference"]
        rounds = {attempt["round_number"] for attempt in state["attempts"]
                  if attempt["kind"] == "round"
                  and attempt["reference_epoch"] == ledger.get("epoch")
                  and attempt["assessment"]["verdict"] in ("PASS", "FAIL")}
        if (ledger.get("epoch") != initial["reference_epoch"]
                or not service_io.finite_number(ledger.get("established_at"))
                or ledger.get("settled_rounds_in_epoch") != len(rounds)
                or ("short_check" in guard and (
                    not ledger.get("short_check_anchor")
                    or ledger["short_check_anchor"] != initial.get("short_check_anchor")
                ))):
            raise ValueError("Incompatible reference guard ledger")
    return active_plan, state


def _service_profiling(root, attempt, *, published=None):
    from .. import executor
    from . import _service_backfill as service_backfill

    profile = (
        published
        or service_backfill.latest(root, attempt)
        or executor.read_service_attempt_profile(root, attempt)
    )
    if not profile:
        return {"available": False}
    view = {"available": True, "result": profile["result"], "artifacts": profile["artifacts"]}
    if "profile_evidence" in profile and service_io.read(root / "plan.json").get("profiler"):
        view["capture_id"] = profile["profile_evidence"]["capture_id"]
    return view


def _service_round_view(root, attempt, *, profiling=None):
    from ..records import service_observations

    if attempt["kind"] == "round":
        if profiling is None:
            profiling = _service_profiling(root, attempt)
        return {**service_observations.display(root, attempt), "profiling": profiling}
    return attempt


def _service_account_capture(root, state, pending, execution):
    from .. import executor

    capture = execution.get("capture")
    attempt_id = pending["attempt_id"]
    if (
        not isinstance(capture, dict)
        or capture.get("id") != attempt_id
        or not isinstance(execution.get("binding"), dict)
        or execution["binding"].get("attempt_id") != attempt_id
        or not service_io.finite_number(capture.get("started_at"))
    ):
        return
    ledger = state.setdefault("profiling_accounting", {})
    if attempt_id not in ledger:
        ledger[attempt_id] = {
            "started_at": capture["started_at"],
            "elapsed_seconds": executor.service_capture_elapsed(root, pending, execution),
        }


def _service_deadline(state):
    entries = state.get("profiling_accounting", {}).values()
    return state["deadline"] + sum(entry["elapsed_seconds"] for entry in entries)


def _service_continuation_block_reason(root, plan, state, reference_reason, *, budget_time):

    if plan.get("allow_final_continuation") is not True or plan["round_mode"] != "up_to":
        return "continuation_not_enabled"
    if state["pending"] is not None:
        return "unresolved_attempt_or_pause"
    if any(attempt.get("continuation") for attempt in state["attempts"]):
        return "continuation_already_used"
    final = state["final"]
    if (
        state["state"] != "completed"
        or state.get("terminal_inconclusive")
        or final is None
        or final["kind"] != "final"
        or final["assessment"]["verdict"] != "FAIL"
        or final["execution"].get("status") != "completed"
        or final not in state["attempts"]
    ):
        return "completed_failed_final_required"
    if not _service_cleanup_confirmed(root, state, final):
        return "failed_final_cleanup_unverified"
    if reference_reason is not None:
        return reference_reason
    if plan.get("diagnosis_required") and not _diagnosis(state):
        return "missing_bottleneck_diagnosis"
    if len(state["rounds"]) >= plan["round_limit"]:
        return "round_budget_exhausted"
    if budget_time >= _service_deadline(state) - plan["final_reserve_seconds"]:
        return "search_time_exhausted"
    return evaluator.service_settlement_reason(
        root, plan, state, final, operator=stages.operator_verifier(plan),
    )


def _service_final_attempts(state):
    return [
        {
            "attempt_id": attempt["attempt_id"],
            "candidate_id": attempt["candidate_id"],
            "revision": attempt["revision"],
            "verdict": attempt["assessment"]["verdict"],
            "reason": attempt["assessment"]["reason"],
            "observation": attempt["path"] + "/observation.json",
            **({key: attempt[key] for key in ("stage_id", "reference_epoch", "stage_protocol",
                                               "protocol_id", "stage_scope")}
               if "stage_id" in attempt else {}),
        }
        for attempt in state["attempts"] if attempt["kind"] == "final"
    ]


def _service_selected_evidence_reason(root, plan, state, *, starting_epoch=False):

    if (
        state["initial_reference"] is None or state["comparison_parent"] is None
        or state["best"] is None and not starting_epoch
    ):
        return "missing_baseline_reference"
    if state["best"] is not None and "parent_reference_at_acceptance" not in state["best"]:
        return "unverifiable_selected_attempt_binding"
    return evaluator.service_references_reason(
        root, plan, state, None if plan.get("stage_parent_only") else state["initial_reference"],
        state["comparison_parent"], state["best"], operator=stages.operator_verifier(plan),
    )


def _service_final_reference_reason(root, plan, state):
    blocked = _service_read_only_reason(plan)
    if blocked is not None:
        return blocked
    if state.get("reference_block_reason"):
        return state["reference_block_reason"]
    if stages.next_stage(state):
        return "mandatory_stage_pending"
    if "stage_id" in state and not state["accepted_attempt_ids"]:
        return "missing_current_conditions_acceptance"
    if state["requires_current_conditions_acceptance"] or (
        state["reference_epoch"] > 0
        and (
            state["best"] is None
            or state["best"]["attempt_id"] not in state["accepted_attempt_ids"]
            or state["best"]["reference_epoch"] != state["reference_epoch"]
        )
    ):
        return "missing_current_conditions_acceptance"
    return _service_selected_evidence_reason(root, plan, state)


def _service_close_exhausted(root, plan, state):
    if "stage_id" not in state or state["pending"] or state["state"] == "completed":
        return False
    if state["attempts"] and not _service_cleanup_confirmed(root, state, state["attempts"][-1]):
        return False
    deadline = _service_deadline(state)
    now = time.time()
    if now >= deadline:
        reason = "deadline_exhausted"
    elif (stages.next_stage(state) or not state["accepted_attempt_ids"]) and (
        now >= deadline - plan["final_reserve_seconds"]
        or sum(r["terminal"] for r in state["rounds"]) >= plan["round_limit"]
    ):
        reason = ("mandatory_stage_pending" if stages.next_stage(state)
                  else "missing_current_conditions_acceptance")
    else:
        return False
    state.update(state="completed", terminal_inconclusive=reason, stop_reason=reason)
    return True


def _service_final_reason(plan, state, reference_reason, *, budget_time=None):
    if state.get("terminal_inconclusive"):
        return state["terminal_inconclusive"]
    if reference_reason is not None:
        return reference_reason
    if state["pending"] is not None or state["state"] != "active":
        return "unresolved_attempt_or_pause"
    completed = sum(item["terminal"] for item in state["rounds"])
    if not completed or plan["round_mode"] == "exact" and completed != plan["round_limit"]:
        return "incomplete_round_policy"
    if (time.time() if budget_time is None else budget_time) >= _service_deadline(state):
        return "deadline_exhausted"
    return None


def _blocked_service_action(state: dict) -> str:
    if state["pending"] is not None:
        return static_round.recovery_action(state["pending"])
    if state.get("reference_block_reason") in reference_guard.STALE_REFERENCES:
        return "refresh_stale_references"
    if state.get("reference_block_reason") == reference_guard.REFERENCE_CHECK_UNAVAILABLE:
        return "investigate_then_explicit_retry_or_refresh"
    return "investigate_then_explicit_retry_or_resume"


def _service_attempt_comparable(attempt: dict) -> bool:
    execution = attempt.get("execution")
    assessment = attempt.get("assessment") or {}
    if (
        not isinstance(execution, dict)
        or execution.get("qualification") == "search_only"
        or attempt.get("kind") == "search"
        or execution.get("status") != "completed"
    ):
        return False
    # Service assessments carry no top-level score; gate via performance + non-empty measurements.
    measurements = execution.get("measurements")
    return (
        assessment.get("status") == "completed"
        and assessment.get("verdict") in ("PASS", "FAIL")
        and assessment.get("quality_passed") is not False
        and isinstance(measurements, dict)
        and bool(measurements.get("values"))
        and isinstance(assessment.get("performance"), dict)
    )


def _service_settled_rounds(state: dict) -> list[SettledRound]:
    attempts_by_id = {
        item["attempt_id"]: item
        for item in state.get("attempts", ())
        if item.get("kind") == "round"
    }
    settled = []
    for slot in state.get("rounds", ()):
        if not slot.get("terminal"):
            continue
        number = slot["number"]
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
        settled.append(
            SettledRound(
                round_number=number,
                diagnosis_id=last.get("diagnosis_id"),
                reference_epoch=slot.get("reference_epoch", last.get("reference_epoch")),
                comparable=any(_service_attempt_comparable(item) for item in round_attempts),
                promoted=any(bool(item.get("selected")) for item in round_attempts),
                search_only=search_only,
            )
        )
    return settled


def _service_status(root, plan, state):
    from ..records import service_observations

    reference_reason = _service_final_reference_reason(root, plan, state)
    now = time.time()
    reason = _service_final_reason(plan, state, reference_reason, budget_time=now)
    continuation_reason = _service_continuation_block_reason(
        root, plan, state, reference_reason, budget_time=now,
    )
    remaining = max(0, _service_deadline(state) - now)
    blocked_action = _blocked_service_action(state) if state["state"] == "blocked" else None
    if reference_reason == _LEGACY_PARENT_ONLY:
        reason = continuation_reason = _LEGACY_PARENT_ONLY
        next_action = "start_new_dual_reference_campaign"
    elif continuation_reason is None:
        next_action = "continue_search_after_failed_final"
    elif state["state"] == "completed" and not state["pending"]:
        next_action = "completed"
    elif reason == "runtime_version_mismatch":
        next_action = "use_recorded_runtime_version"
    elif reason in _SERVICE_RUNTIME_ERRORS:
        next_action = "restore_frozen_runtime"
    elif state["state"] == "needs_baseline":
        next_action = "campaign_baseline"
    elif blocked_action is not None:
        next_action = blocked_action
    elif state["pending"]:
        if state["pending"].get("async_round"):
            live = async_round.worker_state(root, state["pending"]) == "running"
            next_action = "wait_for_pending_round" if live else "recover_pending_round"
        else:
            next_action = static_round.recovery_action(state["pending"])
    elif state["state"] == "paused":
        next_action = "resume_after_recorded_analysis"
    elif stages.due(state):
        next_action = "switch_evaluation_stage"
    elif (plan.get("diagnosis_required") and not _diagnosis(state)
          and _next_knowledge_round(plan, state) <= plan["round_limit"]):
        next_action = "record_bottleneck_diagnosis"
    elif state["requires_current_conditions_acceptance"]:
        next_action = "submit_current_conditions_candidate"
    elif len(state["rounds"]) >= plan["round_limit"]:
        next_action = "independently_retest_selected_candidate_with_final"
    else:
        next_action = "edit_candidate_and_submit_round"
    diagnosis = _diagnosis(state)
    read_only_service = (
        reference_reason == _LEGACY_PARENT_ONLY
        or reason in _SERVICE_RUNTIME_ERRORS
        or _service_read_only_reason(plan) is not None
    )
    guidance = build_retrieval_guidance(
        _service_settled_rounds(state),
        knowledge_allowed=plan.get("knowledge_allowed") is not False,
        state=state["state"],
        pending=state["pending"],
        blocked=(
            blocked_action is not None
            or read_only_service
            or remaining <= 0
            or stages.due(state) is not None
        ),
        diagnosis_required=bool(plan.get("diagnosis_required")),
        active_diagnosis_id=diagnosis["id"] if diagnosis else None,
        reference_epoch=state.get("reference_epoch"),
        # Service Find has no Case hits. Status cannot verify an external channel.
        suggest_retrieval=False,
    )
    finals = _service_final_attempts(state)
    latest = [_service_round_view(root, attempt) for attempt in state["attempts"][-1:]]
    state = service_observations.selection_view(state, latest)
    return {
        "session": str(root),
        "evaluation_mode": "service_reuse",
        **service_io.execution_plan_view(plan),
        "state": state["state"],
        "next_action": next_action,
        **({"blocked_action": blocked_action} if blocked_action is not None else {}),
        "recorded_runtime_version": plan.get("runtime_version"),
        **({"read_only": True} if reference_reason == _LEGACY_PARENT_ONLY else {}),
        "can_finalize": reason is None,
        "can_continue": continuation_reason is None,
        "continuation_block_reason": continuation_reason,
        "final_block_reason": reason,
        "completed_rounds": sum(item["terminal"] for item in state["rounds"]),
        "allocated_rounds": len(state["rounds"]),
        "round_limit": plan["round_limit"],
        **{k: plan[k] for k in ("baseline_rule", "s4_policy") if k in plan},
        **stages.report(plan, state, remaining),
        "remaining_seconds": remaining,
        "remaining_search_seconds": max(0, remaining - plan["final_reserve_seconds"]),
        "round_mode": plan["round_mode"],
        "working_candidate": plan["working_candidate"],
        "best": state["best"],
        "no_candidate_selected": (
            state["best"] is not None and state["best"]["candidate_id"] == "baseline"
        ),
        "pending": static_round.public(state["pending"]),
        **(
            {
                "progress": async_round.read_progress(
                    root, state["pending"]["path"], state["pending"]["attempt_id"],
                )
            }
            if state["pending"] and state["pending"].get("async_round")
            else {}
        ),
        "reference_epoch": state["reference_epoch"],
        "initial_reference": state["initial_reference"],
        "comparison_parent": state["comparison_parent"],
        "requires_current_conditions_acceptance": state["requires_current_conditions_acceptance"],
        **_service_guard_view(state),
        **({"stop_reason": state["stop_reason"]} if state.get("stop_reason") else {}),
        "conditions": state["conditions"],
        "accepted_attempt_ids": state["accepted_attempt_ids"],
        "stagnation": state["stagnation"],
        "final": state["final"],
        "final_attempts": finals,
        "latest_observation": static_round.latest(state, "attempts"),
        "diagnosis": diagnosis,
        **({"retrieval_guidance": guidance} if guidance is not None else {}),
        "summary": str(root / "summary.json"),
    }


def _service_final_view(state, stage):
    last_final = state["final"]
    current_final = (last_final if last_final and not state.get("terminal_inconclusive")
                     and last_final["reference_epoch"] == state["reference_epoch"] else None)
    return {
        "final_assessment": stage.get(
            "stage_final", current_final["assessment"] if current_final else None),
        **({"retained_final_attempt_id": last_final["attempt_id"] if last_final else None}
           if stage else {}),
        "current_final_attempt_id": stage.get(
            "stage_final_attempt_id", current_final["attempt_id"] if current_final else None),
    }


def _service_summary(root, plan, state, *, attempts=None, budget_time=None):
    from ..records import service_observations

    if attempts is None:
        attempts = [_service_round_view(root, attempt) for attempt in state["attempts"]]
    reason = (
        state.get("terminal_inconclusive") if state["state"] == "completed" and not state["pending"]
        else _service_final_reason(
            plan, state, _service_final_reference_reason(root, plan, state),
            budget_time=budget_time,
        )
    )
    state = service_observations.selection_view(state, attempts)
    stage = stages.report(plan, state, _service_deadline(state) - (
        time.time() if budget_time is None else budget_time))
    return {
        "schema_version": 2,
        "evaluation_mode": "service_reuse",
        "task": plan["task"],
        "condition": plan["condition"],
        "state": state["state"],
        **service_io.execution_plan_view(plan),
        **_service_guard_view(state),
        **stage,
        **{k: plan[k] for k in ("baseline_rule", "s4_policy") if k in plan},
        "planned_rounds": plan["round_limit"],
        "completed_rounds": sum(item["terminal"] for item in state["rounds"]),
        "selected_candidate": (state["final"] or {}).get("selected_at_final", state["best"]),
        "selection": plan["selection"],
        **_service_final_view(state, stage),
        "final_attempts": _service_final_attempts(state),
        "final_block_reason": reason,
        "optimization_speedup": None,
        "reference_epoch": state["reference_epoch"],
        "conditions": state["conditions"],
        "initial_reference": state["initial_reference"],
        "comparison_parent": state["comparison_parent"],
        "accepted_attempt_ids": state["accepted_attempt_ids"],
        "attempts": [static_round.public(item) for item in state["attempts"]],
        "knowledge_deliveries": _knowledge_summary(
            state["contexts"],
            lambda ref: service_io.read(service_io.safe_path(root, ref["path"])),
        ),
        "stagnation": state["stagnation"],
        "usage": _token_totals([item for item in state["attempts"] if item["kind"] == "round"]),
        "usage_scope": "caller_round_attempt_exports",
        "other_attempt_usage": _token_totals(
            [item for item in state["attempts"] if item["kind"] != "round"]
        ),
        "stop_reason": state["stop_reason"],
        "wall_elapsed_seconds": time.time() - state["started_at"],
    }


def _service_guard_view(state):
    return {key: state[key] for key in (
        "reference_guard_state", "reference_block_reason", "terminal_inconclusive",
    ) if key in state}


def _service_establish_guard(plan, state):
    guard = plan.get("comparison", {}).get("reference_guard")
    if guard and not guard.get("disabled"):
        state["reference_guard_state"] = {
            "epoch": state["reference_epoch"], "established_at": time.time(),
            "settled_rounds_in_epoch": 0,
            **({"short_check_anchor": state["initial_reference"]["short_check_anchor"]}
               if "short_check" in guard else {}),
        }
    if guard is not None:
        state["reference_block_reason"] = None


def _service_settle(root, plan, state, pending, execution, *, cancel_reason=None):
    from .. import executor
    from ..executor.serving._attempt import COMMAND_DOMAIN_CLEAR, discard_short_check_workspace

    if state["pending"] is None or state["pending"]["attempt_id"] != pending["attempt_id"]:
        raise ValueError("Pending attempt identity mismatch")
    directory = service_io.safe_path(root, pending["path"])
    path = directory / "observation.json"
    record = service_io.read(path) if path.exists() else None
    if record is not None:
        if record["attempt_id"] != pending["attempt_id"]:
            raise ValueError("Recovery attempt identity mismatch")
        if "box_recovery" in record:
            attempt_recovery.retained_box(
                root, record["box_recovery"], pending["path"], pending["attempt_id"],
            )
    if any(item["attempt_id"] == pending["attempt_id"] for item in state["attempts"]):
        state["pending"] = None
        return _service_status(root, plan, state)
    transactions, box_in_doubt = AttemptTransactions(
        root, pending["path"], pending["attempt_id"],
    ).snapshot()
    if box_in_doubt:
        execution.pop("checkpoint", None)
        execution["assessment"] = evaluator.service_assessment(
            "INCONCLUSIVE", "box_transaction_in_doubt",
        )
        atomic_write_json(directory / "execution/execution.json", execution)
    if pending.get("switch_target"):
        # Re-read the child receipts before committing a switch, including on recovery.
        try:
            execution = stages.references(root, plan, state, pending)
        except (ValueError, OSError) as error:
            execution = {
                "assessment": evaluator.service_assessment("INCONCLUSIVE", str(error)),
                "cleanup_verified": False,
            }
        if cancel_reason:
            if not _service_cleanup_confirmed(root, state, {**pending, "execution": execution}):
                raise ValueError("Verify all switch services were cleaned before cancellation")
            execution.update(
                assessment=evaluator.service_assessment("INCONCLUSIVE", "stage_switch_cancelled"),
                cancellation_reason=cancel_reason,
            )
    checkpoint = execution.get("checkpoint")
    if checkpoint:
        if not _service_cleanup_confirmed(root, state, {**pending, "execution": execution}):
            state["state"] = "blocked"
            atomic_write_json(root / "state.json", state)
            return _service_command_result(root, plan, state, execution)
        if (
            execution.get("status") != "completed"
            or execution.get("assessment") != checkpoint["assessment"]
            or execution.get("cleanup_verified") is not True
        ):
            execution.update(
                assessment=checkpoint["assessment"],
                measurements=checkpoint["measurements"],
                quality_score=checkpoint["quality_score"],
                binding=checkpoint["binding"],
                cleanup_verified=True,
                status="interrupted",
            )
            execution.setdefault("elapsed_seconds", time.time() - pending["started_at"])
            if (
                not execution.get("profile")
                and not execution.get("profiling_error")
                and ("profile" in plan["evaluation_settings"]["commands"] or plan.get("profiler"))
                and evaluator.service_profile_eligible(checkpoint["assessment"]["reason"])
                and ("profile_decision" not in execution or execution["profile_decision"]["kinds"])
            ):
                execution["profiling_error"] = executor.service_capture_diagnostic(
                    root,
                    directory,
                    "profile",
                    "interrupted",
                    "Capture interrupted before completion; no further error receipt was recorded",
                )
            atomic_write_json(directory / "execution/execution.json", execution)
    short_checks = (
        _service_short_check_domains(root, pending, execution)
        if plan.get("comparison", {}).get("reference_guard", {}).get("short_check")
        else {}
    )
    checks_pending = short_checks and (
        any(domain not in COMMAND_DOMAIN_CLEAR for domain in short_checks.values())
        or not _service_cleanup_confirmed(root, state, {**pending, "execution": execution})
    )
    if checks_pending or (plan.get(static_round.LEVEL_KEY) == _screening.LEVEL
                          and stages.preparation_pending(root, pending)):
        state["state"] = "blocked"
        atomic_write_json(root / "state.json", state)
        return _service_command_result(root, plan, state, execution)
    for checked in short_checks:
        discard_short_check_workspace(checked)
    if record is None or pending.get("switch_target"):
        record = static_round.sanitize_record({
            **pending,
            "execution": execution,
            "assessment": execution["assessment"],
            "elapsed_seconds": execution.get("elapsed_seconds"),
        })
    if box_in_doubt:
        record.update(execution=execution, assessment=execution["assessment"])
    if transactions and "box_recovery" not in record:
        record["box_recovery"] = attempt_recovery.capture_box(root, pending, transactions)
    reason = evaluator.service_settlement_reason(
        root, plan, state, record, operator=stages.operator_verifier(plan),
        task_checks=(pending.get("pre_check") or {}).get("task_checks", ()),
    )
    if reason:
        record["assessment_before_settlement"] = record["assessment"]
        record["assessment"] = evaluator.service_assessment(
            "INCONCLUSIVE",
            reason,
            performance=record["assessment"].get("performance"),
            quality_passed=record["assessment"].get("quality_passed"),
        )
    kind = record["kind"]
    verdict = record["assessment"]["verdict"]
    guard_reason = record["assessment"]["reason"]
    if guard_reason in reference_guard.REFERENCE_BLOCK_REASONS:
        state["reference_block_reason"] = guard_reason
    if kind == "round":
        choice, record["selected"] = service_round_choice(plan, record, state["best"])
        handoff = record["execution"].get("box", {}).get("handoff")
        if handoff is not None and handoff["retained"] != record["selected"]:
            from ._service_search import retire_idle_resident

            if not retire_idle_resident(root):
                state["state"] = "blocked"
                atomic_write_json(root / "state.json", state)
                return _service_command_result(root, plan, state, execution)
        record["profiling"] = _service_profiling(root, record)
        record["best_after"] = (
            choice if record["selected"] else evaluator.service_reference_snapshot(state["best"])
        )
    record = static_round.sanitize_record(record)
    atomic_write_json(path, record)
    if kind == "baseline":
        if verdict == "PASS":
            choice = evaluator.service_choice(record, record["execution"])
            state.update(
                initial_reference=choice, comparison_parent=choice, best=choice, state="active"
            )
            _service_establish_guard(plan, state)
        else:
            state["state"] = "blocked"
    elif kind == "refresh":
        if verdict == "PASS" and record.get("switch_target"):
            plan = stages.settings_for(root, plan, record)
            state.update(
                stage_index=state["stage_index"] + 1, stage_id=record["stage_id"],
                protocol_id=record["protocol_id"],
                stage_protocol=record["stage_protocol"], reference_epoch=record["reference_epoch"],
                protocol_path=record["protocol_path"], conditions=record["conditions"],
                accepted_attempt_ids=[], requires_current_conditions_acceptance=True,
            )
            state["stagnation"].update(consecutive=0, notified=False)
        if verdict == "PASS":
            references = record["execution"]["references"]
            if "refresh_initial" in record:
                state["initial_reference"] = references[0]
            state.update(
                reference_epoch=record["reference_epoch"], conditions=record["conditions"],
                comparison_parent=references[-1], best=references[-1], state="active",
                accepted_attempt_ids=[], requires_current_conditions_acceptance=True,
            )
            state["stagnation"].update(consecutive=0, notified=False)
            _service_establish_guard(plan, state)
        else:
            state["state"] = "active" if cancel_reason else "blocked"
    elif kind == "round":
        round_record = state["rounds"][record["round_number"] - 1]
        round_record["attempt_ids"].append(record["attempt_id"])
        round_record["terminal"] = verdict != "INCONCLUSIVE"
        if round_record["terminal"] and state.get("reference_guard_state") is not None:
            state["reference_guard_state"]["settled_rounds_in_epoch"] += 1
        if guard_reason not in reference_guard.REFERENCE_BLOCK_REASONS and (
            "reference_block_reason" in state
        ):
            state["reference_block_reason"] = None
        if verdict == "PASS":
            state["accepted_attempt_ids"].append(record["attempt_id"])
            if record["selected"]:
                state.update(
                    best=choice,
                    comparison_parent=choice,
                    requires_current_conditions_acceptance=False,
                )
        state["state"] = "blocked" if verdict == "INCONCLUSIVE" else "active"
        if verdict == "PASS":
            state["stagnation"].update(consecutive=0, notified=False)
        elif verdict != "INCONCLUSIVE" and guard_reason != "s4_early_stop":
            stagnation = state["stagnation"]
            stagnation["consecutive"] += 1
            policy = plan["evaluation_settings"]["stagnation"]
            if (
                not policy.get("disabled")
                and not stagnation["notified"]
                and (stagnation["consecutive"] >= policy["rounds"])
            ):
                event = {
                    "id": record["attempt_id"] + "-stagnation",
                    "round": record["round_number"],
                    "consecutive": stagnation["consecutive"],
                    "best": evaluator.service_reference_snapshot(state["best"]),
                    "attempt_path": record["path"],
                    "action": policy["action"],
                    "message": "Reassess system-wide critical paths, compute, communication, "
                    "scheduling and resources across scenarios. Use available profiles; "
                    "record evidence gaps, the next hypothesis and restructuring tradeoffs.",
                }
                stagnation["events"].append(event)
                stagnation["notified"] = True
                if policy["action"] == "pause":
                    state["state"] = "paused"
    elif kind == "final":
        # A later inconclusive attempt stays in history without superseding a conclusive final.
        previous = state["final"]
        if not record.get("end_search") and (
            verdict != "INCONCLUSIVE"
            or previous is None
            or previous["assessment"]["verdict"] == "INCONCLUSIVE"
        ):
            state["final"] = record
            state["stop_reason"] = record["hypothesis"]
        if verdict != "INCONCLUSIVE":
            state["state"] = "completed"
        elif record.get("terminal_inconclusive"):
            reason = record["assessment"]["reason"]
            state.update(state="completed", terminal_inconclusive=reason,
                         stop_reason=record["hypothesis"] if record.get("end_search") else reason)
        elif not record.get("admission_failure"):
            state["state"] = "blocked"
    if stages.gpu_s1_enabled(plan):
        from ..executor.serving import _gpu_s1

        _gpu_s1.record_settlement(root, plan, record)
    _service_account_capture(root, state, pending, record["execution"])
    state["last_profiling_error"] = record["execution"].get("profiling_error")
    state["attempts"].append(record)
    state["pending"] = None
    _service_close_exhausted(root, plan, state)
    atomic_write_json(root / "state.json", state)
    atomic_write_json(root / "summary.json", _service_summary(root, plan, state))
    return _service_command_result(root, plan, state, record["execution"])


def _service_command_result(root, plan, state, execution):
    result = _service_status(root, plan, state)
    error = execution.get("profiling_error")
    if error and state["attempts"] and error == state["attempts"][-1]["execution"].get(
        "profiling_error"
    ):
        error = (result["latest_observation"]["execution"] or {}).get("profiling_error")
    if error:
        result["profiling_error"] = error
    return result


def _service_execute(
    root, directory, plan, state, deadline, *,
    caller_lock_path=None, session_lock_factory=None, progress=None,
):
    pending = state["pending"]
    if pending["kind"] == "round":
        guard = plan.get("comparison", {}).get("reference_guard")
        reason = reference_guard.evaluate_reference_guard_precheck(
            guard, pending.get("reference_guard_before"), now=pending["started_at"],
        )
        if reason:
            return {
                "status": "completed", "steps": [], "reference_guard_precheck": reason,
                "assessment": evaluator.service_assessment("INCONCLUSIVE", reason),
                "cleanup_verified": True, "elapsed_seconds": 0,
            }
        if not pending.get("async_round"):
            agent_trace.observe_evaluation_start(root, pending["attempt_id"])
        if plan.get("box_round"):
            from . import _service_box

            return _service_box.execute(
                root, directory, plan, state, pending, deadline,
                caller_lock_path=caller_lock_path,
                session_lock_factory=session_lock_factory,
                progress=progress,
            )
    if pending["kind"] == "refresh" and (
        pending.get("switch_target") or plan.get("stage_parent_only")
    ):
        return stages.references(root, plan, state, pending, deadline=deadline)
    if pending["kind"] == "final" and evaluator.refresh_final_baseline(plan):
        job = evaluator.final_baseline_job(plan, pending)
        child = service_io.safe_path(root, job["path"])
        child.mkdir()
        run = stages.execute_attempt(root, child, plan, job, deadline)
        cleaned, valid = evaluator.service_reference_result(
            root, child, plan, job, run, operator=stages.operator_verifier(plan),
        )
        if not valid:
            return {
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", "unverifiable_final_baseline"
                ),
                "cleanup_verified": cleaned,
                "elapsed_seconds": time.time() - pending["started_at"],
            }
        return stages.execute_attempt(
            root, directory, plan, pending, deadline,
            final_baseline=evaluator.service_choice(job, run),
        )
    if pending["kind"] == "baseline" and plan.get("baseline_rule"):
        return stages.paired_baseline(root, directory, plan, pending, deadline)
    if pending["kind"] != "refresh":
        return stages.execute_attempt(root, directory, plan, pending, deadline)
    from ..records import service_observations

    references, runs = [], []
    started = time.monotonic()
    initial = pending["refresh_initial"]
    for label, reference_kind, source in (
        ("baseline", "initial", initial),
        ("parent", "parent", pending["refresh_parent"]),
    ):
        if (
            reference_kind == "parent"
            and source["revision"] == initial["revision"]
            and (
                source["conditions"]["effective_config"]
                == initial["conditions"]["effective_config"]
            )
        ):
            references.append(references[0])
            continue
        relative = pending["path"] + "/" + label
        subdir = service_io.safe_path(root, relative)
        subdir.mkdir()
        job = {
            **pending,
            "path": relative,
            "revision": source["revision"],
            "source_repo": source.get("source_repo"),
            "attempt_id": pending["attempt_id"] + "-" + label,
            "candidate_id": source["candidate_id"],
            "candidate_kind": "baseline" if source["candidate_id"] == "baseline" else "candidate",
            "role": "baseline",
            "reference_kind": reference_kind,
            "parent": None,
            "initial": (references[0] if reference_kind == "parent"
                        and ("s4" in plan["evaluation_settings"]["sampling"]
                             or "s4_review" in runs[0]) else None),
        }
        result = stages.execute_attempt(root, subdir, plan, job, deadline)
        runs.append(result)
        cleaned, valid = evaluator.service_reference_result(
            root, subdir, plan, job, result, operator=stages.operator_verifier(plan),
        )
        if (not valid or result["assessment"]["verdict"] != "PASS"
                or (label == "baseline" and plan.get(static_round.LEVEL_KEY) == _screening.LEVEL
                    and stages.preparation_pending(root, pending))):
            reason = result["assessment"]["reason"]
            return {
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", reason if reason == reference_guard.REFERENCE_CHECK_UNAVAILABLE
                    else "reference_refresh_incomplete"
                ),
                "runs": runs,
                "cleanup_verified": cleaned or result["cleanup_verified"] is True,
                "elapsed_seconds": time.monotonic() - started,
            }
        references.append(evaluator.service_choice(job, result))
    parent_profile = service_observations.reference_view(
        pending["refresh_parent"], service_observations.inline_profiles(state["attempts"])
    )["profile"]
    return {
        "assessment": evaluator.service_assessment(
            "PASS", "references_refreshed_not_candidate_acceptance", eligible=False
        ),
        "retained_parent_profile": parent_profile,
        "parent_profile_applicability": "not_applicable" if parent_profile else "not_available",
        "references": references,
        "runs": runs,
        "cleanup_verified": True,
        "elapsed_seconds": time.monotonic() - started,
    }


def _service_cleanup_confirmed(root, state, attempt):
    if attempt.get("execution", {}).get("cleanup_verified") is True:
        return True
    default_stage = None if static_round.PRE_CHECK in attempt else "runtime"
    for event in reversed(state["recovery_events"]):
        if (event["kind"] != "cleanup_inspection" or event["attempt_id"] != attempt["attempt_id"]
                or event.get("stage", default_stage) != "runtime"):
            continue
        if static_round.has_check(attempt):
            try:
                proof = service_io.read(service_io.safe_path(root, event["path"]))
                _service_validate_cleanup(root, attempt, proof)
            except (OSError, ValueError):
                continue
        return True
    return False


def _service_short_check_domains(root, attempt, execution=None):
    from ..executor.serving._attempt import command_domain

    domains = {}
    for suffix in ("", "/baseline", "/parent", "/a2"):
        directory = service_io.safe_path(root, attempt["path"] + suffix)
        domain = command_domain(directory, "execution", "short-check")
        if domain is None:
            record = execution if not suffix else None
            path = service_io.safe_path(directory, "execution/execution.json")
            if not record and path.is_file():
                try:
                    record = service_io.read(path)
                except (OSError, ValueError):
                    continue
            if any(step.get("id") == "short-check" and (
                step.get("pid") is not None or step.get("cleanup_verified") is not True
            ) for step in (record or {}).get("steps", ())):
                domain = "missing_launch_record"
        if domain is not None:
            domains[directory] = domain
    return domains


def _service_validate_cleanup(root, attempt, proof, *, stage="runtime"):
    from ..executor import process_group_empty
    from ..executor.serving._attempt import COMMAND_DOMAIN_CLEAR

    if (
        attempt is None
        or proof.get("attempt_id") != attempt["attempt_id"]
        or not proof.get("reason")
        or (
            proof.get("cleanup_complete") is not True
            or not service_io.positive_number(proof.get("observed_at"))
            or not isinstance(proof.get("services"), list)
            or any(not isinstance(item, dict) for item in proof.get("services", []))
        )
    ):
        raise ValueError(
            "Cleanup inspection must identify the attempt, time, reason and all services"
        )
    directory = service_io.safe_path(root, attempt["path"])
    if static_round.PRE_CHECK in attempt:
        from . import _round_worker as worker

        if stage == "l1":
            receipt = l1_worker._record(
                directory, l1_worker.ACCEPTED, attempt["attempt_id"],
                attempt[static_round.PRE_CHECK]["snapshot_id"],
            )
        else:
            receipt = worker._record(directory, worker.ACCEPTED, attempt["attempt_id"])
        if receipt is None:
            raise ValueError("Cleanup inspection requires an accepted worker")
        accepted_at = receipt.get("accepted_at")
        if (not service_io.positive_number(accepted_at)
                or not accepted_at < proof["observed_at"] <= time.time()):
            raise ValueError(f"Cleanup inspection must observe the {stage} worker after acceptance")
    if stages.preparation_pending(root, attempt):
        raise ValueError("MindIE preparation process domain is live or its cleanup is unverified")
    if any(domain not in COMMAND_DOMAIN_CLEAR for domain in (
        _service_short_check_domains(root, attempt).values()
    )):
        raise ValueError("Recorded short-check process domain is live or its cleanup is unverified")
    owners = [
        service_io.read(service_io.safe_path(directory, name))
        for name in (
            "service/owner.json",
            "baseline/service/owner.json",
            "parent/service/owner.json",
            "a2/service/owner.json",
        )
        if service_io.safe_path(directory, name).is_file()
    ]
    if len(owners) != len(proof["services"]):
        raise ValueError("Cleanup inspection must cover every recorded service owner")
    for owner in owners:
        matches = [
            item for item in proof["services"] if item.get("service_id") == owner["service_id"]
        ]
        if (
            len(matches) != 1
            or matches[0].get("pid") != owner["pid"]
            or (matches[0].get("domain_empty") is not True)
        ):
            raise ValueError("Cleanup inspection service owner mismatch")
        if (
            owner.get("process_group_id") is not None
            and process_group_empty(owner["process_group_id"]) is not True
        ):
            raise ValueError("Recorded process domain is still live or unobservable")


def _service_cleanup_receipt(root, state, path):
    pending = state["pending"]
    latest = pending or (state["attempts"][-1] if state["attempts"] else None)
    proof = service_io.read(path)
    with ExitStack() as ownership:
        l1_confirmed = False
        if pending and static_round.has_check(pending):
            from . import _round_worker as worker

            directory = service_io.safe_path(root, pending["path"])
            try:
                ownership.enter_context(file_lock(service_io.safe_path(directory, worker.LOCK)))
            except BlockingIOError as error:
                raise ValueError(
                    "Runtime worker is still running; inspect cleanup after it stops"
                ) from error
            if static_round.PRE_CHECK in pending:
                try:
                    ownership.enter_context(l1_worker.stopped(directory))
                except BlockingIOError as error:
                    raise ValueError(
                        "L1 probe worker is still running; inspect cleanup after it stops"
                    ) from error
            runtime_accepted = worker.accepted(directory, pending["attempt_id"])
            l1_accepted = (
                static_round.PRE_CHECK in pending and l1_worker.accepted(
                    directory, pending["attempt_id"], pending[static_round.PRE_CHECK]["snapshot_id"]
                )
            )
            if not runtime_accepted and not l1_accepted:
                raise ValueError(
                    "Runtime worker has not accepted this attempt; recover without a receipt"
                )
            l1_confirmed = l1_accepted and not runtime_accepted
        stage = "l1" if l1_confirmed else "runtime"
        _service_validate_cleanup(root, latest, proof, stage=stage)
        transactions, _ = AttemptTransactions(root, latest["path"], latest["attempt_id"]).snapshot()
        relative = "recoveries/cleanup-" + uuid.uuid4().hex + ".json"
        (root / "recoveries").mkdir(exist_ok=True)
        atomic_write_json(service_io.safe_path(root, relative), proof)
        state["recovery_events"].append(
            {"kind": "cleanup_inspection", "stage": stage,
             "attempt_id": latest["attempt_id"], "path": relative,
             **({"attempt_path": latest["path"], "box_recovery": attempt_recovery.capture_box(
                 root, latest, transactions,
             )} if transactions else {})}
        )
        if l1_confirmed:
            pending[static_round.PRE_CHECK]["probe_cleanup_verified"] = True
            state["state"] = "active"
        atomic_write_json(root / "state.json", state)


def _service_recover_execution(root, plan, state, pending):
    if pending.get("async_round") and async_round.worker_state(root, pending) == "running":
        raise ValueError(
            f"Pending async round {pending['attempt_id']} is still running; "
            "cannot recover while worker is alive"
        )
    directory = service_io.safe_path(root, pending["path"])
    observation = directory / "observation.json"
    if observation.exists():
        result = service_io.read(observation)["execution"]
    else:
        try:
            result = service_io.read(directory / "execution/execution.json")
        except (OSError, ValueError):
            if not _service_cleanup_confirmed(root, state, pending):
                raise ValueError("No execution receipt; inspect cleanup before recovery") from None
            result = {"status": "interrupted", "available_evidence_path": pending["path"]}
        if result.get("status") == "running" or result.get("assessment") is None:
            if not _service_cleanup_confirmed(root, state, {**pending, "execution": result}):
                raise ValueError(
                    "Execution incomplete; inspect cleanup and supply --cleanup-receipt"
                )
            if not result.get("checkpoint"):
                result.update(
                    status="interrupted", cleanup_verified=True,
                    assessment=evaluator.service_assessment(
                        "INCONCLUSIVE", "interrupted_execution_requires_full_retry"
                    ),
                )
    if static_round.has_check(pending) and pending["revision"] is None:
        from ._round_worker import bound_service_pending

        pending = bound_service_pending(directory, pending)
    return _service_settle(root, plan, state, pending, result)


def _service_status_with_rounds(root, plan, state):
    result = _service_status(root, plan, state)
    latest_by_round = {
        attempt["round_number"]: attempt
        for attempt in state["attempts"] if attempt["kind"] == "round"
    }
    result["rounds"] = [
        {
            "round_number": number,
            **({key: attempt[key] for key in ("stage_id", "reference_epoch")}
               if "stage_id" in attempt else {}),
            "attempt_id": attempt["attempt_id"],
            "verdict": attempt["assessment"]["verdict"],
            "profiling": _service_profiling(root, attempt),
            **({"knowledge_refs": attempt["knowledge_refs"]}
               if attempt.get("knowledge_refs") else {}),
        }
        for number, attempt in latest_by_round.items()
    ]
    return result


def _service_open_round(state):
    if state["rounds"] and not state["rounds"][-1]["terminal"]:
        return state["rounds"][-1]
    return None


def _service_reusable_round(state):
    slot = _service_open_round(state)
    if slot and slot.get("reference_epoch", state["reference_epoch"]) < state["reference_epoch"]:
        return slot
    return None


def service_command(root, request, *, ranking_policy_for=None):
    """Service-mode operations inside the shared controller's lock and control record."""
    from .. import executor
    from ._service_search import (
        cleanup_error,
        cleanup_pending,
        cleanup_status,
        reconcile_resident_owner,
        retire_idle_resident,
    )

    action = request.action
    plan, control = _control(root)
    if action == "status":
        if blocked := _integrity_status(root, control):
            return blocked
        plan, control = _service_load(root, plan, control, read_only=True)
        result = _service_status_with_rounds(root, plan, control)
        if _service_read_only_reason(plan) is not None:
            result["read_only"] = True
        else:
            indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for, read_only=True)
            from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

            resolve_frozen_analysis_policy(plan, service_mode=True)
        return cleanup_status(root, result) or result
    if action == "wait":
        return async_round.wait_service_round(
            root,
            until=request.until,
            attempt_id=request.attempt,
            timeout=request.timeout,
        )
    _require_writable_service(plan)
    with _locked(root), ExitStack() as scratch:
        _, live_control = _control(root)
        dispatch = _service_controller.admission(root, live_control, request)
        target = dispatch.get("target") if dispatch else None
        live_pending = async_round.live_async_pending(root, live_control)
        if live_pending and not (
            getattr(request, "cancel_static_check", None)
            and (live_pending.get("pre_check") or {}).get("phase") in ("l0_waiting", "l1_running")
        ):
            raise ValueError(
                f"Pending async round {live_pending['attempt_id']} is still running; "
                f"wait for settle before running {action}"
            )
        reuse_round = plan.get("box_round") and action in ("round", "diagnose")
        if not reuse_round:
            retire_idle_resident(root)
        if action == "recover" and getattr(request, "cleanup_receipt", None) is not None:
            reconciled = reconcile_resident_owner(root, request.cleanup_receipt)
            if reconciled is not None:
                plan, state = _control(root)
                plan, state = _service_load(root, plan, state)
                result = _service_status_with_rounds(root, plan, state)
                return {**result, "resident_reconciled": reconciled}
        if cleanup_pending(root, allow_idle=bool(reuse_round)):
            raise cleanup_error()
        plan, state = _control(root)
        if error := state.get("integrity_error"):
            if action == "recover":
                if state["pending"]:
                    return _reject_frozen_attempt(root, plan, state, error)
                return _integrity_status(root, state)
            raise ValueError(error)
        if action == "recover":
            if (result := _recover_l1_input_refusal(root, plan, state)) is not None:
                return result
        if action == "profile":
            from . import _service_backfill as service_backfill

            indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
            from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

            resolve_frozen_analysis_policy(plan, service_mode=True)
            return service_backfill.run(root, request)
        plan, state = _service_load(root, plan, state)
        indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        from ..analyzer.analysis_policy import resolve_frozen_analysis_policy

        resolve_frozen_analysis_policy(plan, service_mode=True)
        stage_action = getattr(request, "next_stage", False) or getattr(
            request, "stage_config", None
        )
        drift = action == "refresh-references" and request.drift
        end_search = action == "final" and request.end_search
        guard_block = state.get("reference_block_reason")
        if action == "refresh-references" and sum(bool(value) for value in (
            request.next_stage, request.conditions, request.stage_config, drift,
        )) != 1:
            raise ValueError("Choose exactly one reference refresh target")
        if stage_action and "stage_id" not in state:
            raise ValueError("Campaign did not enable staged evaluation")
        after_final = getattr(request, "continue_after_final", None)
        continuation_reason = getattr(request, "continuation_reason", None)
        continuation = None
        if after_final is not None or continuation_reason is not None:
            if (
                action != "round" or not after_final or not (continuation_reason or "").strip()
                or any(getattr(request, name, None) is not None for name in (
                    "retry_of", "repair_reason", "repair_protocol", "cleanup_receipt",
                ))
            ):
                raise ValueError("Continuation requires a failed final ID and a separate reason")
            reason = _service_continuation_block_reason(
                root, plan, state, _service_final_reference_reason(root, plan, state),
                budget_time=time.time(),
            )
            if reason is not None:
                raise ValueError(f"Cannot continue campaign ({reason})")
            if after_final != state["final"]["attempt_id"]:
                raise ValueError("Continuation must name the current failed final")
            continuation = {"after_final": after_final, "reason": continuation_reason.strip()}
        if action == "resume" and guard_block:
            raise ValueError(
                "Cannot resume past a reference guard block; retry unavailable checks or run "
                "refresh-references --drift or final --end-search"
            )
        if (action == "round" and request.retry_of
                and guard_block in reference_guard.STALE_REFERENCES):
            raise ValueError("Stale or drifted references require refresh-references --drift")
        if getattr(request, "cleanup_receipt", None) is not None:
            _service_cleanup_receipt(root, state, request.cleanup_receipt)
        if end_search and not (request.reason or "").strip():
            raise ValueError("Ending a search requires a reason")
        if action == "final" and state.get("terminal_inconclusive"):
            return _service_status(root, plan, state)
        if action == "diagnose":
            return _retain_diagnosis(root, plan, state, request.bottleneck, request.evidence,
                                     request.step_results)
        if action == "recover":
            if static_round.enabled(plan):
                static_round.reap_abandoned(root)
            if (getattr(request, "cancel_static_check", None) is not None
                    and not static_round.has_check(state["pending"])):
                raise ValueError("No waiting static check to cancel")
            if state["pending"] and state["pending"]["kind"] == "profile":
                from . import _service_backfill as service_backfill

                return service_backfill.recover(root, plan, state, request)
            if state["pending"] is None:
                static_round.repair_reports(root, plan, state)
                if _service_close_exhausted(root, plan, state):
                    atomic_write_json(root / "state.json", state)
                atomic_write_json(root / "summary.json", _service_summary(root, plan, state))
                return _service_command_result(
                    root, plan, state, {"profiling_error": state.get("last_profiling_error")}
                )
            pending = state["pending"]
            if pending.get("switch_target"):
                return _service_settle(root, plan, state, pending, {})
            if static_round.has_check(pending):
                return _service_status(root, plan, state)
            return _service_recover_execution(root, plan, state, pending)
        if action == "resume":
            pending = state["pending"]
            if pending and pending.get("switch_target") and request.reason.strip():
                return _service_settle(root, plan, state, pending, {},
                                       cancel_reason=request.reason.strip())
            if not request.reason.strip() or pending is not None:
                raise ValueError(
                    "Record investigation before resume; resolve pending execution first"
                )
            latest = state["attempts"][-1] if state["attempts"] else None
            if (
                state["state"] == "active"
                and state["recovery_events"]
                and (
                    state["recovery_events"][-1].get("kind") == "resume"
                    and state["recovery_events"][-1].get("reason") == request.reason
                )
            ):
                return _service_status(root, plan, state)
            if "stage_id" in state and any(not r["terminal"] for r in state["rounds"]):
                raise ValueError("Explicitly retry the unresolved logical round")
            if (
                state["state"] not in ("paused", "blocked")
                or latest is None
                or not _service_cleanup_confirmed(root, state, latest)
                or latest["kind"] in ("baseline", "refresh") and not latest.get("switch_target")
            ):
                raise ValueError("Cannot resume without verified cleanup and usable references")
            state["recovery_events"].append(
                {"kind": "resume", "reason": request.reason, "attempt_id": latest["attempt_id"]}
            )
            state["state"] = "active"
            atomic_write_json(root / "state.json", state)
            if "stage_id" in state:
                atomic_write_json(root / "summary.json", _service_summary(root, plan, state))
            return _service_status(root, plan, state)
        retry = getattr(request, "retry_of", None)
        repair = getattr(request, "repair_reason", None)
        repaired_protocol = getattr(request, "repair_protocol", None)
        if repaired_protocol and plan.get("baseline_rule") and action == "baseline":
            raise ValueError("Paired baseline retries must use the original frozen protocol")
        if "stage_id" in state and repaired_protocol:
            raise ValueError("Staged retries must use the frozen protocol scripts and inputs")
        if repaired_protocol and not retry:
            raise ValueError("Execution script repairs require an explicit --retry-of")
        old = next((item for item in state["attempts"] if item["attempt_id"] == retry), None)
        latest = state["attempts"][-1] if state["attempts"] else None
        if retry or repair:
            if (
                not old
                or ((repair is None or not repair.strip()) and (
                    old["assessment"]["reason"] != reference_guard.REFERENCE_CHECK_UNAVAILABLE
                    or repaired_protocol is not None
                ))
                or old != latest
                or (
                    old["assessment"]["verdict"] != "INCONCLUSIVE"
                    or not _service_cleanup_confirmed(root, state, old)
                    or old["kind"]
                    != {
                        "round": "round",
                        "baseline": "baseline",
                        "refresh-references": "refresh",
                    }.get(action)
                )
            ):
                raise ValueError(
                    "Retry needs the latest inconclusive attempt, a reason and verified cleanup"
                )
        elif state["state"] in ("blocked", "paused") and not end_search:
            if drift and latest and latest["kind"] == "refresh":
                raise ValueError("Retry the failed reference refresh with --retry-of")
            if not (drift and state["state"] == "blocked"
                    and guard_block in reference_guard.REFERENCE_BLOCK_REASONS):
                raise ValueError(
                    "Investigate and explicitly retry or resume before launching more work"
                )
        append_after_final = (getattr(request, "stage_config", None)
                              and state["state"] == "completed"
                              and not state.get("terminal_inconclusive")
                              and state["final"] is not None
                              and state["final"]["assessment"]["verdict"] == "PASS")
        if state["pending"] is not None or (
            state["state"] == "completed" and continuation is None and not append_after_final
        ):
            raise ValueError("Campaign completed or attempt unresolved")
        if (drift or end_search) and latest and not _service_cleanup_confirmed(root, state, latest):
            raise ValueError("Verify cleanup before refreshing stale references or ending search")
        reserve = 0 if action == "final" else plan["final_reserve_seconds"]
        search_end = _service_deadline(state) - plan["final_reserve_seconds"]
        remaining = search_end - time.time()
        if time.time() >= _service_deadline(state) - reserve and not (
            action == "final" and ("stage_id" in state or end_search)
        ):
            raise ValueError("Campaign budget exhausted; no automatic retry or reduced sampling")
        kind = {
            "round": "round",
            "baseline": "baseline",
            "final": "final",
            "refresh-references": "refresh",
        }.get(action)
        if kind is None:
            raise ValueError("Unknown service campaign action")
        submitted_refs = getattr(request, "knowledge_ref", None)
        abstain = bool(getattr(request, "knowledge_abstain", False))
        if abstain and submitted_refs is not None:
            raise ValueError("Declare --knowledge-ref or --no-knowledge-ref, not both")
        if (submitted_refs is not None or abstain) and action != "round":
            raise ValueError("Round knowledge references require a benchmark or AB/BA campaign")
        refs = (
            _validate_service_round_refs(root, state, submitted_refs)
            if submitted_refs is not None else None
        )
        initial, parent = state["initial_reference"], state["comparison_parent"]
        admission = None
        transition = None
        refresh_review = None
        timeout = None
        open_round = _service_open_round(state)
        reusable = _service_reusable_round(state)
        refresh_epoch = state["reference_epoch"]
        if stages.due(state) and (kind == "round" or kind == "refresh" and not stage_action):
            raise ValueError("Mandatory stage switch due before another candidate or refresh")
        async_mode = action == "round" and bool(getattr(request, "async_round", False))
        added_round_slot = False
        if kind == "baseline":
            if initial is not None:
                raise ValueError("Initial baseline is already measured")
            source, commit = root / plan["baseline_path"], plan["baseline_revision"]
            candidate_id, number = "baseline", None
        elif kind == "round":
            if async_mode:
                if not plan.get("box_round"):
                    raise ValueError("--async requires a Box-enabled service_reuse round")
                if static_round.effective_level(plan) not in (None, _screening.LEVEL):
                    raise ValueError("--async cannot be combined with L0/L1 candidate pre-checks")
            if continuation is None:
                if initial is None or parent is None:
                    raise ValueError("Complete baseline and compatible reference refresh first")
                reason = _service_selected_evidence_reason(
                    root, plan, state,
                    starting_epoch=state["requires_current_conditions_acceptance"],
                )
                if reason:
                    raise ValueError(f"Cannot establish selected parent: {reason}")
                if (
                    (not plan.get("stage_parent_only")
                     and initial["conditions"] != state["conditions"])
                    or parent["conditions"] != state["conditions"]
                ):
                    raise ValueError("Refresh incompatible performance references first")
            diagnosis = _diagnosis_reference(plan, state)
            number = old["round_number"] if old else _next_knowledge_round(plan, state)
            if "stage_id" in state:
                if not old and not reusable and any(not item["terminal"] for item in (
                    state["rounds"]
                )):
                    raise ValueError("Explicitly retry the unresolved logical round")
                if state["stage_index"]:
                    entered = state["stage_transitions"][state["stage_index"] - 1]
                    if number == entered["after_completed_rounds"] + 1:
                        timeout = entered["first_round_timeout_seconds"]
                        if remaining < timeout:
                            raise ValueError("Insufficient search time for first stage round")
            if number > plan["round_limit"] or not request.hypothesis.strip():
                raise ValueError("Round budget exhausted or hypothesis missing")
            if request.candidate.is_symlink():
                raise ValueError("Candidate root cannot be symbolic")
            source = request.candidate.resolve()
            if not source.is_dir():
                raise ValueError("Service instance candidate must be a project directory")
            commit = None if static_round.enabled(plan) else executor.service_revision(
                source, plan["candidate_includes"],
            )
            candidate_id = f"candidate-{number:03d}"
            if not old and not reusable:
                slot = {"number": number, "terminal": False, "attempt_ids": [],
                        "reference_epoch": state["reference_epoch"]}
                if "stage_id" in state:
                    slot.update(stage_id=state["stage_id"])
                state["rounds"].append(slot)
                added_round_slot = True
            elif reusable and not old:
                reusable["reference_epoch"] = state["reference_epoch"]
        elif kind == "refresh":
            if initial is None or parent is None or not request.reason.strip():
                raise ValueError("Initial references and a change reason required")
            if len(state["rounds"]) - bool(drift and open_round) >= plan["round_limit"]:
                raise ValueError("No round budget for current-conditions acceptance")
            if stage_action:
                reference_issue = _service_selected_evidence_reason(
                    root, plan, state,
                    starting_epoch=state["requires_current_conditions_acceptance"],
                )
                if reference_issue:
                    raise ValueError(f"Cannot establish stage anchors: {reference_issue}")
                if any(not r["terminal"] for r in state["rounds"]):
                    raise ValueError("Stage switches require a settled round boundary")
                if request.stage_config and not old:
                    transition = stages.append(root, plan, state, request.stage_config)
                else:
                    transition = stages.due(state)
                if not transition:
                    raise ValueError("No mandatory transition due")
                if old and old.get("switch_target") != transition["stage_id"]:
                    raise ValueError("Stage retry must retain its target")
                timeout = transition["switch_timeout_seconds"]
                if remaining < timeout + transition["first_round_timeout_seconds"]:
                    raise ValueError("Insufficient search time for switch and first round")
                if request.stage_config and not old:
                    transition["reason"] = request.reason.strip()
                    state["stage_transitions"].append(transition)
                conditions = transition["settings"]["conditions"]
            else:
                if old and old.get("switch_target"):
                    raise ValueError("Use --next-stage to retry a stage switch")
                conditions = state["conditions"] if drift else service_io.read(request.conditions)
            settings = transition["settings"] if transition else plan["evaluation_settings"]
            executor.validate_service_conditions(conditions, adapter=settings.get("box_adapter"))
            if not transition and not old:
                if not drift and conditions == state["conditions"]:
                    raise ValueError("No changed conditions; reuse compatible retained references")
                if not drift and conditions["id"] == state["conditions"]["id"]:
                    raise ValueError("Changed conditions require a new explicit ID")
                refresh_epoch += 1
            elif old and conditions != old["conditions"]:
                raise ValueError("Reference retry must retain its declared conditions")
            elif not transition:
                refresh_epoch = old["reference_epoch"]
            if old or drift:
                if request.target_review is not None:
                    raise ValueError("Drift refreshes and retries reuse the retained target review")
                refresh_review = old.get("target_review") if old else None
            elif "target_review" in plan:
                from ..evaluator.project_objectives import review_service_targets

                refresh_review = review_service_targets(
                    request.target_review, conditions, plan["baseline_revision"], settings,
                    root / ("frozen/protocol" if transition else state["protocol_path"]),
                    python=plan["python"], evaluation_prefix=plan["evaluation_prefix"],
                )
            source, commit = root / plan["baseline_path"], plan["baseline_revision"]
            candidate_id, number = "reference-refresh", None
        else:
            if plan["round_mode"] == "up_to" and not (request.reason or "").strip():
                raise ValueError("Record why search stopped")
            admission = _service_final_reason(
                plan, state, _service_final_reference_reason(root, plan, state),
            )
            if end_search:
                admission = admission or "search_ended"
            selected = state["best"]
            if target is not None:
                selected = service_final_source(
                    root, plan, state, target["attempt_id"], target,
                    operator=stages.operator_verifier(plan),
                )
                if not selected:
                    raise ValueError("target_changed")
            source = (
                service_io.safe_path(root, selected["path"])
                if selected
                else root / plan["baseline_path"]
            )
            commit = selected["revision"] if selected else plan["baseline_revision"]
            candidate_id, number = selected["candidate_id"] if selected else "none", None
            parent = selected.get("parent_reference_at_acceptance") if selected else None
        attempt_id = uuid.uuid4().hex
        prefix = (
            f"rounds/round-{number:02d}"
            if kind == "round"
            else (f"references/epoch-{refresh_epoch}" if kind == "refresh" else kind)
        )
        relative = prefix + "/attempt-" + attempt_id
        directory = service_io.safe_path(root, relative)
        # Timed admission counts input preparation against the search budget, but
        # must not publish an attempt directory before the last budget check.
        controlled_round = kind == "round" and dispatch is not None
        prepared = (
            Path(scratch.enter_context(TemporaryDirectory(prefix=".admission-", dir=root)))
            / directory.name
            if timeout or controlled_round else directory
        )
        prepared.mkdir(parents=True)
        protocol_path = "frozen/protocol" if transition else state["protocol_path"]
        if kind == "final" and selected is not None:
            protocol_path = selected["protocol_path"]
        if repaired_protocol:
            candidates.retain(repaired_protocol, prepared / "protocol", fingerprint=False)
            protocol_path = relative + "/protocol"
            state["protocol_path"] = protocol_path
        observations, raw = _usage_record(getattr(request, "usage_export", None), fingerprint=False)
        if raw is not None:
            (prepared / "agent-usage.json").write_bytes(raw)
        snapshot_id = retained_at = None
        if kind == "round":
            if async_mode:
                retained = prepared / "candidate"
                snapshot_id = candidates.retain(source, retained, plan["candidate_includes"])
                retained_at = time.time()
                commit = _service_snapshot_git.seal_candidate(
                    prepared / "source-git", retained, snapshot_id,
                )
                source_repo = str(directory / "source-git")
            elif commit is None:
                retained = prepared / "candidate"
                snapshot_id = candidates.retain(source, retained, plan["candidate_includes"])
                retained_at = time.time()
                source_repo = None  # The runtime worker binds a private revision after approval.
            else:
                executor.retain_service_revision(
                    source, prepared / "candidate", plan["candidate_includes"], commit
                )
                if executor.service_revision(source, plan["candidate_includes"]) != commit:
                    raise ValueError("Candidate revision changed while retaining inputs")
                source_repo = str(source)
            if controlled_round:
                if snapshot_id is None:
                    raise ValueError("missing_candidate_snapshot")
                if snapshot_id in dispatch["excluded_snapshots"]:
                    raise ValueError("snapshot_already_measured")
        elif kind == "final" and selected:
            source_repo = selected.get("source_repo")
        else:
            source_repo = plan["working_candidate"]
        initial = evaluator.service_reference_snapshot(initial)
        parent = evaluator.service_reference_snapshot(parent)
        pending = {
            "attempt_id": attempt_id,
            "protocol_path": protocol_path,
            "kind": kind,
            "path": relative,
            "candidate_id": candidate_id,
            "revision": commit,
            "source_repo": source_repo,
            "round_number": number,
            "started_at": retained_at if retained_at is not None else time.time(),
            "hypothesis": getattr(request, "hypothesis", None)
            or getattr(request, "reason", None)
            or "Initial baseline",
            "retry_of": retry,
            "repair_reason": repair,
            "role": "candidate" if kind == "round" else "final" if kind == "final" else "baseline",
            "conditions": conditions if kind == "refresh" else state["conditions"],
            "reference_epoch": refresh_epoch,
            "observations": observations,
            "parent": parent,
            "initial": None if plan.get("stage_parent_only") else initial,
            "contexts": list(state["contexts"]),
            "admission_failure": admission,
        }
        if dispatch and dispatch.get("service_devices"):
            pending["service_devices"] = dispatch["service_devices"]
        if getattr(request, "dispatch_id", None) is not None:
            pending["dispatch_id"] = request.dispatch_id
        if kind == "final" and target is not None:
            pending["source_attempt_id"] = selected["attempt_id"]
            pending["selected_at_final"] = selected
        if refs is not None:
            pending["knowledge_refs"] = refs
            pending["knowledge_selection"] = "selected" if refs else "abstained"
        elif abstain:
            pending["knowledge_refs"] = []
            pending["knowledge_selection"] = "abstained"
        pending.update(stages.binding(state, plan))
        if "stage_id" in state:
            pending["contexts"] = [c for c in state["contexts"]
                                   if c.get("reference_epoch") == state["reference_epoch"]]
        if kind == "final" and admission and "stage_id" in state:
            pending["terminal_inconclusive"] = bool(
                request.end_search or time.time() >= _service_deadline(state)
                or ((remaining <= 0 or len(state["rounds"]) >= plan["round_limit"])
                    and admission in ("missing_current_conditions_acceptance",
                                      "mandatory_stage_pending"))
            )
        if end_search:
            pending.update(end_search=True, terminal_inconclusive=True)
        if timeout:
            remaining = search_end - time.time()
            needed = timeout + (transition["first_round_timeout_seconds"] if transition else 0)
            if remaining < needed:
                raise ValueError("Insufficient search time at stage admission")
        if timeout or controlled_round:
            directory.parent.mkdir(parents=True, exist_ok=True)
            prepared.rename(directory)
            scratch.close()
        if timeout:
            pending["stage_timeout_seconds"] = timeout
            pending["evaluation_deadline"] = min(search_end, pending["started_at"] + timeout)
        if transition:
            target_path = "frozen/protocol/" + transition["evaluation_config"]
            if state["stage_index"] >= len(plan["stage_transitions"]):
                if transition.get("frozen_config"):
                    target_path = transition["frozen_config"]
                else:
                    target_path = relative + "/evaluation.json"
                    target_file = service_io.safe_path(root, target_path)
                    atomic_write_json(target_file, transition["settings"])
                    target_file.chmod(0o444)
                    transition["frozen_config"] = target_path
            stages.settings_for(root, plan, {**transition, "stage_protocol": target_path})
            pending.update(
                switch_target=transition["stage_id"], from_stage=state["stage_id"],
                contexts=[], stage_scope=stages.stage_scope(plan, state["stage_index"] + 1),
                from_protocol=state["stage_protocol"], stage_id=transition["stage_id"],
                stage_protocol=target_path, protocol_id=transition["settings"]["protocol_id"],
                conditions=conditions, reference_epoch=state["reference_epoch"] + 1,
                switch_id=old["switch_id"] if old else attempt_id,
                trigger_round=transition["after_completed_rounds"],
                remaining_search_seconds=remaining,
                remaining_rounds=plan["round_limit"] - len(state["rounds"]),
                switch_timeout_seconds=timeout,
                first_round_timeout_seconds=transition["first_round_timeout_seconds"],
            )
        if kind == "refresh":
            if refresh_review is not None:
                pending["target_review"] = refresh_review
            pending["refresh_parent"] = parent
            if plan.get("stage_parent_only"):
                pending.update(revision=parent["revision"], source_repo=parent["source_repo"])
            else:
                pending["refresh_initial"] = initial
        if kind == "round":
            pending.update(diagnosis)
            if state.get("reference_guard_state") is not None:
                pending["reference_guard_before"] = dict(state["reference_guard_state"])
            if async_mode or controlled_round:
                pending["snapshot_id"] = snapshot_id
            if async_mode:
                pending["async_round"] = True
                pending["caller_lock_path"] = f"{relative}/{_round_worker.LOCK}"
                pending.setdefault("evaluation_deadline", _service_deadline(state) - reserve)
        if continuation is not None:
            pending["continuation"] = continuation
            state["state"] = "active"
        state["pending"] = pending
        static_round.begin(root, plan, pending, _service_deadline(state) - reserve,
                           snapshot_id=snapshot_id)
        if async_mode and static_round.has_check(pending):
            async_round.reset_progress(root, pending)
        writer = (
            durable_write_json
            if (static_round.has_check(pending) or async_mode)
            else atomic_write_json
        )
        diagnosis_trace.save_state(root, state, writer)
        if static_round.has_check(pending):
            static_round.retain_record(root, pending)
        if transition or (continuation and "stage_id" in state):
            atomic_write_json(root / "summary.json", _service_summary(root, plan, state))
        if static_round.has_check(pending):
            return _service_status(root, plan, state)
        if async_mode:
            try:
                return async_round.submit(root, pending)
            except BaseException:
                state["pending"] = None
                if added_round_slot and state["rounds"]:
                    state["rounds"].pop()
                diagnosis_trace.save_state(root, state, durable_write_json)
                raise
        try:
            if admission:
                result = {
                    "assessment": evaluator.service_assessment("INCONCLUSIVE", admission),
                    "cleanup_verified": True,
                    "elapsed_seconds": 0,
                }
            else:
                result = _service_execute(
                    root, directory, plan, state, pending.get("evaluation_deadline",
                                                              _service_deadline(state) - reserve)
                )
        except (Exception, KeyboardInterrupt) as error:
            receipt = directory / "execution/execution.json"
            try:
                result = service_io.read(receipt)
            except (OSError, ValueError):
                result = {"cleanup_verified": None}
            result["assessment"] = evaluator.service_assessment(
                "INCONCLUSIVE",
                f"coordinator: {error}",
                performance=(result.get("assessment") or {}).get("performance"),
                quality_passed=(result.get("assessment") or {}).get("quality_passed"),
            )
        execution_dir = directory / "execution"
        execution_dir.mkdir(exist_ok=True)
        atomic_write_json(execution_dir / "execution.json", result)
        return _service_settle(root, plan, state, pending, result)
