"""One durable Final dispatch right per CPU search, followed only by readbacks."""

import uuid
from copy import deepcopy
from pathlib import Path

from ...records.service_io import no_fingerprints
from ...records.stream_pool.final import final_operation
from ...records.stream_pool.observation import root_id
from ...records.stream_pool.receipts import content, identifier
from .. import FinalizeSession, SessionStatus
from .final_evidence import (
    NOTICE,
    Conflict,
    admission,
    check_attempt,
    check_target,
    cleanup,
    execution_proof,
    native_check,
    require,
    seconds,
)
from .final_projection import independent_checks, match, select, valid_manifests

_INVALID = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def _skip(result, reason, *, isolated=True):
    result.update(status="not_performed", reason=reason, execution_count=0, known_seconds=0,
                  charge_pending=False, reserved_seconds=0,
                  slot="isolated" if isolated else "released")


def _begin(identity, source, before, idle, selection_id, holder, manifests):
    job = source["job"]
    try:
        reason = admission(before, source, holder)
        if not reason and not valid_manifests(manifests):
            reason = "invalid_holdouts"
    except _INVALID:
        reason = "incomplete_admission_evidence"
    script, projection = select(source, idle, selection_id, reason is None)
    result = {
        "notice": NOTICE, "publications": 0, "promotion_allowed": False,
        "status": "unknown", "verdict": "INCONCLUSIVE", "slot": "isolated",
        "request_count": 0, "execution_count": None, "charge_pending": True,
        "known_seconds": None, "reserved_seconds": seconds(before["remaining_seconds"]),
        "pool_gaps": (source.get("result") or source.get("progress") or {}).get("pool_gaps"),
        "checks": {},
    }
    record = {"identity": identity, "before": before, "script": script, "projection": projection,
              "source_job": job,
              "manifests": deepcopy(manifests), "result": result, "transitions": []}
    if reason:
        _skip(result, reason, isolated=reason != "no_current_candidate"
              or source["result"]["native_selected"] is not False)
        return record
    best = before["best"]
    parent = best["parent_reference_at_acceptance"]
    selected = projection["selections"][selection_id]
    operation = uuid.uuid4().hex
    record["selection"] = {
        "search_id": job["pool_id"], "selection_id": selection_id, "final_operation_id": operation,
        "slot_id": job["slot_id"], "slot_generation": job["slot_generation"],
        "source_operation_id": selected["source"]["operation_id"],
        "source_attempt_id": selected["source"]["attempt_id"],
        "candidate_id": best["candidate_id"], "revision": best["revision"],
        "reference_epoch": best["reference_epoch"], "parent_attempt_id": parent["attempt_id"],
        "parent_revision": parent["revision"], "baseline_revision": job["baseline_revision"],
        "protocol_path": best["protocol_path"], "final_protocol": selected["final_protocol"],
    }
    record["reason"] = f"Complete the single CPU search [{operation}]"
    # There is deliberately no retryable state between this write and dispatch.
    result.update(request_count=None, reason="dispatch_unconfirmed")
    return record


def _conflict(record, reason):
    record.setdefault("conflict", reason)
    record["result"].update(reason=record["conflict"], status="unknown", verdict="INCONCLUSIVE",
                            execution_count=None, slot="isolated", charge_pending=True)


def _blocked(state):
    reason = state["final_block_reason"]
    return (state["state"] == "completed" and state["can_finalize"] is False
            and reason in ("deadline_exhausted", "mandatory_stage_pending",
                           "missing_current_conditions_acceptance")
            and state.get("stop_reason") == reason and state["pending"] is None
            and state["final"] is None and state["final_attempts"] == [])


def _budget(record, state):
    """The unprofiled CPU exercise has a fixed deadline across public readbacks."""
    result = record["result"]
    initial = record["before"]["remaining_seconds"]
    remaining = seconds(state["remaining_seconds"])
    if remaining > result.get("remaining_seconds", initial):
        result.setdefault("conflicting_remaining_seconds", remaining)
        raise Conflict("budget_increased")
    result.update(remaining_seconds=remaining, budget_delta_seconds=initial - remaining)


def _observe(record, state):
    """Track an ID through pending and settlement without charging its transitions."""
    result, before = record["result"], record["before"]
    require(state["session"] == before["session"]
            and state["working_candidate"] == before["working_candidate"], "wrong_session")
    pending, settled, row = state["pending"], state["final_attempts"], state["final"]
    require(isinstance(settled, list), "invalid_final_list")
    ids = {identifier(entry, "attempt_id") for entry in settled}
    if (row is not None and row.get("hypothesis") == record["reason"]
            and row.get("elapsed_seconds") is not None):
        # A conflicting second ID prevents attribution but must not erase observed cost.
        costs = result.setdefault("observed_seconds", {})
        costs.setdefault(identifier(row, "attempt_id"), seconds(row["elapsed_seconds"]))
    if pending is not None:
        require(pending["kind"] == "final", "unexpected_pending")
        ids.add(identifier(pending, "attempt_id"))
    if row is not None:
        ids.add(identifier(row, "attempt_id"))
    if not ids:
        check_target(state, before)
        require(content(state["latest_observation"]) == content(before["latest_observation"]),
                "unexpected_latest_observation")
        require(not record["transitions"], "attempt_disappeared")
        return "blocked" if _blocked(state) else "unknown"
    require(len(ids) == 1 and len({content(s) for s in settled}) <= 1, "multiple_final_receipts")
    attempt, = ids
    target = record["selection"]
    observed = pending if row is None else row
    require(observed is not None and observed["hypothesis"] == record["reason"],
            "unbound_final_attempt")
    require(attempt not in (target["source_attempt_id"], target["parent_attempt_id"])
            and result.setdefault("attempt_id", attempt) == attempt, "changed_final_attempt")
    result["request_count"] = 1
    stage = "settled" if settled and pending is None else "pending"
    transitions = record["transitions"]
    if not transitions or transitions[-1]["stage"] != stage:
        require(not transitions or stage == "settled", "attempt_regressed")
        transitions.append({"attempt_id": attempt, "stage": stage})
    if observed.get("elapsed_seconds") is not None:
        elapsed = seconds(observed["elapsed_seconds"])
        known = result["known_seconds"]
        require(known is None or known == elapsed or (
            "reported_verdict" not in result and known < elapsed), "duration_changed")
        result["known_seconds"] = elapsed
    check_target(state, before)
    check_attempt(observed, record)
    require(state["can_finalize"] is False
            and state["final_block_reason"] == "unresolved_attempt_or_pause",
            "inconsistent_final_admission")
    if pending is not None:
        check_attempt(pending, record)
        require(pending["revision"] == target["revision"]
                and pending["protocol_path"] == target["protocol_path"], "pending_mismatch")
        record.setdefault("pending", state)
        result.update(status="pending", reason="awaiting_settlement")
        if not settled and row is None:
            return "pending"
    # During an overlapping read the summary and observation are already
    # evidence. Pin both before waiting for the pending entry to disappear.
    require(row is not None and settled, "incomplete_final_history")
    summary = settled[0]
    assessment = row.get("assessment") or {}
    require(content(state["latest_observation"]) == content(row)
            and summary["observation"] == row["path"] + "/observation.json"
            and summary["candidate_id"] == row["candidate_id"]
            and summary["revision"] == row["revision"]
            and summary["verdict"] == assessment.get("verdict")
            and summary["reason"] == assessment.get("reason"), "inconsistent_final_history")
    result["reported_verdict"] = summary["verdict"]
    require(content(record.setdefault("observed_final", row)) == content(row),
            "changed_final_receipt")
    if pending is not None:
        return "pending"
    terminal = (state["state"] == "completed" and summary["verdict"] in ("PASS", "FAIL"))
    blocked = state["state"] == "blocked" and summary["verdict"] == "INCONCLUSIVE"
    require((terminal or blocked) and state.get("stop_reason") == record["reason"],
            "unexpected_terminal_state")
    return "settled"


def _inspect(record, state):
    try:
        # Bind native duration first so a clock inconsistency cannot erase a known cost.
        stage = _observe(record, state)
        _budget(record, state)
        return stage
    except _INVALID as error:
        _conflict(record, str(error) if isinstance(error, Conflict) else "invalid_final_evidence")
        return "conflict"


def _finish(record, observe):
    result, target = record["result"], record["selection"]
    row = record["observed_final"]
    source = record["before"]["best"]["binding"]
    binding = execution_proof(row, source)
    expected = {**target, "attempt_id": row["attempt_id"], "run_id": binding["run_id"],
                "revision": binding["revision"]}
    checks = result["checks"]
    try:
        checks["native"] = native_check(row, source)
    except _INVALID:
        checks["native"] = "INCONCLUSIVE"
    checks["cleanup"] = "PASS" if cleanup(row["execution"]) else "INCONCLUSIVE"
    evidence = _receipts(observe, expected)
    actual = evidence.get("actual", {})
    record["receipts"] = evidence
    checks.update(independent_checks(record, expected, evidence))
    try:
        projection = match(record, row, binding, actual) if actual else "unconfirmed"
    except _INVALID:
        projection = "unconfirmed"
    result["match"] = projection
    consistent = content(expected) == content(actual) and projection == "matched"
    reason = "checks_complete" if consistent else "identity_mismatch"
    result.update(status="settled", reason=reason if evidence else "awaiting_receipts",
                  charge_attempt=row["attempt_id"], execution_count=1,
                  reserved_seconds=0, charge_pending=False)
    _verdict(record, consistent)


def _receipts(observe, expected):
    try:
        evidence = deepcopy(observe(deepcopy(expected)))
        if isinstance(evidence, dict):
            no_fingerprints(evidence)
            content(evidence)
            return evidence
    except Exception:
        pass
    return {}


def _verdict(record, consistent):
    result = record["result"]
    checks = result["checks"]
    reasons = {}
    for role, value in checks.items():
        if value == "PASS":
            continue
        if role == "native":
            reasons[role] = (record["observed_final"]["assessment"].get("reason")
                             if value == result["reported_verdict"] else "incomplete_native_proof")
        elif role == "cleanup":
            reasons[role] = "cleanup_unconfirmed"
        elif role not in record["receipts"]:
            reasons[role] = "missing_receipt"
        elif role == "return":
            reasons[role] = "return_unconfirmed"
        else:
            reasons[role] = "synthetic_rejection" if value == "FAIL" else "unverified_receipt"
    result["check_reasons"] = reasons
    if not consistent or "INCONCLUSIVE" in checks.values():
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(v == "PASS" for v in checks.values()) else "FAIL"
    released = checks["cleanup"] == checks["return"] == "PASS" and consistent
    result.update(verdict=verdict, slot="released" if released else "isolated")


def _supplement(record, observe, save):
    """Read a missing envelope or confirm return without replacing any observed verdict."""
    result = record["result"]
    checks = result["checks"]
    if result["reason"] == "awaiting_receipts" and not record["receipts"]:
        _finish(record, observe)
        if record["receipts"]:
            save(record)
        return
    if (result["reason"] != "checks_complete" or checks["return"] == "PASS"
            or checks["cleanup"] != "PASS"):
        return
    target = record["receipts"]["actual"]
    evidence = _receipts(observe, target)
    supplemental = independent_checks(record, target, evidence)
    if (content(evidence.get("actual")) == content(target)
            and supplemental["return"] == "PASS"):
        for role in ("L3", "L4"):
            if checks[role] == "PASS" and supplemental[role] == "FAIL":
                record.setdefault("conflicting_receipts", {})[role] = evidence[role]
                checks[role] = "INCONCLUSIVE"
        record["confirmed_return"] = evidence["return"]
        checks["return"] = "PASS"
        _verdict(record, True)
        save(record)


def _reconcile(record, status, observe, save):
    result = record["result"]
    try:
        after = status()
    except Exception:
        result["reason"] = record.get("conflict", "status_unavailable")
        save(record)
        return
    record["after"] = after
    if not isinstance(after, dict) or "rounds" not in after:
        _conflict(record, "missing_round_history")
        save(record)
        return
    stage = _inspect(record, after)
    reply = record.get("reply_stage")
    if record.get("conflict"):
        _conflict(record, record["conflict"])
    elif (reply in ("blocked", "settled") and stage != reply) or reply == "unknown":
        _conflict(record, "reply_status_disagree")
    elif stage == reply == "blocked":
        if record["reply"]["final_block_reason"] != after["final_block_reason"]:
            _conflict(record, "reply_status_disagree")
        else:
            _skip(result, after["final_block_reason"], isolated=False)
    elif stage == "settled":
        save(record)
        try:
            _finish(record, observe)
        except _INVALID as error:
            _conflict(record, str(error) if isinstance(error, Conflict) else "invalid_receipt")
    elif stage != "pending":
        result["reason"] = "no_confirmed_outcome"
    save(record)


def rehearse(pool: Path, search_id: str, *, round_pool: Path, session: Path, candidate: Path,
             host: Path, idle: Path, holdout: Path, other_roots: tuple[Path, ...],
             selection_id: str, current_holder, manifests: dict, run, observe,
             reconcile_only=False) -> dict:
    """Use public Manager requests only. Existing searches never regain the dispatch right.

    The fixture supplies the live holder, the complete exclusion set and a read-only
    receipt adapter. Private exercise inputs are never forwarded to the session.
    """
    with final_operation(pool, search_id, round_pool=round_pool, session=session,
                         candidate=candidate, host=host, idle=idle, holdout=holdout,
                         other_roots=other_roots) as (identity, source, record, check, save):
        job = source["job"]
        require(job["root"] == str(session.resolve()) and job["session_id"] == root_id(session)
                and job["candidate"] == str(candidate.resolve()), "round_root_mismatch")

        def status():
            check()
            return deepcopy(run(SessionStatus(session=session)))

        if record is not None:
            require(content(record["source_job"]) == content(job), "round_job_changed")
            require(content(record["manifests"]) == content(manifests), "holdouts_changed")
            result = record["result"]
            if result["status"] == "settled" and reconcile_only:
                _supplement(record, observe, save)
            elif result["status"] in ("unknown", "pending") and not record.get("conflict"):
                _reconcile(record, status, observe, save)
            return result
        require(not reconcile_only, "missing_final_reservation")
        before = status()
        require(before["session"] == job["root"]
                and before["working_candidate"] == job["candidate"],
                "wrong_session")
        record = _begin(identity, source, before, idle, selection_id, current_holder(), manifests)
        result = record["result"]
        save(record)
        if result["status"] == "not_performed":
            return result
        latest = status()
        record["pre_call"] = latest
        try:
            reason = admission(latest, source, current_holder())
            check_target(latest, before)
            if not reason:
                _budget(record, latest)
        except Conflict as error:
            reason = str(error)
        except _INVALID:
            reason = "target_changed"
        if reason:
            result["request_count"] = 0
            _skip(result, reason)
            save(record)
            return result
        save(record)
        check()
        request = FinalizeSession(session=session, reason=record["reason"])
        result["request_count"] = 1
        try:
            record["reply"] = deepcopy(run(request))
        except Exception:
            result["reply_lost"] = True
        else:
            result["reply_lost"] = False
            record["reply_stage"] = _inspect(record, record["reply"])
        save(record)
        _reconcile(record, status, observe, save)
        return result
