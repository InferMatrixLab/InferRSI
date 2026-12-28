"""One CPU service round driven exclusively through public Manager requests."""

import json
import math
import uuid
from copy import deepcopy
from pathlib import Path
from subprocess import TimeoutExpired

from ...records.service_io import no_fingerprints
from ...records.stream_pool.observation import epoch, root_id
from ...records.stream_pool.operations import operation
from ...records.stream_pool.receipts import content, identifier, sequence
from .. import EvaluateSessionRound, RecoverSession, SessionStatus, WaitSession

_FIELDS = ("pool_id", "slot_id", "operation_id", "source_revision", "revision", "protocol_id")
_NOTICE = "Synthetic contract data, not a hardware result"


class _Unverified(ValueError):
    """A local reason suitable for the durable record, independent of native exception text."""


class _Pending(_Unverified):
    """An incomplete public observation that permits another read of the same operation."""


def _require(condition, reason):
    if not condition:
        raise _Unverified(reason)


def _seconds(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
             "invalid_budget")
    return value


def _reservation(identity, session, candidate):
    _require(set(identity) == {*_FIELDS, "slot_generation", "reference_epoch",
                               "baseline_revision", "manifest_id", "candidate_id"},
             "unexpected_identity")
    for key in (*_FIELDS, "baseline_revision", "manifest_id", "candidate_id"):
        identifier(identity, key)
    sequence(identity, "slot_generation")
    epoch(identity)
    return {**identity, "root": str(session.resolve()), "session_id": root_id(session),
            "candidate": str(candidate.resolve()), "round_number": 1}


def _session(state, job):
    _require(state["session"] == job["root"] and epoch(state) == job["reference_epoch"],
             "session_mismatch")
    _require(root_id(Path(job["root"])) == job["session_id"], "session_replaced")


def _begin(before, job):
    _session(before, job)
    base = before["latest_observation"]
    _require(before["evaluation_mode"] == "service_reuse" and before["state"] == "active"
             and before["pending"] is None and before["rounds"] == []
             and type(before["allocated_rounds"]) is int and before["allocated_rounds"] == 0
             and type(before["completed_rounds"]) is int and before["completed_rounds"] == 0
             and before["accepted_attempt_ids"] == [] and not before["final_attempts"]
             and before["next_action"] == "edit_candidate_and_submit_round",
             "expected_fresh_diagnosed_session")
    _require(base["kind"] == "baseline" and base["revision"] == job["baseline_revision"]
             and base["attempt_id"] == before["best"]["attempt_id"]
             and base["assessment"]["verdict"] == "PASS"
             and base["execution"]["cleanup_verified"] is True
             and base["execution"]["external_cleanup_verified"] is True, "baseline_mismatch")
    available = _seconds(before["remaining_search_seconds"])
    _require(available > 0, "exhausted_budget")
    # A random token in the existing public hypothesis field survives a lost response.
    # A second submission of the same source cannot prove ownership by revision alone.
    return {
        "job": job, "baseline_attempt": identifier(base, "attempt_id"),
        "diagnosis_id": identifier(before["diagnosis"], "id"),
        "hypothesis": f"Replace integer loop with exact closed form [{uuid.uuid4().hex}]",
        "reserved_seconds": available, "conflicts": [],
    }


def _attempt(row, record, *, pending):
    job = record["job"]
    attempt = identifier(row, "attempt_id")
    _require(attempt != record["baseline_attempt"] and row["kind"] == "round"
             and row["role"] == "candidate" and row["hypothesis"] == record["hypothesis"]
             and row["diagnosis_id"] == record["diagnosis_id"]
             and sequence(row, "round_number") == job["round_number"]
             and epoch(row) == job["reference_epoch"] and row.get("retry_of") is None,
             "attempt_mismatch")
    if pending:
        _require(row.get("async_round", False) is False, "unexpected_async_round")
    if pending and row["revision"] is None:
        # Static checks may precede both source fields. Pin the attempt for later
        # comparison without treating a provisional identity as a runtime binding.
        _require(row["source_repo"] in (None, job["candidate"])
                 and (row.get("execution") or {}).get("binding") is None, "attempt_mismatch")
    else:
        _require(row["revision"] == job["revision"] and row["source_repo"] == job["candidate"],
                 "attempt_mismatch")
    return attempt


def _budget(view, result):
    """Search time is a decreasing wall-clock allowance for this unprofiled CPU round."""
    remaining = _seconds(view["remaining_search_seconds"])
    if remaining > result.get("remaining_seconds", result["reserved_seconds"]):
        result["conflicting_remaining_seconds"] = remaining
        raise _Unverified("budget_increased")
    result["remaining_seconds"] = remaining
    result["budget_delta_seconds"] = result["reserved_seconds"] - remaining


def _observe(row, record, result, *, pending=False):
    """Bind public facts monotonically, allowing a partial duration only while in flight."""
    attempt = _attempt(row, record, pending=pending)
    _require(result.setdefault("attempt_id", attempt) == attempt, "changed_attempt")
    if not pending or "candidate_id" in row:
        candidate = identifier(row, "candidate_id")
        _require(result.setdefault("native_candidate_id", candidate) == candidate,
                 "changed_candidate")
    execution = row.get("execution") or {}
    binding = execution.get("binding")
    if binding is not None:
        _require(binding["attempt_id"] == attempt
                 and binding["revision"] == record["job"]["revision"], "binding_mismatch")
        identifier(binding, "run_id")
        no_fingerprints(binding)
        if "binding" not in record:
            record["binding"] = deepcopy(binding)
        _require(content(record["binding"]) == content(binding), "binding_mismatch")
    if row.get("elapsed_seconds") is not None:
        elapsed = _seconds(row["elapsed_seconds"])
        known = result.get("known_seconds")
        if known is not None and elapsed != known and (
            elapsed < known or "reported_verdict" in result
        ):
            result["conflicting_seconds"] = elapsed
            raise _Unverified("duration_mismatch")
        result["known_seconds"] = elapsed
    if not pending:
        verdict = row["assessment"]["verdict"]
        _require(verdict in ("PASS", "FAIL", "INCONCLUSIVE")
                 and result.setdefault("reported_verdict", verdict) == verdict, "verdict_mismatch")
    return attempt


def _status(run, session, record, cleanup_receipt, result, checkpoint):
    status = run(SessionStatus(session=session))
    _session(status, record["job"])
    _budget(status, result)
    pending = status["pending"]
    if pending is not None:
        _observe(pending, record, result, pending=True)
        if pending["revision"] is None:
            raise _Pending("awaiting_revision")
        if status["next_action"] != "recover_existing_attempt_without_relaunch":
            raise _Pending("unresolved_attempt")
        result["recovery_required"] = True
        checkpoint()
        try:
            run(RecoverSession(session=session, cleanup_receipt=cleanup_receipt))
        except ValueError as error:
            raise _Pending("recovery_unconfirmed") from error
        status = run(SessionStatus(session=session))
        _session(status, record["job"])
        _budget(status, result)
        if status["pending"] is not None:
            _observe(status["pending"], record, result, pending=True)
            raise _Pending("unresolved_recovery")
    return status


def _bound(status, record, result):
    job = record["job"]
    _session(status, job)
    _require(status["pending"] is None and len(status["rounds"]) == 1
             and sequence(status, "allocated_rounds") == job["round_number"],
             "round_not_unique")
    row = status["rounds"][0]
    attempt = _observe(status["latest_observation"], record, result)
    _require(sequence(row, "round_number") == job["round_number"]
             and row["attempt_id"] == attempt, "round_mismatch")
    return attempt


def _cleanup(observation):
    execution = observation["execution"]
    _require(execution["cleanup_verified"] is True
             and execution.get("client_cleanup_verified", True) is True, "cleanup_unknown")
    steps = {step["id"]: step for step in execution["steps"]}
    _require(len(steps) == len(execution["steps"]), "duplicate_step")
    service = steps["service"]
    if service["status"] == "skipped":
        _require(observation["assessment"]["verdict"] == "FAIL"
                 and observation["assessment"]["reason"] == "functional_check_rejected"
                 and service["reason"] == "precheck_rejected"
                 and steps["precheck"]["status"] == "completed"
                 and steps["precheck"]["result"]["passed"] is False
                 and not any(k in service for k in ("pid", "process_group_id", "owner_path",
                                                     "started_at"))
                 and "stop" not in steps, "unconfirmed_skip")
        return "not_performed"
    stop = steps.get("stop", {})
    _require(execution.get("external_cleanup_verified") is True
             and service["status"] == "completed" and stop.get("status") == "completed"
             and stop["result"]["status"] == "completed"
             and stop["result"]["cleanup_complete"] is True
             and content(stop["result"]["binding"]) == content(execution["binding"]),
             "missing_stop_receipt")
    return "stopped"


def _settled(wait, record, target, result):
    job = record["job"]
    # Progress and timeout replies may contain only the target and session path.
    _require(wait["session"] == job["root"] and wait["attempt_id"] == target
             and sequence(wait, "round_number") == job["round_number"], "wait_mismatch")
    if (wait.get("timed_out") is True or wait.get("worker_running") is True
            or wait.get("state") == "worker_exited_unsettled"):
        raise _Pending("wait_incomplete")
    _session(wait, job)
    _budget(wait, result)
    _require(wait.get("reached") == "settled" and wait.get("authoritative") is True
             and type(wait.get("exit_code")) is int and wait["pending"] is None
             and wait.get("worker_running", False) is False and not wait.get("timed_out")
             and wait.get("verdict") in ("PASS", "FAIL", "INCONCLUSIVE"),
             "unconfirmed_settlement")
    observation = wait["observation"]
    binding = observation["execution"]["binding"]
    _require(observation["assessment"]["verdict"] == wait["verdict"]
             and _observe(observation, record, result) == target, "wait_mismatch")
    result["run_id"] = identifier(binding, "run_id")
    result["native_exit_code"] = wait["exit_code"]
    result["native_state"] = wait["state"]
    result["service"] = _cleanup(observation)
    result["native_cleanup_verified"] = True
    _require(wait["exit_code"] == 0 and wait["state"] == "active", "unconfirmed_settlement")
    result["known_seconds"] = _seconds(observation["elapsed_seconds"])
    return observation


def _request(job, binding):
    row = {key: job[key] for key in (*_FIELDS, "slot_generation", "session_id",
                                     "reference_epoch", "root")}
    row.update(attempt_id=binding["attempt_id"], run_id=binding["run_id"])
    no_fingerprints(row)
    return {"version": 1, "requests": [row]}


def _check_pool_gaps(gaps):
    """The service has no evidence for any of the three independent pool gates."""
    required = {"S0", "S2", "same_window_canary"}
    _require(isinstance(gaps, list), "invalid_pool_gaps")
    seen = set()
    for gap in gaps:
        _require(isinstance(gap, dict) and isinstance(gap.get("field"), str),
                 "invalid_pool_gaps")
        field = gap["field"]
        if field in required:
            _require(field not in seen and gap.get("reason_kind") == "unverified"
                     and gap.get("reason") == "no_pool_evidence"
                     and gap.get("source") == "native_session", "invalid_pool_gaps")
            seen.add(field)
    _require(seen == required, "missing_pool_gaps")


def _check_index(index, request, observation, status, result):
    job = request["requests"][0]
    _require(type(index["version"]) is int and index["version"] == 1, "unexpected_version")
    snapshot, = index["sessions"]
    result["collection"] = snapshot["status"]
    result["gaps"] = snapshot["gaps"]
    result["pool_gaps"] = snapshot.get("pool_gaps")
    _require(result["collection"] == "observed", "collection_incomplete")
    row, = snapshot["records"]
    result["record_gaps"] = row["gaps"]
    _check_pool_gaps(result["pool_gaps"])
    expected = {k: v for k, v in job.items() if k != "root"}
    native, projected = observation["execution"], row["execution"]
    _require(content(snapshot["binding"]) == content(expected)
             and snapshot["session_id"] == job["session_id"]
             and snapshot["protocol_id"] == job["protocol_id"]
             and epoch(snapshot) == epoch(row) == epoch(job)
             and row["kind"] == "round" and row["role"] == "candidate"
             and row["candidate_id"] == observation["candidate_id"]
             and sequence(row, "round_number") == observation["round_number"]
             and row["attempt_id"] == job["attempt_id"] and row["revision"] == job["revision"]
             and content(projected["binding"]) == content(native["binding"])
             and content(row["assessment"]) == content(observation["assessment"])
             and snapshot["accepted_attempt_ids"] == status["accepted_attempt_ids"],
             "readback_mismatch")
    cleanup = row["cleanup"]
    for key in ("cleanup_verified", "external_cleanup_verified", "client_cleanup_verified"):
        _require((key in native) == (key in projected)
                 and native.get(key) is projected.get(key), "readback_" + key + "_mismatch")
    _require(_cleanup(row) == result["service"], "readback_service_mismatch")
    verified = (cleanup.get("service") == "not_performed" and "domain_empty" not in cleanup
                if result["service"] == "not_performed"
                else cleanup.get("domain_empty") is True and "service" not in cleanup)
    _require(result["collect_exit"] == 0 and snapshot["gaps"] == [] and row["gaps"] == []
             and verified, "incomplete_evidence")
    result["cleanup_verified"] = True
    membership, = snapshot["rounds"]
    _require(sequence(membership, "round_number") == observation["round_number"]
             and membership["diagnosis_id"] == observation["diagnosis_id"]
             and membership["attempt_ids"] == [job["attempt_id"]]
             and epoch(membership) == epoch(job) and membership["search_only"] is False,
             "invalid_round_membership")
    best = snapshot["best"]
    _require(best["attempt_id"] == status["best"]["attempt_id"]
             and identifier(best, "candidate_id") == status["best"]["candidate_id"]
             and best["revision"] == status["best"]["revision"], "selection_mismatch")
    selected = best["attempt_id"] == job["attempt_id"]
    accepted = job["attempt_id"] in snapshot["accepted_attempt_ids"]
    _require(row["current_best"] is selected and row["selected"] is selected
             and observation["selected"] is selected and row["current_epoch"] is True
             and row["in_acceptance_list"] is accepted
             and type(row["current_eligible"]) is bool, "invalid_eligibility")
    assessment = row["assessment"]
    eligible = (
        selected and membership["comparable"] is True and membership["promoted"] is True
        and row["execution"]["status"] == "completed" and assessment["status"] == "completed"
        and assessment["verdict"] == "PASS" and assessment["eligible"] is True
        and assessment["quality_passed"] is True and assessment["performance"]["passed"] is True
        and row["current_eligible"] and row["in_acceptance_list"]
        and best["candidate_id"] == row["candidate_id"]
        and best["revision"] == job["revision"] and epoch(best) == epoch(job)
    )
    _require(not selected or eligible, "inconsistent_selected_candidate")
    # A verified native selection cannot establish the three independent pool gates.
    result.update(status="settled", native_selected=eligible, slot="released")


def _reconcile(session, record, run, collect, cleanup_receipt, result, checkpoint):
    job = record["job"]
    status = _status(run, session, record, cleanup_receipt, result, checkpoint)
    if status["rounds"] == [] and status["allocated_rounds"] == 0:
        # Absence of a public round cannot distinguish rejection from delayed delivery.
        result["operator_action"] = "inspect_submission"
        raise _Pending("round_not_visible")
    target = _bound(status, record, result)
    result["recovery_required"] = False
    _require(result["reported_verdict"] == status["rounds"][0]["verdict"], "verdict_mismatch")
    timeout = result["remaining_seconds"]
    _require(timeout > 0, "exhausted_budget")
    checkpoint()
    wait = run(WaitSession(session=session, until="settled", attempt=target, timeout=timeout))
    observation = _settled(wait, record, target, result)
    execution = observation["execution"]
    checkpoint()
    final = run(SessionStatus(session=session))
    _require(_bound(final, record, result) == target, "changed_attempt")
    _budget(final, result)
    _require(all(view["latest_observation"].get("elapsed_seconds") is not None
                 for view in (status, final)), "missing_duration")
    _require(final["state"] == "active"
             and sequence(final, "completed_rounds") == job["round_number"]
             and content(final["rounds"]) == content(status["rounds"])
             and content(final["latest_observation"]["execution"]) == content(execution)
             and content(final["latest_observation"]["assessment"])
             == content(observation["assessment"])
             and final["accepted_attempt_ids"] == wait["accepted_attempt_ids"]
             and content(final["best"]) == content(wait["best"]), "session_not_quiescent")
    result.update(verdict=wait["verdict"], charge_attempt=target, charge_pending=False)
    request = _request(job, execution["binding"])
    checkpoint()
    try:
        code, index = collect(deepcopy(request))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        # A lost CLI response permits another read. A decoded but inconsistent
        # snapshot below remains a permanent evidence conflict.
        raise _Pending("unreadable_collection") from error
    _require(type(code) is int, "invalid_exit_code")
    result["collect_exit"] = code
    _check_index(index, request, observation, final, result)


def run_one(pool: Path, session: Path, candidate: Path, identity: dict, *,
            other_roots: tuple[Path, ...], run, collect, cleanup_receipt: Path | None = None,
            reconcile_only: bool = False):
    """Settle one candidate in an exclusively owned, diagnosed CPU session.

    The caller supplies all remaining roots and stops external writers for the
    duration. The request adapter runs public Manager operations. The collection
    adapter returns the CLI process exit code and its unmodified v1 document.
    Explicit reconciliation requires an existing reservation and never submits.
    """
    job = _reservation(identity, session, candidate)
    excluded = (session, candidate, *other_roots)
    with operation(pool, excluded) as (chains, record, _, save):
        submitted = None
        lost = False
        if record is None:
            _require(not reconcile_only, "missing_reservation")
            before = run(SessionStatus(session=session))
            record = _begin(before, job)
            record["roots"] = chains
            save(record)
            try:
                submitted = run(EvaluateSessionRound(
                    session=session, candidate=candidate, hypothesis=record["hypothesis"],
                    async_round=False,
                ))
            except (Exception, KeyboardInterrupt) as error:
                # Delivery failure is ambiguous even if it precedes the first visible receipt.
                record["submission_error"] = type(error).__name__
                lost = True
        elif content(record["job"]) != content(job):
            if not any(content(job) == content(other) for other in record["conflicts"]):
                record["conflicts"].append(job)
                save(record)
            raise ValueError("Conflicting or stale submission")
        elif "result" in record:
            previous = record["result"]
            proof = cleanup_receipt is not None and previous.get("recovery_required")
            if not previous.get("reconcilable") or not (reconcile_only or proof):
                return previous
        else:
            lost = True

        result = deepcopy(record.get("result") or record.get("progress")) or {
            "notice": _NOTICE, "status": "unresolved", "verdict": "INCONCLUSIVE",
            "slot": "isolated", "cleanup_verified": False, "reply_lost": lost,
            "charge_pending": True, "reserved_seconds": record["reserved_seconds"],
            "native_selected": False, "promotion_allowed": False,
        }
        result.pop("reason", None)
        result.pop("operator_action", None)
        result["reconcilable"] = False

        def checkpoint():
            # A crash between public requests preserves the binding without permitting relaunch.
            record.pop("result", None)
            record["progress"] = result
            save(record)

        try:
            if submitted is not None:
                _session(submitted, job)
                pending = submitted["pending"]
                row = submitted["latest_observation"] if pending is None else pending
                _observe(row, record, result, pending=pending is not None)
                _budget(submitted, result)
                checkpoint()
            _reconcile(session, record, run, collect, cleanup_receipt, result, checkpoint)
        except (Exception, KeyboardInterrupt) as error:
            result["reason"] = (str(error) if isinstance(error, _Unverified)
                                else type(error).__name__)
            result["reconcilable"] = isinstance(
                error, (_Pending, OSError, TimeoutExpired, KeyboardInterrupt)
            )
            if "charge_attempt" in result:
                result["status"] = "quarantined"
        record.pop("progress", None)
        record["result"] = result
        save(record)
        return result
