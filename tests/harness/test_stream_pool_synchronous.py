"""Fault injection at public request boundaries. Synthetic contract data, not a hardware result."""

import json
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from inferrsi.harness.manager import (
    EvaluateSessionRound,
    RecoverSession,
    SessionStatus,
    WaitSession,
)
from inferrsi.harness.manager.stream_pool.synchronous import run_one
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.stream_pool import operations


class Fixture:
    """Each fault receives fresh physical roots and independently delivered public views."""

    def __init__(self, root):
        self.pool, self.session, self.work = (root / x for x in ("pool", "session", "work"))
        for path in (self.pool, self.session, self.work):
            path.mkdir()
        self.identity = {
            "slot_id": "A", "pool_id": "pool", "slot_generation": 3, "operation_id": "op",
            "manifest_id": "manifest", "candidate_id": "order", "protocol_id": "protocol",
            "source_revision": "source", "revision": "B", "baseline_revision": "A",
            "reference_epoch": 0,
        }
        self.calls = Counter()
        self.journal = self.pool / "control/operation.json"
        self.before = {
            "session": str(self.session), "reference_epoch": 0, "state": "active", "pending": None,
            "evaluation_mode": "service_reuse", "remaining_search_seconds": 60,
            "allocated_rounds": 0, "completed_rounds": 0, "rounds": [], "accepted_attempt_ids": [],
            "next_action": "edit_candidate_and_submit_round", "final_attempts": [],
            "diagnosis": {"id": "diagnosis"}, "best": {"attempt_id": "base"},
            "latest_observation": {
                "kind": "baseline", "revision": "A", "attempt_id": "base",
                "assessment": {"verdict": "PASS"},
                "execution": {"cleanup_verified": True, "external_cleanup_verified": True},
            },
        }
        binding = {"attempt_id": "attempt", "run_id": "run", "revision": "B"}
        self.row = {
            "round_number": 1, "attempt_id": "attempt", "diagnosis_id": "diagnosis",
            "role": "candidate", "kind": "round", "revision": "B", "reference_epoch": 0,
            "source_repo": str(self.work), "elapsed_seconds": 5,
            "selected": True, "candidate_id": "candidate-001",
            "assessment": {"status": "completed", "verdict": "PASS",
                           "eligible": True, "quality_passed": True,
                           "performance": {"passed": True}},
            "execution": {
                "status": "completed", "binding": binding, "cleanup_verified": True,
                "external_cleanup_verified": True,
                "steps": [
                    {"id": "service", "status": "completed"},
                    {"id": "stop", "status": "completed",
                     "result": {"status": "completed", "cleanup_complete": True,
                                "binding": binding}},
                ],
            },
        }
        self.status = {
            **self.before, "allocated_rounds": 1, "completed_rounds": 1,
            "latest_observation": self.row, "remaining_search_seconds": 52,
            "rounds": [{"round_number": 1, "attempt_id": "attempt", "verdict": "PASS"}],
            "accepted_attempt_ids": ["attempt"],
            "best": {"attempt_id": "attempt", "revision": "B", "reference_epoch": 0,
                     "candidate_id": "candidate-001"},
        }
        self.fault = lambda name, view: None

    def view(self, name, data):
        reply = deepcopy(data)
        self.fault(name, reply)
        return reply

    def run(self, request):
        self.calls[type(request)] += 1
        if isinstance(request, SessionStatus):
            if not self.journal.exists():
                return self.before
            return self.view("status", self.status)
        if isinstance(request, EvaluateSessionRound):
            saved = json.loads(self.journal.read_bytes())
            assert request.async_round is False and request.hypothesis == saved["hypothesis"]
            assert saved["reserved_seconds"] == 60 and "result" not in saved
            self.row["hypothesis"] = request.hypothesis
            return self.view("submitted", self.status)
        if isinstance(request, RecoverSession):
            assert request.confirm_domain_empty is False
            return self.view("recover", vars(request))
        assert isinstance(request, WaitSession)
        assert request.until == "settled" and request.attempt == "attempt"
        assert 0 < request.timeout <= 52
        return self.view("wait", {
            **self.status, "attempt_id": "attempt", "round_number": 1, "reached": "settled",
            "authoritative": True, "exit_code": 0, "verdict": "PASS", "observation": self.row,
        })

    def collect(self, request):
        self.calls["collect"] += 1
        job, = request["requests"]
        assert job["root"] == str(self.session)
        assert job["attempt_id"] == "attempt" and job["run_id"] == "run"
        row = {**self.row, "gaps": [], "cleanup": {"domain_empty": True},
               "current_epoch": True, "in_acceptance_list": True,
               "current_eligible": True, "current_best": True, "selected": True}
        snapshot = {
            "binding": {k: v for k, v in job.items() if k != "root"},
            "session_id": job["session_id"], "protocol_id": "protocol", "reference_epoch": 0,
            "best": self.status["best"], "accepted_attempt_ids": ["attempt"],
            "rounds": [{"round_number": 1, "attempt_ids": ["attempt"], "reference_epoch": 0,
                        "diagnosis_id": "diagnosis", "search_only": False, "comparable": True,
                        "promoted": True}],
            "records": [row], "status": "observed", "gaps": [],
            "pool_gaps": [{"field": gate, "reason_kind": "unverified",
                           "reason": "no_pool_evidence", "source": "native_session"}
                          for gate in ("S0", "S2", "same_window_canary")],
        }
        return 0, {"version": 1, "sessions": [self.view("collect", snapshot)]}

    def deliver(self, **kwargs):
        return run_one(self.pool, self.session, self.work, self.identity,
                       run=self.run, collect=self.collect, other_roots=(), **kwargs)


@pytest.fixture
def cpu(tmp_path):
    return Fixture(tmp_path)


def test_one_execution_full_accounting_and_duplicate(cpu):
    def missing_binding(name, view):
        if name == "submitted":
            del view["latest_observation"]["execution"]["binding"]
        if name == "wait":
            view["wait_target"] = "measured"

    cpu.fault = missing_binding
    result = cpu.deliver()
    assert result["status"] == "settled" and result["native_selected"] is True
    assert result["promotion_allowed"] is False
    assert len(result["pool_gaps"]) == 3 and result["charge_attempt"] == "attempt"
    assert result["known_seconds"] == 5 and result["remaining_seconds"] == 52
    assert cpu.deliver() == result
    assert cpu.calls == {SessionStatus: 3, EvaluateSessionRound: 1, WaitSession: 1, "collect": 1}


def test_native_best_with_unverified_pool_gates_cannot_be_promoted(cpu):
    best = deepcopy(cpu.status["best"])
    result = cpu.deliver()
    assert result["verdict"] == "PASS" and result["native_selected"]
    assert result["charge_attempt"] == best["attempt_id"] and not result["promotion_allowed"]
    assert cpu.status["best"] == best and cpu.status["accepted_attempt_ids"] == [best["attempt_id"]]
    assert {gap["field"] for gap in result["pool_gaps"]} == {"S0", "S2", "same_window_canary"}
    assert all(gap["reason"] == "no_pool_evidence" for gap in result["pool_gaps"])
    assert result == cpu.deliver(reconcile_only=True)
    assert cpu.calls == {SessionStatus: 3, EvaluateSessionRound: 1, WaitSession: 1, "collect": 1}


@pytest.mark.parametrize(("phase", "path", "value"), [
    ("submitted", "latest_observation.round_number", 0),
    ("submitted", "latest_observation.attempt_id", "another"),
    ("submitted", "latest_observation.hypothesis", "another"),
    ("submitted", "latest_observation.revision", "old"),
    ("submitted", "pending", {"attempt_id": "attempt"}),
    ("status", "rounds", []),
    ("status", "rounds", [{"round_number": 1, "attempt_id": "another"}]),
    ("status", "latest_observation.role", "baseline"),
    ("status", "latest_observation.diagnosis_id", "unrelated"),
    ("status", "latest_observation.reference_epoch", True),
    ("status", "latest_observation.source_repo", "elsewhere"),
    ("status", "remaining_search_seconds", 0),
    ("status", "remaining_search_seconds", float("inf")),
    ("status", "session", "wrong-root"),
])
def test_no_wait_without_unique_public_round(cpu, phase, path, value):
    def inject(name, view):
        if name == phase:
            replace(view, path, value)

    cpu.fault = inject
    first = cpu.deliver()
    assert first["status"] == "unresolved" and first["charge_pending"]
    assert first["slot"] == "isolated" and first == cpu.deliver()
    assert cpu.calls[EvaluateSessionRound] == 1
    assert cpu.calls[WaitSession] == cpu.calls["collect"] == 0


def replace(view, path, value):
    *parents, last = path.split(".")
    for field in parents:
        view = view[field]
    view[last] = value


@pytest.mark.parametrize(("path", "value"), [
    ("attempt_id", "other"), ("observation.attempt_id", "other"),
    ("observation.execution.binding.attempt_id", "other"),
    ("observation.execution.binding.run_id", "another"),
    ("observation.execution.binding.revision", "A"),
    ("observation.execution.binding", None), ("observation", None),
    ("observation.execution.cleanup_verified", 1),
    ("observation.execution.external_cleanup_verified", False),
    ("observation.execution.client_cleanup_verified", False),
    ("observation.execution.steps", []),
    ("verdict", None), ("verdict", "FAIL"), ("authoritative", 1),
    ("authoritative", False), ("reached", "measured"), ("exit_code", 2),
    ("exit_code", False), ("state", "blocked"), ("pending", {}),
    ("worker_running", True), ("timed_out", True), ("round_number", True),
])
def test_progress_blocking_and_bad_receipts_never_collect(cpu, path, value):
    def inject(name, view):
        if name == "wait":
            replace(view, path, value)

    cpu.fault = inject
    result = cpu.deliver()
    assert result["status"] in ("unresolved", "quarantined")
    assert result["slot"] == "isolated" and result["known_seconds"] == 5
    assert result["promotion_allowed"] is False and cpu.calls["collect"] == 0
    assert result == cpu.deliver() and cpu.calls[EvaluateSessionRound] == 1


@pytest.mark.parametrize(("field", "value"), [
    ("binding.run_id", "different"), ("binding.operation_id", "other"),
    ("binding.slot_generation", 2), ("accepted_attempt_ids", []),
    ("best.attempt_id", "base"), ("reference_epoch", True),
    ("gaps", [{"field": "contexts", "reason": "missing"}]),
    ("status", "pending"), ("status", "quarantined"),
])
def test_collection_cannot_change_native_outcome(cpu, field, value):
    def inject(name, view):
        if name == "collect":
            replace(view, field, value)

    cpu.fault = inject
    first = cpu.deliver()
    assert first["status"] == "quarantined" and first["native_selected"] is False
    assert first["verdict"] == "PASS" and first["charge_attempt"] == "attempt"
    assert first["slot"] == "isolated" and cpu.status["best"]["attempt_id"] == "attempt"
    assert first == cpu.deliver() == cpu.deliver(reconcile_only=True)
    assert cpu.calls[EvaluateSessionRound] == cpu.calls[WaitSession] == cpu.calls["collect"] == 1
    if field == "gaps":
        assert first["gaps"] == value


@pytest.mark.parametrize(("path", "value"), [
    ("assessment.verdict", "FAIL"), ("current_eligible", 1),
    ("cleanup.domain_empty", False), ("execution.binding.run_id", "changed"),
    ("gaps", [{"source": "receipt", "reason": "missing_step_receipt"}]),
])
def test_record_requires_typed_and_consistent_evidence(cpu, path, value):
    def inject(name, view):
        if name == "collect":
            replace(view["records"][0], path, value)

    cpu.fault = inject
    result = cpu.deliver()
    assert result["status"] == "quarantined" and result["native_selected"] is False
    if path == "gaps":
        assert result["record_gaps"] == value


def test_explicit_interruption_then_verified_recovery(cpu, tmp_path):
    proof = tmp_path / "cleanup-receipt.json"
    proof.write_text('{"inspection":"independent"}', encoding="utf-8")

    def interrupt(name, view):
        if name == "submitted":
            raise KeyboardInterrupt
        if name == "status" and not cpu.calls[RecoverSession]:
            view.update(pending=cpu.row, next_action="recover_existing_attempt_without_relaunch")
        if name == "recover":
            assert view["cleanup_receipt"] == proof

    cpu.fault = interrupt
    result = cpu.deliver(cleanup_receipt=proof)
    assert result["status"] == "settled" and result["reply_lost"] is True
    assert cpu.calls[SessionStatus] == 4 and cpu.calls[RecoverSession] == 1
    assert cpu.calls[EvaluateSessionRound] == cpu.calls["collect"] == 1


@pytest.mark.parametrize("action", ["wait_for_pending_round", "recover_pending_round", "blocked"])
def test_unconfirmed_execution_keeps_reservation(cpu, action):
    def interrupted(name, view):
        if name == "submitted":
            raise ConnectionError
        if name == "status":
            view["pending"] = cpu.row
            view["next_action"] = action

    cpu.fault = interrupted
    result = cpu.deliver()
    assert result["reply_lost"] and result["charge_pending"]
    assert result["status"] == "unresolved" and result["verdict"] == "INCONCLUSIVE"
    assert result["reserved_seconds"] == 60 and result["slot"] == "isolated"
    assert result == cpu.deliver() and cpu.calls[EvaluateSessionRound] == 1
    assert cpu.calls[WaitSession] == cpu.calls[RecoverSession] == cpu.calls["collect"] == 0


def test_refuse_concurrent_delivery_and_changed_generation(cpu):
    def duplicate(name, view):
        if name == "submitted":
            with pytest.raises(BlockingIOError):
                cpu.deliver()

    cpu.fault = duplicate
    result = cpu.deliver()
    assert result["status"] == "settled"
    counts = cpu.calls.copy()
    for changed in ({"slot_generation": 2}, {"revision": "C"}, {"operation_id": "new"}):
        original = cpu.identity
        cpu.identity = {**original, **changed}
        with pytest.raises(ValueError, match="Conflicting"):
            cpu.deliver()
        cpu.identity = original
    saved = json.loads(cpu.journal.read_bytes())
    assert len(saved["conflicts"]) == 3
    assert saved["job"]["slot_generation"] == 3
    assert saved["conflicts"][0]["slot_generation"] == 2
    assert saved["conflicts"][1]["operation_id"] == saved["job"]["operation_id"]
    assert saved["conflicts"][1]["revision"] == "C" != saved["job"]["revision"]
    assert saved["result"] == result == cpu.deliver()
    assert result["charge_attempt"] == "attempt" and cpu.calls == counts
    assert cpu.calls[EvaluateSessionRound] == cpu.calls["collect"] == 1


def test_crash_after_reservation_cannot_relaunch(cpu):
    def crash(request):
        if isinstance(request, EvaluateSessionRound):
            raise SystemExit
        return cpu.run(request)

    with pytest.raises(SystemExit):
        run_one(cpu.pool, cpu.session, cpu.work, cpu.identity,
                run=crash, collect=cpu.collect, other_roots=())
    assert cpu.journal.exists()
    cpu.status = cpu.before
    result = cpu.deliver()
    assert result["charge_pending"] and result["status"] == "unresolved"
    assert not cpu.calls[EvaluateSessionRound] and not cpu.calls["collect"]


def test_submission_exception_without_a_visible_round_requires_inspection(cpu):
    def reject(name, view):
        if name == "submitted":
            raise ValueError("Private rejection detail")
        if name == "status":
            view.update(cpu.before)

    cpu.fault = reject
    first = cpu.deliver()
    assert first["reason"] == "round_not_visible" and first["reconcilable"]
    assert first["operator_action"] == "inspect_submission" and first["reply_lost"]
    assert first["slot"] == "isolated" and first["charge_pending"]
    assert first["verdict"] == "INCONCLUSIVE" and "charge_attempt" not in first
    assert json.loads(cpu.journal.read_bytes())["submission_error"] == "ValueError"
    assert "Private rejection detail" not in cpu.journal.read_text(encoding="utf-8")
    calls = cpu.calls.copy()
    assert cpu.deliver() == first and cpu.calls == calls
    assert cpu.deliver(reconcile_only=True) == first
    assert cpu.calls == calls + Counter({SessionStatus: 1})

    # Even a rejection-shaped error may precede a late public receipt.
    cpu.fault = lambda name, view: None
    result = cpu.deliver(reconcile_only=True)
    assert result["status"] == "settled" and "operator_action" not in result
    assert result["charge_attempt"] == "attempt" and cpu.calls[EvaluateSessionRound] == 1
    assert cpu.calls[WaitSession] == cpu.calls["collect"] == 1


def test_restart_after_native_completion_reconciles_without_resubmission(cpu):
    def crash(name, view):
        if name == "submitted":
            raise SystemExit

    cpu.fault = crash
    with pytest.raises(SystemExit):
        cpu.deliver()
    assert "result" not in json.loads(cpu.journal.read_bytes())
    result = cpu.deliver()
    assert result["reply_lost"] and result["status"] == "settled"
    assert cpu.calls[EvaluateSessionRound] == cpu.calls["collect"] == 1


def test_no_execution_if_durable_reservation_fails(cpu, monkeypatch):
    def fail(path, record):
        raise OSError("Disk full")

    monkeypatch.setattr(operations, "durable_write_json", fail)
    with pytest.raises(OSError):
        cpu.deliver()
    assert not cpu.journal.exists() and not cpu.calls[EvaluateSessionRound]


def test_lock_rechecks_session_identity(cpu, monkeypatch):
    @contextmanager
    def swap(path):
        with file_lock(path):
            cpu.session.rename(cpu.session.with_name("old"))
            cpu.session.mkdir()
            yield

    monkeypatch.setattr(operations, "file_lock", swap)
    with pytest.raises(ValueError, match="roots changed"):
        cpu.deliver()
    assert not cpu.calls and not cpu.journal.exists()


@pytest.mark.parametrize("relative", ["control/replay.json", "control/candidates", "artifact"])
def test_private_writer_rejects_shared_root(cpu, relative):
    path = cpu.pool / relative
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b"untouched")
    with pytest.raises(ValueError):
        cpu.deliver()
    assert not cpu.calls and path.read_bytes() == b"untouched"


def test_nested_excluded_root_rejected_before_creation(cpu):
    with pytest.raises(ValueError, match="Overlapping"):
        run_one(cpu.pool, cpu.session, cpu.work, cpu.identity, run=cpu.run, collect=cpu.collect,
                other_roots=(cpu.pool.parent,))
    assert not list(cpu.pool.iterdir()) and not cpu.calls


def test_missing_proof_only_allows_explicit_native_recovery(cpu, tmp_path):
    proof = tmp_path / "cleanup.json"
    proof.write_text('{"attested":true}', encoding="utf-8")

    def need_proof(name, view):
        if name == "submitted":
            raise ConnectionError
        if name == "status" and cpu.calls[RecoverSession] < 2:
            view.update(pending=cpu.row, next_action="recover_existing_attempt_without_relaunch")
        if name == "recover" and view["cleanup_receipt"] != proof:
            raise ValueError("Native recovery requires a cleanup receipt")

    cpu.fault = need_proof
    unresolved = cpu.deliver()
    assert unresolved["recovery_required"] and unresolved["known_seconds"] == 5
    assert unresolved["charge_pending"] and unresolved["budget_delta_seconds"] == 8
    assert cpu.deliver() == unresolved and cpu.calls[RecoverSession] == 1
    assert cpu.calls["collect"] == 0 and unresolved["slot"] == "isolated"
    recovered = cpu.deliver(cleanup_receipt=proof)
    assert recovered == cpu.deliver(cleanup_receipt=proof)
    assert recovered["status"] == "settled" and recovered["charge_attempt"] == "attempt"
    assert cpu.calls[RecoverSession] == 2 and cpu.calls[EvaluateSessionRound] == 1
    assert cpu.calls["collect"] == 1


@pytest.mark.parametrize("fault", ["authority", "blocked", "pending", "changed", "missing"])
def test_conflicting_state_cannot_be_cleared_by_a_new_delivery(cpu, fault):
    def inject(name, view):
        if name == "wait" and fault in {"authority", "blocked"}:
            view.pop("observation")
            view.update(authoritative=fault == "blocked", reached="settled", verdict=None,
                        exit_code=2 if fault == "blocked" else 0)
        if name == "status" and cpu.calls[SessionStatus] == 3:
            if fault == "pending":
                view["pending"] = cpu.row
            elif fault == "changed":
                view["best"]["revision"] = "changed"
            elif fault == "missing":
                del view["latest_observation"]["execution"]["cleanup_verified"]

    cpu.fault = inject
    first = cpu.deliver()
    assert first["slot"] == "isolated" and cpu.calls["collect"] == 0
    assert first == cpu.deliver(cleanup_receipt=cpu.work / "late.json")
    assert cpu.calls[RecoverSession] == 0 and cpu.calls[EvaluateSessionRound] == 1


@pytest.mark.parametrize("field", ["eligible", "quality_passed", "performance.passed"])
def test_truthy_non_booleans_do_not_establish_eligibility(cpu, field):
    replace(cpu.row["assessment"], field, 1)
    result = cpu.deliver()
    assert result["status"] == "quarantined"
    assert result["verdict"] == "PASS" and result["charge_attempt"] == "attempt"
    assert result["native_selected"] is False and result["promotion_allowed"] is False


def test_only_current_single_member_round_can_be_read_back(cpu):
    def corrupt(name, view):
        if name == "collect":
            view["rounds"][0]["attempt_ids"].append("unrelated")

    cpu.fault = corrupt
    result = cpu.deliver()
    assert result["status"] == "quarantined" and result["reason"] == "invalid_round_membership"
    assert result["charge_attempt"] == "attempt" and result["verdict"] == "PASS"


def test_replaced_session_does_not_inherit_cached_result(cpu):
    assert cpu.deliver()["status"] == "settled"
    cpu.session.rename(cpu.session.with_name("retired"))
    cpu.session.mkdir()
    with pytest.raises(ValueError, match="Changed submission identity"):
        cpu.deliver()
    assert cpu.calls["collect"] == cpu.calls[EvaluateSessionRound] == 1


@pytest.mark.parametrize(("name", "value"), [
    ("slot_generation", True), ("slot_generation", 0), ("reference_epoch", 0.0),
    ("operation_id", " "), ("protocol_id", 1), ("revision", None),
])
def test_invalid_reservation_is_side_effect_free(cpu, name, value):
    cpu.identity[name] = value
    with pytest.raises(ValueError):
        cpu.deliver()
    assert not list(cpu.pool.iterdir()) and not cpu.calls


def _pending_view(cpu, view):
    """A synchronous candidate lacks a public observation until its checkpoint settles."""
    pending = {key: value for key, value in cpu.row.items()
               if key not in ("assessment", "execution", "selected", "elapsed_seconds")}
    view.update(state="blocked", pending=pending,
                latest_observation=cpu.before["latest_observation"],
                rounds=[], completed_rounds=0, best=cpu.before["best"], accepted_attempt_ids=[],
                next_action="recover_existing_attempt_without_relaunch")


@pytest.mark.parametrize("source_bound", [False, True])
@pytest.mark.parametrize("lost", [False, True])
def test_pending_without_revision_only_pins_the_attempt(cpu, source_bound, lost):
    def provisional(name, view):
        if name == "submitted" and lost:
            raise ConnectionError
        if name in ("submitted", "status"):
            _pending_view(cpu, view)
            view["pending"]["revision"] = None
            if not source_bound:
                view["pending"]["source_repo"] = None
                view["next_action"] = "recover_static_candidate_attempt"

    cpu.fault = provisional
    first = cpu.deliver(cleanup_receipt=cpu.work / "proof")
    assert first["attempt_id"] == "attempt" and first["reply_lost"] is lost
    assert first["reason"] == "awaiting_revision" and first["reconcilable"]
    assert first["charge_pending"] and first["slot"] == "isolated"
    assert "binding" not in json.loads(cpu.journal.read_bytes())
    assert cpu.deliver() == first
    assert cpu.calls == {EvaluateSessionRound: 1, SessionStatus: 2}

    cpu.fault = lambda name, view: None
    result = cpu.deliver(reconcile_only=True)
    assert result["status"] == "settled" and result["charge_attempt"] == first["attempt_id"]
    assert cpu.calls[EvaluateSessionRound] == cpu.calls[WaitSession] == cpu.calls["collect"] == 1
    assert not cpu.calls[RecoverSession]


@pytest.mark.parametrize("field", [
    "attempt_id", "revision", "source_repo", "diagnosis_id", "hypothesis", "candidate_id",
])
def test_provisional_attempt_cannot_be_replaced_on_reconciliation(cpu, field):
    def provisional(name, view):
        if name in ("submitted", "status"):
            _pending_view(cpu, view)
            view["pending"].update(revision=None, source_repo=None)

    cpu.fault = provisional
    assert cpu.deliver()["reason"] == "awaiting_revision"
    cpu.fault = lambda name, view: None
    cpu.row[field] = "foreign"
    result = cpu.deliver(reconcile_only=True)
    assert not result["reconcilable"] and result["slot"] == "isolated"
    assert result["charge_pending"] and result["attempt_id"] == "attempt"
    assert not cpu.calls[RecoverSession] and not cpu.calls[WaitSession] and not cpu.calls["collect"]


@pytest.mark.parametrize("fault", ["foreign_source", "binding", "async", "settled"])
def test_null_revision_does_not_relax_other_identity_checks(cpu, fault):
    def conflict(name, view):
        if name != "submitted":
            return
        if fault == "settled":
            view["latest_observation"]["revision"] = None
            return
        _pending_view(cpu, view)
        pending = view["pending"]
        pending["revision"] = None
        if fault == "foreign_source":
            pending["source_repo"] = "foreign"
        elif fault == "binding":
            pending["execution"] = cpu.row["execution"]
        else:
            pending["async_round"] = True

    cpu.fault = conflict
    result = cpu.deliver()
    assert result["slot"] == "isolated" and not result["reconcilable"]
    assert result == cpu.deliver(reconcile_only=True)
    assert cpu.calls == {EvaluateSessionRound: 1, SessionStatus: 1}


@pytest.mark.parametrize("blocked", [False, True])
def test_pending_sync_reply_binds_candidate_and_retains_recovery_facts(cpu, tmp_path, blocked):
    proof = tmp_path / "inspection.json"
    proof.write_text('{"attested":true}', encoding="utf-8")

    def recover(name, view):
        if name in ("submitted", "status") and cpu.calls[RecoverSession] < 2:
            _pending_view(cpu, view)
        if name == "recover" and view["cleanup_receipt"] != proof:
            raise ValueError("Missing cleanup receipt")
        if blocked and cpu.calls[RecoverSession] == 2 and name in ("status", "wait"):
            view.update(state="blocked", remaining_search_seconds=48)
            view["latest_observation"]["assessment"]["verdict"] = "INCONCLUSIVE"
            view["rounds"][0]["verdict"] = "INCONCLUSIVE"
            if name == "wait":
                view.update(exit_code=2, verdict="INCONCLUSIVE")
                view["observation"]["assessment"]["verdict"] = "INCONCLUSIVE"

    cpu.fault = recover
    first = cpu.deliver()
    assert first["attempt_id"] == "attempt" and not first["reply_lost"]
    assert first["recovery_required"] and "known_seconds" not in first
    assert first == cpu.deliver() and cpu.calls[RecoverSession] == 1
    assert not cpu.calls[WaitSession] and not cpu.calls["collect"]
    result = cpu.deliver(cleanup_receipt=proof)
    assert result == json.loads(cpu.journal.read_bytes())["result"]
    assert result["recovery_required"] is False and result["known_seconds"] == 5
    assert result["native_cleanup_verified"] and result["run_id"] == "run"
    assert cpu.calls[EvaluateSessionRound] == cpu.calls[WaitSession] == 1
    assert cpu.calls[RecoverSession] == 2
    if blocked:
        assert result["native_exit_code"] == 2 and result["native_state"] == "blocked"
        assert result["reported_verdict"] == result["verdict"] == "INCONCLUSIVE"
        assert result["budget_delta_seconds"] == 12 and result["charge_pending"]
        assert result["reason"] == "unconfirmed_settlement"
        assert result["slot"] == "isolated" and not cpu.calls["collect"]
    else:
        assert result["slot"] == "released" and result["charge_attempt"] == "attempt"
        assert cpu.calls["collect"] == 1
    counts = cpu.calls.copy()
    assert result == cpu.deliver(cleanup_receipt=proof, reconcile_only=True)
    assert cpu.calls == counts


@pytest.mark.parametrize("field", ["attempt_id", "hypothesis", "revision", "diagnosis_id"])
def test_pending_conflict_cannot_be_recovered_or_rebound(cpu, field):
    def wrong_pending(name, view):
        if name in ("submitted", "status"):
            _pending_view(cpu, view)
        if name == "status":
            view["pending"][field] = "other"

    cpu.fault = wrong_pending
    result = cpu.deliver()
    assert result["slot"] == "isolated" and not result["reconcilable"]
    before = cpu.calls.copy()
    assert result == cpu.deliver(reconcile_only=True, cleanup_receipt=cpu.work / "proof")
    assert before == cpu.calls and not cpu.calls[RecoverSession] and not cpu.calls[WaitSession]


@pytest.mark.parametrize("fault", [
    "status", "wait", "timed_out", "worker_running", "worker_exited_unsettled", "final", "collect",
])
def test_explicit_reconciliation_resumes_only_the_original_debit(cpu, fault):
    def interrupt(name, view):
        if name == "status" and cpu.calls[SessionStatus] == 2 and fault == "status":
            saved = json.loads(cpu.journal.read_bytes())
            assert saved["progress"]["known_seconds"] == 5
            assert saved["progress"]["attempt_id"] == saved["binding"]["attempt_id"] == "attempt"
            raise TimeoutError
        if name == "status" and cpu.calls[SessionStatus] == 3 and fault == "final":
            raise ConnectionError
        if name == "wait" and fault in ("timed_out", "worker_running", "worker_exited_unsettled"):
            view.clear()
            view.update(session=str(cpu.session), attempt_id="attempt", round_number=1,
                        authoritative=False, verdict=None, exit_code=124)
            if fault == "worker_exited_unsettled":
                view.update(state=fault, worker_running=False, exit_code=2)
            else:
                view[fault] = True
        if name == fault == "collect":
            raise subprocess.TimeoutExpired("collect", 60)
        if name == fault == "wait":
            raise TimeoutError

    cpu.fault = interrupt
    first = cpu.deliver()
    counts = cpu.calls.copy()
    assert first["reconcilable"] and first["slot"] == "isolated"
    assert first["known_seconds"] == 5 and first["budget_delta_seconds"] == 8
    assert first["reported_verdict"] == "PASS" and first["attempt_id"] == "attempt"
    assert first["charge_pending"] is (fault != "collect")
    assert cpu.deliver() == first and cpu.calls == counts
    cpu.fault = lambda name, view: None
    resolved = cpu.deliver(reconcile_only=True)
    assert resolved["status"] == "settled" and resolved["slot"] == "released"
    assert resolved["charge_attempt"] == "attempt" and not resolved["charge_pending"]
    assert resolved["known_seconds"] == 5 and resolved["budget_delta_seconds"] == 8
    assert not resolved["reconcilable"] and "reason" not in resolved
    counts = cpu.calls.copy()
    assert resolved == cpu.deliver(reconcile_only=True) == cpu.deliver()
    assert cpu.calls == counts and cpu.calls[EvaluateSessionRound] == 1
    assert cpu.calls["collect"] == (2 if fault == "collect" else 1)


def test_reconciliation_never_starts_a_new_operation(cpu):
    with pytest.raises(ValueError, match="missing_reservation"):
        cpu.deliver(reconcile_only=True)
    assert not cpu.calls and not cpu.journal.exists()


@pytest.mark.parametrize("payload", [b"", b'{"sessions":', b"\xff"])
def test_unreadable_collection_preserves_the_same_debit_until_explicit_retry(cpu, payload):
    def broken(name, view):
        if name == "collect":
            json.loads(payload)

    cpu.fault = broken
    failed = cpu.deliver()
    assert failed["reason"] == "unreadable_collection" and failed["reconcilable"]
    assert failed["slot"] == "isolated" and failed["status"] == "quarantined"
    assert failed["charge_attempt"] == "attempt" and not failed["charge_pending"]
    assert failed["verdict"] == "PASS" and not failed["promotion_allowed"]
    assert failed["native_cleanup_verified"] and not failed["cleanup_verified"]
    calls = cpu.calls.copy()
    assert failed == cpu.deliver() and cpu.calls == calls
    cpu.fault = lambda name, view: None
    result = cpu.deliver(reconcile_only=True)
    assert result["status"] == "settled" and result["slot"] == "released"
    assert result["charge_attempt"] == failed["charge_attempt"]
    assert result["known_seconds"] == failed["known_seconds"] == 5
    assert result == cpu.deliver(reconcile_only=True)
    assert cpu.calls[EvaluateSessionRound] == 1 and cpu.calls["collect"] == 2


def test_manager_decode_error_is_not_misclassified_as_a_lost_cli_reply(cpu):
    def broken(name, view):
        if name == "wait":
            json.loads(b"")

    cpu.fault = broken
    result = cpu.deliver()
    assert result["reason"] == "JSONDecodeError" and not result["reconcilable"]
    assert result["slot"] == "isolated" and not cpu.calls["collect"]


def test_submitted_facts_survive_process_loss_before_status(cpu):
    def crash(name, view):
        if name == "status":
            raise SystemExit

    cpu.fault = crash
    with pytest.raises(SystemExit):
        cpu.deliver()
    saved = json.loads(cpu.journal.read_bytes())
    assert saved["progress"]["charge_pending"] and saved["progress"]["known_seconds"] == 5
    assert saved["binding"]["run_id"] == "run"
    cpu.row["execution"]["binding"]["run_id"] = "replacement"
    cpu.fault = lambda name, view: None
    result = cpu.deliver(reconcile_only=True)
    assert result["reason"] == "binding_mismatch" and not result["reply_lost"]
    assert result["slot"] == "isolated" and result["known_seconds"] == 5
    assert cpu.calls[EvaluateSessionRound] == 1 and not cpu.calls[WaitSession]


@pytest.mark.parametrize("phase", ["submitted", "status", "wait", "final"])
def test_conflicting_duration_cannot_clear_the_reservation(cpu, phase):
    def corrupt(name, view):
        if name == "status" and cpu.calls[SessionStatus] == 3:
            name = "final"
        if name == phase:
            row = view["observation" if name == "wait" else "latest_observation"]
            row["elapsed_seconds"] = 0

    cpu.fault = corrupt
    result = cpu.deliver()
    assert result["reason"] == "duration_mismatch"
    assert {result["known_seconds"], result["conflicting_seconds"]} == {0, 5}
    assert result["slot"] == "isolated" and result["charge_pending"]
    assert "charge_attempt" not in result and not cpu.calls["collect"]
    assert result == cpu.deliver(reconcile_only=True) and cpu.calls[EvaluateSessionRound] == 1


@pytest.mark.parametrize("query", [2, 3])
def test_status_without_duration_cannot_confirm_the_debit(cpu, query):
    def omit(name, view):
        if name == "status" and cpu.calls[SessionStatus] == query:
            del view["latest_observation"]["elapsed_seconds"]

    cpu.fault = omit
    result = cpu.deliver()
    assert result["reason"] == "missing_duration" and result["known_seconds"] == 5
    assert result["charge_pending"] and result["slot"] == "isolated"
    assert "charge_attempt" not in result and not cpu.calls["collect"]


@pytest.mark.parametrize(("phase", "remaining"), [
    ("submitted", 61), ("status", 53), ("wait", 54), ("final", 10000),
])
def test_unexplained_budget_growth_preserves_last_valid_balance(cpu, phase, remaining):
    def grow(name, view):
        if name == "status" and cpu.calls[SessionStatus] == 3:
            name = "final"
        if name == phase:
            view["remaining_search_seconds"] = remaining

    cpu.fault = grow
    result = cpu.deliver()
    assert result["reason"] == "budget_increased" and result["charge_pending"]
    assert result["conflicting_remaining_seconds"] == remaining
    assert result.get("budget_delta_seconds", 0) >= 0
    assert result["slot"] == "isolated" and not cpu.calls["collect"]
    assert cpu.calls[EvaluateSessionRound] == 1 and not result["reconcilable"]


@pytest.mark.parametrize("field", [
    "cleanup_verified", "external_cleanup_verified", "client_cleanup_verified",
    "missing_client", "stop", "service",
])
def test_readback_rejects_contradictory_cleanup_even_with_empty_domain(cpu, field):
    if field == "missing_client":
        cpu.row["execution"]["client_cleanup_verified"] = True

    def contradict(name, view):
        if name == "collect":
            row = view["records"][0]
            execution = row["execution"]
            if field == "missing_client":
                del execution["client_cleanup_verified"]
            elif field == "stop":
                execution["steps"][1]["result"]["cleanup_complete"] = False
            elif field == "service":
                row["cleanup"]["service"] = "not_performed"
            else:
                execution[field] = False

    cpu.fault = contradict
    result = cpu.deliver()
    assert result["slot"] == "isolated" and result["status"] == "quarantined"
    assert result["native_cleanup_verified"] and not result["cleanup_verified"]
    assert not result["native_selected"] and not result["promotion_allowed"]
    assert result["charge_attempt"] == "attempt" and result["verdict"] == "PASS"
    assert result == cpu.deliver(reconcile_only=True) and cpu.calls["collect"] == 1


@pytest.mark.parametrize("fault", ["domain", "flag", "stop"])
def test_skipped_service_cannot_acquire_conflicting_cleanup_evidence(cpu, fault):
    cpu.row.update(selected=False, assessment={"verdict": "FAIL",
                                             "reason": "functional_check_rejected"})
    execution = cpu.row["execution"]
    del execution["external_cleanup_verified"]
    execution["steps"] = [
        {"id": "precheck", "status": "completed", "result": {"passed": False}},
        {"id": "service", "status": "skipped", "reason": "precheck_rejected"},
    ]
    cpu.status["rounds"][0]["verdict"] = "FAIL"
    cpu.status.update(accepted_attempt_ids=[], best={"attempt_id": "base", "revision": "A",
                                                    "candidate_id": "baseline"})

    def contradict(name, view):
        if name == "wait":
            view["verdict"] = "FAIL"
        if name == "collect":
            view.update(accepted_attempt_ids=[], best=cpu.status["best"])
            row = view["records"][0]
            row.update(cleanup={"service": "not_performed"}, current_best=False, selected=False,
                       current_eligible=False, in_acceptance_list=False)
            if fault == "domain":
                row["cleanup"]["domain_empty"] = False
            elif fault == "flag":
                row["execution"]["cleanup_verified"] = False
            else:
                row["execution"]["steps"].append({"id": "stop", "status": "completed"})

    cpu.fault = contradict
    result = cpu.deliver()
    assert result["verdict"] == "FAIL" and result["service"] == "not_performed"
    assert result["charge_attempt"] == "attempt" and result["slot"] == "isolated"
    assert result["status"] == "quarantined" and not result["cleanup_verified"]
    assert cpu.calls["collect"] == 1


@pytest.mark.parametrize("where", ["wait", "status", "record", "best", "both_best"])
def test_native_candidate_must_match_independently_of_host_candidate(cpu, where):
    def corrupt(name, view):
        if name == where == "wait":
            view["observation"]["candidate_id"] = "order"
        if name == where == "status":
            view["latest_observation"]["candidate_id"] = "order"
        if name == "collect" and where == "record":
            view["records"][0]["candidate_id"] = "order"
        if name == "collect" and where == "best":
            view["best"]["candidate_id"] = "order"

    if where == "both_best":
        cpu.status["best"]["candidate_id"] = "order"
    cpu.fault = corrupt
    result = cpu.deliver()
    assert result["slot"] == "isolated" and not result["native_selected"]
    assert result["native_candidate_id"] == "candidate-001" != cpu.identity["candidate_id"]
    assert not result["promotion_allowed"] and cpu.calls[EvaluateSessionRound] == 1


@pytest.mark.parametrize("fault", [
    "S0", "S2", "same_window_canary", "empty", "duplicate", "reason", "missing", "wrong_type",
])
def test_incomplete_pool_gaps_are_retained_without_release(cpu, fault):
    received = []

    def corrupt(name, view):
        if name != "collect":
            return
        gaps = view["pool_gaps"]
        if fault == "missing":
            del view["pool_gaps"]
        elif fault == "wrong_type":
            view["pool_gaps"] = {}
        elif fault == "empty":
            gaps.clear()
        elif fault == "duplicate":
            gaps.append(gaps[0])
        elif fault == "reason":
            gaps[0]["reason"] = "verified"
        else:
            gaps[:] = [gap for gap in gaps if gap["field"] != fault]
        received.append(deepcopy(view.get("pool_gaps")))

    cpu.fault = corrupt
    result = cpu.deliver()
    assert result["reason"] in ("missing_pool_gaps", "invalid_pool_gaps")
    assert result["pool_gaps"] == received[0] and result["slot"] == "isolated"
    assert not result["promotion_allowed"] and result["charge_attempt"] == "attempt"
    assert json.loads(cpu.journal.read_bytes())["result"] == result


def test_death_before_atomic_replace_uses_last_published_reservation(cpu):
    def crash(name, view):
        if name == "submitted":
            raise SystemExit

    cpu.fault = crash
    with pytest.raises(SystemExit):
        cpu.deliver()
    reservation = cpu.journal.read_bytes()
    # Terminate after the temporary file has been flushed, bypassing Python cleanup.
    worker = """
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from inferrsi.harness.records.stream_pool.operations import operation

pool, session, work = map(Path, sys.argv[2:])
with operation(pool, (session, work)) as (_, record, _, save):
    record["hypothesis"] = "never published"
    Path.replace = lambda *args: os._exit(71)
    save(record)
"""
    source = Path(__file__).resolve().parents[2] / "src"
    proc = subprocess.run([sys.executable, "-c", worker, source, cpu.pool, cpu.session, cpu.work],
                          timeout=30)
    assert proc.returncode == 71 and cpu.journal.read_bytes() == reservation
    stage, = cpu.journal.parent.glob("*.tmp")
    assert json.loads(stage.read_bytes())["hypothesis"] == "never published"
    result = cpu.deliver(reconcile_only=True)
    assert result["status"] == "settled" and result["charge_attempt"] == "attempt"
    assert cpu.calls[EvaluateSessionRound] == cpu.calls["collect"] == 1
    stage.write_bytes(b"{")
    assert cpu.deliver() == result


@pytest.mark.parametrize("kind", ["unknown", "directory", "hardlink", "symlink"])
def test_only_regular_private_staging_files_are_ignored(cpu, kind):
    assert cpu.deliver()["slot"] == "released"
    stage = cpu.journal.with_name("operation.json.abcd_123.tmp")
    if kind == "unknown":
        stage.with_name("operation.json.unknown.tmp").write_bytes(b"{}")
    elif kind == "directory":
        stage.mkdir()
    elif kind == "hardlink":
        stage.hardlink_to(cpu.journal)
    else:
        try:
            stage.symlink_to(cpu.journal)
        except OSError as error:
            pytest.skip(f"Symbolic links unavailable: {error}")
    with pytest.raises(ValueError, match="Unsafe submission control entry"):
        cpu.deliver()
    assert cpu.calls[EvaluateSessionRound] == cpu.calls["collect"] == 1
