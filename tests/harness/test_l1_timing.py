"""Regression checks for clocks retained at admission and at L1 settlement."""

import json
import math
import time
from types import SimpleNamespace

import pytest

from inferrsi.harness import manager
from inferrsi.harness.evaluator import _l1_legacy as legacy
from inferrsi.harness.evaluator import _l1_timing as timing
from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence as replay
from inferrsi.harness.manager import _l1_round as admission
from inferrsi.harness.manager import _l1_worker as worker
from inferrsi.harness.manager import _round_worker as downstream
from inferrsi.harness.manager import _static_round as static
from inferrsi.harness.records.artifact_primitives import digest
from inferrsi.harness.records.atomic_json import durable_write_json
from tests.fixtures.l1_probe import finish_measurement
from tests.harness.test_screening_replay import (
    _install_device_probe_dispatch,
    _make_harness,
    _make_manifest,
    _make_service_campaign,
    _snapshot,
    begin_service_campaign,
    call_service_campaign,
)

FAIL = {"status": "failed", "device_executed": True, "precision_ok": False}
PLAN = {"required_probes": ["L1_A"]}
ADMISSION = {"attempt_id": "one", "snapshot_id": "s", "l1_plan": PLAN,
             "admitted_at": 8, "l1_deadline": 10, "outer_deadline": 20}


def _receipts(f=10, t=9):
    device = {"finished_at": f, "evidence": FAIL}
    return timing.Receipts(
        {"accepted_at": t},
        {"finished_at": f, "evidence": {"measurement_id": digest(device), "measured_at": f},
         "status": "finished", "cleanup_verified": True},
        device,
    )


def _resolve(raw, *, at=11, observed=None, cancel=None, proof=None, record=ADMISSION,
             manifest=None):
    return timing.resolve(
        {"action": "run_probes", "l1_plan": PLAN}, record, raw, manager_at=at,
        observed_at=observed, cancellation=cancel, cleanup=proof, manifest=manifest,
        entry=None, manifest_error=False, candidate_files=set(),
    )


@pytest.mark.parametrize("f", [9.875, 10, 10.125, 20])
@pytest.mark.parametrize("m", [19.875, 20, 20.125])
@pytest.mark.parametrize("c", [None, 9.75, 9.875, 10])
def test_exact_cutoffs(f, m, c):
    _, result, _ = _resolve(_receipts(f), at=m, cancel=c)
    if f < 10 and (c is None or f < c):
        assert result["verdict"] == "FAIL" and not result["allow_downstream"]
    elif c is not None or m >= 20:
        assert result["basis"] == ("cancelled" if c is not None else "session_ended")
        assert not result["allow_downstream"]
    elif f >= 20:
        assert result["basis"] != "l1_timeout"
    else:
        assert result["basis"] == "l1_timeout" and result["allow_downstream"]
    assert result["device_executed"] == (f < 10)


@pytest.mark.parametrize("field", ["finished_at", "measured_at"])
@pytest.mark.parametrize("value", [None, False, math.inf, math.nan, math.nextafter(10, -math.inf)])
def test_worker_copies_cannot_override_measurement(field, value):
    raw = _receipts()
    target = raw.finished if field == "finished_at" else raw.finished["evidence"]
    if value is None:
        del target[field]
    else:
        target[field] = value
    with pytest.raises(timing.Refusal, match=field):
        _resolve(raw)
    if field == "measured_at" and value is None:
        assert timing.measurement_time(raw.measurement, raw.finished, legacy=True) == 10


def test_frozen_version_is_the_only_format_selector():
    assert not timing.versioned({})
    assert timing.versioned({"timing_version": 1})
    for invalid in (None, True, 1.0, 0, 2):
        with pytest.raises(timing.Refusal, match="unsupported_l1_timing_version"):
            timing.versioned({"timing_version": invalid})


def test_receipt_presence_cleanup_and_early_exit():
    pair = _receipts(9, 9)
    accepted, finished, measurement = pair.accepted, pair.finished, pair.measurement
    with pytest.raises(timing.Refusal, match="orphan"):
        _resolve(timing.Receipts(None, None, measurement))
    with pytest.raises(timing.Refusal, match="missing_l1_measurement"):
        _resolve(timing.Receipts(accepted, finished, None))
    for done in (None, finished):
        proof = "proof" if done is None else None
        raw = timing.Receipts(accepted, done, measurement)
        assert _resolve(raw, proof=proof)[1]["verdict"] == "FAIL"  # T = F
        with pytest.raises(timing.Refusal, match="finished_at"):
            _resolve(timing.Receipts({"accepted_at": 9.125}, done, measurement), proof=proof)
    for t in (7.875, 10, 20):
        with pytest.raises(timing.Refusal, match="accepted_at"):
            _resolve(_receipts(10, t))
    assert _resolve(_receipts(9, 8))[1]["verdict"] == "FAIL"  # A = T
    with pytest.raises(timing.Refusal, match="conflicting_l1_worker_receipt"):
        _resolve(timing.Receipts(accepted, {**finished, "status": "timeout"}, measurement))
    interrupted = timing.Receipts(accepted, None, None)
    with pytest.raises(timing.Refusal, match="cleanup"):
        _resolve(interrupted)
    assert _resolve(interrupted, proof="proof")[1]["basis"] == "missing_evidence"
    plain = {**finished, "evidence": {"status": "timeout", "cleanup_verified": True,
                                      "reason": "device_scheduler_timeout"}, "status": "timeout"}
    assert _resolve(timing.Receipts(accepted, plain, None), manifest={})[1]["basis"] == "l1_timeout"
    with pytest.raises(timing.Refusal, match="early_exit"):
        _resolve(timing.Receipts(None, plain, None))
    plain.update(finished_at=10, evidence={"status": "timeout", "cleanup_verified": True})
    assert _resolve(timing.Receipts(None, plain, None))[1]["basis"] == "l1_timeout"


@pytest.mark.parametrize("evidence", [
    FAIL, {"precision_ok": False}, {"status": "passed", "device_executed": True},
    {"status": "inconclusive", "reason": "device_scheduler_failed",
     "cleanup_verified": True, "precision_ok": False},
])
def test_finished_is_not_a_measurement(evidence):
    pair = _receipts(9.5)
    receipt = {**pair.finished, "evidence": evidence}
    raw = timing.Receipts(pair.accepted, receipt, None)
    for manifest in (None, {}):
        with pytest.raises(timing.Refusal, match="missing_l1_measurement"):
            _resolve(raw, manifest=manifest)
    assert legacy.project(raw) == ("finished", receipt)


@pytest.mark.parametrize("outcome", ["failed", "error", "completed", "cancelled", "timeout"])
def test_scheduler_exit_without_measurement(outcome):
    pair = _receipts(9.5)
    evidence = {"reason": "device_scheduler_" + outcome, "cleanup_verified": True,
                "status": outcome if outcome in ("timeout", "cancelled") else "inconclusive"}
    receipt = {**pair.finished, "evidence": evidence,
               "status": "timeout" if outcome == "timeout" else "finished"}
    raw = timing.Receipts(pair.accepted, receipt, None)
    result = _resolve(raw, manifest={})[1]
    assert result["verdict"] == ("timeout" if outcome == "timeout" else "INCONCLUSIVE")
    assert not result["device_executed"]
    with pytest.raises(timing.Refusal, match="missing_l1_measurement"):
        _resolve(raw)
    receipt["cleanup_verified"] = False
    with pytest.raises(timing.Refusal, match="missing_l1_measurement"):
        _resolve(raw, manifest={}, proof="proof")


def test_worker_error_without_measurement_requires_cleanup():
    pair = _receipts(9.5)
    error = {"status": "inconclusive", "reason": "l1_probe_worker_error:OSError",
             "cleanup_verified": False}
    receipt = {**pair.finished, "evidence": error, "cleanup_verified": False}
    raw = timing.Receipts(pair.accepted, receipt, None)
    for manifest in (None, {}):
        with pytest.raises(timing.Refusal, match="missing_l1_cleanup"):
            _resolve(raw, manifest=manifest)
        assert _resolve(raw, manifest=manifest, proof="proof")[1]["basis"] == "missing_evidence"


def test_manager_and_locked_observation_are_independent():
    raw = timing.Receipts(None, None, None)
    with pytest.raises(timing.Refusal, match="dispatch_still_required"):
        _resolve(raw, at=9, observed=9.875)
    with pytest.raises(timing.Refusal, match="observed_at"):
        _resolve(raw, at=10, observed=9.875)
    assert _resolve(raw, at=9, observed=9.875, cancel=9)[1]["basis"] == "cancelled"
    for p in (10, 10.125):
        facts, verdict, _ = _resolve(raw, at=9.875, observed=p)
        assert facts["manager_at"] == 9.875 and facts["observed_at"] == p
        assert verdict["basis"] == "l1_timeout"
    assert _resolve(raw, at=20, observed=20)[1]["basis"] == "session_ended"


def test_legacy_requires_nonempty_independently_equivalent_outcomes():
    def check(f, t=9):
        raw = _receipts(f, t)
        receipt = raw.inspect(ADMISSION, manifest=None, entry=None)
        return legacy.replay(
            PLAN, raw, receipt, completed=8, deadline=15, budget=2, outer=20,
            cancellation=f, candidate_files=set(),
        )

    assert check(9.875)["device_executed"] is True
    assert check(11)["device_executed"] is False
    with pytest.raises(timing.Refusal, match="ambiguous_l1_timing"):
        check(10)
    with pytest.raises(timing.Refusal, match="ambiguous_l1_timing"):
        legacy._admission_bounds(8, 8, 2, 20, 9, 10)
    lo, hi = legacy._admission_bounds(8, 15, 2, 20, 12, 14)
    assert lo + 2 > 12 and math.nextafter(lo, -math.inf) + 2 <= 12 and hi == 12


class Interrupted(Exception):
    pass


def _read(path):
    return json.loads(path.read_bytes())


def _campaign(tmp_path, sequential=False):
    c = _make_harness(tmp_path, sequential=sequential)
    c.start(candidate_pre_check="l1", l1_probe_timeout_seconds=5,
            static_check_timeout_seconds=15, evaluation_timeout_seconds=60,
            l1_probe_manifest=_make_manifest(c.base))
    if sequential:
        c.run(manager.BaselineSession)
    c.diagnose()
    c.write("kernels/op.py", "def kernel(x):\n    return x + 1\n")
    return c


def _interrupt(c, patch, stage):
    def write(path, doc, **options):
        pending = doc.get("pending") or {}
        pc = pending.get("pre_check", {})
        hit = (
            stage == "admission" and path.name.startswith("precheck-admission-")
            or stage == "audit" and "l1_plan" in doc and "admission_id" in doc
            or path.name == "state.json" and pc.get("phase") == stage
            or stage == "mirror" and path.name.startswith("precheck-settlement-")
        )
        if path.name.startswith(("precheck-admission-", "precheck-settlement-")):
            assert options.get("exclusive") is True
        durable_write_json(path, doc, **options)
        if hit:
            raise Interrupted

    with patch.context() as hook:
        hook.setattr(admission, "durable_write_json", write)
        hook.setattr(static, "durable_write_json", write)
        with pytest.raises(Interrupted):
            c.submit("interruption")
    return _read(c.root / "state.json")["pending"]


@pytest.mark.parametrize("stage", ["audit", "l0_committed", "l1_running"])
@pytest.mark.parametrize("source", ["removed", "skipped"])
def test_orphan_plan_always_refused_before_readmission(tmp_path, monkeypatch, stage, source):
    c = _campaign(tmp_path)
    monkeypatch.setattr(worker, "dispatch", lambda *_: pytest.fail("unexpected L1 dispatch"))
    monkeypatch.setattr(downstream, "dispatch", lambda *_: pytest.fail("unexpected evaluation"))
    with monkeypatch.context() as hook:
        if source == "skipped":
            hook.setattr(admission, "_publish", lambda *_: None)
        pending = _interrupt(c, monkeypatch, stage)
    attempt_id = pending["attempt_id"]
    path = timing.evidence_path(c.root, attempt_id, "admission")
    if source == "removed":
        path.unlink()
    assert not path.exists()
    before = _snapshot(c.root)
    result = replay(c.root, pending["path"])
    assert _snapshot(c.root) == before
    assert result == {"status": "refused", "reason": timing.ORPHAN, "attempt_path": pending["path"]}
    monkeypatch.setattr(admission, "freeze", lambda *_: pytest.fail("readmission"))
    c.run(manager.RecoverSession)
    audit = static.read_private_audit(c.root, attempt_id)
    assert audit["basis"] == audit["private_reason"] == timing.ORPHAN
    pc = _read(c.root / "state.json")["pending"]["pre_check"]
    assert pc["verdict"] is None and pc["allow_downstream"] is False and not path.exists()


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("stage", ["admission", "audit", "l0_committed", "l1_running",
                                  "settled", "mirror"])
def test_recover_uses_committed_clocks_once(tmp_path, monkeypatch, sequential, stage):
    c = _campaign(tmp_path, sequential)
    calls = []
    _install_device_probe_dispatch(monkeypatch, FAIL)
    dispatch = worker.dispatch

    def counted(root, pending, deadline, outer):
        calls.append(deadline)
        return dispatch(root, pending, deadline, outer)

    monkeypatch.setattr(worker, "dispatch", counted)
    monkeypatch.setattr(downstream, "dispatch", lambda *_: pytest.fail("unexpected evaluation"))
    pending = _interrupt(c, monkeypatch, stage)
    attempt_id = pending["attempt_id"]
    record = timing.read_evidence(c.root, attempt_id, "admission")
    deadline = record["l1_deadline"]
    if stage in ("settled", "mirror"):
        committed = pending["pre_check"]["l1_settlement"]
        assert committed["manager_at"] < record["outer_deadline"]
        monkeypatch.setattr(manager._state, "time", SimpleNamespace(
            time=lambda: record["outer_deadline"] + 1, monotonic=time.monotonic,
        ))
    monkeypatch.setattr(admission, "freeze", lambda *_: pytest.fail("readmission"))
    c.run(manager.RecoverSession)
    assert calls == [deadline]
    assert timing.read_evidence(c.root, attempt_id, "admission") == record
    facts = timing.read_evidence(c.root, attempt_id, "settlement")
    if stage in ("settled", "mirror"):
        assert facts == committed
    result = replay(c.root, pending["path"])
    assert result["status"] == "verified" and result["verdict"] == "FAIL", result
    assert not result["allow_downstream"]


@pytest.mark.parametrize("gap", [0, 0.125])
def test_recover_at_deadline_separates_probe_and_downstream(tmp_path, monkeypatch, gap):
    c = _campaign(tmp_path)
    pending = _interrupt(c, monkeypatch, "audit")
    record = timing.read_evidence(c.root, pending["attempt_id"], "admission")
    deadline = record["l1_deadline"]
    now = deadline - gap
    _install_device_probe_dispatch(monkeypatch, FAIL)
    dispatch = worker.dispatch
    calls = []

    def count_probe(*args):
        calls.append("probe")
        return dispatch(*args)

    def count_downstream(*args):
        calls.append("evaluation")
        return downstream.EXPIRED

    monkeypatch.setattr(worker, "dispatch", count_probe)
    monkeypatch.setattr(downstream, "dispatch", count_downstream)
    monkeypatch.setattr(time, "time", lambda: now)
    c.run(manager.RecoverSession)
    assert calls == (["probe"] if gap else ["evaluation"])
    result = replay(c.root, pending["path"])
    assert result["status"] == "verified", result
    assert result["basis"] == ("device_probe" if gap else "l1_timeout")


@pytest.mark.parametrize("gap", [0, 0.125])
def test_empty_receipts_keep_both_clocks_across_outer_deadline(tmp_path, monkeypatch, gap):
    c = _campaign(tmp_path)
    pending = _interrupt(c, monkeypatch, "audit")
    attempt_id = pending["attempt_id"]
    record = timing.read_evidence(c.root, attempt_id, "admission")
    deadline = record["l1_deadline"]
    directory = c.root / pending["path"]
    monkeypatch.setattr(worker, "dispatch", lambda *_: pytest.fail("unexpected probe"))

    def interrupt_mirror(*_):
        with pytest.raises(BlockingIOError), worker.stopped(directory):
            pytest.fail("worker lock released before commit")
        raise Interrupted

    with monkeypatch.context() as hook:
        hook.setattr(manager._state, "time", SimpleNamespace(
            time=lambda: deadline - 0.125, monotonic=time.monotonic,
        ))
        hook.setattr(admission, "time", SimpleNamespace(time=lambda: deadline + gap))
        hook.setattr(admission, "_mirror", interrupt_mirror)
        with pytest.raises(Interrupted):
            c.run(manager.RecoverSession)
    pc = _read(c.root / "state.json")["pending"]["pre_check"]
    assert pc["phase"] == "settled" and pc["allow_downstream"]
    facts = pc["l1_settlement"]
    assert facts["manager_at"] == deadline - 0.125 and facts["observed_at"] == deadline + gap
    assert facts["accepted_id"] is facts["finished_id"] is None
    worker.accept(c.root, directory, pending["path"])
    assert not (directory / worker.ACCEPTED).exists() and not (directory / worker.FINISHED).exists()
    monkeypatch.setattr(manager._state, "time", SimpleNamespace(
        time=lambda: record["outer_deadline"] + 1, monotonic=time.monotonic,
    ))
    monkeypatch.setattr(downstream, "dispatch", lambda *_: downstream.EXPIRED)
    c.run(manager.RecoverSession)
    assert timing.read_evidence(c.root, attempt_id, "settlement") == facts
    result = replay(c.root, pending["path"])
    assert result["status"] == "verified" and result["basis"] == "l1_timeout", result
    durable_write_json(directory / worker.ACCEPTED, {
        "accepted_at": deadline - 1, "attempt_id": attempt_id, "snapshot_id": record["snapshot_id"],
    })
    assert replay(c.root, pending["path"])["reason"] == "conflicting_l1_accepted_id"


def test_worker_only_failure_is_not_settled(tmp_path, monkeypatch):
    c = _campaign(tmp_path)

    def fake(root, pending, deadline, outer):
        directory = root / pending["path"]
        identity = {"attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"]}
        durable_write_json(directory / worker.ACCEPTED, {**identity, "accepted_at": time.time()})
        receipt = {**identity, "status": "finished", "finished_at": time.time(),
                   "cleanup_verified": True, "evidence": FAIL}
        durable_write_json(directory / worker.FINISHED, receipt)
        return "finished", receipt

    monkeypatch.setattr(worker, "dispatch", fake)
    monkeypatch.setattr(downstream, "dispatch", lambda *_: pytest.fail("unexpected evaluation"))
    c.submit("worker-only failure")
    pending = _read(c.root / "state.json")["pending"]
    assert pending is not None
    pc = pending["pre_check"]
    assert pc["timing_refusal"] == "missing_l1_measurement"
    assert pc["verdict"] is None and not pc["allow_downstream"]
    assert not timing.evidence_path(c.root, pending["attempt_id"], "settlement").exists()


def test_replay_requires_measurement_even_if_receipt_ids_match(tmp_path, monkeypatch):
    c = _campaign(tmp_path)
    _install_device_probe_dispatch(monkeypatch, FAIL)
    c.submit("retained originals")
    path = c.latest_attempt()["path"]
    result = replay(c.root, path)
    assert result["status"] == "verified" and result["verdict"] == "FAIL"
    aid = result["attempt_id"]
    (c.root / f".private/l1-device-{aid}/result.json").unlink()
    finished = c.root / path / worker.FINISHED
    receipt = {**_read(finished), "evidence": FAIL}
    durable_write_json(finished, receipt)
    settled = timing.evidence_path(c.root, aid, "settlement")
    facts = {**_read(settled), "finished_id": digest(receipt), "measurement_id": None}
    durable_write_json(settled, facts)
    audit = static.private_audit_path(c.root, aid)
    durable_write_json(audit, {**_read(audit), "settlement_id": digest(facts),
                               "probe_receipt": receipt})
    before = _snapshot(c.root)
    actual = replay(c.root, path)
    assert actual["status"] == "refused" and "verdict" not in actual
    assert actual["reason"] == "missing_l1_measurement", actual
    assert _snapshot(c.root) == before


def test_replay_binds_originals_before_selecting_receipt_case(tmp_path, monkeypatch):
    c = _campaign(tmp_path)
    _install_device_probe_dispatch(monkeypatch, FAIL)
    c.submit("retained originals")
    path = c.latest_attempt()["path"]
    result = replay(c.root, path)
    assert result["status"] == "verified", result
    aid = result["attempt_id"]
    directory = c.root / path
    accepted, finished = directory / worker.ACCEPTED, directory / worker.FINISHED
    measurement = c.root / f".private/l1-device-{aid}/result.json"
    audit = static.private_audit_path(c.root, aid)
    admitted = timing.evidence_path(c.root, aid, "admission")
    settled = timing.evidence_path(c.root, aid, "settlement")

    def refuse(file, updates=None, reason=None):
        original = file.read_bytes()
        try:
            if updates is None:
                file.unlink()
            else:
                durable_write_json(file, {**_read(file), **updates})
            before = _snapshot(c.root)
            actual = replay(c.root, path)
            assert actual["status"] == "refused" and "verdict" not in actual, (file, actual)
            if reason:
                assert actual["reason"] == reason
            assert _snapshot(c.root) == before
        finally:
            file.write_bytes(original)

    original_l0 = static.private_l0_handoff_path(c.root, aid)
    for key in ("completed_at", "deadline"):
        refuse(original_l0, {key: math.nextafter(_read(original_l0)[key], math.inf)})
    refuse(admitted, reason=timing.ORPHAN)
    refuse(settled, reason="missing_l1_settlement")
    for file, name in ((accepted, "accepted"), (finished, "finished"),
                       (measurement, "measurement")):
        refuse(file, reason=f"conflicting_l1_{name}_id")
        refuse(file, {"attempt_id": "another"})
    for field in ("admitted_at", "budget", "outer_deadline", "l1_deadline"):
        refuse(admitted, {field: _read(admitted)[field] + 0.125})
    for field in ("admission_id", "manager_at", "accepted_id", "finished_id", "measurement_id"):
        refuse(settled, {field: None})
    refuse(settled, {"manager_at": _read(settled)["manager_at"] + 0.125})
    refuse(accepted, {"accepted_at": _read(finished)["finished_at"] + 0.125})
    refuse(finished, {"finished_at": math.nextafter(_read(finished)["finished_at"], -math.inf)})
    refuse(finished, {"evidence": {"measurement_id": digest(_read(measurement))}})
    for field in ("l1_plan", "l1_deadline", "admission_id", "device_executed", "settlement_id"):
        refuse(audit, {field: None})
    assert replay(c.root, path) == result


@pytest.mark.parametrize("target", ["order", "pending", "audit", "prewrite"])
def test_missing_authority_refuses_before_launch(tmp_path, monkeypatch, target):
    c = _campaign(tmp_path)
    pending = _interrupt(c, monkeypatch, "l1_running")
    aid = pending["attempt_id"]
    if target == "pending":
        state = _read(c.root / "state.json")
        state["pending"]["pre_check"]["l1_deadline"] -= 0.125
        durable_write_json(c.root / "state.json", state)
        with pytest.raises(timing.Refusal, match="pending_deadline"):
            worker.accept(c.root, c.root / pending["path"], pending["path"])
    elif target == "audit":
        static.write_private_audit(c.root, aid, {"l1_deadline": 0})
    elif target == "order":
        file = timing.evidence_path(c.root, aid, "admission")
        completed = static.read_l0_handoff(c.root, pending)["completed_at"]
        before = math.nextafter(completed, -math.inf)
        durable_write_json(file, {**_read(file), "admitted_at": before})
    else:
        durable_write_json(timing.evidence_path(c.root, aid, "settlement"), {"attempt_id": aid})
    monkeypatch.setattr(worker, "dispatch", lambda *_: pytest.fail("unexpected probe"))
    c.run(manager.RecoverSession)
    pc = _read(c.root / "state.json")["pending"]["pre_check"]
    assert pc["verdict"] is None and pc["allow_downstream"] is False
    assert pc["timing_refusal"] == {
        "order": "out_of_bounds_l1_admitted_at", "audit": "conflicting_l1_audit_l1_deadline",
        "pending": "conflicting_l1_pending_deadline", "prewrite": "uncommitted_l1_settlement",
    }[target]


@pytest.mark.parametrize("stage", ["admission", "settled"])
def test_service_recovers_admission_and_settlement(tmp_path, monkeypatch, capsys, stage):
    svc = _make_service_campaign(tmp_path, capsys, "service")
    svc["start"] += ["--candidate-pre-check", "l1", "--l1-probe-timeout-seconds", "5"]
    begin_service_campaign(svc)
    (svc["repo"] / "models/layer.py").write_text(
        "CONFIG = {'version': 'svc-l1-fail', 'a': 60, 'b': 60, 'quality': 1}\n", encoding="utf-8",
    )
    root = svc["root"]
    calls = []

    def probe(root, pending, deadline, outer):
        calls.append(deadline)
        identity = {"attempt_id": pending["attempt_id"],
                    "snapshot_id": pending["pre_check"]["snapshot_id"]}
        directory = root / pending["path"]
        durable_write_json(directory / worker.ACCEPTED, {**identity, "accepted_at": time.time()})
        receipt = {
            **identity, "status": "finished", "cleanup_verified": True, "finished_at": time.time(),
            "evidence": {**FAIL, "status": "completed", "executed_probes": ["L1_B"]},
        }
        return "finished", finish_measurement(root, directory, receipt)

    def submit(label):
        call_service_campaign(svc, "round", "--candidate", svc["repo"], "--hypothesis", label)

    monkeypatch.setattr(worker, "dispatch", probe)
    pending = _interrupt(SimpleNamespace(root=root, submit=submit), monkeypatch, stage)
    capsys.readouterr()
    aid = pending["attempt_id"]
    record = timing.read_evidence(root, aid, "admission")
    if stage == "settled":
        monkeypatch.setattr(manager._state, "time", SimpleNamespace(
            time=lambda: record["outer_deadline"] + 1, monotonic=time.monotonic,
        ))
    call_service_campaign(svc, "recover")
    assert calls == [record["l1_deadline"]]
    assert timing.read_evidence(root, aid, "admission") == record
    facts = timing.read_evidence(root, aid, "settlement")
    if stage == "settled":
        assert facts == pending["pre_check"]["l1_settlement"]
    result = replay(root, pending["path"])
    assert result["status"] == "verified" and result["verdict"] == "FAIL", result
    assert result["mode"] == "service" and not result["allow_downstream"]
    for key in (*facts, *record, *pending["pre_check"]):
        assert not any(word in key.lower() for word in ("sha256", "fingerprint", "digest"))


@pytest.mark.parametrize("sequential", [False, True])
@pytest.mark.parametrize("offset", [-0.125, 0, 0.125, None])
def test_supervisor_exit_and_cancel_at_deadline(tmp_path, monkeypatch, sequential, offset):
    c = _campaign(tmp_path, sequential)

    def exit_after_accept(root, pending, deadline, outer):
        directory = root / pending["path"]
        assert deadline + 0.25 < outer
        monkeypatch.setattr(time, "time", lambda: deadline - 1)
        if offset is not None:
            _install_device_probe_dispatch(
                monkeypatch, FAIL, crashed_supervisor=True, finished_at_offset=1 + offset,
            )
            worker.dispatch(root, pending, deadline, outer)
            assert not (directory / worker.FINISHED).exists()
        else:
            durable_write_json(directory / worker.ACCEPTED, {
                "attempt_id": pending["attempt_id"],
                "snapshot_id": pending["pre_check"]["snapshot_id"], "accepted_at": time.time(),
            }, exclusive=True)
        durable_write_json(directory / "static-cancellation.json", {
            "reason": "cancel", "attempt_id": pending["attempt_id"], "at": deadline,
        }, exclusive=True)
        monkeypatch.setattr(time, "time", lambda: deadline + 0.25)

    monkeypatch.setattr(worker, "dispatch", exit_after_accept)
    blocked = c.submit("supervisor exit")
    assert blocked["cleanup_unconfirmed"]["stage"] == "l1_probe"
    monkeypatch.setattr(worker, "dispatch", lambda *_: pytest.fail("repeated probe"))
    monkeypatch.setattr(downstream, "dispatch", lambda *_: pytest.fail("unexpected evaluation"))
    c.run(manager.RecoverSession, confirm_domain_empty=True)
    attempt = c.latest_attempt()
    before = _snapshot(c.root)
    actual = replay(c.root, attempt["path"])
    assert _snapshot(c.root) == before
    assert actual["status"] == "verified" and not actual["allow_downstream"], actual
    timely = offset is not None and offset < 0
    assert actual["device_executed"] is timely
    assert actual["verdict"] == ("FAIL" if timely else "INCONCLUSIVE")
    assert actual["basis"] == ("device_probe" if timely else "cancelled")
