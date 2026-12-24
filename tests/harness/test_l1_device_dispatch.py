"""CPU checks of scheduler ownership and late device worker reconciliation."""

import os
import sys
import time

import pytest

from inferrsi.harness.executor import candidates, local_process
from inferrsi.harness.manager import _l1_device as device
from inferrsi.harness.manager import _l1_worker as worker
from inferrsi.harness.manager import _state
from inferrsi.harness.records.artifact_primitives import digest, file_lock
from inferrsi.harness.records.atomic_json import durable_write_json


def test_cleanup_waits_for_device_child_and_revokes_queued_launch(tmp_path):
    ticket = tmp_path / device.TICKET
    ticket.touch()
    durable_write_json(tmp_path / worker.ACCEPTED, {
        "attempt_id": "a", "snapshot_id": "s", "accepted_at": time.time(),
    })

    def inspect():
        return worker.probe_state(tmp_path, "a", 0, 0, snapshot_id="s", root=tmp_path)[0]

    with file_lock(tmp_path / device.DEVICE_LOCK):
        assert inspect() == "running"
        assert ticket.exists()
    assert inspect() == "unconfirmed_cleanup"
    assert not ticket.exists()


def test_recovery_preserves_measurement_before_scheduler_cleanup(tmp_path):
    directory = tmp_path / "attempt"
    directory.mkdir()
    durable_write_json(directory / worker.ACCEPTED, {
        "attempt_id": "a", "snapshot_id": "s", "accepted_at": 1,
    })
    work = tmp_path / ".private/l1-device-a"
    work.mkdir(parents=True)
    durable_write_json(work / "result.json", {
        "attempt_id": "a", "snapshot_id": "s", "finished_at": 2,
        "evidence": {"status": "failed", "precision_ok": False, "device_executed": True},
    })
    status, receipt = worker.probe_state(directory, "a", 3, 4, snapshot_id="s", root=tmp_path)
    assert status == worker.SUCCEEDED and receipt["finished_at"] == 2
    assert receipt["cleanup_verified"] is False and receipt["evidence"]["precision_ok"] is False

    measurement = device.measurement(tmp_path, "a", "s")
    durable_write_json(directory / worker.FINISHED, {
        "attempt_id": "a", "snapshot_id": "s", "finished_at": 2,
        "status": worker.SUCCEEDED, "cleanup_verified": True,
        "evidence": {"measurement_id": digest(measurement)},
    })
    _, receipt = worker.probe_state(directory, "a", 3, 4, snapshot_id="s", root=tmp_path)
    assert receipt["cleanup_verified"] and receipt["evidence"] == measurement["evidence"]
    measurement["evidence"]["precision_ok"] = True
    durable_write_json(work / "result.json", measurement)
    with pytest.raises(ValueError, match="changed"):
        worker.probe_state(directory, "a", 3, 4, snapshot_id="s", root=tmp_path)


def test_large_device_traces_preserve_confirmed_failure(tmp_path, monkeypatch):
    work = tmp_path / ".private/l1-device-a"
    work.mkdir(parents=True)
    monkeypatch.setattr(device.service_io, "JSON_SIZE_LIMIT", 500)
    device._publish(work, {"attempt_id": "a", "snapshot_id": "s", "finished_at": 2,
                           "evidence": {"status": "failed", "workloads": {"trace": "x" * 1000},
                                        "device_executed": True, "multistream_ok": False}})
    assert (work / "full-evidence.json").stat().st_size > 500
    evidence = device.measurement(tmp_path, "a", "s")["evidence"]
    assert evidence["multistream_ok"] is False and "workloads" not in evidence
    assert evidence["status"] == "failed"
    (work / "full-evidence.json").write_text("{}")
    with pytest.raises(ValueError, match="details changed"):
        device.measurement(tmp_path, "a", "s")


@pytest.mark.parametrize("change", [
    "queued_expiry", "queued_cancel", "invalid_cancel", "rules_changed",
    "manifest_changed", "snapshot_changed", "missing_asset", "missing_asset_drift",
])
def test_admission_rechecked_without_running_device(tmp_path, monkeypatch, change):
    directory = tmp_path / "attempt"
    directory.mkdir()
    work = tmp_path / ".private/l1-device-a"
    work.mkdir(parents=True)
    baseline = tmp_path / "baseline"
    candidate = directory / "candidate"
    baseline.write_text("base")
    candidate.write_text("candidate")
    plan = {"baseline_path": baseline.name, "candidate_name": candidate.name,
            "candidate_kind": "file"}
    deadline = time.time() + 60
    pc = {"snapshot_id": candidates.identity(candidate),
          "baseline_id": candidates.identity(baseline),
          "phase": "l0_committed", "l1_deadline": deadline, "evaluation_deadline": deadline,
          "search_deadline": deadline}
    pending = {"attempt_id": "a", "path": "attempt", "pre_check": pc}
    monkeypatch.setattr(_state, "_control", lambda root: (plan, {"pending": pending}))
    monkeypatch.setattr(worker.static_round, "committed_probe_plan",
                        lambda *args: {"required_probes": ["L1_B"]})

    def refuse(*args):
        raise ValueError("frozen inputs changed")

    monkeypatch.setattr(worker.static_round, "require_version",
                        refuse if change == "rules_changed" else lambda plan: None)
    manifest = {"backend": "cuda", "probes": ["L1_B"], "assets": {}}
    monkeypatch.setattr(worker._l1_manifest, "header", lambda *args: manifest)
    monkeypatch.setattr(worker._l1_manifest, "load", refuse if change == "manifest_changed"
                        else lambda *args: manifest)
    if change in ("missing_asset", "missing_asset_drift"):
        if change == "missing_asset_drift":
            candidate.write_text("later")
        else:
            del plan["candidate_kind"]  # Older plans can omit the kind.
        monkeypatch.setattr(device, "schedule", lambda *args: pytest.fail("unexpected allocation"))
        worker.accept(tmp_path, directory, "attempt")
        assert not (directory / worker.ACCEPTED).exists()
        _, receipt = worker.probe_state(directory, "a", deadline, deadline,
                                        snapshot_id=pc["snapshot_id"], root=tmp_path)
        if change == "missing_asset":
            assert receipt["evidence"]["missing_assets"] == ["adapter", "layer_slice_2l"]
        else:
            assert receipt["status"] == worker.INPUT_CHANGED
        assert receipt["cleanup_verified"]
        return
    if change == "queued_expiry":
        pc["l1_deadline"] = time.time() - 1
    if change == "snapshot_changed":
        candidate.write_text("later")
    if change in ("queued_cancel", "invalid_cancel"):
        durable_write_json(directory / "static-cancellation.json", {
            "attempt_id": "a" if change == "queued_cancel" else "other", "at": time.time(),
        })
    durable_write_json(directory / device.TICKET, {
        "submitted_at": time.time() - 2, "preparation_seconds": 0.125,
    })
    if change == "invalid_cancel":
        with pytest.raises(ValueError, match="does not match"):
            device.allocated(tmp_path, "attempt", "a")
        assert not (work / "started.json").exists()
        return
    device.allocated(tmp_path, "attempt", "a")
    result = device.measurement(tmp_path, "a", pc["snapshot_id"])["evidence"]
    expected = {"queued_expiry": "timeout", "queued_cancel": "cancelled"}
    assert result["status"] == expected.get(change, "input_changed")
    assert result["preparation_seconds"] == 0.125
    assert result["queue_seconds"] >= 2
    assert result["device_executed"] is False
    assert (work / "started.json").exists() == (change == "snapshot_changed")


@pytest.mark.skipif(os.name != "posix", reason="uses a POSIX scheduler fixture")
@pytest.mark.parametrize("complete", [True, False])
def test_scheduler_command_and_cleanup(tmp_path, monkeypatch, complete):
    pending = {"path": "attempt", "attempt_id": "a", "pre_check": {"snapshot_id": "s"}}
    (tmp_path / pending["path"]).mkdir()
    work = tmp_path / ".private/l1-device-a"
    scheduler = tmp_path / "gpu"
    scheduler.write_text(
        '#!/bin/sh\n[ "$1 $2 $3 $4" = "run --gpus 1 --" ] || exit 9\n'
        '[ -z "$CUDA_VISIBLE_DEVICES$ASCEND_RT_VISIBLE_DEVICES" ] || exit 10\n'
        'shift 4\nexec "$@"\n'
    )
    scheduler.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "inherited")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "inherited")
    # The stand-in scheduled task only exercises the subprocess and receipt boundary.
    if complete:
        script = ("import json, sys; from pathlib import Path; "
                  "Path(sys.argv[1], 'result.json').write_text(json.dumps("
                  "{'attempt_id':'a','snapshot_id':'s','finished_at':1,"
                  "'evidence':{'status':'completed'}}))")
    else:
        script = ("import sys; from pathlib import Path; "
                  "Path(sys.argv[1], 'started.json').touch(); sys.exit(2)")
    monkeypatch.setattr(device, "child_command", lambda *args: [sys.executable, "-c", script, work])
    result = device.schedule(tmp_path, pending, time.time() + 10, python=sys.executable)
    assert result["status"] == ("completed" if complete else "inconclusive")
    assert result["cleanup_verified"] is complete
    assert not (tmp_path / pending["path"] / device.TICKET).exists()


def test_scheduler_exit_with_live_child_keeps_measurement_recoverable(tmp_path, monkeypatch):
    directory = tmp_path / "attempt"
    directory.mkdir()
    baseline, candidate = tmp_path / "baseline", directory / "candidate"
    baseline.write_text("base")
    candidate.write_text("candidate")
    plan = {"baseline_path": baseline.name, "candidate_name": candidate.name,
            "candidate_kind": "file", "python": sys.executable}
    deadline = time.time() + 10
    snapshot_id = candidates.identity(candidate)
    pc = {"snapshot_id": snapshot_id, "baseline_id": candidates.identity(baseline),
          "phase": "l0_committed", "l1_deadline": deadline, "evaluation_deadline": deadline,
          "search_deadline": deadline}
    pending = {"attempt_id": "a", "path": "attempt", "pre_check": pc}
    monkeypatch.setattr(_state, "_control", lambda root: (plan, {"pending": pending}))
    monkeypatch.setattr(worker.static_round, "committed_probe_plan",
                        lambda *args: {"required_probes": ["L1_B"]})
    monkeypatch.setattr(worker.static_round, "require_version", lambda plan: None)
    monkeypatch.setattr(worker._l1_manifest, "header", lambda *args: {
        "probes": ["L1_B"], "assets": {"adapter": object(), "layer_slice_2l": object()},
    })
    monkeypatch.setattr(worker._l1_manifest, "load", lambda *_: pytest.fail("early weight hash"))
    monkeypatch.setattr(candidates, "identity", lambda *_: pytest.fail("early snapshot hash"))
    monkeypatch.setattr(local_process, "_supervise", lambda *args, **kwargs: {
        "status": "failed", "domain_empty": True, "pid": 10,
    })

    with file_lock(directory / device.DEVICE_LOCK):
        worker.accept(tmp_path, directory, "attempt")
        assert not (directory / worker.FINISHED).exists()
        work = tmp_path / ".private/l1-device-a"
        durable_write_json(work / "result.json", {
            "attempt_id": "a", "snapshot_id": snapshot_id, "finished_at": time.time(),
            "evidence": {"status": "failed", "precision_ok": False, "device_executed": True},
        })
    status, receipt = worker.probe_state(directory, "a", deadline, deadline,
                                         snapshot_id=snapshot_id, root=tmp_path)
    assert status == worker.SUCCEEDED
    assert receipt["evidence"]["precision_ok"] is False
    assert receipt["cleanup_verified"] is False


@pytest.mark.parametrize("domain_empty", [True, False])
def test_scheduler_timeout_after_timely_measurement_uses_confirmed_cleanup(
    tmp_path, monkeypatch, domain_empty,
):
    (tmp_path / "attempt").mkdir()
    pending = {"path": "attempt", "attempt_id": "a", "pre_check": {"snapshot_id": "s"}}
    finished = time.time()

    def timeout(*args, **kwargs):
        durable_write_json(tmp_path / ".private/l1-device-a/result.json", {
            "attempt_id": "a", "snapshot_id": "s", "finished_at": finished,
            "evidence": {"status": "failed", "precision_ok": False},
        })
        return {"status": "timeout", "domain_empty": domain_empty, "pid": 10}

    monkeypatch.setattr(local_process, "_supervise", timeout)
    receipt = device.schedule(tmp_path, pending, finished + 10, python=sys.executable)
    assert receipt["status"] == "failed" and receipt["measured_at"] == finished
    assert receipt["cleanup_verified"] is domain_empty


@pytest.mark.parametrize("domain_empty", [True, False])
def test_waiting_scheduler_observes_cancellation(tmp_path, monkeypatch, domain_empty):
    directory = tmp_path / "attempt"
    directory.mkdir()
    pending = {"path": "attempt", "attempt_id": "a", "pre_check": {"snapshot_id": "s"}}

    def wait(*args, cancellation):
        assert not cancellation.is_set()
        durable_write_json(directory / "static-cancellation.json", {
            "attempt_id": "a", "at": time.time(),
        })
        assert cancellation.is_set()
        return {"status": "cancelled", "pid": 10, "domain_empty": domain_empty}

    monkeypatch.setattr(local_process, "_supervise", wait)
    result = device.schedule(tmp_path, pending, time.time() + 10, python=sys.executable)
    assert result["status"] == "cancelled"
    assert result["cleanup_verified"] is domain_empty
    assert not (directory / device.TICKET).exists()
