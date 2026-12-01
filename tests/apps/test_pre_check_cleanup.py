"""CPU recovery of accepted L1 probes across cancellation, cleanup and deadlines."""

import json
import subprocess
import time
from threading import Event

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.manager import _l1_worker as worker
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.apps.test_managed_pre_check import (
    _make_benchmark_task,
    _setup_service_classified_r3,
    _start_benchmark_cli,
)
from tests.fixtures.service_reuse import begin, call, campaign  # noqa: F401


def interrupt_after_accept(root, pending, *deadlines):
    atomic_write_json(root / pending["path"] / worker.ACCEPTED, {
        "attempt_id": pending["attempt_id"],
        "snapshot_id": pending["pre_check"]["snapshot_id"],
        "accepted_at": time.time(),
    })
    raise RuntimeError("interrupted after L1 acceptance")


@pytest.mark.parametrize(("case", "verdict", "count"), [
    ("cancelled_crash", "INCONCLUSIVE", 0),
    ("failure_before_cancel", "FAIL", 1),
    ("failure_after_cancel", "INCONCLUSIVE", 0),
    ("outer_cutoff", "INCONCLUSIVE", 0),
])
def test_cleanup_confirmation_preserves_gate_decision(
    tmp_path, monkeypatch, capsys, case, verdict, count,
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
    ])
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    cmd = ["benchmarks", "session"]
    recover = [*cmd, "recover", "--session", str(root)]
    monkeypatch.setattr(worker, "dispatch", interrupt_after_accept)
    with pytest.raises(RuntimeError, match="interrupted after L1 acceptance"):
        main([*cmd, "round", "--session", str(root), "--candidate", str(candidate),
              "--hypothesis", case])
    state = json.loads((root / "state.json").read_bytes())
    pending = state["pending"]
    directory = root / pending["path"]
    if case == "outer_cutoff":
        pending["pre_check"]["evaluation_deadline"] = time.time() - 1
        atomic_write_json(root / "state.json", state)
    finished_before = time.time()
    with file_lock(directory / worker.LOCK):
        assert main([*recover, "--cancel-static-check", "Stop candidate"]) == 0
        capsys.readouterr()
    assert (directory / "static-cancellation.json").is_file() == (case != "outer_cutoff")
    if case != "cancelled_crash":
        atomic_write_json(directory / worker.FINISHED, {
            "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": worker.SUCCEEDED, "evidence": {"precision_ok": False},
            "finished_at": finished_before if case == "failure_before_cancel" else time.time(),
        })
    for _ in range(2):
        assert main(recover) == 2
        view = json.loads(capsys.readouterr().out)
        assert view["pending"]["attempt_id"] == pending["attempt_id"]
        assert view["completed_rounds"] == 0
    assert main([*recover, "--confirm-domain-empty"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["latest_observation"]["pre_check"]["verdict"] == verdict
    assert result["completed_rounds"] == count
    assert not (directory / "runtime-accepted.json").exists()


def test_service_cleanup_does_not_dispatch_cancelled_probe(campaign, monkeypatch):  # noqa: F811
    _setup_service_classified_r3(campaign)
    campaign["start"] += ["--candidate-pre-check", "l1"]
    begin(campaign)
    repo = campaign["repo"]
    (repo / "models/layer.py").write_text("CONFIG = {'version': 'cancelled'}\n", encoding="utf-8")
    monkeypatch.setattr(worker, "dispatch", interrupt_after_accept)
    with pytest.raises(RuntimeError, match="interrupted after L1 acceptance"):
        call(campaign, "round", "--candidate", repo, "--hypothesis", "cancelled probe")
    root = campaign["root"]
    pending = json.loads((root / "state.json").read_bytes())["pending"]
    directory = root / pending["path"]
    with file_lock(directory / worker.LOCK):
        call(campaign, "recover", "--cancel-static-check", "Stop candidate")
    blocked = call(campaign, "recover", expected=2)
    assert blocked["state"] == "blocked"
    proof = root / "cleanup.json"
    atomic_write_json(proof, {
        "attempt_id": pending["attempt_id"], "observed_at": time.time(),
        "reason": "No running probes", "cleanup_complete": True, "services": [],
    })
    result = call(campaign, "recover", "--cleanup-receipt", proof)
    assert result["latest_observation"]["pre_check"]["verdict"] == "INCONCLUSIVE"
    assert result["completed_rounds"] == 0
    assert not (directory / "runtime-accepted.json").exists()


def test_probe_runner_must_explicitly_confirm_cleanup(tmp_path, capsys, monkeypatch):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--candidate-target-path", "kernels/op.py",
    ])
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")

    def run_in_process(root, pending, *deadlines):
        worker.accept(root, root / pending["path"], pending["path"])

    monkeypatch.setattr(worker, "run_probes", lambda *args: {"status": "missing_assets"})
    monkeypatch.setattr(worker, "dispatch", run_in_process)
    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "missing cleanup"]) == 2
    result = json.loads(capsys.readouterr().out)
    directory = root / result["pending"]["path"]
    assert result["state"] == "blocked"
    assert result["pending"]["pre_check"]["downstream_status"] == "未开始"
    assert result["latest_observation"]["pre_check"]["downstream_status"] == "未开始"
    assert json.loads((directory / worker.FINISHED).read_bytes())["cleanup_verified"] is False
    assert not (directory / "runtime-accepted.json").exists()


@pytest.mark.parametrize("omitted", ["snapshot_id", "finished_at"])
def test_unbound_or_undated_l1_receipt_cannot_authorize_runtime(tmp_path, omitted):
    receipt = {"attempt_id": "a", "snapshot_id": "s", "finished_at": time.time(),
               "status": worker.SUCCEEDED, "cleanup_verified": True,
               "evidence": {"status": "completed"}}
    del receipt[omitted]
    atomic_write_json(tmp_path / worker.FINISHED, receipt)
    with pytest.raises(ValueError, match="snapshot|finished_at"):
        worker.probe_state(tmp_path, "a", time.time() + 1, time.time() + 2, snapshot_id="s")


def test_dispatch_returns_at_budget_and_reaps_detached_worker(tmp_path, monkeypatch):
    directory = tmp_path / "attempt"
    directory.mkdir()
    released = Event()
    reaped = Event()

    class Child:
        def wait(self, timeout=None):
            if timeout is not None:
                assert timeout <= 1
                raise subprocess.TimeoutExpired("probe", timeout)
            released.wait()
            reaped.set()

    monkeypatch.setattr(worker.subprocess, "Popen", lambda *args, **kwargs: Child())
    pending = {"path": "attempt", "attempt_id": "a", "pre_check": {"snapshot_id": "s"}}
    try:
        result = worker.dispatch(tmp_path, pending, time.time() + 1, time.time() + 3)
        assert result == ("running", None)
    finally:
        released.set()
    assert reaped.wait(2)
