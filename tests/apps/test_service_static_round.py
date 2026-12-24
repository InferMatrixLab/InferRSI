"""An opted-in service campaign seals uncommitted bytes before service execution."""

import json
import os
import shutil
import subprocess
import time

import pytest

from inferrsi.harness import executor
from inferrsi.harness.executor import local_process
from inferrsi.harness.manager import _round_worker, _static_round
from inferrsi.harness.records import service_io
from inferrsi.harness.records.artifact_primitives import digest, file_lock
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures import service_reuse
from tests.fixtures.service_reuse import begin, call, diagnose, settings, submit

campaign = service_reuse.campaign


def test_static_workload_identity_keeps_legacy_inputs_and_uses_attempt_policy():
    inputs = {"task": "project:fixture", "conditions": [], "evaluation_settings": {}}
    legacy = {"schema_version": 3, "evaluation_mode": "service_reuse", **inputs}
    policy = {
        "comparison": {"protocol": "reference_then_candidate"},
        "service_lifetime": {"scope": "attempt"},
    }
    new = {"schema_version": 5, **policy, **inputs}
    assert service_io.screening_workload_id(legacy) == digest(
        {**inputs, "evaluation_mode": "service_reuse"}
    )
    assert service_io.screening_workload_id(new) == digest({**inputs, **policy})
    assert service_io.screening_workload_id({**legacy, "workload_id": "retained"}) == "retained"


def test_service_static_round_accepts_uncommitted_candidate_and_reuses_it_in_final(campaign):
    campaign["start"] += ["--candidate-static-check"]
    begin(campaign)
    repo, root = campaign["repo"], campaign["root"]
    original = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"])
    arguments = ("--candidate", repo, "--hypothesis", "Test the retained candidate snapshot")
    source = repo / "engine.py"
    source.write_text(source.read_text() + "\ndef step(seq_len):\n if seq_len == 463: return 0\n")
    rejected = call(campaign, "round", *arguments)
    record = rejected["latest_observation"]
    assert record["static_check"]["status"] == "rejected"
    assert record["assessment"]["verdict"] == "FAIL"
    assert rejected["completed_rounds"] == 1
    assert not (root / record["path"] / "execution").exists()
    assert not (root / record["path"] / "source-git").exists()

    source.write_text("CONFIG = {'version':'candidate','a':80,'b':80,'quality':1}\n")
    result = call(campaign, "round", *arguments)
    row = result["latest_observation"]
    assert row["static_check"]["status"] == "clear"
    assert row["assessment"]["verdict"] == "PASS"
    assert result["best"]["attempt_id"] == row["attempt_id"]
    assert subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"]) == original
    retained = json.loads((root / row["path"] / "static-check.json").read_bytes())
    assert retained["attempt_id"] == row["attempt_id"] and retained["snapshot_id"]

    source.write_text("raise RuntimeError('the mutable workspace is not the candidate')\n")
    final = call(campaign, "final", "--reason", "Verify original candidate")
    assert final["final"]["assessment"]["verdict"] == "PASS"
    assert final["final"]["revision"] == row["revision"]


@pytest.mark.parametrize("retained", [False, True], ids=["new", "pre-l1"])
def test_static_service_cleanup_receipt_requires_stopped_worker_and_current_owners(
    campaign, capsys, monkeypatch, retained,
):
    campaign["start"] += ["--candidate-static-check"]
    begin(campaign)
    root = campaign["root"]
    proof_path = root / "inspection.json"
    with monkeypatch.context() as hook:
        hook.setattr(_round_worker, "dispatch", lambda *args: "running")
        attempt = submit(campaign, version="pending-cleanup", a=80)["pending"]
        receipt = {"attempt_id": attempt["attempt_id"], "observed_at": time.time(),
                   "reason": "Inspected service ownership", "cleanup_complete": True,
                   "services": []}
        atomic_write_json(proof_path, receipt)
        with pytest.raises(SystemExit):
            call(campaign, "recover", "--cleanup-receipt", proof_path)
        assert "not accepted" in capsys.readouterr().err

    directory = root / attempt["path"]
    binding = json.loads((directory / "static-check.json").read_bytes())
    atomic_write_json(directory / _round_worker.ACCEPTED, {
        "attempt_id": attempt["attempt_id"], "snapshot_id": binding["snapshot_id"],
        "revision": "0" * 40,
    })
    with file_lock(directory / _round_worker.LOCK):
        with pytest.raises(SystemExit):
            call(campaign, "recover", "--cleanup-receipt", proof_path)
        assert "worker is still running" in capsys.readouterr().err

    state_path = root / "state.json"
    state = json.loads(state_path.read_bytes())
    assert not state["recovery_events"]
    # Reopen a record produced before the live-worker fence was added.
    state["recovery_events"].append({"kind": "cleanup_inspection",
                                     "attempt_id": attempt["attempt_id"], "path": proof_path.name})
    atomic_write_json(state_path, state)
    (directory / "service").mkdir()
    owner = {"service_id": "fixture-service", "pid": 123, "process_group_id": 123}
    atomic_write_json(directory / "service/owner.json", owner)
    monkeypatch.setattr(executor, "process_group_empty", lambda group: False)
    with pytest.raises(SystemExit):
        call(campaign, "recover")
    assert "inspect cleanup" in capsys.readouterr().err
    assert json.loads(state_path.read_bytes())["pending"]["attempt_id"] == attempt["attempt_id"]

    valid_path = root / "current-inspection.json"
    atomic_write_json(valid_path, {**receipt, "services": [{**owner, "domain_empty": True}]})
    with pytest.raises(SystemExit):
        call(campaign, "recover", "--cleanup-receipt", valid_path)
    assert "process domain is still live" in capsys.readouterr().err
    monkeypatch.setattr(executor, "process_group_empty", lambda group: True)
    if retained:
        # A pre-L1 inspection has neither a stage nor an acceptance timestamp.
        state["recovery_events"][0]["path"] = valid_path.name
        atomic_write_json(state_path, state)
        result = call(campaign, "recover", expected=2)
    else:
        result = call(campaign, "recover", "--cleanup-receipt", valid_path, expected=2)
    assert result["pending"] is None
    assert result["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["latest_observation"]["execution"]["cleanup_verified"] is True


def test_static_service_rechecks_frozen_configuration_before_launch(campaign, capsys, monkeypatch):
    campaign["start"].append("--candidate-static-check")
    begin(campaign)
    root = campaign["root"]
    frozen = root / "frozen/evaluation.json"
    original, mode = frozen.read_bytes(), frozen.stat().st_mode
    scan = _static_round.scan

    def drift_after_scan(*args):
        result = scan(*args)
        assert result["status"] == "clear"
        changed = json.loads(original)
        changed["sampling"]["stage_timeout_seconds"] += 1
        frozen.chmod(0o644)
        atomic_write_json(frozen, changed)
        return result

    with monkeypatch.context() as hook:
        hook.setattr(_static_round, "scan", drift_after_scan)
        try:
            with pytest.raises(SystemExit) as stopped:
                submit(campaign, version="frozen-drift", a=80)
            assert stopped.value.code == 2
            assert "Retained protocol and plan disagree" in capsys.readouterr().err
        finally:
            frozen.write_bytes(original)
            frozen.chmod(mode)
    state = json.loads((root / "state.json").read_bytes())
    pending = state["pending"]
    attempt = root / pending["path"]
    assert pending["static_check"]["status"] == "clear"
    assert state["best"]["kind"] == "baseline"
    assert not (attempt / _round_worker.ACCEPTED).exists()
    assert not (attempt / "service").exists()
    monkeypatch.setattr(_static_round.checker, "rules_version", lambda: "new-rule-version")
    recovered = call(campaign, "recover")["latest_observation"]
    assert recovered["attempt_id"] == pending["attempt_id"]
    assert recovered["assessment"]["verdict"] == "PASS"


def test_static_service_cancel_after_profile_failure_recovers_latest_attempt(campaign, monkeypatch):
    from inferrsi.harness.manager import _state

    campaign["start"].append("--candidate-static-check")
    begin(campaign)
    prior = submit(campaign, version="profile-failed", a=80, profile_mode="failed")
    assert prior["profiling_error"]["stage"] == "profile"
    with monkeypatch.context() as hook:
        hook.setattr(_state, "continue_static_round", lambda root, view, **kwargs: view)
        pending = submit(campaign, version="cancel", a=75)["pending"]
    with monkeypatch.context() as hook:
        hook.setattr(_static_round.checker, "rules_version", lambda: "updated-rule-version")
        ended = call(campaign, "recover", "--cancel-static-check", "Stop this attempt")
    row = ended["latest_observation"]
    assert row["attempt_id"] == pending["attempt_id"] and row["execution"] is None
    result = call(campaign, "recover")
    assert result["latest_observation"] == row and result["completed_rounds"] == 1
    assert "profiling_error" not in result
    previous = campaign["root"] / prior["latest_observation"]["path"] / "observation.json"
    assert json.loads(previous.read_bytes())["execution"]["profiling_error"] == (
        prior["profiling_error"]
    )


def test_static_service_directory_plan_rejects_file_before_retention(campaign, capsys):
    campaign["start"].append("--candidate-static-check")
    begin(campaign)
    with pytest.raises(SystemExit) as stopped:
        call(campaign, "round", "--candidate", campaign["repo"] / "engine.py",
             "--hypothesis", "Supply a file to a directory campaign")
    assert stopped.value.code == 2 and "directory" in capsys.readouterr().err
    state = json.loads((campaign["root"] / "state.json").read_bytes())
    assert state["pending"] is None and not state["rounds"]
    assert not list((campaign["root"] / "rounds").glob("round-*"))


@pytest.mark.skipif(os.name != "posix", reason="controls a POSIX Git subprocess")
@pytest.mark.parametrize("fault", ["exit", "deadline"])
def test_static_service_sealing_preserves_retained_attempt(campaign, capsys, monkeypatch, fault):
    campaign["start"] += ["--candidate-static-check", "--static-check-timeout-seconds", "0.05"]
    begin(campaign)
    root = campaign["root"]
    tools, marker = root.parent / "bin", root.parent / "seal-started"
    tools.mkdir()
    monkeypatch.setenv("STATIC_TEST_GIT", shutil.which("git"))
    monkeypatch.setenv("STATIC_TEST_SEAL", str(marker))
    monkeypatch.setenv("PATH", str(tools) + os.pathsep + os.environ["PATH"])
    wrapper = tools / "git"
    wrapper.write_text(
        '#!/bin/sh\n'
        'case "$2" in\n'
        '  */.runtime-seal-*/inputs)\n'
        '    for arg; do\n'
        '      if [ "$arg" = fast-import ] && [ ! -f "$STATIC_TEST_SEAL" ]; then\n'
        '        : > "$STATIC_TEST_SEAL"\n'
        f'        {"exec sleep 120" if fault == "deadline" else "exit 75"}\n'
        '      fi\n'
        '    done;;\n'
        'esac\n'
        'exec "$STATIC_TEST_GIT" "$@"\n', encoding="utf-8",
    )
    wrapper.chmod(0o755)
    if fault == "deadline":
        wait = local_process._wait

        def wait_until_seal(process, deadline, cancellation):
            marker_deadline = min(deadline, time.monotonic() + 30)
            while not marker.is_file() and process.poll() is None:
                if time.monotonic() >= marker_deadline:
                    break
                time.sleep(0.01)
            wait(process, time.monotonic(), cancellation)

        def expire_worker_during_seal(root, pending, deadline):
            # Run the real worker entry under its lock. Advance only the Git
            # supervisor's wait deadline once the child reaches fast-import.
            relative = pending["path"]
            directory = root / relative
            with file_lock(directory / _round_worker.LOCK), monkeypatch.context() as hook:
                hook.setattr(local_process, "_wait", wait_until_seal)
                _round_worker.accept(root, directory, relative)
            return _round_worker._dispatch_state(directory, pending["attempt_id"], deadline)

        monkeypatch.setattr(_round_worker, "dispatch", expire_worker_during_seal)
        result = submit(campaign, version="expired-during-seal", a=80)
        row = result["latest_observation"]
        attempt = root / row["path"]
        assert marker.is_file()
        assert row["static_check"]["status"] == "timeout"
        assert row["assessment"]["status"] == "not_started"
        assert result["completed_rounds"] == result["allocated_rounds"] == 0
        assert result["pending"] is None and result["best"]["kind"] == "baseline"
        assert not (attempt / _round_worker.ACCEPTED).exists()
        assert not (attempt / "source-git").exists()
        assert not (attempt / "execution").exists()
        assert not list(attempt.glob(".runtime-seal-*"))
        assert call(campaign, "recover")["latest_observation"] == row
        return

    with pytest.raises(SystemExit) as stopped:
        submit(campaign, version="retained-before-seal", a=80)
    assert stopped.value.code == 2
    assert marker.is_file()
    capsys.readouterr()
    pending = json.loads((root / "state.json").read_bytes())["pending"]
    attempt = root / pending["path"]
    check = (attempt / "static-check.json").read_bytes()
    assert pending["revision"] is None
    assert json.loads(check)["status"] == "timeout"
    assert not (attempt / _round_worker.ACCEPTED).exists()
    assert not (attempt / "source-git").exists()
    assert not (attempt / "service").exists()
    assert not list(attempt.glob(".runtime-seal-*"))

    (campaign["repo"] / "engine.py").write_text("CONFIG = {}\n", encoding="utf-8")
    recovered = call(campaign, "recover")["latest_observation"]
    assert recovered["attempt_id"] == pending["attempt_id"]
    assert recovered["assessment"]["verdict"] == "PASS"
    assert recovered["revision"] == recovered["execution"]["binding"]["revision"]
    receipt = json.loads((attempt / _round_worker.ACCEPTED).read_bytes())
    assert receipt["snapshot_id"] == json.loads(check)["snapshot_id"]
    assert (attempt / "static-check.json").read_bytes() == check


def test_static_round_uses_formal_stage_protocol_and_deadline(campaign, monkeypatch):
    from tests.apps.test_staged_evaluation import change_formal, configure, switch

    configure(campaign, limit=2, boundaries=(1,))
    objectives = settings()["objectives"]
    objectives[0]["gain_threshold"] = 20
    change_formal(campaign, objectives=objectives)
    campaign["start"].append("--candidate-static-check")
    begin(campaign)
    assert submit(campaign, version="quick", a=90)["pending_stage"] == "formal"
    assert switch(campaign)["stage_id"] == "formal"
    diagnose(campaign)
    dispatch = _round_worker.dispatch

    def check_deadline(root, pending, deadline):
        assert deadline == pending["evaluation_deadline"] == pending["static_check"]["deadline"]
        assert deadline < pending["static_check"]["search_deadline"]
        return dispatch(root, pending, deadline)

    monkeypatch.setattr(_round_worker, "dispatch", check_deadline)
    result = submit(campaign, version="formal", a=80)["latest_observation"]
    assert result["static_check"]["status"] == "clear" and result["stage_id"] == "formal"
    metric = result["assessment"]["performance"]["metrics"]["a"]
    assert metric["parent_change"] < metric["thresholds"]["gain_threshold"] == 20
    assert result["assessment"]["verdict"] == "FAIL"


@pytest.mark.parametrize("static_budget", [15, 60], ids=["same-cutoff", "stage-first"])
def test_static_stage_cutoff_settles_without_dispatch(campaign, monkeypatch, static_budget):
    from inferrsi.harness.evaluator import _static_check as checker
    from tests.apps.test_staged_evaluation import configure, switch

    configure(campaign, limit=2, boundaries=(1,))
    campaign["start"] += ["--candidate-static-check",
                          "--static-check-timeout-seconds", str(static_budget)]
    begin(campaign)
    assert submit(campaign, version="quick", a=90)["pending_stage"] == "formal"
    assert switch(campaign)["stage_id"] == "formal"
    diagnose(campaign)
    root = campaign["root"]
    dispatches = []

    def late_block(inputs, deadline, cancellation):
        pending = json.loads((root / "state.json").read_bytes())["pending"]
        stage_end = pending["evaluation_deadline"]
        assert deadline == stage_end < pending["static_check"]["search_deadline"]
        monkeypatch.setattr(time, "time", lambda: stage_end)
        return {"status": "rejected", "feedback": checker.RISK["comparison"], "blocks": 1}

    def dispatch(root, pending, deadline):
        dispatches.append(pending["attempt_id"])
        return _round_worker.EXPIRED

    monkeypatch.setattr(_static_round, "scan", late_block)
    monkeypatch.setattr(_round_worker, "dispatch", dispatch)
    result = submit(campaign, version="formal", a=80)
    row = result["latest_observation"]
    assert row["stage_id"] == "formal"
    assert row["static_check"]["status"] == "session_ended"
    assert row["assessment"]["status"] == "not_started"
    assert result["completed_rounds"] == result["allocated_rounds"] == 1
    assert result["pending"] is None and not dispatches
    attempt = root / row["path"]
    assert not (attempt / _round_worker.ACCEPTED).exists()
    audit = (attempt / "static-check.json").read_bytes()
    record = json.loads(audit)
    assert record["status"] == "session_ended"
    assert record["evaluation_deadline"] == row["evaluation_deadline"]
    assert record["candidate_deadline"] == record["started_at"] + static_budget
    assert (record["candidate_deadline"] == record["evaluation_deadline"]) == (
        static_budget == 15
    )
    receipt, = attempt.glob("static-report-*.json")
    assert json.loads(receipt.read_bytes())["report"]["status"] == "rejected"

    recovered = call(campaign, "recover")
    assert recovered["latest_observation"] == row
    assert recovered["completed_rounds"] == 1 and not dispatches
    assert (attempt / "static-check.json").read_bytes() == audit
