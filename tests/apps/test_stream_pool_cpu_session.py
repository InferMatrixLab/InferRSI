"""Exercise a real CPU service with no hardware, engine or model claim."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from stream_pool_cpu import settle

from inferrsi.harness.manager import SessionStatus
from tests.fixtures.target_review import functional_cpu_calibration


@pytest.fixture(autouse=True)
def _local_service(monkeypatch):
    source = Path(__file__).resolve().parents[2] / "src"
    monkeypatch.setenv("PYTHONPATH", str(source), prepend=os.pathsep)
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(key, "127.0.0.1,localhost")


@pytest.mark.parametrize("case", ["normal", "lost-reply", "rejected"])
def test_public_cpu_round_and_cli_evidence(tmp_path, case):
    existing = tuple(tmp_path / name for name in ("replay", "candidates", "work", "session"))
    for path in existing:
        path.mkdir()
    root = tmp_path / "case"
    report = settle.execute(root, case=case, other_roots=existing,
                            calibrate=functional_cpu_calibration)
    result = report["result"]
    evidence = root / "evidence"

    def load(name):
        return json.loads((evidence / (name + ".json")).read_bytes())

    review = load("StartProjectSession-1")["target_review"]["objectives"]["compute"]
    assert review["baseline_samples"] == [100, 100] and review["target"] == 50
    job = json.loads((root / "pool/control/operation.json").read_bytes())["job"]
    assert job["baseline_revision"] != job["revision"]
    assert job["manifest_id"] == settle.sha256(settle.HERE / "profile.json")
    assert all(not list(path.iterdir()) for path in existing)
    assert result["reply_lost"] is (case == "lost-reply")
    assert report["replay_identical"] and report["calls"]["EvaluateSessionRound"] == 1
    assert report["calls"]["WaitSession"] == report["calls"]["collect"] == 1
    assert result["status"] == "settled" and result["slot"] == "released"
    assert result["charge_pending"] is False and result["cleanup_verified"] is True
    assert 0 < result["known_seconds"] and result["remaining_seconds"] < result["reserved_seconds"]
    assert result["promotion_allowed"] is False
    assert {gap["field"] for gap in result["pool_gaps"]} == {"S0", "S2", "same_window_canary"}
    wait = load("WaitSession-1")
    binding = wait["observation"]["execution"]["binding"]
    submitted = load("EvaluateSessionRound-1")["latest_observation"]
    assert binding == submitted["execution"]["binding"]
    assert load("SessionStatus-1")["rounds"] == []
    assert load("SessionStatus-2")["rounds"] == load("SessionStatus-3")["rounds"]
    assert load("SessionStatus-3")["rounds"][0]["attempt_id"] == result["attempt_id"]
    request, = load("bound.request")["requests"]
    assert request["attempt_id"] == result["charge_attempt"] == binding["attempt_id"]
    assert request["revision"] == binding["revision"] == job["revision"]
    assert request["run_id"] == binding["run_id"] == result["run_id"]
    assert load("bound.process")["exit_code"] == 0
    snapshot, = load("bound.stdout")["sessions"]
    assert snapshot["status"] == "observed"
    assert len(snapshot["records"]) == 1
    if case == "rejected":
        assert result["verdict"] == "FAIL" and result["native_selected"] is False
        assert result["service"] == "not_performed"
        assert snapshot["records"][0]["cleanup"]["service"] == "not_performed"
        return
    assert result["verdict"] == "PASS" and result["native_selected"] is True
    assert result["service"] == "stopped" and result["attempt_id"] == snapshot["best"]["attempt_id"]
    missing, = load("missing.request")["requests"]
    assert missing == {**request, "attempt_id": "never-submitted"}
    assert load("missing.process")["exit_code"] == 2
    assert load("missing.stdout")["sessions"][0]["status"] == "pending"
    assert "Unknown attempt_id" in report["negative_control"]["wait"]


def test_noisy_cpu_calibration_blocks_before_baseline(tmp_path):
    """A 60% range around the median cannot support the example's 50% gain target."""
    def noisy_calibration(work, protocol):
        target = functional_cpu_calibration(work, protocol)
        path = target.parent / json.loads(target.read_bytes())["calibration"]
        receipt = json.loads(path.read_bytes())
        receipt["objectives"]["compute"]["baseline_samples"] = [70, 100, 130]
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return target

    root = tmp_path / "noisy"
    with pytest.raises(ValueError, match="indistinguishable_from_baseline"):
        settle.execute(root, calibrate=noisy_calibration)
    assert not (root / "evidence/BaselineSession-1.json").exists()


@pytest.mark.parametrize("fault", ["status_timeout", "truncated_cli"])
def test_explicit_reconciliation_of_real_cpu_submission(tmp_path, monkeypatch, fault):
    """Lose one public response before or after charging the same native attempt."""
    original = settle.run_session
    run_process = subprocess.run
    queries = 0

    def interrupt(request, **kwargs):
        nonlocal queries
        if isinstance(request, SessionStatus):
            queries += 1
            if queries == 2:
                raise TimeoutError
        return original(request, **kwargs)

    def truncate(args, *rest, **kwargs):
        response = run_process(args, *rest, **kwargs)
        if (isinstance(args, list) and args[1:5] == ["-m", "inferrsi", "stream-pool", "collect"]
                and Path(args[-1]).name == "bound.request.json"):
            assert response.returncode == 0 and json.loads(response.stdout)["version"] == 1
            response.stdout = response.stdout[:1]
        return response

    if fault == "status_timeout":
        monkeypatch.setattr(settle, "run_session", interrupt)
    else:
        monkeypatch.setattr(subprocess, "run", truncate)
    root = tmp_path / fault
    with pytest.raises(RuntimeError, match="Unexpected settlement"):
        settle.execute(root, calibrate=functional_cpu_calibration)
    report = json.loads((root / "report.json").read_bytes())
    pending = report["result"]
    evidence = root / "evidence"
    submitted = json.loads((evidence / "EvaluateSessionRound-1.json").read_bytes())
    row = submitted["latest_observation"]
    assert report["calls"]["EvaluateSessionRound"] == 1 and report["replay_identical"]
    assert pending["reconcilable"] and pending["slot"] == "isolated"
    assert pending["known_seconds"] == row["elapsed_seconds"] > 0
    if fault == "status_timeout":
        assert pending["charge_pending"]
        assert "collect" not in report["calls"] and "WaitSession" not in report["calls"]
    else:
        assert pending["reason"] == "unreadable_collection" and not pending["charge_pending"]
        assert pending["charge_attempt"] == row["attempt_id"]
        assert report["calls"]["collect"] == report["calls"]["WaitSession"] == 1
    calls = []

    def run(request):
        calls.append(type(request).__name__)
        return original(request, ranking_policy_for=settle.managed_ranking_policy,
                        assess_packaged=None)

    def collect(request):
        calls.append("collect")
        return settle._collect(evidence, "reconciled", request)

    def reconcile():
        return settle.run_one(
            root / "pool", root / "cpu/session", root / "cpu/project",
            json.loads((evidence / "input.json").read_bytes()),
            other_roots=(root / "host-input",), run=run, collect=collect, reconcile_only=True,
        )

    result = reconcile()
    assert result == reconcile() and result["status"] == "settled"
    assert result["charge_attempt"] == row["attempt_id"] == pending["attempt_id"]
    assert result["known_seconds"] == pending["known_seconds"] and not result["charge_pending"]
    assert result["cleanup_verified"] and result["slot"] == "released"
    assert calls == ["SessionStatus", "WaitSession", "SessionStatus", "collect"]
    if fault == "truncated_cli":
        assert (evidence / "bound.stdout.json").read_bytes() == b"{"
        assert (evidence / "bound.request.json").read_bytes() == (
            evidence / "reconciled.request.json"
        ).read_bytes()
        assert json.loads((evidence / "reconciled.process.json").read_bytes())["exit_code"] == 0


def test_interrupt_after_service_start_never_resubmits(tmp_path, monkeypatch):
    """Interrupt before the second quality client, after candidate measurement."""
    original = subprocess.Popen.__init__
    seen = []

    def interrupt(process, args, *rest, **options):
        if isinstance(args, (list, tuple)) and len(args) > 2 and args[2] == "quality":
            seen.append(args[2])
            if len(seen) == 2:
                raise KeyboardInterrupt
        original(process, args, *rest, **options)

    monkeypatch.setattr(subprocess.Popen, "__init__", interrupt)
    root = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="Unexpected settlement"):
        settle.execute(root, calibrate=functional_cpu_calibration)
    report = json.loads((root / "report.json").read_bytes())
    assert len(seen) == 2 and report["replay_identical"]
    assert report["calls"]["EvaluateSessionRound"] == 1
    assert "collect" not in report["calls"]
    assert report["result"]["slot"] == "isolated"
    assert report["result"]["verdict"] == "INCONCLUSIVE"
    assert report["result"]["charge_pending"] is True
    assert report["result"]["native_state"] == "blocked"
    assert report["result"]["native_exit_code"] == 2
    assert report["result"]["native_cleanup_verified"] is True
    assert report["result"]["known_seconds"] > 0


@pytest.mark.parametrize("kind", ["nested", "alias", "legacy", "absent", "parent"])
def test_excluded_destination_is_rejected_before_any_directory_creation(tmp_path, kind):
    protected = tmp_path / "protected"
    protected.mkdir()
    excluded = (protected,)
    root = protected / "new" / "case"
    if kind == "alias":
        alias = tmp_path / "alias"
        try:
            alias.symlink_to(protected, target_is_directory=True)
        except OSError as error:
            pytest.skip(f"Symbolic links unavailable: {error}")
        root = alias / "new" / "case"
    elif kind == "legacy":
        (protected / "control").mkdir()
        (protected / "control/replay.json").write_bytes(b"{}")
        excluded = ()
    elif kind == "absent":
        excluded = (root.parent,)
    elif kind == "parent":
        root = protected / "new" / ".." / "case"
    before = set(tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        settle.execute(root, other_roots=excluded)
    assert set(tmp_path.rglob("*")) == before
