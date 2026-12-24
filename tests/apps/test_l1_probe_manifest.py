"""Managed startup, isolation and integrity of private L1 device inputs."""

import json
import os
import shlex
import sys
import time

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.manager import _l1_manifest
from inferrsi.harness.manager import _l1_worker as worker
from inferrsi.harness.records.atomic_json import durable_write_json
from tests.apps.test_managed_pre_check import _make_benchmark_task, _start_benchmark_cli
from tests.fixtures.l1_probe import finish_measurement
from tests.fixtures.service_reuse import call
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness.test_sequential_project import one_shot as one_shot


@pytest.fixture
def manifest(tmp_path):
    operator = tmp_path / "operator"
    operator.mkdir()
    asset = operator / "inputs.json"
    asset.write_text('{"model":"private-op-fixture"}')
    source = operator / "manifest.json"
    source.write_text(json.dumps({
        "schema_version": 1, "backend": "cuda", "device_model": "private-device-fixture",
        "probes": ["L1_A", "L1_B"],
        "assets": {"adapter": asset.name, "op_shape_corpus": asset.name,
                   "layer_slice_2l": asset.name},
        "thresholds": {"degradation_pct": 4.25},
    }))
    return source


def test_benchmark_cli_freezes_private_inputs_and_rejects_asset_drift(
    tmp_path, capsys, monkeypatch, manifest,
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--l1-probe-manifest", str(manifest),
    ])
    plan = json.loads((root / "plan.json").read_bytes())
    for path in (root / "plan.json", root / "state.json", root / "campaign.json"):
        record = json.dumps(json.loads(path.read_bytes()))
        assert "private-device-fixture" not in record and "private-op-fixture" not in record
        assert '"degradation_pct": 4.25' not in record and str(manifest.parent) not in record
    assert len(plan["candidate_static_check"]["l1_manifest_id"]) == 64
    assert "probe_thresholds" not in plan["candidate_static_check"]
    assert _l1_manifest.thresholds(root, plan)["degradation_pct"] == 4.25
    (manifest.parent / "inputs.json").write_text("changed source")
    frozen = _l1_manifest.load(root, plan)
    assert frozen["backend"] == "cuda" and frozen["device_model"] == "private-device-fixture"
    assert frozen["probes"] == ["L1_A", "L1_B"]
    adapter = frozen["assets"]["adapter"]
    assert json.loads(adapter.read_bytes()) == {"model": "private-op-fixture"}
    adapter.chmod(0o600)
    adapter.write_text("{}")
    with pytest.raises(ValueError, match="Frozen L1 probe asset"):
        _l1_manifest.load(root, plan)
    (root / ".private/l1-probes/manifest.json").unlink()
    with pytest.raises(ValueError, match="Frozen L1 probe manifest"):
        _l1_manifest.thresholds(root, plan)


def test_frozen_threshold_controls_the_managed_gate(tmp_path, capsys, monkeypatch, manifest):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--l1-probe-manifest", str(manifest),
        "--candidate-target-path", "kernels/op.py",
    ])
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n")

    def finish(root, pending, *deadlines):
        durable_write_json(root / pending["path"] / worker.ACCEPTED, {
            "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
            "accepted_at": time.time(),
        })
        finish_measurement(root, root / pending["path"], {
            "attempt_id": pending["attempt_id"], "snapshot_id": pending["pre_check"]["snapshot_id"],
            "status": worker.SUCCEEDED, "cleanup_verified": True, "finished_at": time.time(),
            "evidence": {"status": "completed", "device_executed": True,
                         "timing": {"max_single_shape_degradation_pct": 4.5, "repeatable": True}},
        })

    monkeypatch.setattr(worker, "dispatch", finish)
    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "change the operator"]) == 0
    result = json.loads(capsys.readouterr().out)["latest_observation"]
    assert result["pre_check"]["verdict"] == "FAIL"
    assert not (root / result["path"] / "runtime-accepted.json").exists()


def test_python_sequential_start_accepts_only_l1_and_private_files(
    one_shot, manifest,  # noqa: F811
):
    c = one_shot
    for level in (None, "l0"):
        with pytest.raises(ValueError, match="requires --candidate-pre-check=l1"):
            c.start(candidate_pre_check=level, l1_probe_manifest=manifest)
        assert not c.root.exists()
    source = c.root.parent / "source"
    (source / "manifest.json").write_bytes(manifest.read_bytes())
    (source / "inputs.json").write_text("{}")
    with pytest.raises(ValueError, match="outside the candidate"):
        c.start(candidate_pre_check="l1", l1_probe_manifest=source / "manifest.json")
    assert not c.root.exists()
    c.start(candidate_pre_check="l1", l1_probe_manifest=manifest)
    plan = json.loads((c.root / "plan.json").read_bytes())
    assert plan["schema_version"] == 4
    assert _l1_manifest.load(c.root, plan)["assets"]["adapter"].is_file()


def test_service_intake_publishes_the_same_manifest_binding(campaign, manifest):  # noqa: F811
    campaign["start"] += ["--candidate-pre-check", "l1", "--l1-probe-manifest", str(manifest)]
    call(campaign, "start")
    root = campaign["root"]
    plan = json.loads((root / "plan.json").read_bytes())
    header = json.loads((root / "campaign.json").read_bytes())
    assert plan["candidate_static_check"] == header["candidate_static_check"]
    assert _l1_manifest.load(root, plan)["thresholds"]["degradation_pct"] == 4.25
    receipt = json.loads((root / plan["intake_receipt"]).read_bytes())
    approved = json.loads((root / receipt["record"]).read_bytes())
    assert approved["campaign_launch"]["candidate_static_check"] == {
        key: value for key, value in plan["candidate_static_check"].items() if key != "baseline_id"
    }


@pytest.mark.parametrize(("field", "value"), [
    ("schema_version", True), ("backend", "cpu"), ("probes", ["unknown"]),
    ("probes", ["L1_B", "L1_B"]), ("assets", {"adapter": "../inputs.json"}),
    ("assets", {"bad/name": "inputs.json"}), ("thresholds", {"degradation_pct": False}),
    ("thresholds", {"shape_target_count": 5}), ("command", ["anything"]),
    ("thresholds", {"complexity_non_aligned_multiplier": 2}),
    ("scheduler_prefix", []), ("scheduler_prefix", "program"),
    ("scheduler_prefix", ["program", ""]),
])
def test_invalid_manifest_is_rejected_before_session_creation(
    one_shot, manifest, field, value,  # noqa: F811
):
    raw = json.loads(manifest.read_bytes())
    raw[field] = value
    manifest.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        one_shot.start(candidate_pre_check="l1", l1_probe_manifest=manifest)
    assert not one_shot.root.exists()


def test_no_manifest_retains_the_slice_one_gate(tmp_path):
    assert _l1_manifest.load(tmp_path, {"candidate_static_check": {}}) is None
    plan = {"candidate_static_check": {"probe_thresholds": {"degradation_pct": 5}}}
    assert _l1_manifest.thresholds(tmp_path, plan) == {"degradation_pct": 5}


@pytest.mark.skipif(os.name != "posix", reason="uses filesystem symlinks")
def test_linked_parent_is_supported_but_symbolic_bundle_entries_are_rejected(
    one_shot, tmp_path, manifest,  # noqa: F811
):
    parent = tmp_path / "operator-alias"
    parent.symlink_to(manifest.parent, target_is_directory=True)
    source = parent / manifest.name
    asset = manifest.parent / "inputs.json"
    linked = manifest.parent / "link"
    raw = json.loads(manifest.read_bytes())
    linked.symlink_to(manifest.parent, target_is_directory=True)
    manifest.write_text(json.dumps({**raw, "assets": {"adapter": "link/inputs.json"}}))
    with pytest.raises(ValueError, match="Symbolic"):
        one_shot.start(candidate_pre_check="l1", l1_probe_manifest=source)
    assert not one_shot.root.exists()
    linked.unlink()
    linked.symlink_to(asset)
    manifest.write_text(json.dumps({**raw, "assets": {"adapter": "link"}}))
    with pytest.raises(ValueError, match="Symbolic"):
        one_shot.start(candidate_pre_check="l1", l1_probe_manifest=source)
    assert not one_shot.root.exists()
    manifest.write_text(json.dumps(raw))
    one_shot.start(candidate_pre_check="l1", l1_probe_manifest=source)
    alias = tmp_path / "session-alias"
    alias.symlink_to(one_shot.root)
    plan = json.loads((alias / "plan.json").read_bytes())
    frozen = _l1_manifest.load(alias, plan)["assets"]["adapter"]
    assert _l1_manifest.asset_id(parent / asset.name) == _l1_manifest.asset_id(frozen)
    frozen.unlink()
    frozen.symlink_to(asset)
    with pytest.raises(ValueError, match="Frozen L1 probe asset"):
        _l1_manifest.load(alias, plan)


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX scheduler and interpreter fixtures")
@pytest.mark.parametrize("native", [False, True], ids=["default", "native-custom-scheduler"])
def test_benchmark_cli_uses_frozen_python_in_device_allocation(
    tmp_path, capsys, monkeypatch, manifest, native,
):
    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    scheduler = tmp_path / ("operator-scheduler" if native else "gpu")
    scheduler.write_text('#!/bin/sh\n[ "$1 $2 $3 $4" = "run --gpus 1 --" ] || exit 9\n'
                         'shift 4\nexec "$@"\n')
    scheduler.chmod(0o700)
    if native:
        raw = json.loads(manifest.read_bytes())
        raw.update(assets={"adapter": "inputs.json"},
                   scheduler_prefix=[str(scheduler), "run", "--gpus", "1", "--"])
        manifest.write_text(json.dumps(raw))
    interpreter = tmp_path / "frozen-python"
    marker = tmp_path / "python-invoked"
    interpreter.write_text(
        f'#!/bin/sh\nif [ "$1" = -B ]; then touch {shlex.quote(str(marker))}; exit 17; fi\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    interpreter.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "l1", "--l1-probe-manifest", str(manifest),
        "--candidate-target-path", "kernels/op.cpp" if native else "kernels/op.py",
        "--python", str(interpreter),
    ])
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n")

    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "change the operator"]) == 0
    result = json.loads(capsys.readouterr().out)["latest_observation"]
    receipt = json.loads((root / result["path"] / worker.FINISHED).read_bytes())
    assert marker.is_file()
    assert receipt["cleanup_verified"] is True
    assert receipt["evidence"]["reason"] == "device_scheduler_failed"
    assert result["pre_check"]["verdict"] == "INCONCLUSIVE"


def test_multistage_benchmark_gap_consumes_one_round_without_adoption(
    tmp_path, capsys, monkeypatch,
):
    from inferrsi.harness.evaluator.screening_replay import replay_screening_attempt_evidence
    from inferrsi.harness.manager import _static_round

    task = _make_benchmark_task(tmp_path, monkeypatch)
    root = tmp_path / "session"
    _start_benchmark_cli(task, root, capsys, [
        "--candidate-pre-check", "multistage", "--candidate-target-path", "kernels/op.py",
    ])
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n")
    scans = []
    scan = _static_round.scan_handoff

    def observe(*args, **kwargs):
        scans.append(1)
        return scan(*args, **kwargs)

    monkeypatch.setattr(_static_round, "scan_handoff", observe)
    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "change the operator"]) == 0
    state = json.loads((root / "state.json").read_bytes())
    record, = state["rounds"]
    assert scans == [1] and record["execution"]["status"] == "completed"
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert record["assessment"]["score"] is None and state["best"]["kind"] == "baseline"
    assert not (root / record["path"] / "pre_check_report.json").exists()
    assert replay_screening_attempt_evidence(root, record["path"])["status"] == "verified"
