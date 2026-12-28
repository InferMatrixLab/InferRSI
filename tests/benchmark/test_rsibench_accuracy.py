"""Replay RSIBench accuracy decisions against the controller's dispatch-time rule."""

import importlib.util
import json
import math
import shutil
import sys
from types import SimpleNamespace

import pytest

from inferrsi.apps.workflows import rsibench_live
from inferrsi.benchmark.external import rsibench_infra as lite
from inferrsi.benchmark.external import rsibench_trial as evidence
from tests.benchmark.test_rsibench_live import (
    TASK,
    make_trial,
    plugin_files,
    record_accuracy,
    update,
    write,
)
from tests.benchmark.test_rsibench_replay import _output

LOWER = dict(center=0.73, tolerance=0.05, comparison="lower_bound")
TWO_SIDED = dict(center=0.5, tolerance=0.125, comparison="two_sided")


@pytest.fixture(params=[False, True], ids=["root", "optimize"])
def collected(tmp_path, request):
    return make_trial(tmp_path, TASK, request.param)


def _collect(collected, rule, accuracy, flag, **veto):
    """Build a consistent controller observation, including any upstream veto."""
    trial, step, receipt, _ = collected
    reward = flag if not veto else 0
    record_accuracy(step / "verifier", accuracy, accuracy_within_tolerance=flag,
                    reward=reward, sol_score=reward / 2, **veto)
    receipt["accuracy_rule"] = rule
    receipt["harbor_scores"].update(reward=reward, sol_score=reward / 2)
    receipt["files"] = evidence.fingerprints(trial)


def _inspect(collected):
    trial, _, receipt, calls = collected
    return evidence.inspect_trial(trial, receipt, calls)


def _assert_unverified(row, error):
    assert row["status"] == "graded"
    assert row["evidence_error"] == error
    assert row["formal"] is row["receipts_verified"] is row["trial_checks_passed"] is False
    assert row["optimization_attribution"] == "unverified"
    assert "call_location" not in row and "change_location" not in row


@pytest.mark.parametrize("rule,accuracy,passed", [
    (LOWER, 0.5, False),
    (LOWER, 0.9, True),
    (LOWER, 0.73 - 0.05, True),
    (LOWER, math.nextafter(0.73 - 0.05, 0), False),
    (TWO_SIDED, 0.375, True),
    (TWO_SIDED, math.nextafter(0.375, 0), False),
    (TWO_SIDED, 0.625, True),
    (TWO_SIDED, math.nextafter(0.625, 1), False),
    # abs(0.8 - 0.75) > 0.05 in the pinned verifier, even though 0.75 + 0.05 == 0.8.
    (dict(TWO_SIDED, center=0.75, tolerance=0.05), 0.8, False),
    (dict(TWO_SIDED, center=1, tolerance=0), 1, True),
    (dict(TWO_SIDED, center=1, tolerance=0), math.nextafter(1, 0), False),
    (dict(LOWER, center=0, tolerance=0), 0, True),
])
@pytest.mark.parametrize("invert", [False, True], ids=["consistent", "contradictory"])
def test_accuracy_flag_must_follow_frozen_rule(collected, rule, accuracy, passed, invert):
    flag = int(passed != invert)
    _collect(collected, rule, accuracy, flag)
    row = _inspect(collected)
    assert row["reason"] == ("scored" if flag else "accuracy_failed")
    assert row["reward"] == row["accuracy_within_tolerance"] == flag
    assert row["performance_score"] == 1 and row["sol_score"] == flag / 2
    assert row["formal"] is False and "accuracy_rule" not in row
    if invert:
        _assert_unverified(row, "accuracy_gate_mismatch")
    else:
        assert row["trial_checks_passed"] is row["receipts_verified"] is True
        assert row["optimization_attribution"] == "pending_review"


@pytest.mark.parametrize("veto,reason", [
    (dict(grm_succ_quality=0), "compliance_failed"),
    (dict(rollout_gate_passed=0), "rollout_failed"),
])
def test_other_veto_cannot_hide_a_false_accuracy_pass(collected, veto, reason):
    _collect(collected, LOWER, 0.9, 1, **veto)
    good = _inspect(collected)
    assert good["trial_checks_passed"] and good["reward"] == 0 and good["reason"] == reason

    _collect(collected, LOWER, 0.5, 1, **veto)
    bad = _inspect(collected)
    assert bad["reward"] == 0 and bad["reason"] == reason
    _assert_unverified(bad, "accuracy_gate_mismatch")


@pytest.mark.parametrize("rule", [
    None, [], {}, {"center": 0.5, "tolerance": 0.5},
    dict(LOWER, center=True), dict(LOWER, tolerance=False),
    dict(LOWER, center="0.73"), dict(LOWER, tolerance=None),
    dict(LOWER, center=math.nan), dict(LOWER, tolerance=math.inf),
    dict(LOWER, center=-0.1), dict(LOWER, center=1.1), dict(LOWER, tolerance=-0.01),
    dict(LOWER, comparison=None), dict(LOWER, comparison="SYNTHETIC_PRIVATE_MODE"),
])
def test_replay_never_repairs_a_malformed_rule(collected, rule):
    _collect(collected, rule, 0.9, 1)
    row = _inspect(collected)
    _assert_unverified(row, "invalid_accuracy_rule")
    assert row["reward"] == 1 and "SYNTHETIC_PRIVATE_MODE" not in json.dumps(row)


@pytest.mark.parametrize("accuracy", [
    True, False, "0.9", None, math.inf, -math.inf, math.nan, -0.01, 1.01, 10**400,
])
def test_matching_bad_observations_cannot_verify(collected, accuracy):
    _collect(collected, LOWER, accuracy, 1)
    _assert_unverified(_inspect(collected), "measurement_unverified")


@pytest.mark.parametrize("artifact", ["gate-result", "benchmark-summary", "reward"])
@pytest.mark.parametrize("change", ["missing", "boolean", "different"])
def test_each_accuracy_copy_must_be_present_numeric_and_consistent(collected, artifact, change):
    _collect(collected, LOWER, 1, 1)
    trial, step, receipt, _ = collected
    path = step / f"verifier/{artifact}.json"
    data = json.loads(path.read_bytes())
    target = data["gate"] if artifact == "benchmark-summary" else data
    key = "gate_accuracy" if artifact == "reward" else "accuracy"
    if change == "missing":
        del target[key]
    else:
        target[key] = True if change == "boolean" else 0.9
    write(path, data)
    receipt["files"] = evidence.fingerprints(trial)
    _assert_unverified(_inspect(collected), "measurement_unverified")


@pytest.mark.parametrize("step", [True, False])
def test_legacy_receipt_preserves_observation_without_backfill(tmp_path, step):
    output = _output(tmp_path / "run", step=step)
    work = output / "private"
    path = work / "receipt.json"
    current, = evidence.summarize([output])
    assert current["trial_checks_passed"]
    receipt = json.loads(path.read_bytes())
    rule = receipt.pop("accuracy_rule")
    write(path, receipt)
    # A later copy of configuration is not evidence of the rule used at dispatch.
    write(work / "job.json", {"accuracy_rule": rule})
    copy = shutil.copytree(output, tmp_path / "restored")
    old, = evidence.summarize([output, copy])
    _assert_unverified(old, "missing_accuracy_rule")
    for key in ("status", "reason", "reward", "performance_score", "accuracy_within_tolerance",
                "sol_score", "sol_score_valid", "sol_score_status", "job_id", "trial_id"):
        assert old[key] == current[key]
    assert json.loads(path.read_bytes()) == receipt

    update(path, accuracy_rule=rule)
    conflict, = evidence.summarize([copy, output])
    assert conflict["reason"] == "conflicting_receipts" and "reward" not in conflict


@pytest.mark.parametrize("outcome", ["exception", "ungraded", "mismatch", "cleanup"])
def test_legacy_rule_gap_does_not_mask_earlier_failures(collected, outcome):
    trial, step, receipt, _ = collected
    del receipt["accuracy_rule"]
    if outcome == "exception":
        update(trial / "result.json", exception_info={"type": "timeout"})
        assert _inspect(collected)["status"] == "runner_failed"
    elif outcome == "ungraded":
        update(step / "verifier/reward.json", grm_error="unavailable")
        assert _inspect(collected)["status"] == "ungraded"
    elif outcome == "mismatch":
        receipt["task_checksum"] = "different"
        _assert_unverified(_inspect(collected), "trial_mismatch")
    else:
        update(step / "verifier/runtime-lifecycle.json", serve_terminal_status=None)
        receipt["files"] = evidence.fingerprints(trial)
        _assert_unverified(_inspect(collected), "serve_cleanup_unverified")


@pytest.fixture
def worker(monkeypatch):
    """Load the production controller with only the optional Harbor imports substituted."""
    job = SimpleNamespace(
        n_attempts=1, n_concurrent_trials=1, retry=SimpleNamespace(max_retries=0),
        datasets=[], install_only=False, verifier=SimpleNamespace(disable=False),
        is_regrade=False, environment=SimpleNamespace(delete=True),
    )
    modules = {
        "harbor.agents.installed.codex": dict(Codex=object),
        "harbor.job": dict(Job=object),
        "harbor.models.job.config": dict(JobConfig=SimpleNamespace(model_validate=lambda _: job)),
        "harbor.models.task.task": dict(Task=lambda _: SimpleNamespace(checksum="checksum")),
        "harbor.publisher.packager": dict(
            Packager=SimpleNamespace(compute_content_hash=lambda _: ("digest", None))),
    }
    for name, attrs in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))
    spec = importlib.util.find_spec("inferrsi.apps.workflows.rsibench_harbor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "version", lambda _: "0.21.0")
    return module


@pytest.mark.parametrize("base,overlay,expected", [
    ({"gate": LOWER}, {}, LOWER),
    ({"gate": LOWER}, {"gate": dict(center=0.5, tolerance=0.125)}, TWO_SIDED),
    ({"gate": TWO_SIDED}, {"gate": dict(LOWER, data="SYNTHETIC_PRIVATE_GATE")}, LOWER),
    ({"gate": dict(center=1, tolerance=0)}, {}, dict(TWO_SIDED, center=1, tolerance=0)),
    ({}, {}, None),
    ({"gate": LOWER}, {"gate": {"center": 0.5}}, None),
    ({"gate": LOWER}, {"gate": dict(LOWER, comparison=None)}, None),
    ({"gate": LOWER}, {"gate": dict(LOWER, center=True)}, None),
    ({"gate": LOWER}, {"gate": ["SYNTHETIC_PRIVATE_GATE"]}, None),
])
def test_controller_records_effective_gate_without_changing_dispatch(
    worker, tmp_path, base, overlay, expected,
):
    task = tmp_path / "suite/.agents/workdir" / TASK
    plugin = tmp_path / "plugin"
    plugin_files(plugin)
    update(plugin / "runtime/manifest.json", runtime_version="test", content_sha256="content")
    request = dict(model="example", task=TASK, upstream_revision=lite.REVISION,
                   plugin_sha256=rsibench_live.plugin_digest(plugin))
    write(tmp_path / "config.json", dict(
        tasks=[{"path": str(task)}], agents=[dict(name="codex", model_name=request["model"])],
        verifier=dict(import_path="verify.inference.runtime_infer_verifier:RuntimeInferVerifier",
                      kwargs={"mode": "score"}),
        environment=dict(import_path="harbor_envs.modal:ModalEnvironment"),
    ))
    write(task / "tests/runtime.json", dict(
        baseline_policy="reuse_resources", evaluator_sha256="evaluator", sha256="runtime",
        engine_repo="/work/engine", source_launch_sha256="launch", sol_reference_sha256="sol",
        inputs=[dict(kind="data", manifest_sha256="data"),
                dict(kind="model", manifest_sha256="model", revision="revision")],
    ))
    baseline = dict(status="CALIBRATED", source="test", output_throughput=2)
    write(task / "tests/verifier-config.json", dict(base, performance_baseline=baseline))
    write(task / "tests/modal-scoring.json", overlay)
    _, source = worker.prepare(tmp_path, request)
    assert source["accuracy_rule"] == expected

    # Collection must use the pre-run snapshot even if the staged files disappear.
    (task / "tests/modal-scoring.json").unlink()
    (tmp_path / "inferrsi").mkdir()
    worker._receipt(tmp_path, tmp_path / "empty-trial", source)
    receipt = json.loads((tmp_path / "receipt.json").read_bytes())
    assert receipt["accuracy_rule"] == expected
    assert "SYNTHETIC_PRIVATE_GATE" not in json.dumps(receipt)


@pytest.mark.parametrize("step", [False, True])
def test_video_gate_replays_saved_accuracy_after_calibration(worker, tmp_path, step):
    trial, folder, receipt, calls = make_trial(tmp_path, "infer-wan2p2ti2v-5b", step)
    gate = dict(kind="video-reference", center=1.0, tolerance=0.0, data="original")
    calibrated = dict(gate, data="replacement", source="SYNTHETIC_PRIVATE_GATE")
    rule = worker._accuracy_rule({"gate": calibrated})
    assert rule == worker._accuracy_rule({"gate": gate}) == dict(
        center=1.0, tolerance=0.0, comparison="two_sided",
    )
    receipt["accuracy_rule"] = rule
    path = folder / "verifier"
    # The two values display identically but only one passes the exact video gate.
    for accuracy in (1.0, math.nextafter(1.0, 0.0)):
        record_accuracy(path, accuracy)
        receipt["files"] = evidence.fingerprints(trial)
        row = evidence.inspect_trial(trial, receipt, calls)
        if accuracy == 1.0:
            assert row["trial_checks_passed"]
        else:
            _assert_unverified(row, "accuracy_gate_mismatch")
