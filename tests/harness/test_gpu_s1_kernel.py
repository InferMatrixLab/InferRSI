"""CPU-only kernel evidence, lineage and deployment calibration."""

from __future__ import annotations

import json

import pytest
from gpu_screening import account, prepare, replay

from inferrsi.harness.evaluator import _l1_timing
from inferrsi.harness.executor.serving import _gpu_s1 as screening
from inferrsi.harness.executor.serving.gpu_s1 import (
    CalibrationProfile,
    DeploymentSpec,
    OpDeltaOverlay,
    StepCostOracle,
    StepSpec,
    _sched_sandbox,
    hotspots,
)
from inferrsi.harness.executor.serving.gpu_s1.compiler_audit import compare_artifacts
from inferrsi.harness.executor.serving.gpu_s1.policy import validate_gpu_screening
from tests.fixtures.service_reuse import begin, call
from tests.harness import test_screening_stage_box_ready as box
from tests.harness.test_gpu_s1_screening import (
    _gpu_settings,
    _matrix_task,
    _read_private,
    _settled,
    requires_genz,
)
from tests.harness.test_gpu_s1_screening import (
    gpu_task as gpu_task,
)
from tests.harness.test_screening_replay import _make_service_campaign

_PARENT = "Used 20 registers, 0 bytes spill stores"
_CANDIDATE = "Used 24 registers, 8 bytes spill stores"
_DEPLOYMENT = DeploymentSpec("qwen3-8b", "RTX_4060_Laptop", quantization="w4a16")


@pytest.mark.parametrize("share,expected", [(0.2, 1.25), (0.75, 4), (1, None), (None, None)])
def test_compiler_bound_never_implies_a_point_estimate(share, expected):
    result = compare_artifacts(
        _PARENT, _CANDIDATE, family="gemm", hotspot_shares={"gemm": share, "other": 0.1}
    )
    pure = result["s1_only_prediction"]
    assert pure["reason"] == "increased_spills"
    assert pure["resource_delta"] == {"n_regs": 4, "spill_stores_bytes": 8}
    assert pure["hotspot_share"] == share
    assert pure["amdahl_speedup_bound"] == expected
    assert pure["advice"] == result["advice"] == "unknown"
    assert "relative_change" not in pure and "relative_change" not in result


def test_prepare_single_kernel_mapping_without_a_step_table():
    settings = _gpu_settings()
    kernel = dict(entry="linear.ptxas", hotspot_family="gemm")
    case = dict(reuse=1, kernel=kernel)
    settings["gpu_screening"] = policy = prepare.prepare(
        settings, case, kineto_summary={"gemm": 1, "norm": 3}
    )
    validate_gpu_screening(settings)
    assert not policy["table"] and policy["calibration"]["hotspot_shares"]["gemm"] == 0.25
    policy["kernel"]["hotspot_family"] = "unspecified"
    with pytest.raises(ValueError):
        validate_gpu_screening(settings)


@requires_genz
def test_oracle_overlay_uses_device_components_even_with_kineto():
    cal = CalibrationProfile(hotspot_shares={"gemm": 0.01}, beta_compute=2, beta_memory=3)
    oracle = StepCostOracle(_DEPLOYMENT, calibration=cal)
    step = StepSpec("decode", (512, 512))
    raw = oracle.backend.predict_raw_step(step)
    overlay = OpDeltaOverlay(
        op_runtime_multipliers={"gemm": 0.5}, hotspot_family="gemm", hotspot_share=0.9
    )
    before = oracle.predict_step(step)
    after = oracle.predict_step(step, overlay=overlay)
    assert before.compute_ms - after.compute_ms == pytest.approx(raw["op_compute_ms"]["gemm"])
    assert before.memory_ms - after.memory_ms == pytest.approx(1.5 * raw["op_memory_ms"]["gemm"])
    assert before.comm_ms == after.comm_ms


@requires_genz
def test_service_round_keeps_compiler_evidence_advisory(tmp_path, capsys):
    task = _make_service_campaign(tmp_path, capsys, "service", multistage=True)
    repo = task["repo"]
    path = repo / "kernels/linear.ptxas"
    path.parent.mkdir()
    task["start"].extend(["--include", "kernels"])
    path.write_text(_PARENT)
    box._git(repo, "add", "kernels")
    box._git(repo, "commit", "-qm", "Record initial compiler resources")
    config = _gpu_settings()
    config["sampling"]["s4_mode"] = "task"
    config["gpu_screening"] = dict(
        kernel=dict(entry="kernels/linear.ptxas", hotspot_family="gemm"),
        calibration=dict(hotspot_shares={"gemm": 0.25}),
    )
    task["config"].write_text(json.dumps(config))
    begin(task)
    path.write_text(_CANDIDATE)
    box._git(repo, "commit", "-qam", "Change register allocation")
    call(
        task, "round", "--candidate", repo, "--hypothesis", "Change register allocation"
    )
    root = task["root"]
    record = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    assert record["pre_check"]["verdict"] == "PASS"
    assert record["assessment"]["reason"] == "performance_gate_not_met"
    result = _read_private(root, record["attempt_id"], "s1")["s1"]
    assert result["advice"] == "unknown" and result["reason"] == "increased_spills"
    assert result["s1_only_prediction"]["amdahl_speedup_bound"] == pytest.approx(4 / 3)
    steps = [step["id"] for step in record["execution"]["steps"]]
    assert [step for step in steps if step.startswith("measure-")] == ["measure-001", "measure-002"]


@pytest.fixture
def kernel_task(tmp_path, gpu_task):
    plan, base, pending, settings = _matrix_task(gpu_task)
    plan["candidate_pre_check"] = "multistage"
    policy = settings["gpu_screening"]
    policy.update(
        kernel=dict(entry="sample.ptxas", hotspot_family="gemm"),
        calibration=dict(hotspot_shares={"gemm": 0.25}),
    )
    validate_gpu_screening(settings)
    for aid, text in (("base", _PARENT), ("r01", _CANDIDATE)):
        path = tmp_path / "attempts" / aid / "candidate"
        (path / "sample.ptxas").write_text(text)
        (path / "deployment.json").write_text('{"cuda_graph":true}')
    (tmp_path / ".private").mkdir(exist_ok=True)
    _route(tmp_path, "r01", {"sample.ptxas": ["R4_loader_infra"]})
    return plan, base, pending, policy


def _route(root, aid, files):
    handoff = dict(
        attempt_id=aid, baseline_id="initial", snapshot_id="snap-01", route={"file_buckets": files}
    )
    labels = sorted({b for path in files.values() for b in path})
    admission = dict(attempt_id=aid, snapshot_id="snap-01", l1_plan={"matched_buckets": labels})
    _l1_timing.evidence_path(root, aid, "l0").write_text(json.dumps({"handoff": handoff}))
    _l1_timing.evidence_path(root, aid, "admission").write_text(json.dumps(admission))


def _measured(row, **extra):
    binding = {"attempt_id": row["attempt_id"]}
    samples = {k: dict(ttft=50, tpot=7, e2e=360) for k in ("S", "M", "P", "X", "H1", "H2", "D")}
    receipt = dict(binding=binding, scenarios={"text": samples}, s4={"complete": True})
    return _settled(
        row,
        binding=binding,
        steps=[dict(id="measure-001", status="completed", result=receipt)],
        measurements={"values": {"rate": 1.2}},
        **extra,
    )


@requires_genz
def test_mismatched_admission_prevents_calibration(tmp_path, kernel_task, monkeypatch):
    plan, _, pending, _ = kernel_task
    pending["pre_check"]["snapshot_id"] = "another-snapshot"

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Mismatched source evidence reached calibration")

    monkeypatch.setattr(screening, "_fit_anchors", unexpected_fit)
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["status"] == "inconclusive" and result["reason"] == "handoff_mismatch"
    assert "relative_change" not in result


@requires_genz
@pytest.mark.parametrize("mode", ["normal", "hot_switch", "insufficient_budget"])
def test_kernel_promotion_excludes_bound_buckets_even_when_skipped(tmp_path, kernel_task, mode):
    plan, base, pending, policy = kernel_task
    if mode == "insufficient_budget":
        policy.update(preparation_seconds=150, reuse=10)
    screening.record_settlement(tmp_path, plan, _measured(base))
    assert screening.predict(tmp_path, plan, pending, hot=mode == "hot_switch") is None
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "kernel"
    if mode == "normal":
        assert result["s1_only_prediction"]["amdahl_speedup_bound"] == pytest.approx(4 / 3)
        assert result["advice"] == "unknown" and "relative_change" not in result
    else:
        assert result["reason"] == mode
    screening.record_settlement(tmp_path, plan, _measured(pending, selected=True))
    feedback = _read_private(tmp_path, "r01", "feedback")
    assert feedback["track"] == "kernel" and len(feedback["buckets"]) == 7
    state = json.loads(screening._adaptive_path(tmp_path, pending).read_bytes())
    assert state["lineage_head_id"] == "r01"
    assert [r["attempt_id"] for r in state["des_state"]["references"]] == ["base"]


@requires_genz
@pytest.mark.parametrize(
    "change", ["inherited", "rollback", "other_kernel", "other_only", "config"]
)
def test_kernel_attribution_uses_only_parent_relative_changes(tmp_path, kernel_task, change):
    plan, _, pending, policy = kernel_task
    pending["parent"] = dict(pending["parent"], kind="round")
    parent = tmp_path / pending["parent"]["path"]
    candidate = tmp_path / pending["path"] / "candidate"
    old = {
        "old.ptxas": ["R1_kernel"],
        "model.py": ["R3_model_graph"],
        "deployment.json": ["R3_model_graph"],
    }
    for directory in (parent, candidate):
        (directory / "old.ptxas").write_text(_PARENT)
    files = {**old, "sample.ptxas": ["R1_kernel"]}
    if change == "rollback":
        del files["model.py"]
    else:
        (candidate / "model.py").write_bytes((parent / "model.py").read_bytes())
    if change in ("other_kernel", "other_only"):
        (candidate / "old.ptxas").write_text(_CANDIDATE)
    if change == "other_only":
        (candidate / "sample.ptxas").write_text(_PARENT)
    if change == "config":
        old["sample.ptxas"] = ["R1_kernel"]
        (candidate / "sample.ptxas").write_text(_PARENT)
        (candidate / "deployment.json").write_text('{"cuda_graph":false}')
    _route(tmp_path, "base", old)
    _route(tmp_path, "r01", files)
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    if change == "config":
        assert result["track"] == "config" and result["mode"] == "0"
        screening.record_settlement(tmp_path, plan, _measured(pending, selected=True))
        state = json.loads(screening._adaptive_path(tmp_path, pending).read_bytes())
        (reference,) = state["des_state"]["references"]
        assert reference["deployment"] == result["deployment"]
        return
    if change == "other_only":
        assert result["artifact"] == "old.ptxas" and not result["mixed_kernel_changes"]
        assert result["s1_only_prediction"]["hotspot_share"] is None
        return
    assert result["artifact"] == "sample.ptxas" and result["resource_delta"]["n_regs"] == 4
    assert result["mixed_kernel_changes"] == (change != "inherited")
    if change == "inherited":
        del policy["kernel"]
        other = dict(pending, attempt_id="auto")
        _route(tmp_path, "auto", files)
        screening.predict(tmp_path, plan, other)
        assert _read_private(tmp_path, "auto", "s1")["s1"]["artifact"] == "sample.ptxas"
    else:
        assert result["s1_only_prediction"]["amdahl_speedup_bound"] is None


@requires_genz
def test_changed_kernel_source_can_retain_identical_compiler_statistics(tmp_path, kernel_task):
    plan, _, pending, _ = kernel_task
    parent = tmp_path / pending["parent"]["path"]
    candidate = tmp_path / pending["path"] / "candidate"
    (candidate / "sample.ptxas").write_text(_PARENT)
    (parent / "kernel.cu").write_text("// version one")
    (candidate / "kernel.cu").write_text("// version two")
    _route(tmp_path, "r01", {"kernel.cu": ["R1_kernel"]})
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["artifact"] == "sample.ptxas" and result["resource_delta"] == {}
    assert result["advice"] == "unknown"


@requires_genz
@pytest.mark.parametrize("extra", [None, "R2_scheduler", "R3_model_graph"])
def test_python_kernel_uses_the_l0_classification(tmp_path, kernel_task, extra):
    plan, _, pending, _ = kernel_task
    name = "triton_linear.py"
    for aid in ("base", "r01"):
        (tmp_path / "attempts" / aid / "candidate" / name).write_text(f"variant = '{aid}'")
    labels = ["R1_kernel", extra] if extra else ["R1_kernel"]
    _route(tmp_path, "r01", {name: labels, "sample.ptxas": ["R1_kernel"]})
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["mixed_kernel_changes"] == bool(extra)
    expected = None if extra else pytest.approx(4 / 3)
    assert result["s1_only_prediction"]["amdahl_speedup_bound"] == expected


@requires_genz
@pytest.mark.parametrize("mode", ["1B", "2"])
def test_kernel_policy_preserves_the_promoted_scheduler(tmp_path, kernel_task, monkeypatch, mode):
    plan, _, pending, policy = kernel_task
    pending["parent"]["kind"] = "candidate"
    scheduler = _sched_sandbox.SCHEDULER
    if mode == "1B":
        scheduler = "policy.py"
        policy["window"] = {"entry": scheduler}
    else:
        monkeypatch.setattr(_sched_sandbox, "dependencies", lambda *a, **kw: tmp_path)
    for aid in ("base", "r01"):
        path = tmp_path / "attempts" / aid / "candidate" / scheduler
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def decide_step(state): return (4096, 512)")
    candidate = tmp_path / pending["path"] / "candidate"
    (candidate / "sample.ptxas").write_text(_PARENT)
    (candidate / "deployment.json").write_text('{"cuda_graph":false}')
    _route(tmp_path, "base", {scheduler: ["R2_scheduler"]})
    _route(tmp_path, "r01", {"deployment.json": ["R4_loader_infra"]})

    def estimate(*args, drivers, **kwargs):
        return {"mode": drivers.mode if drivers else "0", "reason": "test"}

    monkeypatch.setattr(screening.des_screening, "estimate", estimate)
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert "R2_scheduler" in result["buckets"]
    assert result["mode"] == mode


@requires_genz
def test_kernel_without_route_also_checks_explicit_graph_edits(tmp_path, kernel_task):
    plan, _, pending, policy = kernel_task
    policy["graph"] = {"entry": "model.py"}
    screening.begin(tmp_path, plan, pending, [])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["mixed_kernel_changes"]
    assert result["s1_only_prediction"]["hotspot_share"] is None


@requires_genz
def test_current_ptxas_remains_visible_without_a_parent_route(tmp_path, kernel_task):
    plan, _, pending, policy = kernel_task
    del policy["kernel"]
    pending["parent"]["kind"] = "candidate"
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["artifact"] == "sample.ptxas"
    assert result["s1_only_prediction"]["hotspot_share"] is None


@requires_genz
def test_missing_parent_ptxas_does_not_predict_a_deployment_change(tmp_path, kernel_task):
    plan, _, pending, _ = kernel_task
    (tmp_path / pending["parent"]["path"] / "sample.ptxas").unlink()
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "kernel" and result["reason"] == "missing_kernel_artifacts"
    assert result["advice"] == "unknown"


@requires_genz
@pytest.mark.parametrize("matrix", [True, False])
def test_promotion_without_profile_cannot_reuse_baseline_mapping(tmp_path, kernel_task, matrix):
    plan, base, pending, _ = kernel_task
    if not matrix:
        del plan["evaluation_settings"]["sampling"]
    screening.record_settlement(tmp_path, plan, _measured(base))
    screening.predict(tmp_path, plan, pending)
    screening.record_settlement(tmp_path, plan, _measured(pending, selected=True))
    parent = dict(pending, path="attempts/r01/candidate")
    sibling = dict(pending, attempt_id="r02", parent=parent, path="attempts/base")
    _route(tmp_path, "r02", {})
    screening.predict(tmp_path, plan, sibling)
    result = _read_private(tmp_path, "r02", "s1")["s1"]
    assert result["s1_only_prediction"]["hotspot_share"] is None


@requires_genz
@pytest.mark.parametrize("changed", [False, True])
def test_independent_kernel_comparison_uses_both_graph_trees(
    tmp_path, kernel_task, monkeypatch, changed
):
    plan, base, _, policy = kernel_task
    policy["graph"] = {"entries": ["model.py", "layer.py"]}
    source, candidate = tmp_path / "reference", tmp_path / "held-out"
    for root, text in ((source, _PARENT), (candidate, _CANDIDATE)):
        tree = root / "baseline/candidate"
        tree.mkdir(parents=True)
        (root / "plan.json").write_text(json.dumps(plan))
        (tree / "deployment.json").write_text('{"cuda_graph":true}')
        (tree / "sample.ptxas").write_text(text)
        (tree / "model.py").write_text("import layer")
        (tree / "layer.py").write_text(f"flag = {changed and root == candidate}")

    def baseline(session, plan):
        return _settled(dict(base, path="baseline")), {"rate": 1}, []

    monkeypatch.setattr(replay, "_baseline", baseline)
    result = replay.compare(source, candidate, tmp_path / "scratch")
    expected = None if changed else pytest.approx(4 / 3)
    assert result["s1_only_prediction"]["amdahl_speedup_bound"] == expected


@pytest.fixture
def kineto_receipt(tmp_path):
    from inferrsi.harness.profiler import decode_profile
    from inferrsi.harness.records.profile_evidence import retain_profile
    from tests.harness.test_profile_evidence import _receipt

    events = [
        dict(
            ph="X",
            cat="kernel",
            pid=1,
            tid=2,
            ts=i * 10,
            dur=duration,
            name=name,
            args={"device": 0, "stream": 2},
        )
        for i, (name, duration) in enumerate((("gemm", 4), ("rms_norm", 6)))
    ]
    raw = json.dumps({"traceEvents": events}).encode()
    path = tmp_path / "capture"
    path.write_bytes(raw)
    receipt = _receipt(raw, decoder="kineto-summary-v1")
    retain_profile(tmp_path, path, receipt, decode=decode_profile)
    return receipt


@pytest.mark.parametrize("damage", ["malformed", "missing", "wrong_type"])
def test_corrupt_hotspot_cache_is_rebuilt_from_the_bound_capture(tmp_path, kineto_receipt, damage):
    binding = {
        k: getattr(kineto_receipt, k)
        for k in ("capture_id", "attempt_id", "revision", "service_id")
    }
    cache = tmp_path / "hotspots.json"
    cached = {"binding": binding}
    if damage == "wrong_type":
        cached["shares"] = "invalid"
    cache.write_text("{" if damage == "malformed" else json.dumps(cached))
    shares = hotspots.profile_shares(tmp_path, binding, cache=cache)
    assert shares["gemm"] == 0.4
    assert json.loads(cache.read_bytes()) == {"binding": binding, "shares": shares}


@requires_genz
def test_kernel_replay_resolves_the_bound_parent_profile_outside_settlement(
    tmp_path, kernel_task, monkeypatch, kineto_receipt
):
    plan, base, pending, _ = kernel_task
    receipt = kineto_receipt
    base["attempt_id"] = pending["parent"]["attempt_id"] = receipt.attempt_id
    binding = dict(service_id=receipt.service_id, revision=receipt.revision)
    profile = dict(
        profile_evidence={"capture_id": receipt.capture_id},
        binding=binding,
        conditions=base["conditions"],
    )
    baseline = _settled(
        base, binding=binding, profile=profile, measurements={"values": {"rate": 1}}
    )
    with monkeypatch.context() as check:
        check.setattr(
            hotspots, "decode_kineto_hotspots", lambda *a: pytest.fail("decoded under lock")
        )
        screening.record_settlement(tmp_path, plan, baseline)
    screening.predict(tmp_path, plan, pending)
    (online,) = account.report(tmp_path, settings=plan["evaluation_settings"])["attempts"]
    assert online["s1_only_prediction"]["hotspot_share"] == 0.4
    assert online["s1_only_prediction"]["amdahl_speedup_bound"] == pytest.approx(5 / 3)
    assert online["snapshot_id"] == "snap-01"
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "state.json").write_text(json.dumps({"attempts": [baseline, _measured(pending)]}))
    screening._path(tmp_path, pending, "s1").write_text("stale prediction")
    (offline,) = replay.replay(tmp_path, tmp_path / "replay")["attempts"]
    assert offline["s1_only_prediction"] == online["s1_only_prediction"]
    assert offline["snapshot_id"] == online["snapshot_id"]
    assert screening._path(tmp_path, pending, "s1").read_text() == "stale prediction"
