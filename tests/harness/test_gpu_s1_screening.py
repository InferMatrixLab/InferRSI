"""Integration tests for adaptive GPU S1 screening inside the InferRSI harness."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from gpu_screening import account, prepare

from inferrsi.harness.executor import artifact_sandbox
from inferrsi.harness.executor.serving import _gpu_s1 as screening
from inferrsi.harness.executor.serving import _plan
from inferrsi.harness.executor.serving.gpu_s1 import (
    AdaptiveS1Engine,
    genz_adapter,
    get_hardware_spec,
)
from inferrsi.harness.executor.serving.gpu_s1 import _sched_sandbox as sandbox
from inferrsi.harness.executor.serving.gpu_s1 import worker as gpu_worker
from inferrsi.harness.executor.serving.gpu_s1.policy import validate_gpu_screening
from tests.fixtures.service_reuse import begin, call, diagnose, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.harness import test_screening_stage_box_ready as box
from tests.harness.test_screening_replay import _make_service_campaign

requires_genz = pytest.mark.skipif(
    not screening.backend_available(), reason="requires inferrsi[gpu-s1]"
)


@pytest.fixture
def gpu_task(tmp_path):
    conditions = {
        "runtime": "vllm_cuda",
        "model": "qwen3-8b",
        "precision": "bf16",
        "effective_config": {
            "gpu_sku": "RTX_4060_Laptop",
            "hardware_profile": {
                "model": "qwen3-8b",
                "devices": 1,
                "parallelism": {"tp": 1, "pp": 1, "dp": 1, "expert_parallel": False},
            },
            "quantization": "w4a16",
            "kv_cache_dtype": "auto",
            "cuda_graph": True,
            "block_size": 16,
            "gpu_memory_utilization": 0.90,
        },
    }
    settings = {
        "protocol_id": "vllm-gpu-serving-v1",
        "conditions": conditions,
        "ranking": ["tpot_ms"],
        "objectives": [
            {"id": "ttft_ms", "direction": "minimize", "unit": "ms"},
            {"id": "tpot_ms", "direction": "minimize", "unit": "ms"},
            {"id": "throughput", "direction": "maximize", "unit": "tok/s"},
        ],
    }
    case = {
        "model": "qwen3-8b",
        "sku": "RTX_4060_Laptop",
        "tp": 1,
        "steps": [
            {"phase": "prefill", "lengths": [512]},
            {"phase": "decode", "lengths": [512, 512]},
            {"phase": "decode", "lengths": [512, 512, 512, 512]},
        ],
        "history": {"cold": [100.0]},
        "reuse": 10,
        "noise": 0.03,
        "calibrate_on_baseline": True,
        "graph": {"entry": "model.py"},
    }
    policy = settings["gpu_screening"] = prepare.prepare(settings, case)
    validate_gpu_screening(settings)

    base_dir = tmp_path / "attempts/base/candidate"
    base_dir.mkdir(parents=True)
    parent_src = (
        "def forward(x, r, w):\n"
        "    h = x + r\n"
        "    y = rms_norm(h, w)\n"
        "    z = y.clone()\n"
        "    return z\n"
    )
    (base_dir / "model.py").write_text(parent_src, encoding="utf-8")

    cand_dir = tmp_path / "attempts/r01/candidate"
    cand_dir.mkdir(parents=True)
    cand_src = "def forward(x, r, w):\n    y = fused_add_rms_norm(x, r, w)\n    return y\n"
    (cand_dir / "model.py").write_text(cand_src, encoding="utf-8")

    baseline_attempt = {
        "kind": "baseline",
        "attempt_id": "base",
        "path": "attempts/base",
        "stage_id": "s0",
        "protocol_id": settings["protocol_id"],
        "conditions": conditions,
        "measurements": {"values": {"ttft_ms": 18.0, "tpot_ms": 9.5, "throughput": 105.0}},
    }
    pending = {
        "kind": "round",
        "attempt_id": "r01",
        "path": "attempts/r01",
        "stage_id": "s0",
        "protocol_id": settings["protocol_id"],
        "parent": dict(baseline_attempt, path="attempts/base/candidate"),
        "pre_check": {"snapshot_id": "snap-01"},
        "conditions": conditions,
        "evaluation_deadline": time.time() + 60.0,
    }
    plan = {"candidate_name": "candidate", "evaluation_settings": settings}
    return plan, baseline_attempt, pending, policy, case


def _read_private(root: Path, attempt_id: str, name: str) -> dict:
    return json.loads((root / f".private/gpu_s1/{attempt_id}/{name}.json").read_bytes())


@requires_genz
def test_prepare_and_validate_generic_gpu_screening(gpu_task, monkeypatch):
    plan, _, _, policy, case = gpu_task
    settings = plan["evaluation_settings"]
    assert policy["table"] and len(policy["table"]) == 3
    assert policy["calibrate_on_baseline"] is True
    assert policy["calibration"]["status"] == "uncalibrated_roofline"

    monkeypatch.setattr(prepare, "predict", lambda *_: pytest.fail("should reuse cache"))
    reused = prepare.prepare(settings, case, cached=policy)
    assert reused["table"] == policy["table"]

    bad_case = dict(case, sku="Ascend910_9362")
    with pytest.raises(ValueError, match="non-Ascend GPU"):
        prepare.prepare(settings, bad_case)

    bad_settings = json.loads(json.dumps(settings))
    bad_settings["gpu_screening"]["adaptive"] = {"aci_alpha": 0.9}
    with pytest.raises(ValueError, match="Out-of-range"):
        validate_gpu_screening(bad_settings)


@requires_genz
def test_custom_sku_alias_survives_preparation_prediction_and_settlement(gpu_task, tmp_path):
    plan, base, pending, _, case = gpu_task
    settings = plan["evaluation_settings"]
    config = settings["conditions"]["effective_config"]
    config["gpu_sku"] = "New Card"
    path = tmp_path / "card.json"
    path.write_text(json.dumps(dict(get_hardware_spec(case["sku"]).to_dict(), sku="NEW_CARD")))
    policy = settings["gpu_screening"] = prepare.prepare(
        settings, dict(case, sku="new-card"), custom_hw_path=path
    )
    assert policy["table"]
    validate_gpu_screening(settings)
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["status"] == "completed" and result["calibration_status"] == "baseline_anchored"
    config["gpu_sku"] = "Other"
    assert screening.resolve_policy(settings) is None


def _settled(pending, *, selected=False, measurements=None, **extra):
    execution = {
        "cleanup_verified": True,
        "elapsed_seconds": 30.0,
        "measurements": measurements or pending.get("measurements"),
        **extra,
    }
    return dict(
        pending,
        assessment={"verdict": "PASS", "quality_passed": True},
        execution=execution,
        selected=selected,
    )


def test_resuming_step_screening_ignores_legacy_cost_corrections(tmp_path):
    pending = {"stage_id": "s0", "protocol_id": "text"}
    old = AdaptiveS1Engine()
    old.lineage_head_id = "base"
    old.active_expert = "physics_residual"
    old.aci_quantile = 0.07
    path = tmp_path / "state.json"
    path.write_text(json.dumps(dict(old.to_dict(), scope=screening._scope_dict(pending))))

    engine = screening._load_or_create_engine(path, pending, {})
    assert engine.lineage_head_id == "base" and engine.aci_quantile == 0.07
    assert engine.rls is None and engine.active_expert == "physics_prior"
    pred = engine.predict(track="config", phys_delta=-0.97, cost_features=(0.5,))
    assert pred.relative_change == pred.phys_relative_change == -0.97
    assert not pred.cost_features
    update = engine.observe(
        attempt_id="r01",
        parent_id="base",
        track="config",
        phys_delta=-0.97,
        actual_delta=-0.9,
        snapshot=dict(
            pred.to_dict(),
            relative_change=0.4,
            active_expert="physics_residual",
            cost_features=[0.5],
        ),
    )
    assert not update["eligible"] and not update["cost_features"]
    assert (
        update["pre_active_expert"] == "physics_residual" and update["pre_relative_change"] == 0.4
    )
    assert engine.active_expert == "physics_prior" and engine.aci_quantile == 0.07


@pytest.mark.parametrize("automatic", [False, True])
@requires_genz
def test_graph_diff_prediction_and_closed_loop_settlement(gpu_task, tmp_path, automatic):
    plan, base, pending, _, _ = gpu_task
    if automatic:
        del plan["evaluation_settings"]["gpu_screening"]
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed" and s1["track"] == "graph"
    assert s1["calibration_status"] == "baseline_anchored"
    assert s1["relative_change"] == s1["phys_relative_change"] < 0
    assert s1["layer_edits"] == {"split_norm": -1, "clone": -1}
    record = _settled(
        pending,
        selected=True,
        measurements={"values": {"ttft_ms": 16.2, "tpot_ms": 8.5}},
        screening={"measurements": {"values": {"tpot_ms": 8.6}}},
    )
    screening.record_settlement(tmp_path, plan, record)
    screening.record_settlement(tmp_path, plan, record)
    fb = _read_private(tmp_path, "r01", "feedback")
    (update,) = fb["updates"]
    assert update["fidelity"] == "s4" and not update["eligible"]
    assert update["actual_relative_change"] == pytest.approx(8.5 / 9.5 - 1)
    assert update["s3_relative_change"] == pytest.approx(8.6 / 9.5 - 1)
    assert update["abs_error"] == pytest.approx(abs(s1["relative_change"] - (8.5 / 9.5 - 1)))
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.live_calibration.anchor_count == 4
    assert engine.rls is None and engine.lineage_head_id == "r01"
    assert fb["promoted"] and fb["regime_epoch"] == 1
    acct = account.report(tmp_path)
    assert acct["attempts"][0]["promoted"]
    assert acct["adaptive_progress"][0]["observed_rounds"] == 1


@requires_genz
@pytest.mark.parametrize("side, change", [("parent", "deleted"), ("candidate", "added")])
def test_one_sided_graph_retains_unpriced_evidence(gpu_task, tmp_path, side, change):
    plan, _, pending, policy, _ = gpu_task
    parent = tmp_path / pending["parent"]["path"]
    candidate = tmp_path / pending["path"] / "candidate"
    policy["graph"]["entry"] = "only.py"
    folder = parent if side == "parent" else candidate
    (folder / "only.py").write_text("def forward(x): return x.clone()")
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["reason"] == "one_sided_source" and "relative_change" not in result
    row, = result["graph_diff"]["files"]
    assert row["change"] == change and row["symbols"][0][side][0]["call"] == "x.clone"


@requires_genz
def test_partial_graph_never_credits_an_unmodeled_call(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    source = tmp_path / pending["path"] / "candidate/model.py"
    source.write_text(source.read_text().replace("return y", "return opaque(y)"))
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["scope"] == "recognized_ops" and result["advice"] == "unknown"
    assert result["modeled_relative_change"] < 0
    assert "relative_change" not in result and "phys_relative_change" not in result
    assert result["graph_diff"]["files"][0]["partial"]
    row, = account.report(tmp_path)["attempts"]
    assert row["s1_scope"] == "recognized_ops" and row["s1_relative_change"] is None


@requires_genz
def test_source_receipt_fits_feedback_reader(gpu_task, tmp_path, monkeypatch):
    plan, _, pending, _, _ = gpu_task
    text = "def forward(x):\n" + "    x.clone()\n" * 60 + "    return x\n"
    (tmp_path / pending["parent"]["path"] / "model.py").write_text(text)
    (tmp_path / pending["path"] / "candidate/model.py").write_text("def forward(x): return x")
    monkeypatch.setattr(screening.io, "JSON_SIZE_LIMIT", 4096)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = screening.io.read(screening._path(tmp_path, pending, "s1"))["s1"]
    row, = result["graph_diff"]["files"]
    assert row["file"] == "model.py" and row["truncated"]
    assert result["advice"] == "unknown" and result["reason"] == "incomplete_coverage"
    assert "relative_change" not in result and "phys_relative_change" not in result
    record = _settled(pending, selected=True, measurements={"values": {"tpot_ms": 8.5}})
    screening.record_settlement(tmp_path, plan, record)
    assert not _read_private(tmp_path, "r01", "feedback")["updates"]


@requires_genz
@pytest.mark.parametrize("changed", [True, False])
def test_unmodeled_arguments_gate_round_feedback(gpu_task, tmp_path, changed):
    plan, _, pending, _, _ = gpu_task
    old = ('def forward(x):\n    y = F.interpolate(x, scale_factor=2, mode="nearest")\n'
           '    return y.clone()')
    new = old.replace("y.clone()", "y")
    if changed:
        new = new.replace("nearest", "bicubic")
    (tmp_path / pending["parent"]["path"] / "model.py").write_text(old)
    (tmp_path / pending["path"] / "candidate/model.py").write_text(new)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert ("relative_change" in result) != changed
    if changed:
        assert result["scope"] == "recognized_ops" and "phys_relative_change" not in result
        assert "bicubic" not in json.dumps(result)
    record = _settled(pending, selected=True, measurements={"values": {"tpot_ms": 8.5}})
    screening.record_settlement(tmp_path, plan, record)
    updates = _read_private(tmp_path, "r01", "feedback")["updates"]
    assert len(updates) == (0 if changed else 1)


@requires_genz
def test_conditional_graph_hazard_is_advisory_and_unpriced(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    policy["graph"]["fake_tensor"] = {"site_packages": str(tmp_path / "missing")}
    validate_gpu_screening(plan["evaluation_settings"])
    (tmp_path / pending["path"] / "candidate/model.py").write_text(
        "def forward(x, r, w):\n    if r is None:\n        return x.cpu()\n    return x\n"
    )
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert (s1["tier"], s1["advice"], s1["track"]) == ("tier_a_risk", "unknown", "graph")
    assert s1["analysis_mode"] == "static_ast" and "phys_relative_change" not in s1
    (row,) = s1["graph_diff"]["files"]
    assert row["fallback_reason"] == "driver_incompatible" and row["conditional_ops"] == ["cpu"]


@requires_genz
def test_account_uses_recorded_elapsed_time_and_rejects_symlinks(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    screening.predict(tmp_path, plan, pending)
    path = screening._path(tmp_path, pending, "s1")
    path.with_suffix(".time.json").write_text('{"seconds": 1000}')
    (row,) = account.report(tmp_path)["attempts"]
    assert row["s1_seconds"] == _read_private(tmp_path, "r01", "s1")["elapsed_seconds"]
    try:
        path.with_name("feedback.json").symlink_to(path)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(ValueError, match="Symbolic"):
        account.report(tmp_path)


@requires_genz
def test_maximize_objective_inverts_to_latency_convention(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    plan["evaluation_settings"]["ranking"] = ["throughput"]
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    record = _settled(pending, measurements={"values": {"throughput": 131.25}})
    screening.record_settlement(tmp_path, plan, record)
    fb = _read_private(tmp_path, "r01", "feedback")
    assert not fb["promoted"] and fb["promotable"]
    assert fb["updates"][0]["actual_relative_change"] == pytest.approx(-0.20)


@requires_genz
def test_scheduler_window_replay_and_skip_guards(gpu_task, tmp_path, monkeypatch):
    plan, baseline_attempt, pending, policy, _ = gpu_task
    policy["window"] = {
        "phase": "decode",
        "entry": "scheduler.py",
        "requests": [{"length": 512}, {"length": 512, "arrival_ms": 1.0}],
        "parent_batches": [[0], [1]],
    }
    policy["steps"].append({"phase": "decode", "lengths": [512]})
    cand_dir = tmp_path / "attempts/r01/candidate"
    (cand_dir / "scheduler.py").write_text(
        "def evaluate(requests, table):\n    return [[0, 1]]\n", encoding="utf-8"
    )
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *args, **kwargs: [[[0, 1]]])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    s1 = _read_private(tmp_path, "r01", "s1")["s1"]
    assert s1["status"] == "completed" and s1["track"] == "scheduler"
    assert s1["window_ms"] < s1["parent_ms"]
    assert s1["relative_change"] == s1["phys_relative_change"] < 0.0
    assert not s1["cost_features"]

    bad_pending = dict(
        pending, attempt_id="r02", conditions=dict(pending["conditions"], model="other")
    )
    screening.begin(tmp_path, plan, bad_pending, ["R2_scheduler"])
    assert _read_private(tmp_path, "r02", "s1")["s1"] == {
        "status": "skipped",
        "reason": "deployment_changed",
    }

    # Older prepared settings cannot opt a hot switch into an S1 prediction.
    policy["skip_hot_switch"] = False
    hot_pending = dict(pending, attempt_id="r03")
    screening.begin(tmp_path, plan, hot_pending, [], hot=True)
    assert _read_private(tmp_path, "r03", "s1")["s1"] == {
        "status": "skipped",
        "reason": "hot_switch",
    }
    screening.record_settlement(
        tmp_path, plan, _settled(hot_pending, measurements=baseline_attempt["measurements"])
    )
    feedback = _read_private(tmp_path, "r03", "feedback")
    assert feedback["actual_relative_change"] == 0 and feedback["promotable"]
    assert not feedback["updates"]


def test_vllm_policy_resolution_without_prepare_py(gpu_task):
    """Deployment detection is independent of the manager's multistage opt-in."""
    plan, *_ = gpu_task
    settings = plan["evaluation_settings"]
    settings.pop("gpu_screening")

    resolved = screening.resolve_policy(settings, plan=plan)
    assert resolved is not None and resolved["auto_resolved"] is True
    assert resolved["calibrate_on_baseline"] is True
    assert resolved["preparation_seconds"] == 0.0

    settings["gpu_screening"] = {"noise": 0.05, "adaptive": {"lcb_z": 1.2}}
    validate_gpu_screening(settings)
    assert screening.resolve_policy(settings)["noise"] == 0.05
    settings["gpu_screening"] = {"enabled": False}
    assert screening.resolve_policy(settings) is None
    del settings["gpu_screening"]
    settings["conditions"]["runtime"] = "CANN"
    assert screening.resolve_policy(settings) is None


def _gpu_settings():
    config = settings()
    config["conditions"].update(
        runtime="vllm_cuda",
        model="qwen3-8b",
        precision="bf16",
        topology="one-gpu",
        effective_config={"gpu_sku": "L20X"},
    )
    return config


@pytest.mark.parametrize("history", [{}, {"cold": [100]}])
def test_prepared_settings_pass_full_service_validation(history, gpu_task):
    config = _gpu_settings()
    case = dict(gpu_task[-1], sku="L20X", history=history)
    config["gpu_screening"] = prepare.prepare(
        config, case, calibration={"anchors_digest": "legacy"}
    )
    _plan.validate_service_settings(config)
    validate_gpu_screening(config)
    assert "anchors_digest" not in config["gpu_screening"]["calibration"]


def _unexpected_gpu_s1(*args, **kwargs):
    pytest.fail("Ordinary service entered GPU S1")


@pytest.mark.parametrize(
    "model, failure",
    [
        ("qwen3-8b", "raise ImportError('missing System')"),
        ("outside-presets", "import missing_genz_dependency"),
        (
            "outside-presets",
            "class MODEL_DICT:\n    def list_models():\n        import missing_genz_dependency",
        ),
    ],
)
def test_unloadable_genz_does_not_block_baseline_hot_switch_or_retry(
    tmp_path, capsys, monkeypatch, model, failure
):
    from inferrsi.harness.evaluator import _l1_timing
    from inferrsi.harness.manager import _service_stages as stages

    package = tmp_path / "GenZ"
    package.mkdir()
    marker = package / "imported"
    (package / "__init__.py").write_text("")
    module = "system" if model == "qwen3-8b" else "Models"
    (package / f"{module}.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('imported').touch()\n" + failure
    )
    spec = importlib.util.spec_from_file_location("GenZ", package / "__init__.py")
    monkeypatch.setitem(sys.modules, "GenZ", importlib.util.module_from_spec(spec))
    # Restore even an initially absent submodule after a successful but incomplete import.
    monkeypatch.setitem(sys.modules, f"GenZ.{module}", None)
    del sys.modules[f"GenZ.{module}"]
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    assert screening.backend_available()

    task = _make_service_campaign(tmp_path, capsys, "service", multistage=True)
    config = json.loads(task["config"].read_bytes())
    config["conditions"] = dict(_gpu_settings()["conditions"], model=model)
    config["gpu_screening"] = {
        "history": {"cold": [100.0]},
        "metric_steps": {"a": {"phase": "prefill", "lengths": [17]}},
    }
    task["config"].write_text(json.dumps(config))
    begin(task)
    root = task["root"]
    state = json.loads((root / "state.json").read_bytes())
    (base,) = state["attempts"]
    assert base["assessment"]["verdict"] == "PASS" and state["pending"] is None
    assert account.report(root)["baseline_calibrations"][0]["status"] == "pending"
    assert not marker.exists()

    plan = json.loads((root / "plan.json").read_bytes())
    pending = dict(base, attempt_id="retry", kind="round", parent=state["best"])
    keys = dict(attempt_id="retry", snapshot_id="snap")
    handoff = dict(keys, baseline_id="initial", route={"file_buckets": {}})
    _l1_timing.evidence_path(root, "retry", "l0").write_text(json.dumps({"handoff": handoff}))
    _l1_timing.evidence_path(root, "retry", "admission").write_text(
        json.dumps(dict(keys, l1_plan={"matched_buckets": ["R3_model_graph"]}))
    )
    monkeypatch.setattr(
        stages.executor, "execute_service_attempt", lambda *args, **kwargs: "executed"
    )
    for reused in (True, False):
        result = stages.execute_attempt(
            root,
            root,
            plan,
            pending,
            time.time() + 30,
            managed_search=SimpleNamespace(reused=reused),
        )
        assert result == "executed"
        receipt = _read_private(root, "retry", "s1")
        assert receipt["s1"]["status"] == "skipped"
        if reused:
            assert receipt["s1"]["reason"] == "hot_switch" and not marker.exists()
            hot_seconds = receipt["total_elapsed_seconds"]
        else:
            assert receipt["s1"]["reason"] == "unavailable_gpu_s1_backend" and marker.exists()
            assert receipt["s1"]["buckets"] == ["R3_model_graph"]
            assert receipt["total_elapsed_seconds"] >= hot_seconds

    step = config["gpu_screening"]["metric_steps"]["a"]
    case = dict(model=model, sku="L20X", reuse=2, history={"cold": [100]}, steps=[step])
    for anchors in ([], [dict(step=step, observed_ms=10)]):
        prepared = prepare.prepare(config, dict(case, step_anchors=anchors))
        assert prepared["unavailable"] == "unavailable_gpu_s1_backend"
        assert prepared["table"] == []
        assert bool(prepared.get("step_anchors")) == bool(anchors)


@pytest.mark.parametrize("level", [None, "l0", "l1"])
def test_explicit_gpu_settings_cannot_enable_multistage(tmp_path, monkeypatch, level):
    from inferrsi.harness.manager import _service_stages as stages

    config = dict(_gpu_settings(), gpu_screening={"enabled": True})
    plan = dict(evaluation_settings=config, candidate_pre_check=level)

    monkeypatch.setattr(screening, "predict", _unexpected_gpu_s1)
    monkeypatch.setattr(stages.executor, "execute_service_attempt", lambda *args: "executed")
    assert stages.execute_attempt(tmp_path, tmp_path, plan, {"kind": "round"}, 0) == "executed"


@pytest.mark.parametrize("mode", ["default", "l0", pytest.param("multistage", marks=requires_genz)])
def test_real_session_only_screens_multistage_model_changes(tmp_path, capsys, monkeypatch, mode):
    task = _make_service_campaign(tmp_path, capsys, "service", multistage=mode == "multistage")
    config = json.loads(task["config"].read_bytes())
    config["conditions"] = _gpu_settings()["conditions"]
    config["gpu_screening"] = {"history": {"cold": [300.0]}}
    task["config"].write_text(json.dumps(config))
    if mode == "l0":
        task["start"].extend(["--candidate-pre-check", mode])
    if mode != "multistage":
        monkeypatch.setattr(screening, "record_settlement", _unexpected_gpu_s1)
    repo = task["repo"]
    layer = repo / "models/layer.py"
    with layer.open("a") as out:
        out.write("def forward(x):\n    return x.clone()\n")
    box._git(repo, "commit", "-qam", "Model with clone")
    begin(task)
    layer.write_text(
        "CONFIG = {'version': 'candidate', 'a': 60, 'b': 60, 'quality': 1}\n"
        "def forward(x):\n    return x\n"
    )
    box._git(repo, "commit", "-qam", "Remove clone")
    call(
        task,
        "round",
        "--candidate",
        repo,
        "--hypothesis",
        "Remove clone",
    )
    root = task["root"]
    record = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    assert record["assessment"]["verdict"] == "PASS"
    if mode != "multistage":
        assert not (root / ".private/gpu_s1").exists()
        return
    aid = record["attempt_id"]
    pred = _read_private(root, aid, "s1")["s1"]
    assert pred["track"] == "graph" and pred["layer_edits"] == {"clone": -1}
    assert pred["buckets"] == ["R3_model_graph"]
    assert record["pre_check"]["verdict"] == "PASS" and record["selected"]
    assert screening._path(root, record, "feedback").exists()


def _configure_gpu_transition(campaign, config, policy):
    from tests.apps.test_staged_evaluation import change_formal, configure

    configure(campaign, limit=2, boundaries=(1,))
    config["staged_evaluation"] = json.loads(campaign["config"].read_bytes())["staged_evaluation"]
    config["gpu_screening"] = {"enabled": False}
    change_formal(
        campaign,
        conditions=config["conditions"],
        sampling=config["sampling"],
        gpu_screening=policy,
    )


@pytest.mark.parametrize("staged", [False, True])
def test_multistage_validates_gpu_policy_before_freezing(campaign, staged):
    config = _gpu_settings()
    config["sampling"]["s4_mode"] = "task"
    invalid = {"noise": -1}
    if staged:
        _configure_gpu_transition(campaign, config, invalid)
    else:
        config["gpu_screening"] = invalid
    campaign["config"].write_text(json.dumps(config))
    campaign["start"].append("--multistage")
    with pytest.raises(SystemExit):
        call(campaign, "start")
    assert "Invalid GPU screening deployment" in campaign["capsys"].readouterr().err
    assert not campaign["root"].exists()


@pytest.mark.parametrize("mode", ["automatic", "prepared", "staged"])
@requires_genz
def test_refresh_uses_current_deployment_and_reference(campaign, mode):
    from tests.harness.test_s4 import start, submit

    config = _gpu_settings()
    config["sampling"]["s4_mode"] = "task"
    root = campaign["root"]
    staged = mode == "staged"
    if mode == "prepared":
        config["gpu_screening"] = prepare.prepare(
            config,
            dict(
                model="qwen3-8b",
                sku="L20X",
                tp=1,
                reuse=2,
                steps=[{"phase": "decode", "lengths": [512]}],
                history={"cold": [100.0]},
            ),
        )
    if staged:
        _configure_gpu_transition(campaign, config, {"noise": 0.08})
    start(campaign, config, module="loader/weights.py")
    assert submit(campaign, a=90)["latest_observation"]["selected"]
    if staged:
        assert not (root / ".private/gpu_s1").exists()
        extra = ["--next-stage"]
    else:
        path = root.parent / "updated.json"
        path.write_text(json.dumps(dict(config["conditions"], id="updated", workload="updated")))
        extra = ["--conditions", path]
    call(campaign, "refresh-references", "--reason", "Update workload", *extra)
    records = json.loads((root / "state.json").read_bytes())["attempts"]
    refresh = records[-1]
    engine = AdaptiveS1Engine.load(screening._adaptive_path(root, refresh))
    assert engine.lineage_head_id == refresh["execution"]["references"][-1]["attempt_id"]
    assert engine.lineage_head_id.endswith("-parent")
    assert (
        _read_private(root, refresh["attempt_id"], "reference")["seconds"]
        < refresh["elapsed_seconds"]
    )
    # The synthetic service is too short to cover a cold GenZ import.
    plan = json.loads((root / "plan.json").read_bytes())
    if staged:
        plan["evaluation_settings"] = json.loads((root / refresh["stage_protocol"]).read_bytes())
    policy = screening.resolve_policy(screening._settings(plan, refresh))
    cache = screening._physics_cache_path(root, refresh)
    assert not cache.exists()
    oracle = screening.StepCostOracle(
        gpu_worker.parse_deployment(policy["identity"]), cache_path=cache
    )
    oracle.kv_capacity_blocks()
    for step in screening._policy_steps(policy):
        oracle.predict_step_components(step)
    diagnose(campaign)
    submit(campaign, a=80)
    row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
    doc = _read_private(root, row["attempt_id"], "s1")
    assert doc["s1"]["status"] == "completed"
    assert _read_private(root, row["attempt_id"], "feedback")["updates"][0]["fidelity"] == "s4"
    if staged:
        assert doc["protocol_id"] == "formal" and doc["s1"]["aci_quantile"] == 0.08
    if mode == "prepared":
        ref = _read_private(root, refresh["attempt_id"], "reference")
        assert doc["charge_seconds"] == ref["settlement_seconds"] / policy["reuse"]
        assert doc["budget_seconds"] < 10


@pytest.mark.skipif(sys.platform != "linux", reason="Resident Box uses Unix sockets")
def test_ordinary_resident_box_does_not_record_gpu_feedback(tmp_path, monkeypatch):
    leases = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases))
    monkeypatch.setattr(box, "settings", _gpu_settings)
    root, candidate = box._formal_box_screening_campaign(tmp_path, "failed_result")
    try:
        completed, _ = box._run_round_cli(root, candidate, leases)
        row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
        assert completed.returncode == 0, completed.stderr
        assert row["execution"]["evaluation_path"] == "box"
        assert row["execution"]["cleanup_verified"] and row["selected"]
        assert not (root / ".private/gpu_s1").exists()
    finally:
        box.retire_resident_box(root)


@requires_genz
def test_recovery_after_publication_interruption(gpu_task, tmp_path, monkeypatch):
    plan, base, pending, _, _ = gpu_task
    original = screening.durable_write_json

    def interrupt(path, *args, **kwargs):
        if path.name == "history.json":
            raise InterruptedError
        original(path, *args, **kwargs)

    for record in (
        _settled(base),
        _settled(pending, selected=True, measurements=base["measurements"]),
    ):
        if record["kind"] == "round":
            screening.predict(tmp_path, plan, pending)
        with monkeypatch.context() as m:
            m.setattr(screening, "durable_write_json", interrupt)
            screening.record_settlement(tmp_path, plan, record)
        assert screening._path(tmp_path, record, "reference").exists()
        screening.record_settlement(tmp_path, plan, record)
    (group,) = json.loads((tmp_path / ".private/gpu_s1/history.json").read_bytes())["groups"]
    assert group["attempts"] == ["base", "r01"]
    elapsed = _read_private(tmp_path, "base", "reference")["settlement_seconds"]
    assert elapsed == group["baseline_calibration"]["settlement_seconds"] > 0
    assert (
        group["preparation_seconds"]
        == plan["evaluation_settings"]["gpu_screening"]["preparation_seconds"] + elapsed
    )
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.round_counter == 1 and engine.live_calibration.anchor_count == 4


@requires_genz
@pytest.mark.parametrize("kind", ["baseline", "refresh"])
def test_reference_defers_uncached_anchor_prices_and_charges_once(
    gpu_task, tmp_path, monkeypatch, kind
):
    plan, base, pending, policy, _ = gpu_task
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    if kind == "refresh":
        record = _settled(
            dict(base, kind=kind, attempt_id="refresh"),
            references=[pending["parent"]],
            runs=[_settled(base)["execution"]],
        )
    else:
        record = _settled(base)
    with monkeypatch.context() as m:

        def unexpected(*args):
            pytest.fail("Settlement cannot run native physics or size the KV cache")

        m.setattr(genz_adapter.GenZStepBackend, "_ensure_genz", unexpected)
        m.setattr(screening.StepCostOracle, "kv_capacity_blocks", unexpected)
        screening.record_settlement(tmp_path, plan, record)
        screening.record_settlement(tmp_path, plan, record)
    (cal,) = account.report(tmp_path)["baseline_calibrations"]
    assert cal["kind"] == kind and cal["status"] == "pending"
    assert cal["settlement_seconds"] > 0
    screening.predict(tmp_path, plan, pending)
    receipt = _read_private(tmp_path, "r01", "s1")
    assert receipt["s1"]["calibration_status"] == "baseline_anchored"
    fitted = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert fitted.live_calibration.anchor_count == 2
    assert all("deployment" not in row for row in fitted.to_dict()["anchors"])
    assert (
        receipt["preparation_seconds"] == policy["preparation_seconds"] + cal["settlement_seconds"]
    )
    assert receipt["charge_seconds"] == receipt["preparation_seconds"] / policy["reuse"]


@requires_genz
@pytest.mark.parametrize("failure", ["deadline", "unavailable_gpu_s1_backend"])
def test_cold_anchor_worker_obeys_prediction_deadline(gpu_task, tmp_path, monkeypatch, failure):
    plan, base, pending, _, _ = gpu_task
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    monkeypatch.setattr(gpu_worker, "sys", SimpleNamespace(modules={}, executable=sys.executable))
    screening.record_settlement(tmp_path, plan, _settled(base))

    def run(cmd, *, timeout, **kwargs):
        assert 0 < timeout <= 1.0
        if failure == "deadline":
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout=b'{"unavailable":true}')

    monkeypatch.setattr(subprocess, "run", run)
    screening.predict(tmp_path, plan, pending, deadline=time.time() + 1.0)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["reason"] == failure and "relative_change" not in result
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert all("deployment" in row for row in engine.to_dict()["anchors"])


@requires_genz
def test_reference_budget_expires_between_roles_without_partial_fit(
    gpu_task, tmp_path, monkeypatch
):
    from inferrsi.harness.executor.serving.gpu_s1 import adaptive

    plan, base, pending, _, _ = gpu_task
    settings = plan["evaluation_settings"]
    del settings["gpu_screening"]
    config = base["conditions"]["effective_config"]
    config["hardware_profile"] = dict(
        devices=3,
        model="qwen3-8b",
        prefill=dict(devices=1, parallelism={"tp": 1}),
        decode=dict(devices=2, parallelism={"tp": 2}),
    )
    with monkeypatch.context() as m:
        m.setattr(adaptive, "monotonic", iter([0, math.inf]).__next__)
        screening.record_settlement(tmp_path, plan, _settled(base))
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, base))
    assert [row["deployment"]["tp"] for row in engine.to_dict()["anchors"]] == [1, 2]
    assert engine.live_calibration.anchor_count == 0
    screening.predict(tmp_path, plan, pending)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["calibration_status"] == "baseline_anchored"


@pytest.mark.parametrize("persistent", [False, True])
@requires_genz
def test_interrupted_feedback_published_once(gpu_task, tmp_path, monkeypatch, persistent):
    plan, base, pending, _, _ = gpu_task
    original = screening.durable_write_json
    failed = False

    def interrupt(path, *args, **kwargs):
        nonlocal failed
        if path.name == "feedback.json" and (persistent or not failed):
            failed = True
            raise InterruptedError
        original(path, *args, **kwargs)

    screening.predict(tmp_path, plan, pending)
    with monkeypatch.context() as m:
        m.setattr(screening, "durable_write_json", interrupt)
        screening.record_settlement(
            tmp_path, plan, _settled(pending, measurements=base["measurements"])
        )
    assert failed and screening._path(tmp_path, pending, "feedback").exists() != persistent
    later = dict(pending, attempt_id="r02")
    screening.predict(tmp_path, plan, later)
    screening.record_settlement(tmp_path, plan, _settled(later, measurements=base["measurements"]))
    (group,) = json.loads((tmp_path / ".private/gpu_s1/history.json").read_bytes())["groups"]
    assert group["attempts"] == ["r01", "r02"] and group["cold"] == [30, 30]
    assert _read_private(tmp_path, "r01", "feedback")["updates"][0]["attempt_id"] == "r01"
    assert AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending)).round_counter == 2


@pytest.mark.parametrize("explicit", [True, False])
@requires_genz
def test_promoted_parent_supersedes_frozen_source_and_l0_paths(gpu_task, tmp_path, explicit):
    from inferrsi.harness.evaluator import _l1_timing

    plan, _, pending, policy, _ = gpu_task
    pending["parent"]["kind"] = "candidate"
    pending["pre_check"]["snapshot_id"] = pending["attempt_id"]
    candidate = tmp_path / pending["path"] / "candidate"
    if explicit:
        policy["graph"]["parent_source"] = (candidate / "model.py").read_text()
    else:
        del policy["graph"]
        # model.py was changed in the parent and reverted to baseline in the candidate.
        (tmp_path / ".private").mkdir()
        for aid, changed in (("base", "model.py"), ("r01", "scheduler.py")):
            handoff = dict(
                attempt_id=aid,
                baseline_id="original",
                snapshot_id=aid,
                route={"file_buckets": {changed: ["R3_model_graph"]}},
            )
            _l1_timing.evidence_path(tmp_path, aid, "l0").write_text(
                json.dumps({"handoff": handoff})
            )
            _l1_timing.evidence_path(tmp_path, aid, "admission").write_text(
                json.dumps({"attempt_id": aid, "snapshot_id": aid})
            )
    screening.predict(tmp_path, plan, pending)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["layer_edits"]["clone"] == -1


@requires_genz
def test_cold_fallback_replaces_hot_skip_and_preserves_route(gpu_task, tmp_path):
    plan, _, pending, _, _ = gpu_task
    screening.predict(tmp_path, plan, pending, box=True, hot=True)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["reason"] == "hot_switch"
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    doc = _read_private(tmp_path, "r01", "s1")
    assert doc["startup"] == "cold"
    assert doc["s1"]["buckets"] == ["R3_model_graph"] and doc["s1"]["track"] == "graph"


@requires_genz
def test_scheduler_reprices_promoted_parent_and_charges_full_cost(gpu_task, tmp_path, monkeypatch):
    plan, base, pending, policy, _ = gpu_task
    del policy["graph"]
    policy["window"] = {
        "phase": "decode",
        "entry": "scheduler.py",
        "requests": [{"length": 512}, {"length": 512}],
        "parent_batches": [[0], [1]],
    }
    policy["steps"].append({"phase": "decode", "lengths": [512]})
    (tmp_path / pending["path"] / "candidate/scheduler.py").write_text(
        "def evaluate(a,b): return [[0,1]]"
    )
    batches = [[0, 1]]
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **kw: [batches])
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"])
    promoted = _settled(pending, selected=True, measurements=base["measurements"])
    screening.record_settlement(tmp_path, plan, promoted)
    batches = [[0], [1]]
    later = dict(
        pending,
        attempt_id="r02",
        parent=dict(
            pending,
            path="attempts/r01/candidate",
            kind="candidate",
            measurements=base["measurements"],
        ),
    )
    history = tmp_path / ".private/gpu_s1/history.json"
    data = json.loads(history.read_bytes())
    data["groups"][0]["preparation_seconds"] = 1.25
    history.write_text(json.dumps(data))
    screening.begin(tmp_path, plan, later, ["R2_scheduler"])
    row = _read_private(tmp_path, "r02", "s1")
    assert row["preparation_seconds"] == 1.25 and row["charge_seconds"] == 0.125
    assert row["s1"]["relative_change"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "verdict,quality,cleanup",
    [("FAIL", False, True), ("INCONCLUSIVE", True, True), ("PASS", True, False)],
)
def test_unverified_results_do_not_write_history(gpu_task, tmp_path, verdict, quality, cleanup):
    plan, base, pending, _, _ = gpu_task
    row = _settled(pending, measurements=base["measurements"], cleanup_verified=cleanup)
    row["assessment"].update(verdict=verdict, quality_passed=quality)
    screening.record_settlement(tmp_path, plan, row)
    assert not (tmp_path / ".private/gpu_s1").exists()


def test_gpu_s1_reads_verified_kineto_and_rejects_other_bindings(gpu_task, tmp_path):
    from inferrsi.harness.profiler import decode_profile
    from inferrsi.harness.records.profile_evidence import retain_profile
    from tests.harness.test_profile_evidence import _receipt

    _, base, _, _, _ = gpu_task
    raw = json.dumps(
        {
            "traceEvents": [
                {
                    "ph": "X",
                    "cat": "kernel",
                    "pid": 1,
                    "tid": 2,
                    "ts": 1,
                    "dur": 9,
                    "name": "cublas_gemm",
                    "args": {"device": 0, "stream": 2},
                },
                {
                    "ph": "X",
                    "cat": "cpu_op",
                    "pid": 2,
                    "tid": 1,
                    "ts": 1,
                    "dur": 999,
                    "name": "rms_norm",
                },
            ]
        }
    ).encode()
    path = tmp_path / "capture"
    path.write_bytes(raw)
    receipt = _receipt(raw, decoder="kineto-summary-v1")
    retain_profile(tmp_path, path, receipt, decode=decode_profile)
    base["attempt_id"] = receipt.attempt_id
    binding = dict(service_id=receipt.service_id, revision=receipt.revision)
    profile = dict(
        profile_evidence={"capture_id": receipt.capture_id},
        binding=binding,
        conditions=base["conditions"],
    )
    execution = dict(profile=profile, binding=binding)
    assert screening._hotspots(tmp_path, execution, base)["gemm"] == 1.0
    assert screening._hotspots(tmp_path, execution, dict(base, attempt_id="other")) is None


@requires_genz
def test_real_s4_task_without_sku_and_explicit_model_path(tmp_path):
    from inferrsi.harness.executor.serving.gpu_s1 import get_model_spec
    from inferrsi.harness.executor.serving.hardware import configure_hardware

    config = _gpu_settings()
    config["conditions"]["effective_config"] = {}
    task = json.loads((Path(__file__).parents[2] / "trace/s4_vllm/task.json").read_bytes())
    configure_hardware(config, task)
    policy = screening.resolve_policy(config)
    deploy = gpu_worker.parse_deployment(policy["identity"])
    assert deploy.sku == "generic" and not deploy.cuda_graph
    assert deploy.gpu_memory_utilization == 0.73
    assert get_model_spec(deploy.model).hidden_size == 1536

    folder = tmp_path / "local-model"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                hidden_size=512,
                num_hidden_layers=4,
                intermediate_size=1024,
                num_attention_heads=8,
                num_key_value_heads=4,
            )
        )
    )
    config["conditions"].update(model="other", effective_config={"model_path": str(folder)})
    assert screening.resolve_policy(config)["hf_config_path"] == str(folder / "config.json")
    case = dict(
        model="other",
        sku="L20X",
        tp=1,
        reuse=1,
        history={"cold": [10.0]},
        steps=[{"phase": "decode", "lengths": [4]}],
    )
    assert prepare.prepare(config, case)["table"][0]["ms"] > 0
    config["conditions"]["runtime"] = "cuda"
    config["conditions"]["effective_config"] = {}
    config["conditions"]["model"] = "qwen3-8b"
    assert screening.resolve_policy(config) is None


@pytest.mark.parametrize("flag", ["--enable-expert-parallel", "-ep", "--no-enable-expert-parallel"])
def test_gpu_short_parallel_flags_and_expert_consistency(flag):
    config = _gpu_settings()
    config["conditions"]["effective_config"]["hardware_profile"] = dict(
        devices=12, serve_args=["-tp", "2", "-pp=2", "-dp", "3", flag]
    )
    identity = screening.resolve_policy(config)["identity"]
    dep = gpu_worker.parse_deployment(identity)
    ep = 1 if flag.startswith("--no-") else 6
    assert (dep.tp, dep.pp, dep.dp, dep.ep) == (2, 2, 3, ep)
    with pytest.raises(ValueError, match="expert parallelism"):
        gpu_worker.parse_deployment(dict(identity, ep=ep + 1))


def test_pd_uses_each_roles_devices_and_launch_settings():
    config = _gpu_settings()
    profile = dict(
        devices=3,
        model="qwen3-8b",
        prefill=dict(devices=2, parallelism={"tp": 2}, serve_args=["--tensor-parallel-size=2"]),
        decode=dict(devices=1, parallelism={"tp": 1}, serve_args=["--enforce-eager"]),
    )
    config["conditions"]["effective_config"]["hardware_profile"] = profile
    identity = screening.resolve_policy(config)["identity"]
    assert gpu_worker.parse_deployment(identity).tp == 2
    decode = gpu_worker.parse_deployment(identity, phase="decode")
    assert decode.tp == 1 and not decode.cuda_graph
    profile["devices"] = 4
    assert screening.resolve_policy(config) is None


def test_anchor_units_and_no_unrelated_minimize_fallback(gpu_task):
    plan, base, _, policy, _ = gpu_task
    opts = plan["evaluation_settings"]
    opts["objectives"][0]["unit"] = ""
    opts["objectives"][1]["unit"] = "requests"
    assert not screening._extract_anchors_from_record(base, policy, opts)
    opts["objectives"][0]["unit"] = "s"
    (anchor,) = screening._extract_anchors_from_record(base, policy, opts)
    assert anchor.observed_ms == 18000


@requires_genz
def test_retained_deployment_features_survive_rejected_round_and_refresh(gpu_task, tmp_path):
    plan, base, pending, policy, _ = gpu_task
    del policy["graph"]
    policy["deployment"] = {"entry": "deployment.json"}
    parent = tmp_path / pending["parent"]["path"]
    candidate = tmp_path / pending["path"] / "candidate"
    (candidate / "model.py").write_bytes((parent / "model.py").read_bytes())
    (parent / "deployment.json").write_text('{"cuda_graph":false}')
    (candidate / "deployment.json").write_text('{"cuda_graph":true}')
    screening.record_settlement(tmp_path, plan, _settled(base))
    screening.predict(tmp_path, plan, pending)
    result = _settled(pending, measurements=base["measurements"])
    screening.record_settlement(tmp_path, plan, result)
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.rls is None
    (update,) = _read_private(tmp_path, "r01", "feedback")["updates"]
    assert not update["eligible"] and not update["cost_features"]
    modes = {
        row["id"]: row["components"]["cuda_graph_hit"]
        for row in engine.to_dict()["anchors"]
        if row["anchor"]["step"]["phase"] == "decode"
    }
    assert modes == {"base": False, "r01": True}
    refresh = dict(base, attempt_id="refresh", kind="refresh")
    settled = _settled(
        refresh, references=[dict(pending["parent"], attempt_id="new")], runs=[result["execution"]]
    )
    screening.record_settlement(tmp_path, plan, settled)
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.lineage_head_id == "new"
    assert not engine.to_dict()["anchors"][-1]["components"]["cuda_graph_hit"]


@pytest.mark.parametrize("concurrency", [1, 2, 3, 4, 8, 16])
def test_matrix_steps_preserve_token_counts_and_concurrency(concurrency):
    from inferrsi.harness.evaluator._s4_matrix import matrix
    from inferrsi.harness.executor.serving.gpu_s1.workload import matrix_latency

    config = _gpu_settings()
    config["sampling"] = {"s4": {"profile": "mixed", "concurrency": concurrency}}
    policy = screening.resolve_policy(config)
    steps = screening._policy_steps(policy)
    assert max(len(step.lengths) for step in steps) == concurrency
    groups = screening.matrix_steps(json.loads(json.dumps(policy))["_matrix"])
    for request in matrix("mixed"):
        assert sum(groups[request.kind].values()) == pytest.approx(request.output_tokens)
    assert matrix_latency(groups, dict.fromkeys(steps, 5.0)) == pytest.approx(5)
    config["gpu_screening"] = {"steps": [{"phase": "decode", "lengths": [12]}]}
    assert len(screening._policy_steps(screening.resolve_policy(config))) == 1


def test_scheduler_matrix_prices_waiting_and_decode_only_for_complete_work():
    from inferrsi.harness.evaluator._s4_matrix import matrix
    from inferrsi.harness.executor.serving.gpu_s1.workload import scheduler_latency

    config = {"profile": "short", "concurrency": 1}
    requests = matrix("short")
    window = {
        "requests": [
            {"prompt": r.ordinal, "length": r.input_tokens // (2 if r.kind == "P" else 1)}
            for r in requests
        ]
    }
    timeline = [(i + 1, 1.0, [i]) for i in range(len(requests))]
    decode = {r.kind: 10 for r in requests}
    assert scheduler_latency(config, window, timeline, decode) == pytest.approx(11)
    config["concurrency"] = 4
    assert scheduler_latency(config, window, timeline, decode) > 11
    assert scheduler_latency(config, window, timeline[:-1], decode) is None


@requires_genz
def test_deployment_and_kernel_artifacts_are_compared_as_data(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    del policy["graph"]
    before = tmp_path / pending["parent"]["path"]
    after = tmp_path / pending["path"] / "candidate"
    (after / "model.py").write_bytes((before / "model.py").read_bytes())
    policy["deployment"] = {"entry": "deployment.json"}
    (before / "deployment.json").write_text('{"cuda_graph":true}')
    (after / "deployment.json").write_text('{"cuda_graph":false}')
    screening.predict(tmp_path, plan, pending)
    report = _read_private(tmp_path, "r01", "s1")["s1"]
    assert report["track"] == "config" and report["relative_change"] > 0
    del policy["deployment"]
    policy["kernel"] = {"entry": "sample.ptxas"}
    (before / "sample.ptxas").write_text("Used 20 registers, 0 bytes spill stores")
    (after / "sample.ptxas").write_text("Used 28 registers, 16 bytes spill stores")
    screening.begin(tmp_path, plan, dict(pending, attempt_id="r02"), ["R1_kernel"])
    report = _read_private(tmp_path, "r02", "s1")["s1"]
    assert report["track"] == "kernel" and report["resource_delta"]["n_regs"] == 8
    assert report["reason"] == "increased_spills" and report["advice"] == "unknown"


@requires_genz
def test_large_graph_parser_timeout_preserves_attempt_budget(gpu_task, tmp_path, monkeypatch):
    plan, _, pending, _, _ = gpu_task
    source = tmp_path / pending["path"] / "candidate/model.py"
    source.write_text("def f(x): return x.clone()\n" * 10000)

    def timeout(cmd, *, timeout, **kwargs):
        assert 0 < timeout <= 1.0
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", timeout)
    screening.predict(tmp_path, plan, pending, deadline=time.time() + 1)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["reason"] == "deadline"


@requires_genz
def test_large_model_after_128_files_and_symlink_guard(gpu_task, tmp_path):
    plan, _, pending, policy, _ = gpu_task
    del policy["graph"]
    before = tmp_path / pending["parent"]["path"]
    after = tmp_path / pending["path"] / "candidate"
    for root in (before, after):
        for i in range(130):
            (root / f"a{i}.py").write_text("n = 1")
        model = root / "model.py"
        model.write_text("#" + "x" * 65536 + "\n" + model.read_text())
    screening.predict(tmp_path, plan, pending)
    assert _read_private(tmp_path, "r01", "s1")["s1"]["layer_edits"]["clone"] == -1
    try:
        (after / "alias.py").symlink_to(before / "model.py")
    except OSError:
        pytest.skip("Symbolic links unavailable")
    with pytest.raises(ValueError):
        screening._read(after, "alias.py")
    with pytest.raises(ValueError):
        screening._read(after, "../model.py")
    policy["hf_config_path"] = str(after / "alias.py")
    assert screening.resolve_policy(plan["evaluation_settings"]) is None


@pytest.mark.skipif(sys.platform != "linux", reason="S4 service isolation requires Linux")
@requires_genz
def test_multistage_box_keeps_scheduler_feedback_out_of_static_calibration(tmp_path, monkeypatch):
    from tests.harness import test_s4

    leases = tmp_path / "leases"
    monkeypatch.setenv("INFERRSI_BOX_LEASE_DIR", str(leases))
    monkeypatch.setattr(test_s4, "settings", _gpu_settings)
    root, candidate = box._formal_box_screening_campaign(tmp_path, "s4")
    try:
        base = json.loads((root / "state.json").read_bytes())["attempts"][0]
        path = screening._adaptive_path(root, base)
        engine = AdaptiveS1Engine.load(path)
        assert engine.baseline_calibration.anchor_count == 0
        assert engine.des_state["references"][0]["samples"]
        for number, delay in enumerate((500, 70), start=1):
            box._commit_engine(candidate, f"1 + value, {delay}", "scheduler")
            completed, _ = box._run_round_cli(root, candidate, leases)
            assert completed.returncode == 0, completed.stderr
            row = json.loads((root / "state.json").read_bytes())["attempts"][-1]
            doc = _read_private(root, row["attempt_id"], "s1")
            hot = number == 2
            assert row["execution"]["resident"]["reused"] is hot
            assert doc["startup"] == ("hot" if hot else "cold")
            assert doc["s1"]["reason"] == ("hot_switch" if hot else "driver_incompatible")
            if not hot:
                assert doc["s1"]["buckets"] == ["R2_scheduler"]
            fb = _read_private(root, row["attempt_id"], "feedback")
            assert fb["promoted"] is hot
            assert (fb["actual_relative_change"] < 0) is hot
            assert fb["buckets"]["D"]["tpot"] > 0
            engine = AdaptiveS1Engine.load(path)
            # A hot switch can promote code whose behavior no deployment record can reproduce.
            assert engine.des_state["revision"] == 1
            assert [r["attempt_id"] for r in engine.des_state["references"]] == [base["attempt_id"]]
            assert engine.lineage_head_id == (row if hot else base)["attempt_id"]
    finally:
        box.retire_resident_box(root)


@pytest.mark.parametrize("failure", ["absent", "blocked", "no_spec"])
def test_missing_gpu_s1_extra_skips_cleanly_like_mindie(gpu_task, tmp_path, monkeypatch, failure):
    plan, base, pending, _, case = gpu_task
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        if name != "GenZ":
            return real_find_spec(name, *args, **kwargs)
        if failure == "blocked":
            raise ModuleNotFoundError("GenZ disabled by the import hook")
        return None

    if failure == "no_spec":
        monkeypatch.setitem(sys.modules, "GenZ", SimpleNamespace(__spec__=None))
    else:
        monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    settings = json.loads(json.dumps(plan["evaluation_settings"]))
    validate_gpu_screening(settings)

    prepared = prepare.prepare(settings, case)
    assert prepared["unavailable"] == "missing_gpu_s1_extra"
    assert prepared["table"] == []
    anchored = prepare.prepare(
        settings, dict(case, history={}, step_anchors=[dict(step=case["steps"][0], observed_ms=10)])
    )
    assert anchored["unavailable"] == "missing_gpu_s1_extra"
    assert anchored["step_anchors"][0]["observed_ms"] == 10

    screening.record_settlement(tmp_path, plan, _settled(base))
    assert not (tmp_path / ".private/gpu_s1/adaptive").exists()

    screening.predict(tmp_path, plan, pending)
    doc = _read_private(tmp_path, "r01", "s1")
    assert doc["s1"] == {"status": "skipped", "reason": "missing_gpu_s1_extra"}
    assert all(row.get("consumers") == 0 for row in account.report(tmp_path)["attempts"])

    auto_root = tmp_path / "auto"
    auto_plan = json.loads(json.dumps(plan))
    auto_plan["evaluation_settings"].pop("gpu_screening", None)
    screening.predict(auto_root, auto_plan, pending)
    auto_doc = _read_private(auto_root, "r01", "s1")
    assert auto_doc["s1"] == {"status": "skipped", "reason": "missing_gpu_s1_extra"}
    assert account.report(auto_root)["attempts"] == []


def test_genz_only_sku_defers_hardware_lookup_until_prediction(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "Systems.system_configs", None)
    monkeypatch.setattr(screening, "backend_available", lambda: True)
    settings = _gpu_settings()
    settings["conditions"]["effective_config"]["gpu_sku"] = "NVIDIA GH200"
    settings["gpu_screening"] = {
        "sku": "GH200",
        "history": {"cold": [100.0]},
        "metric_steps": {"a": {"phase": "prefill", "lengths": [17]}},
    }
    validate_gpu_screening(settings)
    plan = dict(candidate_name="candidate", evaluation_settings=settings)
    base = dict(kind="baseline", attempt_id="base", conditions=settings["conditions"], path="base")
    screening.record_settlement(tmp_path, plan, _settled(base, measurements={"values": {"a": 8}}))
    assert account.report(tmp_path)["baseline_calibrations"][0]["status"] == "pending"
    pending = dict(base, kind="round", attempt_id="retry", parent=base, path="round")
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    assert _read_private(tmp_path, "retry", "s1")["s1"]["reason"] == "unavailable_gpu_s1_backend"

    for mismatch in ("GB200", "unknown"):
        settings["gpu_screening"]["sku"] = mismatch
        with pytest.raises(ValueError, match="Invalid or incompatible"):
            validate_gpu_screening(settings)


@requires_genz
@pytest.mark.parametrize("sku", ["GH200", "GB200", "B100"])
def test_genz_hardware_table(sku):
    hardware = get_hardware_spec(f"NVIDIA {sku}")
    assert hardware.sku == sku and hardware.bf16_tflops > 0


@pytest.mark.parametrize("chunk, prefix", [(False, True), (True, False)])
def test_scheduler_launch_and_effective_limits_are_separate_from_client_concurrency(chunk, prefix):
    from inferrsi.harness.executor.serving.gpu_s1 import DeploymentSpec, SchedulerSpec

    args = [
        "--max-num-seqs=4",
        "--max-num-batched-tokens",
        "2048",
        "--long-prefill-token-threshold=256",
        "--no-async-scheduling",
        "--enable-chunked-prefill" if chunk else "--no-enable-chunked-prefill",
        "--enable-prefix-caching" if prefix else "--no-enable-prefix-caching",
    ]
    config = {"hardware_profile": {"serve_args": args}, "max_num_batched_tokens": 1024}
    dep = gpu_worker.parse_deployment(dict(model="qwen3-8b", sku="generic", **config))
    assert dep.scheduler == SchedulerSpec(4, 1024, 256, chunk, prefix, False)
    assert DeploymentSpec.from_dict(json.loads(json.dumps(dep.to_dict()))) == dep
    with pytest.raises(ValueError):
        gpu_worker.parse_deployment(
            dict(model="qwen3-8b", sku="generic", **config, max_num_seqs=True)
        )


@pytest.mark.parametrize("value", [None, [True, 1], [0, 1], [1, -2], [1, 2, 3], "untrusted"])
def test_invalid_sandbox_limits_never_reach_des(monkeypatch, value):
    from inferrsi.harness.executor.serving.gpu_s1 import SchedulerSpec
    from inferrsi.harness.executor.serving.gpu_s1._sched_sandbox import read_limits

    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **kw: [value])
    with pytest.raises(ValueError, match="driver_incompatible"):
        read_limits(b"raise RuntimeError", SchedulerSpec(), deadline=time.monotonic() + 1)


def _matrix_task(gpu_task):
    plan, base, pending, _, _ = gpu_task
    settings = plan["evaluation_settings"]
    settings.update(
        objectives=[
            dict(
                id="rate",
                scenario="text",
                key="geomean_e2e_rate",
                aggregate="mean",
                direction="maximize",
                threshold_type="relative_percent",
                gain_threshold=3,
                parent_regression_limit=3,
            )
        ],
        ranking=["rate"],
        sampling=dict(s4=dict(profile="mixed", concurrency=4, top_k=5)),
        gpu_screening=dict(history={"cold": [100]}, deployment={"entry": "deployment.json"}),
    )
    values = {"values": {"rate": 1}}
    pending["parent"]["measurements"] = values
    pending["initial"] = pending["parent"]
    return plan, base, pending, settings


@requires_genz
@pytest.mark.skipif(
    not os.getenv("INFERRSI_TEST_TORCH_SITE_PACKAGES"),
    reason="requires an isolated PyTorch environment",
)
def test_matrix_graph_route_confirms_a_live_branch_in_isolation(gpu_task, tmp_path):
    plan, _, pending, settings = _matrix_task(gpu_task)
    settings["gpu_screening"].update(
        graph=dict(
            entry="model.py",
            fake_tensor=dict(site_packages=os.environ["INFERRSI_TEST_TORCH_SITE_PACKAGES"]),
        ),
        history={"cold": [240]},
    )
    validate_gpu_screening(settings)
    for name, body in (
        ("base", "return x"),
        ("r01", "return x.cpu() if x.is_cuda and x.dtype == torch.bfloat16 else x"),
    ):
        directory = tmp_path / "attempts" / name / "candidate"
        (directory / "deployment.json").write_text('{"cuda_graph":true}')
        (directory / "model.py").write_text(f"raise RuntimeError()\ndef forward(x):\n    {body}\n")
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["analysis_mode"] == "fake_tensor" and result["track"] == "graph"
    assert result["tier"] == "tier_a_cliff" and result["advice"] == "regression"


@requires_genz
def test_round_zero_anchors_are_reused_once_per_matrix_fit(gpu_task, tmp_path, monkeypatch):
    from inferrsi.harness.executor.serving.gpu_s1 import des_screening

    plan, base, pending, settings = _matrix_task(gpu_task)
    case = dict(
        gpu_task[-1], deployment={"entry": "deployment.json"}, calibration={"step_host_ms": 0.4}
    )
    deployment = gpu_worker.parse_deployment(gpu_task[3]["identity"])
    probe = dict(
        deployment=deployment.to_dict(),
        device="NVIDIA GeForce RTX 4060 Laptop GPU",
        elapsed_seconds=7,
        measurements=[
            dict(
                step=case["steps"][1],
                capture_width=width,
                samples=[dict(device_ms=elapsed, host_ms=20) for elapsed in (6, 70, 5)],
            )
            for width in (0, 2)
        ],
    )
    case["step_anchors"] = [dict(step=case["steps"][0], observed_ms=40)]
    del case["steps"]
    start = time.monotonic()
    policy = settings["gpu_screening"] = prepare.prepare(settings, case, probe=probe)
    assert 7 <= policy["preparation_seconds"] <= 7 + (time.monotonic() - start)
    validate_gpu_screening(settings)
    assert policy["calibration"]["step_host_ms"] == 0.4
    assert policy["calibration"]["anchor_count"] == 3
    assert [a["observed_ms"] for a in policy["step_anchors"]] == [40, 6, 6]
    assert "steps" not in policy and not policy["table"]
    assert "host_ms" not in json.dumps(policy["step_anchors"])
    model = tmp_path / "attempts/base/candidate/model.py"
    shutil.copyfile(model, tmp_path / "attempts/r01/candidate/model.py")
    for name, sizes in (("base", [1, 2, 4]), ("r01", [1, 4])):
        path = tmp_path / "attempts" / name / "candidate/deployment.json"
        path.write_text(json.dumps({"cudagraph_capture_sizes": sizes}))
    binding = {"attempt_id": "base"}
    samples = {k: dict(ttft=50, tpot=7, e2e=360) for k in ("S", "M", "P", "X", "H1", "H2", "D")}
    receipt = dict(binding=binding, scenarios={"text": samples}, s4={"complete": True})
    steps = [dict(id="measure-001", status="completed", result=receipt)]
    screening.record_settlement(
        tmp_path, plan, _settled(base, binding=binding, steps=steps, s4_mode="matrix")
    )
    fit_des = des_screening.fit_des

    def refit(observations, config, prior, **kwargs):
        assert prior == des_screening.CalibrationProfile(step_host_ms=0.4)
        assert sum(len(o.anchors) for o in observations) == 3
        return fit_des(observations, config, prior, **kwargs)

    monkeypatch.setattr(des_screening, "fit_des", refit)
    screening.begin(tmp_path, plan, pending, [])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["fit_published"]
    assert result["calibration"]["anchor_count"] == 2 * len(samples) + 3
    assert result["calibration"]["step_host_ms"] == 0.4
    refresh = dict(kind="refresh", conditions=dict(base["conditions"], id="new"))
    refreshed = screening._settings(plan, refresh)["gpu_screening"]
    assert not {"step_anchors", "calibration", "calibration_prior"}.intersection(refreshed)
    assert policy["step_anchors"]


def test_unprepared_anchors_cannot_cross_a_deployment_refresh(gpu_task):
    plan, base, _, _, case = gpu_task
    settings = plan["evaluation_settings"]
    policy = settings["gpu_screening"] = dict(
        step_anchors=[dict(step=case["steps"][1], observed_ms=2)],
        calibration={"step_host_ms": 0.4},
    )
    with pytest.raises(ValueError, match="prepare.py"):
        validate_gpu_screening(settings)
    config = dict(base["conditions"]["effective_config"], enforce_eager=True)
    refresh = dict(kind="refresh", conditions=dict(base["conditions"], effective_config=config))
    fresh = screening._settings(plan, refresh)
    validate_gpu_screening(fresh)
    assert not {"step_anchors", "calibration"}.intersection(fresh["gpu_screening"])
    assert policy["step_anchors"]


def test_pending_conditional_forecast_cannot_enter_physical_diagnostics():
    from inferrsi.harness.executor.serving.gpu_s1 import des_screening

    model = dict(
        mean_log=0.2,
        observed_mean_log=0.33,
        variance=0.009,
        calibrated_variance=0.005,
        advice="regression",
    )
    prediction = dict(
        reason="ok",
        parent_id="base",
        track="scheduler",
        calibration_version=3,
        surrogate={"prefill_attention": "causal"},
        models={"M0": model, "M1": {}, "M2": {}},
    )
    state = {}
    des_screening._observe(state, {"parent": {"attempt_id": "base"}}, prediction, 0.3)
    assert "diagnostics" not in state


@requires_genz
def test_matrix_prediction_refits_after_settlement_and_reuses_only_matching_parent(
    gpu_task, tmp_path, monkeypatch
):
    from inferrsi.harness.executor.serving.gpu_s1 import des_screening
    from inferrsi.harness.records.artifact_primitives import file_lock

    plan, base, pending, settings = _matrix_task(gpu_task)
    paths = [tmp_path / "attempts" / name / "candidate" for name in ("base", "r01")]
    for directory, sizes in zip(paths, ([1, 2, 4], [1, 2])):
        (directory / "deployment.json").write_text(json.dumps({"cudagraph_capture_sizes": sizes}))
    binding = {"attempt_id": "base"}
    samples = {k: dict(ttft=50, tpot=7, e2e=360) for k in ("S", "M", "P", "X", "H1", "H2", "D")}
    receipt = dict(binding=binding, scenarios={"text": samples}, s4={"complete": True})
    steps = [dict(id="measure-001", status="completed", result=receipt)]
    settled = _settled(base, binding=binding, steps=steps, s4_mode="matrix")
    with file_lock(tmp_path / ".session.lock"), monkeypatch.context() as m:
        m.setattr(des_screening, "simulate", lambda *a, **kw: pytest.fail("DES under lock"))
        m.setattr(des_screening, "fit_des", lambda *a, **kw: pytest.fail("fit under lock"))
        screening.record_settlement(tmp_path, plan, settled)
        screening.record_settlement(tmp_path, plan, settled)
    path = screening._adaptive_path(tmp_path, base)
    state = json.loads(path.read_bytes())
    assert state["schema_version"] == 3 and state["scope"]["protocol_id"] == settings["protocol_id"]
    assert state["des_state"]["revision"] == 1 and not state["anchors"]
    state["live_calibration"].update(alpha_req_start_ms=123, beta_memory=5.0)
    # A checkpoint from the comparison branch may contain obsolete residual pairs.
    state["des_state"]["evolution"] = {"config": {"pairs": [{"version": 1}], "history": []}}
    path.write_text(json.dumps(state))
    fit_des = des_screening.fit_des

    def refit(observations, config, prior, **kwargs):
        assert prior == des_screening.CalibrationProfile()
        return fit_des(observations, config, prior, **kwargs)

    with file_lock(tmp_path / ".session.lock"), monkeypatch.context() as m:
        m.setattr(des_screening, "fit_des", refit)
        screening.begin(tmp_path, plan, pending, [])
    original = _read_private(tmp_path, "r01", "s1")
    first = original["s1"]
    assert first["fit_published"] and not first["parent_cache_hit"]
    assert first["calibration_version"] == 1 and first["mode"] == "0"
    assert first["active_expert"] == "M0"
    assert set(first["models"]) == {"M0"}
    assert not {"left", "right", "parent_deployment"} & first.keys()
    assert "reprice_seconds" not in first["timings"]
    model = first["models"]["M0"]
    assert model["training_pairs"] == 0
    assert model["relative_change"] == first["relative_change"] == first["phys_relative_change"]
    assert model["mean_log"] == pytest.approx(math.log(first["candidate_ms"] / first["parent_ms"]))
    checkpoint = json.loads(path.read_bytes())
    assert "evolution" not in checkpoint["des_state"]
    assert checkpoint["des_state"]["fitted_revision"] == 1
    assert checkpoint["live_calibration"] == first["calibration"]
    assert first["stats"]["cg_hit_rate"] < first["parent_stats"]["cg_hit_rate"]
    assert first["predicted_buckets"].keys() == samples.keys()
    screening.begin(tmp_path, plan, dict(pending, attempt_id="r02"), [])
    other = _read_private(tmp_path, "r02", "s1")["s1"]
    assert other["parent_cache_hit"] and other["relative_change"] == first["relative_change"]
    assert "fit_seconds" not in other["timings"]
    for verdict, quality in (("INCONCLUSIVE", True), ("FAIL", False), ("PASS", None)):
        record = _settled(pending, selected=True, binding=binding, steps=steps)
        record["assessment"].update(verdict=verdict, quality_passed=quality)
        screening.record_settlement(tmp_path, plan, record)
    assert not screening._path(tmp_path, pending, "feedback").exists()
    assert "diagnostics" not in json.loads(path.read_bytes())["des_state"]
    screening.record_settlement(
        tmp_path,
        plan,
        _settled(
            pending,
            selected=True,
            binding=binding,
            steps=steps,
            measurements={"values": {"rate": 1.2}},
            s4_mode="matrix",
        ),
    )
    assert _read_private(tmp_path, "r01", "s1") == original
    state = json.loads(path.read_bytes())
    assert state["des_state"]["revision"] == 2
    assert state["des_state"]["fitted_revision"] == 1
    data = state["des_state"]["diagnostics"]["config"]
    assert set(data) == {"observed_rounds", "history"} and data["observed_rounds"] == 1
    (observation,) = data["history"]
    assert observation["version"] == 1 and observation["mean_log"] == model["mean_log"]
    assert observation["actual_log"] == pytest.approx(math.log(1 / 1.2))
    screening.begin(tmp_path, plan, dict(pending, attempt_id="r03"), [])
    latest = _read_private(tmp_path, "r03", "s1")["s1"]
    assert latest["calibration_version"] == 2
    assert set(latest["models"]) == {"M0"}
    assert latest["models"]["M0"]["window"]["n"] == 0
    assert latest["relative_change"] == latest["phys_relative_change"]
    assert "reprice_seconds" not in latest["timings"]
    updated = json.loads(path.read_bytes())["des_state"]
    assert updated["diagnostics"]["config"] == data and "evolution" not in updated
    assert _read_private(tmp_path, "r01", "s1") == original
    assert len(path.read_text().splitlines()) == 1
    assert all(v >= 0 for v in _read_private(tmp_path, "r01", "feedback")["timings"].values())

    # A retained rectangular-attention checkpoint needs a fresh fit. A failed
    # publication must not leak stale diagnostics or trigger a retry mid-holdout.
    old = json.loads(path.read_bytes())
    del old["des_state"]["prefill_attention"]
    path.write_text(json.dumps(old))
    with monkeypatch.context() as m:
        m.setattr(des_screening, "publish_fit", lambda *a, **kw: False)
        screening.predict(tmp_path, plan, dict(pending, attempt_id="r04"))
        m.setattr(
            des_screening, "fit_des", lambda *a, **kw: pytest.fail("refit inside frozen cohort")
        )
        screening.predict(tmp_path, plan, dict(pending, attempt_id="r05"), freeze_calibration=True)
    for attempt in ("r04", "r05"):
        frozen = _read_private(tmp_path, attempt, "s1")["s1"]
        assert frozen["calibration_version"] == 0
        assert frozen["models"]["M0"]["window"]["n"] == 0
    screening.predict(tmp_path, plan, dict(pending, attempt_id="r06"))
    restored = json.loads(path.read_bytes())["des_state"]
    assert restored["prefill_attention"] == "causal" and "diagnostics" not in restored
    assert restored["fitted_revision"] == 2


@requires_genz
def test_explicit_static_window_precedes_r2_and_preserves_no_divergence(
    gpu_task, tmp_path, monkeypatch
):
    plan, _, pending, settings = _matrix_task(gpu_task)
    window = {"entry": "vllm/v1/core/sched/policy.py"}
    settings["gpu_screening"] = {"window": window, "history": {"cold": [100]}}
    validate_gpu_screening(settings)
    for name in ("base", "r01"):
        path = tmp_path / "attempts" / name / "candidate" / window["entry"]
        path.parent.mkdir(parents=True)
        path.write_text("raise RuntimeError('candidate code is isolated')")
    responses = iter(([4096, 4096], [4096, 4096], [4096, 4096], [2048, 128], None))

    def replay(source, calls, *, deadline):
        assert b"limits()" in source and calls == [[]]
        return [next(responses)]

    monkeypatch.setattr(artifact_sandbox, "replay", replay)
    for i, reason in enumerate(("no_schedule_divergence", "ok", "driver_incompatible")):
        attempt = dict(pending, attempt_id=f"limits-{i}")
        screening.begin(tmp_path, plan, attempt, ["R2_scheduler"])
        result = _read_private(tmp_path, attempt["attempt_id"], "s1")["s1"]
        assert result["track"] == "scheduler" and result["reason"] == reason
        if i < 2:
            assert result["mode"] == "1A"
        if i == 0:
            assert result["relative_change"] == 0 and result["advice"] == "unknown"
            assert all(m["advice"] == "unknown" for m in result["models"].values())
        if i == 1:
            assert result["stats"]["steps"] > result["parent_stats"]["steps"]
        if i == 2:
            assert result["status"] == "inconclusive" and result["advice"] == "unknown"


@requires_genz
def test_static_schedule_still_prices_changed_device_costs(gpu_task, tmp_path, monkeypatch):
    plan, _, pending, settings = _matrix_task(gpu_task)
    settings["gpu_screening"]["window"] = {"entry": "policy.py"}
    validate_gpu_screening(settings)
    for name, enabled in (("base", True), ("r01", False)):
        directory = tmp_path / "attempts" / name / "candidate"
        (directory / "deployment.json").write_text(json.dumps({"cuda_graph": enabled}))
        (directory / "policy.py").write_text("def limits(): return [4096, 4096]")
    monkeypatch.setattr(artifact_sandbox, "replay", lambda *a, **kw: [[4096, 4096]])
    screening.begin(tmp_path, plan, pending, ["R4_loader_infra"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["mode"] == "1A" and result["status"] == "completed"
    assert result["phys_relative_change"] > 0
    assert result["reason"] == "ok"


def test_scheduler_inputs_are_explicit_and_bounded(tmp_path):
    assert not sandbox.dynamic(b'"""\ndef decide_step(state): ...\n"""\ndef limits(): return 1, 1')
    assert sandbox.dynamic(b"def decide_step (state): return [1, 1]")
    assert sandbox.dynamic(b"decide_step = lambda state: [1, 1]")
    assert sandbox.dynamic(b"decide_step: object = policy")
    deps = tmp_path / "dist-packages"
    for package in ("vllm", "torch"):
        (deps / package).mkdir(parents=True)
        (deps / package / "__init__.py").touch()
    assert sandbox.dependencies({"site_packages": str(deps)}, check=True) == deps
    site = tmp_path / "site-packages"
    site.symlink_to(tmp_path)
    for driver in (
        {"site_packages": str(site)},
        {"site_packages": "/"},
        {"site_packages": "site-packages"},
        {"site_packages": "/env/site-packages", "python": "/other/python"},
    ):
        with pytest.raises(ValueError, match="driver_incompatible"):
            sandbox.dependencies(driver)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux sandbox")
def test_scheduler_preflight_distinguishes_isolation_failure(monkeypatch):
    from inferrsi.harness.executor.serving.s1_common import replay as _sandbox

    monkeypatch.setattr(_sandbox, "_command", lambda *args: ["/bin/false"])
    with pytest.raises(artifact_sandbox.SandboxUnavailable), sandbox.endpoint(time.monotonic() + 2):
        pytest.fail("failed isolation reached candidate binding")


def test_scheduler_route_rejects_unmodeled_r2_with_deployment():
    entry = "vllm/model_loader/deployment.json"
    files = {entry: ["R4_loader_infra"], "vllm/v1/core/sched/request_queue.py": ["R2_scheduler"]}
    with pytest.raises(sandbox.DriverError):
        sandbox.route(None, entry, True, files, {}, None, time.monotonic() + 2)
    assert (
        sandbox.route(None, entry, True, {entry: ["R2_scheduler"]}, {}, None, time.monotonic() + 2)
        is None
    )


def test_scheduler_host_cost_filters_jitter_and_preserves_signed_shifts():
    parent = dict(schedule_ms=0.06, schedule_mad_ms=0.005)
    for shift, expected in ((0.02, 0), (0.25, 0.25), (-0.05, -0.05)):
        candidate = dict(parent, schedule_ms=parent["schedule_ms"] + shift)
        assert screening.des_screening._schedule_delta(parent, candidate) == pytest.approx(expected)


def _scheduler_case(gpu_task, tmp_path, path, parent, candidate, **policy):
    plan, _, pending, settings = _matrix_task(gpu_task)
    settings["conditions"]["effective_config"]["max_num_seqs"] = 4
    settings["gpu_screening"] = dict(history={"cold": [900]}, **policy)
    pending["evaluation_deadline"] = time.time() + 120
    validate_gpu_screening(settings)
    for name, source in (("base", parent), ("r01", candidate)):
        entry = tmp_path / "attempts" / name / "candidate" / path
        entry.parent.mkdir(exist_ok=True, parents=True)
        entry.write_bytes(source)
    return plan, pending


@requires_genz
@pytest.mark.parametrize("config_only", [False, True])
def test_promoted_scheduler_remains_routed_on_rollback(
    gpu_task, tmp_path, monkeypatch, config_only
):
    from inferrsi.harness.evaluator import _l1_timing

    path = sandbox.SCHEDULER
    plan, pending = _scheduler_case(gpu_task, tmp_path, path, b"", b"")
    pending["parent"] = dict(pending["parent"], kind="round", attempt_id="promoted")
    (tmp_path / ".private").mkdir(exist_ok=True)
    files = {"deployment.json": ["R4_loader_infra"]} if config_only else {}
    labels = ["R4_loader_infra"] if config_only else []
    for aid, route in (("promoted", {path: ["R2_scheduler"]}), ("r01", files)):
        handoff = dict(
            attempt_id=aid, baseline_id="base", snapshot_id=aid, route={"file_buckets": route}
        )
        _l1_timing.evidence_path(tmp_path, aid, "l0").write_text(json.dumps({"handoff": handoff}))
    pending["pre_check"]["snapshot_id"] = "r01"
    admission = dict(attempt_id="r01", snapshot_id="r01", l1_plan={"matched_buckets": labels})
    _l1_timing.evidence_path(tmp_path, "r01", "admission").write_text(json.dumps(admission))
    observed = {}

    def capture(window, entry, routed, files, programs, driver, deadline):
        assert routed
        observed.update(files)
        raise sandbox.DriverError

    monkeypatch.setattr(sandbox, "route", capture)
    screening.predict(tmp_path, plan, pending)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "scheduler" and result["buckets"] == [*labels, "R2_scheduler"]
    assert observed == {path: ["R2_scheduler"], **files}


@requires_genz
@pytest.mark.skipif(not shutil.which("bwrap"), reason="requires Linux bubblewrap")
def test_dynamic_scheduler_refits_cold_baseline_and_bounds_partial_cache(gpu_task, tmp_path):
    path = "vllm/v1/core/sched/policy.py"
    plan, pending = _scheduler_case(
        gpu_task,
        tmp_path,
        path,
        b"decide_step = lambda s: [4096, 4096]",
        b"decide_step = lambda s: [4096, 1024]",
        window={"entry": path},
    )
    base = gpu_task[1]
    binding = {"attempt_id": "base"}
    samples = {k: dict(ttft=50, tpot=7, e2e=360) for k in ("S", "M", "P", "X", "H1", "H2", "D")}
    receipt = dict(binding=binding, scenarios={"text": samples}, s4={"complete": True})
    steps = [dict(id="measure-001", status="completed", result=receipt)]
    screening.record_settlement(tmp_path, plan, _settled(base, binding=binding, steps=steps))
    dep = gpu_worker.parse_deployment(
        screening.resolve_policy(plan["evaluation_settings"])["identity"]
    )
    cache = screening._physics_cache_path(tmp_path, pending)
    screening.StepCostOracle(dep, cache_path=cache).kv_capacity_blocks()
    assert not json.loads(cache.read_bytes())["surrogates"]

    # Use a fresh interpreter to exclude GenZ imports made by the test fixture.
    script = """
import json, sys, time
from pathlib import Path
from inferrsi.harness.executor.serving import _gpu_s1
root, plan, row, path = json.load(sys.stdin)
assert "GenZ" not in sys.modules
_gpu_s1.begin(Path(root), plan, dict(row, attempt_id="small"), ["R2_scheduler"],
              file_buckets=[path], deadline=time.time()+0.2, prewarm=True)
_gpu_s1.begin(Path(root), plan, row, ["R2_scheduler"], file_buckets=[path])
assert "GenZ" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        timeout=45,
        input=json.dumps([str(tmp_path), plan, pending, path]).encode(),
    )
    small = _read_private(tmp_path, "small", "s1")
    assert small["s1"]["reason"] == "insufficient_budget" and small["total_elapsed_seconds"] < 0.5
    doc = _read_private(tmp_path, "r01", "s1")
    result = doc["s1"]
    assert result["reason"] == "ok" and result["mode"] == "1B", result
    assert result["fit_published"] and result["calibration_version"] == 1
    assert doc["elapsed_seconds"] <= sandbox.STEP_BUDGET
    assert doc["driver_preparation_seconds"] >= result["timings"]["fit_seconds"] > 0


@requires_genz
@pytest.mark.skipif(not shutil.which("bwrap"), reason="requires Linux bubblewrap")
def test_dynamic_scheduler_persists_per_endpoint_and_rejects_bad_or_stalled_steps(
    gpu_task, tmp_path
):
    path = "vllm/v1/core/sched/policy.py"
    source = b"""import os
step = 0
def decide_step(state):
    global step
    assert not os.path.exists('/deps') and not os.path.exists('/home')
    assert step == state['step']
    step += 1
    return [4096, 4096]
"""
    plan, pending = _scheduler_case(
        gpu_task,
        tmp_path,
        path,
        source,
        source,
        window=dict(entry=path),
    )
    screening.begin(tmp_path, plan, dict(pending, attempt_id="unrouted"), ["R2_scheduler"])
    assert _read_private(tmp_path, "unrouted", "s1")["s1"]["reason"] == "driver_incompatible"
    for i, (body, expected) in enumerate(
        [
            (b"return [4096, 4096]", "no_schedule_divergence"),
            (b"return [4096, 1024]", "ok"),
            (b"return [True, 1]", "driver_incompatible"),
            (b"raise RuntimeError", "driver_incompatible"),
            (b"return 'x' * 70000", "driver_incompatible"),
            (b"while True: pass", "deadline"),
        ]
    ):
        aid = f"dynamic-{i}"
        (tmp_path / pending["path"] / "candidate" / path).write_bytes(
            source.replace(b"return [4096, 4096]", body)
        )
        screening.begin(
            tmp_path,
            plan,
            dict(pending, attempt_id=aid),
            ["R2_scheduler"],
            file_buckets=[path],
        )
        doc = _read_private(tmp_path, aid, "s1")
        result = doc["s1"]
        assert result["mode"] == "1B" and result["reason"] == expected, result
        assert doc["elapsed_seconds"] <= sandbox.STEP_BUDGET
        if i == 0:
            assert result["advice"] == "unknown" and not result["parent_cache_hit"]
        elif i == 1:
            assert result["parent_cache_hit"] and result["first_divergence"]["step"] == 0
            assert result["stats"]["steps"] > result["parent_stats"]["steps"]
        else:
            assert result["status"] == "inconclusive" and result["advice"] == "unknown"


@requires_genz
def test_scheduler_route_requires_evidence_and_controlled_dependencies(
    gpu_task, tmp_path, monkeypatch
):
    monkeypatch.setattr(sandbox, "endpoint", lambda *a, **kw: pytest.fail("unexpected import"))
    site = tmp_path / "site-packages"
    path = sandbox.SCHEDULER
    plan, pending = _scheduler_case(
        gpu_task,
        tmp_path,
        path,
        b"",
        b"raise RuntimeError",
        vllm_driver=dict(site_packages=str(site)),
    )
    for i, files in enumerate(
        ([path], [], ["scheduler.py"], [path, "vllm/v1/core/other.py"], {path: ["R3_model_graph"]})
    ):
        if i == 1:
            for package in ("vllm", "torch"):
                (site / package).mkdir(parents=True)
                (site / package / "__init__.py").touch()
        aid = f"missing-{i}"
        screening.begin(
            tmp_path, plan, dict(pending, attempt_id=aid), ["R2_scheduler"], file_buckets=files
        )
        assert _read_private(tmp_path, aid, "s1")["s1"]["reason"] == "driver_incompatible"
    settings = plan["evaluation_settings"]
    settings["gpu_screening"]["history"]["cold"] = [0.2]
    screening.begin(tmp_path, plan, pending, ["R2_scheduler"], file_buckets=[path])
    skipped = _read_private(tmp_path, pending["attempt_id"], "s1")["s1"]
    assert skipped["status"] == "skipped" and skipped["reason"] == "insufficient_budget"


@requires_genz
def test_scheduler_preparation_failures_keep_distinct_evidence(gpu_task, tmp_path, monkeypatch):
    site = tmp_path / "deps"
    for package in ("torch", "vllm"):
        (site / package).mkdir(parents=True)
        (site / package / "__init__.py").touch()
    path = sandbox.SCHEDULER
    plan, pending = _scheduler_case(
        gpu_task, tmp_path, path, b"", b"", vllm_driver=dict(site_packages=str(site))
    )
    plan["evaluation_settings"]["gpu_screening"]["history"]["cold"] = [30.0]

    def predict(aid):
        screening.begin(
            tmp_path, plan, dict(pending, attempt_id=aid), ["R2_scheduler"], file_buckets=[path]
        )
        return _read_private(tmp_path, aid, "s1")["s1"]

    def failed_start(*args, **kwargs):
        raise failure

    monkeypatch.setattr(sandbox, "endpoint", failed_start)
    failure = artifact_sandbox.SandboxUnavailable()
    assert predict("isolation")["reason"] == "cpu_isolation_unavailable"
    failure = sandbox.DriverError()
    assert predict("unsupported")["reason"] == "driver_incompatible"
    failure = TimeoutError()
    result = predict("r01")
    assert result["reason"] == "insufficient_budget"
    screening.record_settlement(
        tmp_path, plan, _settled(pending, measurements={"values": {"rate": 1}})
    )
    group = screening._series(tmp_path, pending)[2]
    assert "driver_import_seconds" not in group
    assert group["driver_start_lower_bound_seconds"]["2"] > 2.5
    monkeypatch.setattr(sandbox, "endpoint", lambda *a, **kw: pytest.fail("repeated startup"))
    assert predict("again")["reason"] == "insufficient_budget"
    screening._physics_cache_path(tmp_path, pending).with_suffix(".parent.json").write_text("{")
    assert predict("bad-cache")["reason"] == "unavailable_input"


@requires_genz
def test_scheduler_import_history_prevents_startup_on_short_budget(gpu_task, tmp_path, monkeypatch):
    site = tmp_path / "site-packages"
    for package in ("torch", "vllm"):
        (site / package).mkdir(parents=True)
        (site / package / "__init__.py").touch()
    path = sandbox.SCHEDULER
    plan, pending = _scheduler_case(
        gpu_task, tmp_path, path, b"", b"", vllm_driver=dict(site_packages=str(site))
    )
    history, groups, group = screening._series(tmp_path, pending)
    group["driver_import_seconds"] = [0.001, 5, 6]
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text(json.dumps(dict(groups=groups)))
    monkeypatch.setattr(sandbox, "endpoint", lambda *a, **kw: pytest.fail("unexpected import"))
    for i in (0, 1):
        aid = f"short-{i}"
        screening.begin(
            tmp_path,
            plan,
            dict(pending, attempt_id=aid),
            ["R2_scheduler"],
            file_buckets=[path],
            prewarm=bool(i),
            deadline=time.time() + 2,
        )
        result = _read_private(tmp_path, aid, "s1")["s1"]
        assert result["status"] == "skipped" and result["reason"] == "insufficient_budget"


@requires_genz
@pytest.mark.skipif(
    not os.environ.get("INFERRSI_TEST_VLLM_SITE_PACKAGES"),
    reason="requires an explicit vLLM V1 site-packages directory",
)
def test_real_scheduler_source_changes_the_s4_trajectory(gpu_task, tmp_path):
    from inferrsi.harness.evaluator import _l1_timing

    site = Path(os.environ["INFERRSI_TEST_VLLM_SITE_PACKAGES"])
    path = sandbox.SCHEDULER
    baseline = (site / path).read_bytes()
    line = b"token_budget = self.max_num_scheduled_tokens"
    assert baseline.count(line) == 1
    changed = baseline.replace(line, b"token_budget = min(1024, self.max_num_scheduled_tokens)")
    plan, pending = _scheduler_case(
        gpu_task,
        tmp_path,
        path,
        baseline,
        changed,
        vllm_driver=dict(site_packages=str(site)),
        prewarm_scheduler=True,
    )
    aid = pending["attempt_id"]
    buckets = ["R2_scheduler"]
    pending["pre_check"]["snapshot_id"] = aid
    handoff = dict(attempt_id=aid, snapshot_id=aid, baseline_id="base",
                   route={"file_buckets": {path: buckets}})
    admission = dict(attempt_id=aid, snapshot_id=aid, l1_plan={"matched_buckets": buckets})
    (tmp_path / ".private").mkdir(exist_ok=True)
    _l1_timing.evidence_path(tmp_path, aid, "l0").write_text(json.dumps({"handoff": handoff}))
    _l1_timing.evidence_path(tmp_path, aid, "admission").write_text(json.dumps(admission))
    screening.predict(tmp_path, plan, pending)
    doc = _read_private(tmp_path, pending["attempt_id"], "s1")
    result = doc["s1"]
    assert result["mode"] == "2" and result["reason"] == "ok", result
    assert result["driver_workers"] == 2
    assert result["parent_stats"]["schedule_ms"] > 0 and result["stats"]["schedule_ms"] > 0
    assert result["scheduler_module"] == path
    assert result["first_divergence"]["step"] == 0
    assert sum(n for _, n in result["first_divergence"]["candidate"]) == 1024
    assert result["stats"]["steps"] > result["parent_stats"]["steps"]
    assert doc["elapsed_seconds"] <= sandbox.STEP_BUDGET
    assert doc["driver_preparation_seconds"] >= result["timings"]["driver_import_seconds"] > 0
    (row,) = account.report(tmp_path, settings=plan["evaluation_settings"])["attempts"]
    assert row["s1_seconds"] == doc["driver_preparation_seconds"] + doc["elapsed_seconds"]
    assert row["s1_seconds"] == doc["total_elapsed_seconds"]
    assert row["first_divergence"] == result["first_divergence"]
    screening.record_settlement(
        tmp_path, plan, _settled(pending, measurements={"values": {"rate": 1}})
    )
    assert screening._series(tmp_path, pending)[2]["driver_import_seconds"] == [
        result["timings"]["driver_import_seconds"]
    ]
    # The retained module must define schedule itself, even if it can reuse a stock class.
    (tmp_path / pending["path"] / "candidate" / path).write_bytes(
        b"from vllm.v1.core.sched import scheduler as stock\nScheduler = stock.Scheduler\n"
    )
    with screening.prepare_scheduler(
        tmp_path, plan, pending, deadline=time.monotonic() + 80
    ) as warm:
        assert len(warm.workers) == 1
        screening.begin(
            tmp_path,
            plan,
            dict(pending, attempt_id="stock"),
            buckets,
            file_buckets=[path],
            prepared=warm,
        )
    rejected = _read_private(tmp_path, "stock", "s1")
    assert rejected["s1"]["status"] == "inconclusive"
    assert rejected["s1"]["reason"] == "driver_incompatible"
    assert rejected["elapsed_seconds"] <= sandbox.STEP_BUDGET
    assert "vllm.v1.core.sched.scheduler" not in sys.modules


def _matrix_graph_pair(gpu_task, root, expression, *, deployment=None, **policy):
    plan, _, pending, settings = _matrix_task(gpu_task)
    settings["gpu_screening"].update(policy)
    validate_gpu_screening(settings)
    for name, body in (("base", "x"), ("r01", expression)):
        directory = root / "attempts" / name / "candidate"
        config = deployment if name == "r01" and deployment else {"cuda_graph": True}
        (directory / "deployment.json").write_text(json.dumps(config))
        (directory / "model.py").write_text(f"def forward(x, flag):\n    return {body}\n")
    return plan, pending


@requires_genz
def test_matrix_deployment_keeps_des_on_default_l0_graph_fallback(gpu_task, tmp_path):
    from inferrsi.harness.evaluator._act_base import l0_gatekeeper as l0

    plan, pending = _matrix_graph_pair(gpu_task, tmp_path, "x", deployment={"cuda_graph": False})
    route, _, _ = l0.compute_route(tmp_path, {"deployment.json"}, l0.DEFAULT_ROUTER_POLICY)
    assert route.matched_buckets == ["R3_model_graph"]
    screening.begin(tmp_path, plan, pending, route.matched_buckets, file_buckets=route.file_buckets)
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "config" and result["mode"] == "0"
    assert set(result["models"]) == {"M0"} and result["surrogate"]


@requires_genz
@pytest.mark.parametrize("window", [False, True])
def test_matrix_graph_cliff_skips_unchanged_window_and_pricing(
    gpu_task, tmp_path, monkeypatch, window
):
    policy = {"window": {"entry": "policy.py"}} if window else {}
    plan, pending = _matrix_graph_pair(gpu_task, tmp_path, "x.cpu()", **policy)
    if window:
        for name in ("base", "r01"):
            path = tmp_path / "attempts" / name / "candidate" / "policy.py"
            path.write_text("def limits():\n    return (2048, 1024)\n")
    monkeypatch.setattr(
        screening.StepCostOracle, "predict_step", lambda *a, **kw: pytest.fail("priced hard cliff")
    )
    buckets = ["R3_model_graph"]
    screening.begin(tmp_path, plan, pending, buckets, file_buckets={"model.py": buckets})
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "graph" and result["tier"] == "tier_a_cliff"
    assert result["advice"] == "regression" and result.get("relative_change") is None


@requires_genz
def test_matrix_graph_risk_preserves_capacity_cliff(gpu_task, tmp_path):
    plan, pending = _matrix_graph_pair(
        gpu_task,
        tmp_path,
        "x.cpu() if flag else x",
        deployment={"gpu_memory_utilization": 0.1},
        graph={"entry": "model.py"},
    )
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["reason"] == "vram_oom_cliff"
    assert result["tier"] == "tier_a_cliff" and result["advice"] == "regression"
    (row,) = result["graph_diff"]["files"]
    assert row["tier"] == "tier_a_risk" and row["conditional_ops"] == ["cpu"]


@requires_genz
def test_matrix_graph_deadline_discards_late_estimates(gpu_task, tmp_path, monkeypatch):
    plan, pending = _matrix_graph_pair(gpu_task, tmp_path, "x.clone()")
    now = time.monotonic()

    def late_prediction(*args, **kwargs):
        nonlocal now
        now += 20
        return dict(
            status="completed", track="graph", relative_change=0.1, phys_relative_change=0.1
        )

    monkeypatch.setattr(screening.time, "monotonic", lambda: now)
    monkeypatch.setattr(screening, "_prediction", late_prediction)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["status"] == "inconclusive" and result["reason"] == "deadline"
    assert result["track"] == "graph"
    assert result.get("relative_change") is None and result.get("phys_relative_change") is None


@requires_genz
def test_graph_budget_checked_between_parent_and_candidate(gpu_task, tmp_path, monkeypatch):
    plan, pending = _matrix_graph_pair(gpu_task, tmp_path, "x.clone()")
    now = time.monotonic()
    calls = []

    def expensive_step(oracle, step, **kwargs):
        nonlocal now
        calls.append(step)
        now += 20

    monkeypatch.setattr(screening.time, "monotonic", lambda: now)
    monkeypatch.setattr(screening.StepCostOracle, "predict_step", expensive_step)
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert len(calls) == 1 and result["reason"] == "deadline"
    assert result["track"] == "graph" and result["graph_diff"]["files"]


@requires_genz
@pytest.mark.parametrize("timeout", [False, True])
def test_matrix_promoted_graph_records_s4_without_des_refit(
    gpu_task, tmp_path, monkeypatch, timeout
):
    def expire(*args, **kwargs):
        raise TimeoutError

    if timeout:
        monkeypatch.setattr(screening, "diff_graph_sources", expire)
    plan, pending = _matrix_graph_pair(
        gpu_task, tmp_path, "x.cpu() if flag else x", graph={"entry": "model.py"}
    )
    screening.begin(tmp_path, plan, pending, ["R3_model_graph"])
    result = _read_private(tmp_path, "r01", "s1")["s1"]
    assert result["track"] == "graph"
    assert result["reason"] == ("deadline" if timeout else "conditional_graph_hazard")
    binding = {"attempt_id": "r01"}
    samples = {k: dict(ttft=50, tpot=7, e2e=360) for k in ("S", "M", "P", "X", "H1", "H2", "D")}
    receipt = dict(binding=binding, scenarios={"text": samples}, s4={"complete": True})
    settled = _settled(
        pending,
        selected=True,
        binding=binding,
        steps=[dict(id="measure-001", status="completed", result=receipt)],
        measurements={"values": {"rate": 1.2}},
        s4_mode="matrix",
    )
    screening.record_settlement(tmp_path, plan, settled)
    feedback = _read_private(tmp_path, "r01", "feedback")
    assert feedback["promoted"] and feedback["buckets"] == samples
    assert feedback["actual_relative_change"] == pytest.approx(1 / 1.2 - 1)
    engine = AdaptiveS1Engine.load(screening._adaptive_path(tmp_path, pending))
    assert engine.lineage_head_id == "r01"
    assert not engine.des_state.get("references") and not engine.des_state.get("revision")
