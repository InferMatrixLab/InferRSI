"""Closed-loop GPU S1 calibration and numerical regression tests."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from inferrsi.harness.executor.serving.gpu_s1 import (
    AdaptiveS1Engine,
    AnchorSample,
    CalibrationProfile,
    DeploymentSpec,
    OpDeltaOverlay,
    S1Estimator,
    StepCostOracle,
    StepSpec,
    backend_available,
    diff_graph_sources,
    fit_calibration,
    get_hardware_spec,
    get_model_spec,
)

requires_genz = pytest.mark.skipif(not backend_available(), reason="requires inferrsi[gpu-s1]")


def test_legacy_model_ids_without_a_local_config():
    assert get_model_spec("meta-llama/Llama-3.1-8B-Instruct") == get_model_spec("llama3-8b")
    assert get_model_spec("deepseek-v3-0324").moe_intermediate_size == 2048
    assert get_model_spec("qwen3.5-35b-a3b").name == "qwen4-35b-a3b"


@requires_genz
def test_moe_residency_routing_and_context_are_conserved():
    dep = DeploymentSpec("qwen3-30b-a3b", "H100_SXM")
    oracle = StepCostOracle(dep)
    model = oracle.model
    short, long = [oracle.predict_step(StepSpec("decode", (n,))) for n in (16, 8192)]
    assert long.kv_memory_gb == pytest.approx(short.kv_memory_gb * 512)
    assert long.ms > short.ms
    assert 54 < short.weight_memory_gb < 60 and oracle.kv_capacity_blocks() > 0
    wide = StepCostOracle(dep, model=replace(model, moe_intermediate_size=1536))
    assert wide.predict_step(StepSpec("decode", (16,))).weight_memory_gb == pytest.approx(
        short.weight_memory_gb + 54
    )
    for tokens in (1, 8, 15, 16, 17, 31, 32):
        table, _ = oracle.backend._run_genz_df(StepSpec("prefill", (tokens,)))
        routed = table["Layer Name"].isin(["up+gate", "down"])
        macs = table.loc[routed, "Num ops (MFLOP)"].sum() * 1e6 / 2
        expected = 3 * model.hidden_size * model.moe_intermediate_size * model.num_experts_per_tok
        assert macs == pytest.approx(tokens * expected)
        row = oracle.predict_step(StepSpec("prefill", (tokens,)))
        assert row.total_flops >= 2 * macs * model.num_hidden_layers


@requires_genz
def test_ep_reuses_attention_ranks_and_accounts_for_shared_and_dense_layers():
    dep = DeploymentSpec("qwen3-30b-a3b", "H100_SXM", tp=2)
    step = StepSpec("decode", (32, 128))
    tp = StepCostOracle(dep)
    ep = StepCostOracle(replace(dep, ep=2))
    a, b = tp.predict_step(step), ep.predict_step(step)
    assert a.kv_memory_gb == b.kv_memory_gb
    assert a.op_breakdown_ms["attention"] == b.op_breakdown_ms["attention"]
    assert a.comm_ms != b.comm_ms
    with pytest.raises(ValueError, match="expert group"):
        StepCostOracle(replace(dep, ep=3)).predict_step(step)
    model = replace(ep.model, num_shared_experts=1, shared_expert_intermediate_size=512)
    shared = StepCostOracle(ep.deployment, model=model).predict_step(step)
    increment = 3 * 512 * model.hidden_size * model.num_hidden_layers * 2 / dep.tp / 1024**3
    assert shared.weight_memory_gb - b.weight_memory_gb == pytest.approx(increment)
    mixed = StepCostOracle(dep, model=replace(model, first_k_dense_replace=3)).predict_step(step)
    assert mixed.weight_memory_gb < shared.weight_memory_gb


@requires_genz
def test_calibrated_launch_and_interleaved_physics_cache(tmp_path, monkeypatch):
    from GenZ.Models import get_language_model

    monkeypatch.setattr(get_language_model, "save_layers", lambda **kw: pytest.fail("CSV export"))
    path = tmp_path / "steps.json"
    dep = DeploymentSpec("qwen3-8b", "H100_SXM", cuda_graph=False)
    cal = CalibrationProfile(launch_overhead_us=5.0)
    eager, graph = [
        StepCostOracle(replace(dep, cuda_graph=hit), calibration=cal, cache_path=path)
        for hit in (False, True)
    ]
    for length in (128, 512):
        step = StepSpec("decode", (length,) * 4)
        assert eager.predict_step(step).ms > graph.predict_step(step).ms
    assert len(json.loads(path.read_bytes())["steps"]) == 4
    smaller = StepCostOracle(replace(dep, gpu_memory_utilization=0.6), cache_path=path)
    assert 0 < smaller.kv_capacity_blocks() < eager.kv_capacity_blocks()
    assert len(json.loads(path.read_bytes())["kv_blocks"]) == 2
    engine = AdaptiveS1Engine(base_calibration=cal)
    engine.calibrate_baseline(eager, [AnchorSample(step, 10.0)], baseline_attempt_id="base")
    assert engine.live_calibration.launch_overhead_us == 5.0


def test_shared_cost_correction_is_prequential_and_persistent(tmp_path):
    engine = AdaptiveS1Engine()
    opts = dict(track="config", phys_delta=0.1, cost_features=(0.1, 0.2, 0.0, 0.0, -0.6, 0.0))
    for i in range(8):
        pred = engine.predict(**opts)
        row = engine.observe(
            attempt_id=str(i),
            parent_id="p",
            track="config",
            phys_delta=0.1,
            snapshot=pred.to_dict(),
            actual_delta=0.4,
        )
        assert row["pre_relative_change"] == pred.relative_change
        assert row["eligible"]
    path = tmp_path / "state.json"
    engine.save(path)
    loaded = AdaptiveS1Engine.load(path)
    for track in ("config", "scheduler"):
        pred = loaded.predict(**dict(opts, track=track))
        assert pred.active_expert == "physics_residual" and 0.1 < pred.relative_change <= 0.4
    assert loaded.predict(**dict(opts, phys_delta=0, cost_features=(0.0,) * 6)).relative_change == 0


@requires_genz
def test_generic_rtx4060_skus_and_auto_eager_floor():
    from inferrsi.harness.executor.serving.gpu_s1 import ModelSpec

    hw_laptop = get_hardware_spec("RTX 4060 Laptop GPU")
    hw_desktop = get_hardware_spec("NVIDIA GeForce RTX 4060")
    assert (
        hw_laptop.sku == "RTX_4060_Laptop" and hw_laptop.sm_arch == 89 and hw_laptop.num_sms == 24
    )
    assert hw_desktop.sku == "RTX_4060" and hw_desktop.sm_arch == 89

    tiny_model = ModelSpec(
        name="tiny-llama-63m",
        num_hidden_layers=8,
        hidden_size=768,
        intermediate_size=2048,
        num_attention_heads=12,
        num_key_value_heads=4,
        head_dim=64,
        vocab_size=32000,
    )
    dep = DeploymentSpec(model="tiny-llama-63m", sku="RTX_4060_Laptop", tp=1, cuda_graph=True)
    oracle = StepCostOracle(dep, model=tiny_model)

    # Simulate realistic GPU baseline: host dispatch plateau of 4.2ms for short prefills <= 512,
    # scaled device slope (beta_compute=0.55, beta_memory=0.90) for larger prefills & graph decodes.
    plateau_ms = 4.2
    true_bc, true_bm = 0.55, 0.90
    steps = [
        StepSpec("prefill", (64,)),
        StepSpec("prefill", (128,)),
        StepSpec("prefill", (256,)),
        StepSpec("prefill", (512,)),
        StepSpec("prefill", (1024,)),
        StepSpec("prefill", (2048,)),
        StepSpec("prefill", (4096,)),
        StepSpec("decode", (256,)),
        StepSpec("decode", (512, 512)),
        StepSpec("decode", (512, 512, 512, 512)),
    ]
    anchors: list[AnchorSample] = []
    for s in steps:
        comp = oracle.predict_step_components(s)
        device_ms = true_bc * comp["compute_ms"] + true_bm * comp["memory_ms"]
        if not comp["cuda_graph_hit"]:
            obs = max(plateau_ms, device_ms + comp["overhead_ms"])
        else:
            obs = device_ms + comp["overhead_ms"]
        anchors.append(AnchorSample(step=s, observed_ms=obs))

    linear = fit_calibration(oracle, anchors, auto_eager_floor=False)
    auto = fit_calibration(oracle, anchors, auto_eager_floor=True)
    assert linear.eager_baseline_floor_ms == 0.0
    assert auto.eager_baseline_floor_ms == pytest.approx(plateau_ms, rel=0.05)
    assert auto.loo_mape is not None and linear.loo_mape is not None
    assert auto.loo_mape < linear.loo_mape * 0.6


def test_layer1_rls_learns_true_per_edit_microsecond_costs():
    engine = AdaptiveS1Engine(noise=0.03)
    num_layers = 16
    parent_ms = 20.0
    # The synthetic GPU has different edit costs from the initial prior.
    true_us = {"clone": 44.0, "split_norm": 52.0, "launch": 2.0}
    prior_us = {"clone": 20.0, "split_norm": 24.0, "launch": 8.0}

    early_errs: list[float] = []
    late_errs: list[float] = []

    schedule = [
        {"clone": 1},
        {"split_norm": -1},
        {"launch": -8},
        {"clone": -1, "launch": -4},
        {"split_norm": 1},
        {"clone": 2},
        {"split_norm": -1, "clone": -1},
        {"launch": 10},
        {"clone": -1},
        {"split_norm": -2},
        {"launch": -12},
        {"clone": 1, "split_norm": 1},
    ]

    for idx, edits in enumerate(schedule, start=1):
        prior_delta_ms = sum(c * num_layers * prior_us[k] / 1000.0 for k, c in edits.items())
        true_delta_ms = sum(c * num_layers * true_us[k] / 1000.0 for k, c in edits.items())
        phys_rel = prior_delta_ms / parent_ms
        actual_rel = true_delta_ms / parent_ms

        pred = engine.predict(
            phys_delta=phys_rel,
            track="graph",
            parent_ms=parent_ms,
            exec_mode="prefill",
            layer_edits=edits,
            num_layers=num_layers,
            attempt_id=f"r{idx}",
        )
        err = abs(pred.rls_relative_change - actual_rel)
        if idx <= 4:
            early_errs.append(err)
        elif idx >= 9:
            late_errs.append(err)

        engine.observe(
            attempt_id=f"r{idx}",
            parent_id="base",
            track="graph",
            phys_delta=phys_rel,
            actual_delta=actual_rel,
            parent_ms=parent_ms,
            exec_mode="prefill",
            layer_edits=edits,
            num_layers=num_layers,
        )

    learned = engine.rls.learned_costs_us()["prefill"]
    assert abs(learned["clone"] - true_us["clone"]) < 8.0
    assert abs(learned["split_norm"] - true_us["split_norm"]) < 8.0
    assert abs(learned["launch"] - true_us["launch"]) < 3.0
    assert sum(late_errs) / len(late_errs) < (sum(early_errs) / len(early_errs)) * 0.35


@requires_genz
def test_extrapolated_savings_cannot_exceed_parent_latency():
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X", tp=1, cuda_graph=False)
    engine = AdaptiveS1Engine()
    layers = get_model_spec(dep.model).num_hidden_layers
    for i in range(5):
        engine.observe(
            attempt_id=str(i),
            parent_id="base",
            track="graph",
            exec_mode="eager_decode",
            layer_edits={"clone": -1},
            num_layers=layers,
            actual_delta=-0.2,
            phys_delta=0,
            parent_ms=10,
        )
    source = "def forward(x): return x"
    report = S1Estimator().evaluate_round(
        parent_deployment=dep,
        steps=[StepSpec("decode", (512,))],
        overlay=diff_graph_sources(source + ".clone()" * 20, source).overlay,
        adaptive_engine=engine,
    )
    pred = report.details["adaptive"]
    assert pred["rls_relative_change"] < -1
    assert pred["active_expert"] == "physics_prior" and report.advice == "unknown"
    assert report.relative_change >= -0.95 and report.candidate_ms > 0


@requires_genz
def test_measured_and_learned_sync_costs_use_the_same_units():
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X", tp=1, cuda_graph=False)
    costs = {"item": 3, "synchronize": 5, "graph_break": 7}
    cal = CalibrationProfile(
        incremental_target=StepCostOracle(dep).incremental_target(),
        incremental_costs_us={"eager_decode": [dict(tokens=1, **costs)]},
    )
    oracle = StepCostOracle(dep, calibration=cal)
    engine = AdaptiveS1Engine(base_calibration=cal)
    step = StepSpec("decode", (512,))
    layers = oracle.model.num_hidden_layers
    for key, us in costs.items():
        source = "def forward(x): return x"
        overlay = diff_graph_sources(source, source + f".{key}()").overlay
        pred = engine.predict(
            track="graph",
            phys_delta=0,
            parent_ms=1,
            exec_mode="eager_decode",
            layer_edits=overlay.layer_edits,
            num_layers=layers,
        )
        expected = us * (1 if key == "graph_break" else layers) / 1000
        delta = oracle.predict_step(step, overlay=overlay).ms - oracle.predict_step(step).ms
        assert delta == pytest.approx(expected)
        assert pred.rls_relative_change == pytest.approx(expected)


def test_calibrated_error_does_not_include_the_noise_threshold_twice():
    engine = AdaptiveS1Engine(base_calibration=CalibrationProfile(loo_mape=0.01), noise=0.03)
    engine.aci_quantile = 0
    pred = engine.predict(track="config", phys_delta=0.05)
    assert pred.uncertainty == 0.01 and pred.advice == "regression"


def test_covariance_stays_positive_and_observations_are_mode_specific():
    engine = AdaptiveS1Engine()
    paired = {"launch": 1, "clone": 1}
    for i, edit in enumerate([paired] * 3 + [{"split_norm": 1}] * 60 + [paired]):
        result = engine.observe(
            attempt_id=str(i),
            parent_id="base",
            track="graph",
            exec_mode="prefill",
            phys_delta=0.01,
            actual_delta=0.02,
            parent_ms=20,
            num_layers=36,
            layer_edits=edit,
        )
        assert result["eligible"]
        cov = engine.rls._modes["prefill"]["cov"]
        assert cov[0][0] * cov[1][1] > cov[0][1] ** 2
        _, sigma, _ = engine.rls.predict(
            exec_mode="prefill",
            phys_delta=0,
            parent_ms=20,
            exposure=engine.rls.build_exposure_vector(layer_edits=paired, num_layers=36),
        )
        assert sigma > 0
    assert engine.rls._modes["graph_decode"]["updates"] == 0
    before = engine.rls.learned_costs_us()
    engine.observe(
        attempt_id="cfg",
        parent_id="base",
        track="config",
        actual_delta=0.1,
        phys_delta=0.03,
        exec_mode="prefill",
        parent_ms=20,
        layer_edits=paired,
    )
    assert before == engine.rls.learned_costs_us()


def test_same_attempt_is_scored_once_against_original_prediction(tmp_path):
    engine = AdaptiveS1Engine()
    for i in (1, 2):
        kw = dict(
            attempt_id=f"r{i}",
            track="graph",
            parent_ms=20,
            phys_delta=-0.01,
            layer_edits={"clone": -1},
            num_layers=36,
        )
        prediction = engine.predict(**kw)
        engine.observe(**kw, parent_id="base", actual_delta=-0.06, fidelity="s3")
        assert engine.round_counter == i - 1
        engine.save(tmp_path / "state.json")
        engine = AdaptiveS1Engine.load(tmp_path / "state.json")
        row = engine.observe(**kw, parent_id="base", actual_delta=-0.06)
        assert row["pre_relative_change"] == prediction.relative_change
        assert row["abs_error"] == pytest.approx(0.05)
        assert row["s3_relative_change"] == -0.06
        assert engine.observe(**kw, parent_id="base", actual_delta=-0.06) == row
        assert engine.round_counter == i
        assert engine.rls._modes["mixed"]["updates"] == i


@requires_genz
def test_identical_steps_do_not_rescale_rls_targets():
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X")
    step = StepSpec("prefill", (512,))
    kwargs = dict(
        parent_deployment=dep,
        overlay=OpDeltaOverlay(
            source="graph_diff", layer_edits={"clone": -1}, delta_kernel_launches_per_layer=-1
        ),
    )
    single = S1Estimator().evaluate_round(**kwargs, steps=[step])
    multiple = S1Estimator().evaluate_round(**kwargs, steps=[step] * 3, weights=[1, 2, 4])
    assert multiple.parent_ms == pytest.approx(single.parent_ms)
    assert multiple.relative_change == pytest.approx(single.relative_change)


@requires_genz
def test_calibration_validates_whole_shapes_and_normalizes_hotspots():
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X")
    oracle = StepCostOracle(dep)
    samples = [
        AnchorSample(StepSpec("prefill", (length,)), value)
        for length, value in [(128, 3), (128, 3), (512, 5)]
    ]
    assert fit_calibration(oracle, samples).loo_mape is None
    samples.append(AnchorSample(StepSpec("decode", (128,)), 2))
    merged = [AnchorSample(samples[0].step, 3, weight=2), *samples[2:]]
    assert fit_calibration(oracle, samples).loo_mape == pytest.approx(
        fit_calibration(oracle, merged).loo_mape
    )
    cal = AdaptiveS1Engine().calibrate_baseline(
        oracle, [], baseline_attempt_id="base", kineto_hotspots={"gemm": 75, "attention": 25}
    )
    assert cal.hotspot_shares["gemm"] == pytest.approx(0.75)


def test_lcb_aci_and_tier_a_precedence():
    engine = AdaptiveS1Engine(noise=0.03, lcb_z=1.0)
    # High initial uncertainty should keep a borderline regression undecided.
    borderline = engine.predict(
        phys_delta=0.05,
        track="config",
        attempt_id="border_1",
    )
    assert borderline.advice == "unknown"

    # Tier A hard cliff ALWAYS stays regression regardless of uncertainty
    cliff = engine.predict(
        phys_delta=0.04,
        track="graph",
        attempt_id="cliff_1",
        has_tier_a_cliff=True,
    )
    assert cliff.advice == "regression"

    # A surprising improvement widens the interval immediately.
    q_before = engine.aci_quantile
    engine.observe(
        attempt_id="surprise_1",
        parent_id="base",
        track="config",
        phys_delta=0.20,
        actual_delta=-0.05,
    )
    assert engine.aci_quantile > q_before

    # Consecutive accurate rounds smoothly tighten ACI quantile
    q_after_spike = engine.aci_quantile
    for i in range(15):
        engine.observe(
            attempt_id=f"ok_{i}",
            parent_id="base",
            track="config",
            phys_delta=-0.05,
            actual_delta=-0.05,
        )
    assert engine.aci_quantile < q_after_spike


@requires_genz
def test_closed_loop_36_round_rsi_trajectory_improves_across_regime_shift(tmp_path):
    """End-to-end 36-round RSI simulation with baseline anchoring and Round-18 parent promotion.

    Proves that S1 starts from the generic base model, calibrates on baseline measurements,
    learns unmodeled stack/edit costs online, survives a Round-18 bottleneck shift when a
    winner is promoted to the new parent, and achieves strictly lower late-half error and
    high ranking correlation with zero false prunes.
    """
    dep = DeploymentSpec(model="qwen3-8b", sku="L20X", tp=1, precision="bf16", cuda_graph=True)
    steps = [StepSpec("prefill", (512,)), StepSpec("decode", (512, 512, 512, 512))]
    estimator = S1Estimator()
    base_oracle = StepCostOracle(dep)

    baseline_anchors = []
    for s in (
        StepSpec("prefill", (512,)),
        StepSpec("prefill", (1024,)),
        StepSpec("decode", (512, 512)),
        StepSpec("decode", (512, 512, 512, 512)),
    ):
        c = base_oracle.predict_step_components(s)
        obs = 0.4 + 1.25 * c["compute_ms"] + 0.85 * c["memory_ms"] + c["overhead_ms"]
        baseline_anchors.append(AnchorSample(step=s, observed_ms=obs))

    engine = AdaptiveS1Engine(noise=0.03)
    cal = engine.calibrate_baseline(
        base_oracle,
        baseline_anchors,
        baseline_attempt_id="baseline",
        kineto_hotspots={"attention": 0.45, "gemm": 0.35, "norm": 0.10, "other": 0.10},
    )
    assert cal.status == "baseline_anchored"
    assert cal.fit_mape is not None and cal.fit_mape < 0.05

    parent_id = "baseline"
    # True hidden edit cost regime 0 (Rounds 1..18) vs regime 1 after promotion (Rounds 19..36)
    regime_costs = {
        0: {"clone": 55.0, "split_norm": 60.0, "launch": 14.0},
        1: {"clone": 32.0, "split_norm": 38.0, "launch": 10.0},
    }
    patterns = [
        ({"split_norm": -1}, -0.02),
        ({"clone": 1}, 0.02),
        ({"launch": -6}, -0.015),
        ({"clone": -1, "launch": -4}, -0.025),
        ({"split_norm": 1}, 0.025),
        ({"launch": 8}, 0.02),
        ({"split_norm": -2}, -0.035),
        ({"clone": 2}, 0.04),
        ({"launch": -10}, -0.025),
    ]

    false_prunes = 0
    for r in range(1, 37):
        edits, extra_bias = patterns[(r - 1) % len(patterns)]
        overlay = OpDeltaOverlay(
            source="graph_diff",
            layer_edits=edits,
            delta_kernel_launches_per_layer=edits.get("launch", 0),
            delta_bytes_per_layer=float(edits.get("clone", 0) * 8_000_000),
            features={f"edit_{k}": float(v) for k, v in edits.items()},
        )
        report = estimator.evaluate_round(
            parent_deployment=dep,
            steps=steps,
            overlay=overlay,
            adaptive_engine=engine,
            attempt_id=f"round_{r:02d}",
            noise=0.03,
        )
        assert report.status == "completed" and report.relative_change is not None
        assert report.parent_ms is not None

        # True ground truth from current bottleneck regime
        regime_idx = 0 if r <= 18 else 1
        costs = regime_costs[regime_idx]
        layers = base_oracle.model.num_hidden_layers
        true_delta_ms = sum(cnt * layers * costs[k] / 1000.0 for k, cnt in edits.items())
        actual_rel = true_delta_ms / report.parent_ms + extra_bias

        if actual_rel < -0.03 and report.advice == "regression":
            false_prunes += 1

        promoted = r == 18
        new_anchors = None
        new_kineto = None
        if promoted:
            # New promoted parent is 15% faster on memory and shifts hotspot shares toward GEMM
            new_anchors = [
                AnchorSample(step=a.step, observed_ms=a.observed_ms * 0.88)
                for a in baseline_anchors
            ]
            new_kineto = {"attention": 0.30, "gemm": 0.52, "norm": 0.08, "other": 0.10}

        ap = report.details["adaptive"]
        engine.observe(
            attempt_id=f"round_{r:02d}",
            parent_id=parent_id,
            track=report.track,
            phys_delta=ap["phys_relative_change"],
            actual_delta=actual_rel,
            snapshot=ap,
            parent_ms=report.parent_ms,
            exec_mode=report.details["exec_mode"],
            layer_edits=edits,
            num_layers=layers,
            promoted=promoted,
            measured_anchors=new_anchors,
            kineto_hotspots=new_kineto,
            base_oracle=base_oracle,
        )
        if promoted:
            parent_id = f"round_{r:02d}"

    summary = engine.progress_summary()
    assert summary["observed_rounds"] == 36
    assert summary["regime_epoch"] == 1
    assert summary["active_expert"] == "physics_rls"
    assert false_prunes == 0
    assert summary["late_half"]["mae"] < summary["early_half"]["mae"]
    assert summary["late_half"]["mae"] < summary["late_half"]["prior_mae"]
    assert (
        summary["late_half"]["spearman_rho"] is not None
        and summary["late_half"]["spearman_rho"] >= 0.85
    )

    # Verify JSON persistence round-trip reproduces identical predictions
    state_file = tmp_path / "adaptive_state.json"
    engine.save(state_file)
    reloaded = AdaptiveS1Engine.load(state_file)
    p1 = engine.predict(
        phys_delta=-0.04,
        track="graph",
        parent_ms=25.0,
        exec_mode="mixed",
        layer_edits={"split_norm": -1},
        num_layers=36,
        attempt_id="verify",
    )
    p2 = reloaded.predict(
        phys_delta=-0.04,
        track="graph",
        parent_ms=25.0,
        exec_mode="mixed",
        layer_edits={"split_norm": -1},
        num_layers=36,
        attempt_id="verify",
    )
    assert math.isclose(p1.relative_change, p2.relative_change, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(p1.uncertainty, p2.uncertainty, rel_tol=1e-12, abs_tol=1e-12)
    assert p1.active_expert == p2.active_expert


@pytest.mark.parametrize(
    "name,sku",
    [
        ("H100 PCIe GPU", "H100_PCIE"),
        ("NVIDIA A100 40G GPU", "A100_40G"),
        ("RTX 4060 Laptop 8GB", "RTX_4060_Laptop"),
    ],
)
def test_specific_sku_match_wins(name, sku):
    assert get_hardware_spec(name).sku == sku


def test_moving_syncs_across_files_cancels_cliff_warnings():
    source = "def f(x): return x"
    sync = source + ".item().graph_break()"
    added = diff_graph_sources(source, sync).overlay
    removed = diff_graph_sources(sync, source).overlay
    assert set(added.cliff_reasons) == {"added_host_syncs", "added_graph_breaks"}
    assert not removed.merge(added).cliff_reasons
    assert not added.merge(removed).layer_edits


def test_collection_add_is_not_a_tensor_operation():
    source = "def f(x): return len(x)"
    after = "def f(x):\n    seen = set()\n    seen.add(1)\n    return len(x)"
    delta = diff_graph_sources(source, after).overlay
    assert delta.delta_bytes_per_layer == delta.delta_kernel_launches_per_layer == 0
    for call in ("x.add(1)", "torch.add(x, 1)", "x.clone().add(1)"):
        edited = f"def f(x: Tensor): return {call}"
        assert diff_graph_sources(source, edited).overlay.features["add"] == 1


def test_split_silu_counts_multiplication_of_tensor_call_result():
    parent = "def f(x): return silu_and_mul(x)"
    split = "def f(x):\n    gate, up = x.chunk(2, -1)\n    return functional.silu(gate) * up"
    assert diff_graph_sources(parent, split).overlay.layer_edits == {"split_silu": 1}


def test_changed_methods_keep_branch_edits_and_ignore_scalar_metadata():

    source = """
class Attention:
    def forward(self, x):
        return x.clone()
class Decoder:
    def forward(self, x, attn_metadata):
        if attn_metadata.num_prefills > 0:
            return x.clone()
        return x
"""
    candidate = source.replace("            return x.clone()", "            return x")
    report = diff_graph_sources(source, candidate)
    assert report.overlay.layer_edits == {"clone": -1}
    scalar = diff_graph_sources(
        candidate,
        candidate.replace(
            "if attn_metadata.num_prefills > 0:", "if attn_metadata.num_prefills + 1 > 0:"
        ),
    )
    assert not scalar.overlay.cliff_reasons
    assert scalar.overlay.delta_bytes_per_layer == 0
    merged = report.overlay.merge(scalar.overlay)
    assert merged.layer_edits == {"clone": -1} and merged.source == "graph_diff"
    assert merged.merge(report.overlay).layer_edits == {"clone": -2}
    assert diff_graph_sources("def broken(", candidate).advice == "unknown"
    assert (
        diff_graph_sources(source, candidate.replace("return x", "return x.item()")).tier
        == "tier_a_cliff"
    )


@requires_genz
def test_genz_upstream_models_chunked_and_moe_decomposition():
    from inferrsi.harness.executor.serving.gpu_s1 import (
        DeploymentSpec,
        StepCostOracle,
        StepSpec,
        backend_available,
        get_model_spec,
    )

    assert backend_available("genz") is True
    # Resolved directly from upstream GenZ MODEL_DICT (not hardcoded in InferRSI)
    llama70 = get_model_spec("meta-llama/Llama-3.1-70B")
    assert llama70.num_hidden_layers == 80 and llama70.hidden_size == 8192

    # Dense + mixed chunked prefill & heterogeneous decode
    dep_dense = DeploymentSpec(model="Qwen/Qwen2.5-7B", sku="H100_SXM", tp=1, precision="bf16")
    oracle_dense = StepCostOracle(dep_dense)
    assert oracle_dense.backend.name == "genz"
    mix_step = StepSpec(
        phase="mix",
        prefill_tokens=(256,),
        prefill_prefixes=(128,),
        decode_contexts=(512, 1024),
    )
    row = oracle_dense.predict_step(mix_step)
    assert row.ms > 0.0 and row.compute_ms > 0.0 and row.memory_ms > 0.0
    assert row.op_breakdown_ms["gemm"] > 0.0 and row.op_breakdown_ms["attention"] > 0.0

    # MoE with TP + EP communication from GenZ
    dep_moe = DeploymentSpec(
        model="Qwen/Qwen1.5-MoE-A2.7B", sku="H100_SXM", tp=2, ep=2, precision="bf16"
    )
    oracle_moe = StepCostOracle(dep_moe)
    moe_row = oracle_moe.predict_step(StepSpec("decode", (512, 512)))
    assert moe_row.ms > 0.0 and moe_row.comm_ms > 0.0 and moe_row.op_breakdown_ms["moe"] > 0.0


def test_pluggable_backend_and_missing_extra_raises():
    import importlib.util

    from inferrsi.harness.executor.serving.gpu_s1 import (
        OP_FAMILIES,
        BackendUnavailableError,
        DeploymentSpec,
        StepCostOracle,
        StepSpec,
        backend_available,
    )

    class StubBackend:
        name = "stub"

        def predict_raw_step(self, step):
            return {
                "compute_ms": 2.0,
                "memory_ms": 1.0,
                "comm_ms": 0.0,
                "overhead_ms": 0.1,
                "total_flops": 1e9,
                "total_bytes": 1e6,
                "kv_memory_gb": 0.01,
                "weight_memory_gb": 1.0,
                "op_breakdown_ms": {f: (2.0 if f == "gemm" else 0.0) for f in OP_FAMILIES},
                "op_compute_ms": {f: (2.0 if f == "gemm" else 0.0) for f in OP_FAMILIES},
                "op_memory_ms": {f: (1.0 if f == "attention" else 0.0) for f in OP_FAMILIES},
                "cuda_graph_hit": False,
                "active_tokens": 128,
                "total_kernels": 10,
                "eff_hbm_bytes_ms": 1e8,
                "eff_gemm_flops_ms": 1e11,
            }

        def kv_capacity_blocks(self):
            return 100

    dep = DeploymentSpec(model="qwen3-8b", sku="L20X")
    oracle = StepCostOracle(dep, backend=StubBackend())
    assert oracle.predict_step(StepSpec("prefill", (128,))).compute_ms == pytest.approx(2.0)

    real_find_spec = importlib.util.find_spec
    try:
        importlib.util.find_spec = lambda name, *a, **kw: (  # type: ignore[assignment]
            None if name == "GenZ" else real_find_spec(name, *a, **kw)
        )
        assert backend_available("genz") is False
        with pytest.raises(BackendUnavailableError, match="inferrsi\\[gpu-s1\\]"):
            StepCostOracle(dep)
    finally:
        importlib.util.find_spec = real_find_spec
