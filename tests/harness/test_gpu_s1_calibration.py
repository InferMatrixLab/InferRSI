"""Numerical and publication invariants for the matrix cost model."""

import gzip
import json
from dataclasses import replace
from functools import partial
from time import monotonic

import pytest
from gpu_screening.prepare import prepare

from inferrsi.harness.executor.serving.gpu_s1 import (
    AdaptiveS1Engine,
    CalibrationProfile,
    Observation,
    SchedulerSpec,
    StepCost,
    extract_kineto_hotspots,
    fit_des,
    simulate,
)
from inferrsi.harness.executor.serving.gpu_s1.anchor_calibrator import decode_kineto_hotspots
from inferrsi.harness.executor.serving.gpu_s1.decision import point_advice as _advice
from inferrsi.harness.executor.serving.gpu_s1.des_calibrator import (
    _bounded_solution,
    _bucket_targets,
    trace_features,
)
from inferrsi.harness.executor.serving.gpu_s1.des_screening import (
    _retain_reference,
    publish_fit,
)
from inferrsi.harness.profiler.decoders import decode_bytes
from inferrsi.harness.records.artifact_primitives import file_lock
from inferrsi.harness.records.profile_evidence import DecoderVersion
from tests.harness.test_gpu_s1_probe import _DECODE, _settings
from tests.harness.test_profile_decode_perf_parity import _pack_tar

CONFIG = dict(profile="mixed", concurrency=4, top_k=5)


def _event(name, ts, dur, cat="kernel"):
    return dict(ph="X", cat=cat, name=name, pid=1, tid=1, ts=ts, dur=dur)


def test_kineto_shares_include_all_device_groups_without_expanding_the_report():
    events = [_event(f"rms_norm_{i}", 10 * i, 10) for i in range(31)]
    events += [_event(f"gemm_{i}", 310 + 10 * i, 9 if i else 10) for i in range(69)]
    trace = {"traceEvents": events}
    raw = json.dumps(trace).encode()
    summary = decode_bytes(raw, DecoderVersion.KINETO_SUMMARY)
    assert len(summary["operators"]) == 32
    assert summary["coverage"]["omitted_operator_groups"] == 68
    assert not any(extract_kineto_hotspots(summary).values())
    shares = decode_kineto_hotspots(raw, DecoderVersion.KINETO_SUMMARY)
    assert shares["gemm"] == pytest.approx(622 / 932)
    case = dict(reuse=1, steps=[_DECODE.to_dict()])
    prepared = prepare(_settings(), case, kineto_summary=trace)
    assert prepared["calibration"]["hotspot_shares"] == shares
    assert not prepare(_settings(), case, kineto_summary=summary)["calibration"]["hotspot_shares"]


@pytest.mark.parametrize(
    "events", [None, "invalid", [_event("gemm", 0, 2), None], [{"cat": "kernel"}]]
)
def test_malformed_kineto_trace_cannot_supply_a_partial_mapping(events):
    assert not any(extract_kineto_hotspots({"traceEvents": events}).values())


def test_kineto_directory_weights_exclusive_device_time_and_ignores_host_ops():
    host = _event("aten::mm", 0, 999, "cpu_op")
    first = [host, _event("gemm", 0, 10), _event("rms_norm", 2, 4)]
    second = [host, _event("rms_norm", 0, 30)]
    raw = _pack_tar(
        {
            "first.json": json.dumps({"traceEvents": first}).encode(),
            "second.json.gz": gzip.compress(json.dumps({"traceEvents": second}).encode()),
        }
    )
    version = DecoderVersion.KINETO_DIRECTORY
    shares = decode_kineto_hotspots(raw, version)
    assert shares["gemm"] == pytest.approx(6 / 40)
    assert shares["norm"] == pytest.approx(34 / 40)
    summary = decode_bytes(raw, version)
    assert extract_kineto_hotspots(summary) == shares
    summary["traces"][0]["summary"]["coverage"]["operator_lanes_complete"] = False
    assert not any(extract_kineto_hotspots(summary).values())
    assert not any(extract_kineto_hotspots({"traceEvents": [host]}).values())


def _run(cal, *, graph=False, config=CONFIG, budget=4096):
    def price(step):
        hit = graph and step.phase == "decode"
        prompt = sum(step.prefill_tokens)
        width = len(step.decode_contexts)
        return StepCost(0.015 * prompt, 0.1 + 0.15 * width**2, 0, 0.2 if hit else 1, hit)

    return simulate(
        config,
        SchedulerSpec(4, budget),
        price,
        block_size=16,
        capacity_blocks=None,
        calibration=cal,
    )


def test_fixed_order_repricing_fits_shared_scale_and_holds_out_e2e():
    prior = CalibrationProfile(alpha_req_start_ms=0.1)
    target = replace(
        prior,
        alpha_eager_launch_ms=3.0,
        beta_compute=1.6,
        beta_memory=1.6,
        alpha_req_start_ms=0.2,
        alpha_req_tail_ms=0.1,
    )
    samples = _run(target).buckets
    for row in samples.values():
        row["e2e"] = 1e8
    calls = []

    def run(cal):
        calls.append(cal)
        return _run(cal)

    fit = fit_des([Observation(run, [samples], [], 0.1)], CONFIG, prior)
    assert len(calls) == 1
    assert fit.fit_mape < 1e-10
    assert fit.beta_compute == fit.beta_memory == pytest.approx(1.6)
    assert fit.alpha_eager_launch_ms == pytest.approx(3)
    assert fit.alpha_req_start_ms == pytest.approx(0.2)
    assert fit.beta_comm == 1 and fit.alpha_graph_ms is None
    assert {"alpha_graph_ms", "beta_comm", "alpha_eager_floor_ms"} <= set(fit.frozen_parameters)
    assert CalibrationProfile.from_dict(json.loads(json.dumps(fit.to_dict()))) == fit


def test_split_requires_independent_evidence_and_generalizes_to_unseen_budget():
    prior = CalibrationProfile(alpha_req_start_ms=0.15)
    target = replace(
        prior, alpha_eager_launch_ms=3, alpha_graph_ms=0.7, beta_compute=1.25, beta_memory=1.85
    )
    data = []
    for graph, budget in ((False, 4096), (True, 2048)):

        def run(cal, graph=graph, budget=budget):
            return _run(cal, graph=graph, budget=budget)

        data.append(Observation(run, [run(target).buckets], []))
    fit = fit_des(data, CONFIG, prior)
    assert fit.beta_compute == pytest.approx(target.beta_compute)
    assert fit.beta_memory == pytest.approx(target.beta_memory)
    assert fit.alpha_graph_ms == pytest.approx(0.7)
    assert _run(fit, graph=True, budget=1024).rate == pytest.approx(
        _run(target, graph=True, budget=1024).rate
    )


def test_mode_costs_floor_and_explicit_step_anchors():
    prior = CalibrationProfile(alpha_eager_floor_ms=1000, alpha_graph_ms=2, step_host_ms=5)
    target = replace(prior, alpha_eager_floor_ms=1200)
    eager = StepCost(1, 0, 0, 0.2, False)
    graph = replace(eager, cuda_graph_hit=True)
    assert eager.duration(prior) == 1000
    assert graph.duration(prior) == 3
    fit = fit_des([Observation(_run, [], [(eager, eager.duration(target), 1)])], CONFIG, prior)
    assert fit.alpha_eager_floor_ms == pytest.approx(1200)
    assert fit.alpha_eager_launch_ms is None
    assert {"beta_memory", "beta_compute", "alpha_eager_launch_ms"} <= set(fit.frozen_parameters)


def test_eager_floor_is_identifiable_from_zero_without_an_external_anchor():
    target = CalibrationProfile(
        alpha_eager_floor_ms=8,
        alpha_eager_launch_ms=0.3,
        beta_compute=1.2,
        beta_memory=1.2,
        alpha_req_tail_ms=0.1,
    )
    obs = Observation(_run, [_run(target).buckets], [], target.alpha_req_tail_ms)
    fit = fit_des([obs], CONFIG, CalibrationProfile())
    assert fit.alpha_eager_floor_ms == pytest.approx(8)
    assert fit.alpha_eager_launch_ms == pytest.approx(0.3)
    assert fit.beta_compute == fit.beta_memory == pytest.approx(1.2)
    assert "alpha_eager_floor_ms" not in fit.frozen_parameters
    assert fit.fit_mape < 1e-10


@pytest.mark.parametrize("aggregate", ["mean", "median"])
def test_singletons_borrow_only_within_bucket_and_metric_variation(aggregate):
    def sample(center, offset):
        return {
            "D": dict(ttft=center * (1 + offset), tpot=10 * (1 + 2 * offset), e2e=1000),
            "X": dict(ttft=center, tpot=8, e2e=1000),
        }

    baseline = Observation(_run, [sample(100, x) for x in (-0.1, 0, 0.1)], [])
    promoted = Observation(_run, [sample(250, 0)], [])
    single, repeated = _bucket_targets([promoted, baseline], aggregate, 0.03)
    for key, expected in {("D", "ttft"): 0.1, ("D", "tpot"): 0.2, ("X", "ttft"): 0.03}.items():
        target, scale = single[key]
        reference, error = repeated[key]
        assert scale / target == pytest.approx(expected)
        # The same fractional error carries three times the weight after three repetitions.
        assert (reference / error) ** 2 == pytest.approx(3 * (target / scale) ** 2)

    other = Observation(_run, [sample(400, x) for x in (-0.2, 0.2)], [])
    pooled = _bucket_targets([baseline, other, promoted], aggregate, 0.03)[-1]
    target, scale = pooled["D", "ttft"]
    assert (scale / target) ** 2 == pytest.approx((2 * 0.01 + 0.08) / 3)
    unreplicated = _bucket_targets([promoted], aggregate, 0.03)[0]
    assert unreplicated["D", "ttft"] == pytest.approx((250, 7.5))


def test_one_conflicting_promotion_does_not_erase_the_repeated_eager_floor():
    reference = CalibrationProfile(
        alpha_eager_floor_ms=8,
        alpha_eager_launch_ms=0.3,
        beta_compute=1.2,
        beta_memory=1.2,
        alpha_req_tail_ms=0.1,
    )
    samples = _run(reference).buckets
    repeated = [
        {
            kind: {metric: factor * value for metric, value in row.items()}
            for kind, row in samples.items()
        }
        for factor in (0.9, 1, 1.1)
    ]
    additive = replace(reference, alpha_eager_floor_ms=0, alpha_eager_launch_ms=7.9)
    observations = [
        Observation(_run, repeated, [], 0.1),
        Observation(_run, [_run(additive).buckets], [], 0.1),
    ]
    fit = fit_des(observations, CONFIG, CalibrationProfile())
    assert fit.alpha_eager_floor_ms == pytest.approx(reference.alpha_eager_floor_ms, rel=0.1)
    assert fit.alpha_eager_launch_ms < fit.alpha_eager_floor_ms


def test_distinct_prefill_shapes_relax_the_launch_prior_only_with_multiple_references():
    target = CalibrationProfile(
        alpha_eager_launch_ms=3.5,
        alpha_eager_floor_ms=8,
        beta_compute=1.4,
        beta_memory=1.4,
        alpha_req_tail_ms=0.1,
    )

    def observation(budget):
        run = partial(_run, budget=budget)
        samples = run(target).buckets
        for i, row in enumerate(samples.values()):
            row["ttft"] *= 1.08 if i % 2 else 0.92
        return Observation(run, [samples], [], target.alpha_req_tail_ms)

    base = observation(4096)
    single = fit_des([base], CONFIG, CalibrationProfile())
    repeated = fit_des([base, base], CONFIG, CalibrationProfile())
    varied = fit_des([base, observation(1024)], CONFIG, CalibrationProfile())
    assert single.alpha_eager_launch_ms < 1.5 and repeated.alpha_eager_launch_ms < 1.5
    assert varied.alpha_eager_launch_ms == pytest.approx(target.alpha_eager_launch_ms, rel=0.25)
    assert varied.alpha_eager_floor_ms == pytest.approx(target.alpha_eager_floor_ms, rel=0.1)
    assert varied.beta_compute == pytest.approx(target.beta_compute, rel=0.15)


def test_constrained_quadratic_checks_competing_faces():
    # Both unconstrained coordinates are negative. Fixing the second releases the first.
    gram = [[1, -0.8], [-0.8, 1]]
    bounds = [(0, 10)] * 2
    assert _bounded_solution(gram, [0.6, -1.2], bounds) == pytest.approx([0.6, 0])
    assert _bounded_solution(gram, [-1.2, 0.6], bounds) == pytest.approx([0, 0.6])


def test_frontend_search_replays_admissions_and_respects_the_fastest_verified_request():
    target = CalibrationProfile(alpha_req_start_ms=3, alpha_req_tail_ms=0.1)
    obs = Observation(_run, [_run(target).buckets], [], tail_ms=0.1)
    fit = fit_des([obs], CONFIG, CalibrationProfile())
    assert _run(fit).plan == _run(target).plan
    assert fit.fit_mape < 0.01
    constrained = fit_des([replace(obs, min_ttft_ms=0.1)], CONFIG, CalibrationProfile())
    assert constrained.alpha_req_start_ms == 0
    assert "alpha_req_start_ms" in constrained.frozen_parameters


@pytest.mark.parametrize(
    "schedule", [dict(concurrency=32, interval_ms=1000, burst_gap_ms=0), dict(concurrency=2)]
)
@pytest.mark.parametrize("field, index", [("alpha_req_start_ms", -2), ("alpha_req_tail_ms", -1)])
def test_clock_jacobian_matches_finite_differences(schedule, field, index):
    config = dict(CONFIG, **schedule)
    cal = CalibrationProfile(alpha_req_start_ms=0.2, alpha_req_tail_ms=120.1)
    baseline = _run(cal, config=config)
    eps = 1e-4
    other = _run(replace(cal, **{field: getattr(cal, field) + eps}), config=config)
    assert baseline.plan == other.plan and baseline.stats["idle_ms"] > 0
    for (k, metric), features in trace_features(baseline, "mixed", cal).items():
        delta = other.buckets[k][metric] - baseline.buckets[k][metric]
        assert features[index] == pytest.approx(delta / eps, abs=1e-6)


def test_recent_references_preserve_baseline_and_rare_mode():
    refs = [{"attempt_id": "baseline"}]
    for i in range(8):
        dep = dict(cuda_graph=True, cudagraph_capture_sizes=[] if i == 0 else [1, 2])
        _retain_reference(refs, dict(attempt_id=i, deployment=dep))
    assert [r["attempt_id"] for r in refs] == ["baseline", 0, 5, 6, 7]


def test_advice_uses_frozen_percent_thresholds_and_a_noise_floor():
    obj = dict(
        threshold_type="relative_percent",
        direction="maximize",
        gain_threshold=5,
        parent_regression_limit=2,
    )
    assert _advice(100 / 97.05 - 1, obj, 0.03) == "unknown"
    assert _advice(100 / 97 - 1, obj, 0.03) == "regression"
    assert _advice(100 / 104 - 1, obj, 0.03) == "unknown"
    assert _advice(100 / 105 - 1, obj, 0.03) == "improvement"
    assert _advice(None, obj, 0.03) == "unknown"
    assert _advice(-0.05, dict(obj, direction="minimize"), 0.03) == "improvement"
    assert _advice(0.02, dict(obj, direction="minimize"), 0.01) == "regression"
    assert _advice(-0.1, dict(obj, threshold_type="absolute"), 0.01) == "unknown"


def test_open_loop_rechecks_event_order_and_obeys_deadline():
    config = dict(CONFIG, concurrency=32, interval_ms=3, burst_gap_ms=0)
    calls = []

    def run(cal):
        calls.append(cal)
        return _run(cal, config=config)

    samples = _run(CalibrationProfile(alpha_eager_launch_ms=3), config=config).buckets
    obs = Observation(run, [samples], [])
    fit_des([obs], config, CalibrationProfile())
    assert len(calls) >= 2
    with pytest.raises(TimeoutError):
        fit_des([obs], config, CalibrationProfile(), deadline=monotonic() - 1)


def test_fit_publication_checks_scope_revision_and_competing_session(tmp_path):
    path = tmp_path / "state.json"
    scope = {"protocol_id": "S4"}
    engine = AdaptiveS1Engine()
    engine.lineage_head_id = "base"
    engine.des_state = {"revision": 1}
    path.write_text(json.dumps(dict(engine.to_dict(), scope=scope)))
    fit = CalibrationProfile(beta_memory=2.0)
    deadline = monotonic() + 3
    for invalid in ({"protocol_id": "old"}, {}):
        assert not publish_fit(tmp_path, path, invalid, engine, fit, deadline)
    with file_lock(path.with_suffix(".lock")):
        assert not publish_fit(tmp_path, path, scope, engine, fit, deadline)
    assert not publish_fit(tmp_path, path, scope, engine, fit, monotonic() - 1)
    old = AdaptiveS1Engine.load(path)
    with file_lock(tmp_path / ".session.lock"):
        assert publish_fit(tmp_path, path, scope, engine, fit, deadline)
    assert not publish_fit(tmp_path, path, scope, old, CalibrationProfile(), deadline)
    assert engine.live_calibration == AdaptiveS1Engine.load(path).live_calibration == fit
    assert engine.des_state["fitted_revision"] == 1


def test_bound_ledger_is_opened_only_after_settlement(tmp_path, monkeypatch):
    from inferrsi.harness.executor.serving.gpu_s1 import des_screening

    root = tmp_path
    directory = root / ".private/s4/rounds/r1/execution/measure-001"
    directory.mkdir(parents=True)
    binding = {"attempt_id": "r1", "run_id": "measurement"}
    trace = _run(CalibrationProfile(alpha_req_tail_ms=0.5))
    ledger = dict(binding=binding, config=CONFIG, protocol="test", repetition=1, rows=trace.rows)
    (directory / "s4.json").write_text(json.dumps(ledger))
    receipt = dict(
        binding=binding, s4={"complete": True, "repetition": 1}, scenarios={"text": trace.buckets}
    )
    stage = dict(status="completed", id="measure-001", result=receipt)
    execution = dict(
        binding=binding,
        steps=[stage, dict(stage, id="measure-002", result=dict(receipt, binding={}))],
    )
    settings = dict(
        protocol_id="test",
        sampling={"s4": CONFIG},
        ranking=["rate"],
        objectives=[dict(id="rate", scenario="text")],
    )
    with monkeypatch.context() as m:
        m.setattr(des_screening, "read_regular", lambda *a: pytest.fail("ledger read under lock"))
        samples, evidence = des_screening._receipts("rounds/r1", execution, settings)
    assert samples == [trace.buckets] and evidence["repetitions"] == {"measure-001": 1}
    tail, first_token, match = des_screening.read_settled_trace(root, evidence, trace.rows)
    assert tail == pytest.approx(0.5)
    assert first_token == min(r["first"] - r["start"] for r in trace.rows)
    assert match["valid"] and match["matches"] == match["compared"]
    for changed in (dict(protocol="other"), dict(binding={}), dict(repetitions={"measure-001": 2})):
        assert des_screening.read_settled_trace(root, dict(evidence, **changed)) == (
            None,
            None,
            None,
        )
