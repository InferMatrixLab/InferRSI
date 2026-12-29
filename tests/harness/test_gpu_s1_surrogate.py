"""Compare interpolated device costs with native GenZ across DES and graph boundaries."""

import json
from dataclasses import replace
from statistics import mean
from types import SimpleNamespace

import pytest

from inferrsi.harness.executor.serving.gpu_s1 import (
    CalibrationProfile,
    DeploymentSpec,
    ModelSpec,
    OpDeltaOverlay,
    StepCostOracle,
    StepSpec,
    backend_available,
    genz_adapter,
    get_model_spec,
    surrogate,
)
from inferrsi.harness.executor.serving.gpu_s1.contracts import SchedulerSpec
from inferrsi.harness.executor.serving.gpu_s1.des_screening import parent_cache
from inferrsi.harness.executor.serving.gpu_s1.des_simulator import simulate
from inferrsi.harness.executor.serving.gpu_s1.genz_adapter import AdaptiveStepSurrogate

pytestmark = pytest.mark.skipif(not backend_available(), reason="requires inferrsi[gpu-s1]")
_DENSE = DeploymentSpec("qwen3-8b", "H100_SXM")
_MOE = DeploymentSpec("deepseek-v3", "H100_SXM", tp=32, ep=32)
_COMPONENTS = ("compute_ms", "memory_ms", "comm_ms")


def _check(surrogate, step):
    actual = surrogate.backend.predict_raw_step(step)
    predicted = surrogate(step)
    for key in (*_COMPONENTS, "overhead_ms"):
        assert getattr(predicted, key) == pytest.approx(actual[key])
    assert predicted.padded_tokens == actual["padded_tokens"]
    assert predicted.cuda_graph_hit == actual["cuda_graph_hit"]
    native = sum(actual[k] for k in _COMPONENTS)
    return abs(sum(getattr(predicted, k) for k in _COMPONENTS) / native - 1)


@pytest.mark.parametrize("dense_layers", [48, 24])
def test_moe_overlay_excludes_dense_ffns_and_includes_shared_experts(dense_layers):
    dep = DeploymentSpec("qwen3-30b-a3b", "H100_SXM")
    model = replace(
        get_model_spec(dep.model), num_shared_experts=1, shared_expert_intermediate_size=512
    )
    step = StepSpec("prefill", (31,))
    # A homogeneous routed block gives an independent per-layer roofline reference.
    frame, _ = StepCostOracle(dep, model=model).backend._run_genz_df(step)
    experts = frame[frame["Layer Name"].isin(("Gate", "up+gate", "down"))]
    per_layer = sum(map(max, experts["Compute time (msec)"], experts["Memory time (msec)"]))
    expected = (48 - dense_layers) * per_layer
    oracle = StepCostOracle(dep, model=replace(model, first_k_dense_replace=dense_layers))
    before = oracle.predict_step(step)
    after = oracle.predict_step(step, overlay=OpDeltaOverlay(op_runtime_multipliers={"moe": 0.5}))
    assert before.op_breakdown_ms["moe"] == pytest.approx(expected)
    assert before.ms - after.ms == pytest.approx(expected / 2)
    assert after.op_breakdown_ms["gemm"] == before.op_breakdown_ms["gemm"]


@pytest.mark.parametrize("step", [StepSpec("prefill", (31,)), StepSpec("decode", (128,) * 3)])
def test_launch_override_matches_native_surrogate_and_cached_fallback(step, tmp_path, monkeypatch):
    path = tmp_path / "physics.json"
    cal = CalibrationProfile(launch_overhead_us=1, alpha_host_ms=0.25, step_host_ms=0.5)
    oracle = StepCostOracle(_DENSE, calibration=cal, cache_path=path)
    proxy = AdaptiveStepSurrogate(oracle.backend)
    raw = oracle.backend.predict_raw_step(step)
    hw = oracle.hardware
    ratio = (
        hw.launch_overhead_cudagraph_us / hw.launch_overhead_eager_us
        if raw["cuda_graph_hit"]
        else 1
    )
    device = sum(raw[k] for k in _COMPONENTS)
    expected = device + raw["total_kernels"] * ratio / 1000 + 0.25
    assert oracle.predict_step(step).ms == pytest.approx(expected)
    assert proxy(step).duration(cal) == pytest.approx(expected)
    assert proxy(step).duration(CalibrationProfile()) == pytest.approx(device + raw["overhead_ms"])

    # Legacy rows have the kernel count, so a cache-only replay can recover the launch prior.
    doc = json.loads(path.read_text())
    (row,) = doc["steps"].values()
    del row["eager_launches"]
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    backend = StepCostOracle(_DENSE, cache_path=path).backend
    backend.cache_only = True
    warm = AdaptiveStepSurrogate(backend)
    warm._table["fallback"] = ["small_prefill", "decode"]
    assert warm(step).duration(cal) == pytest.approx(expected)
    fitted = replace(cal, alpha_eager_launch_ms=0.75, alpha_graph_ms=0.75)
    assert warm(step).duration(fitted) == pytest.approx(device + 0.75)
    assert warm.stats["fallback_shapes"] == 1 and warm.stats["native_calls"] == 0


def test_parent_replay_only_invalidates_unapplied_launch_overrides(tmp_path):
    path = tmp_path / "physics.json"
    stats = AdaptiveStepSurrogate(StepCostOracle(_DENSE).backend).stats
    for cal, replay in (
        (CalibrationProfile(), False),
        (CalibrationProfile(launch_overhead_us=1), True),
        (
            CalibrationProfile(launch_overhead_us=1, alpha_eager_launch_ms=1, alpha_graph_ms=1),
            False,
        ),
    ):
        engine = SimpleNamespace(live_calibration=cal, des_state={})
        args = path, {}, "parent", _DENSE, {}, engine
        parent, key, _ = parent_cache(*args)
        key.pop("calibrated_launch", None)
        parent.write_text(json.dumps(dict(key=key, surrogate=stats)))
        assert (parent_cache(*args)[2] is None) is replay


@pytest.mark.parametrize("length", [4096, 16384])
def test_causal_attention_conserves_work_but_charges_each_chunk(length):
    model = ModelSpec("tiny-llama-63m", 8, 768, 2048, 12, 4, 64, 8192, 16512)
    dep = DeploymentSpec(model.name, "RTX_4060_Laptop")
    backend = StepCostOracle(dep, model=model).backend
    proxy = AdaptiveStepSurrogate(backend)
    cal = CalibrationProfile(alpha_eager_launch_ms=0.5, alpha_eager_floor_ms=8.0)

    def price(chunk):
        rectangular = causal = flops = elapsed = 0.0
        for prefix in range(0, length, chunk):
            step = StepSpec("prefill", (prefix + chunk,), prefix=prefix)
            ref = backend.predict_raw_step(step, causal=False)
            raw = backend.predict_raw_step(step)
            assert raw["kv_memory_gb"] == ref["kv_memory_gb"]
            assert raw["overhead_ms"] == ref["overhead_ms"] > 0
            rectangular += ref["op_breakdown_ms"]["attention"]
            causal += raw["op_breakdown_ms"]["attention"]
            flops += raw["total_flops"]
            _check(proxy, step)
            cost = proxy(step)
            device = sum(getattr(cost, k) for k in _COMPONENTS)
            assert cost.duration(cal) == pytest.approx(max(8.0, device + 0.5))
            elapsed += cost.duration(cal)
        return rectangular, causal, flops, elapsed

    coarse, fine = price(4096), price(1024)
    assert coarse[0] > fine[0]
    assert coarse[1:3] == pytest.approx(fine[1:3])
    assert coarse[3] < fine[3]
    assert proxy.stats["native_intervals"] == []


def test_mixed_causal_mask_preserves_prefix_and_decode_rows():
    backend = StepCostOracle(replace(_DENSE, kv_cache_dtype="fp8")).backend
    proxy = AdaptiveStepSurrogate(backend)
    step = StepSpec(
        "mix", prefill_tokens=(1, 7, 256), prefill_prefixes=(0, 4096, 15), decode_contexts=(120,)
    )
    raw = backend.predict_raw_step(step)
    ref = backend.predict_raw_step(step, causal=False)
    model = backend.model
    # Two matrix products per head, each with a BF16 score tensor and two FLOPs per MAC.
    masked = sum(q * (q - 1) // 2 for q in step.prefill_tokens)
    scores = 2 * model.num_hidden_layers * model.num_attention_heads * masked
    assert ref["total_flops"] - raw["total_flops"] == pytest.approx(scores * model.head_dim * 2)
    assert ref["total_bytes"] - raw["total_bytes"] == pytest.approx(scores * 2)
    assert raw["kv_memory_gb"] == ref["kv_memory_gb"]
    _check(proxy, step)


@pytest.mark.parametrize("dep,left,n,right", [(_DENSE, 256, 320, 1024), (_MOE, 16, 31, 64)])
def test_roofline_and_expert_transitions_beat_fixed_interpolation(dep, left, n, right):
    backend = StepCostOracle(dep).backend
    surrogate = AdaptiveStepSurrogate(backend)

    def native(tokens):
        row = backend.predict_raw_step(StepSpec("prefill", (tokens,)))
        return sum(row[k] for k in _COMPONENTS)

    a, b = native(left), native(right)
    fixed = a + (b - a) * (n - left) / (right - left)
    assert abs(fixed / native(n) - 1) > 0.02
    widths = (1, 5, 16, 28, 29, 31, 32, 33, 63, 64, 65, 252, 253, 266, 271, 320, 471, 1023, 8191)
    errors = [_check(surrogate, StepSpec("prefill", (width,))) for width in widths]
    mixed = StepSpec(
        "mix",
        prefill_tokens=(1, 73, 513),
        prefill_prefixes=(0, 64, 8192),
        decode_contexts=(3, 500, 1180),
    )
    errors.append(_check(surrogate, mixed))
    assert mean(errors) < 0.01
    assert surrogate.stats["weighted_error"] < 0.01
    assert surrogate.stats["native_calls"] <= 20
    assert surrogate.stats["fallback_shapes"] == 0
    assert not surrogate.stats["low_surrogate_confidence"]


def test_cuda_graph_pads_dense_moe_and_sync_without_padding_kv():
    step = StepSpec("decode", (1024, 256, 12))
    graph = StepCostOracle(replace(_MOE, cudagraph_capture_sizes=(16, 8, 2))).backend
    eager = StepCostOracle(replace(_MOE, cuda_graph=False)).backend
    exact = eager.predict_raw_step(step)
    padded = graph.predict_raw_step(step)
    assert padded == graph.predict_raw_step(step, causal=False)
    full = eager.predict_raw_step(StepSpec("decode", step.lengths + (1,) * 5))
    assert padded["active_tokens"] == 3 and padded["padded_tokens"] == 5
    assert padded["op_breakdown_ms"]["attention"] == exact["op_breakdown_ms"]["attention"]
    assert padded["kv_memory_gb"] == exact["kv_memory_gb"] < full["kv_memory_gb"]
    for name in ("gemm", "moe", "comm"):
        assert padded["op_breakdown_ms"][name] == full["op_breakdown_ms"][name]
        assert padded["op_breakdown_ms"][name] > exact["op_breakdown_ms"][name]
    surrogate = AdaptiveStepSurrogate(graph)
    _check(surrogate, step)
    miss = StepSpec("decode", (512,) * 17)
    _check(surrogate, miss)
    assert not surrogate(miss).cuda_graph_hit
    assert not surrogate(StepSpec("mix", prefill_tokens=(2,), decode_contexts=(3,))).cuda_graph_hit


def test_disk_cache_reuses_physics_across_engine_changes(tmp_path, monkeypatch):
    path = tmp_path / "physics.json"
    baseline = AdaptiveStepSurrogate(StepCostOracle(_DENSE, cache_path=path).backend)
    assert not baseline.stats["cache_hit"] and baseline.stats["build_seconds"] > 0
    doc = json.loads(path.read_text())
    (key,) = doc["surrogates"]
    assert json.loads(key)["deployment"]["model"] == _DENSE.model
    adjusted = replace(
        _DENSE,
        scheduler=SchedulerSpec(16, 2048),
        cudagraph_capture_sizes=(8,),
        block_size=32,
        gpu_memory_utilization=0.8,
    )
    backend = StepCostOracle(adjusted, cache_path=path).backend
    monkeypatch.setattr(backend, "_run_genz_df", lambda _: pytest.fail("unexpected native probe"))
    warm = AdaptiveStepSurrogate(backend)
    step = StepSpec("decode", (4096, 2048, 1024))
    assert warm(step).padded_tokens == 5 and baseline(step).padded_tokens == 1
    assert warm.stats["cache_hit"] and warm.stats["cache_seconds"] > 0
    assert warm.stats["import_seconds"] == warm.stats["build_seconds"] == 0
    assert warm.stats["native_calls"] == 0
    candidate = AdaptiveStepSurrogate(
        StepCostOracle(replace(adjusted, tp=2), cache_path=path).backend
    )
    assert not candidate.stats["cache_hit"]
    assert candidate.pair_error(json.loads(json.dumps(warm.stats, allow_nan=False))) < 0.005
    assert candidate.stats["import_seconds"] == 0


def test_causal_costs_invalidate_old_physics_and_parent_traces(tmp_path, monkeypatch):
    path = tmp_path / "physics.json"
    step = StepSpec("prefill", (2048,))
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    with monkeypatch.context() as old:
        old.setattr(genz_adapter, "_CACHE_SCHEMA", 3)
        legacy = StepCostOracle(_DENSE, cache_path=path).backend
        AdaptiveStepSurrogate(legacy)
        legacy.predict_raw_step(step)
    backend = StepCostOracle(_DENSE, cache_path=path).backend
    proxy = AdaptiveStepSurrogate(backend)
    assert not proxy.stats["cache_hit"]
    before = backend.native_calls
    _check(proxy, step)
    assert backend.native_calls == before + 1
    old_stats = proxy.stats
    del old_stats["prefill_attention"]
    assert proxy.requires_replay(old_stats)
    assert not proxy.requires_replay(proxy.stats)


@pytest.mark.parametrize("kv_first", [False, True])
def test_first_import_is_charged_once_and_excluded_from_build(monkeypatch, kv_first):
    # Simulate cold module state without unloading GenZ or changing the process-wide clock.
    monkeypatch.setattr(genz_adapter, "_KV_BLOCKS_CACHE", {})
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    monkeypatch.setattr(genz_adapter, "sys", SimpleNamespace(modules={}))
    monkeypatch.setattr(genz_adapter, "_GENZ_IMPORT_SECONDS", 0.0)
    monkeypatch.setattr(genz_adapter, "monotonic", iter((1.0, 3.0)).__next__)
    monkeypatch.setattr(surrogate, "monotonic", iter((3.0 if kv_first else 0.0, 4.0)).__next__)
    oracle = StepCostOracle(_DENSE)
    if kv_first:
        oracle.kv_capacity_blocks()
    proxy = AdaptiveStepSurrogate(oracle.backend)
    assert genz_adapter.genz_import_seconds() == 2.0
    assert proxy.stats["import_seconds"] == (0.0 if kv_first else 2.0)
    assert proxy.stats["build_seconds"] == (1.0 if kv_first else 2.0)


@pytest.mark.parametrize("error", [0.003, 0.002499])
def test_opposite_parent_and_child_errors_recheck_legacy_tables(tmp_path, monkeypatch, error):
    monkeypatch.setattr(genz_adapter, "_RAW_STEP_CACHE", {})
    original = AdaptiveStepSurrogate._estimate

    def biased(self, width, active, prefill, decode):
        result = original(self, width, active, prefill, decode)
        if prefill and decode:
            sign = -1 if self.backend.deployment.tp == 1 else 1
            device = sum(getattr(result, k) for k in _COMPONENTS)
            return replace(result, memory_ms=result.memory_ms + sign * error * device)
        return result

    monkeypatch.setattr(AdaptiveStepSurrogate, "_estimate", biased)
    path = tmp_path / "physics.json"
    deployments = [_DENSE, replace(_DENSE, tp=2)]

    def build():
        return [
            AdaptiveStepSurrogate(StepCostOracle(d, cache_path=path).backend) for d in deployments
        ]

    parent, child = build()
    assert child.stats["validation"]["mix"] / parent.stats["validation"]["mix"] - 1 > 0.005
    assert child.stats["native_intervals"] == parent.stats["native_intervals"] == ["mix"]
    assert child.requires_replay(dict(parent.stats, native_intervals=[]))
    assert not child.requires_replay(parent.stats)

    doc = json.loads(path.read_text())
    for table in doc["surrogates"].values():
        table["fallback"] = []
    path.write_text(json.dumps(doc))
    parent, child = build()
    step = StepSpec("mix", prefill_tokens=(37,), decode_contexts=(1019, 2062))
    for proxy in (parent, child):
        assert proxy.stats["cache_hit"] and proxy.stats["native_calls"] == 0
        proxy(step)
        _check(proxy, step)
        assert proxy.stats["native_calls"] == 1
        assert proxy.stats["fallback_shapes"] == 1
        assert not proxy.stats["low_surrogate_confidence"]
    assert child.pair_error(parent.stats) < 0.005


def test_native_fallback_is_local_and_deadline_is_visible(monkeypatch):
    original = AdaptiveStepSurrogate._estimate

    def biased(self, width, active, prefill, decode):
        result = original(self, width, active, prefill, decode)
        if prefill and decode:
            return replace(result, memory_ms=result.memory_ms + 50)
        return result

    monkeypatch.setattr(AdaptiveStepSurrogate, "_estimate", biased)
    surrogate = AdaptiveStepSurrogate(StepCostOracle(_DENSE).backend)
    step = StepSpec("mix", prefill_tokens=(217,), decode_contexts=(1030,))
    assert surrogate.stats["validation"]["mix"] > 1.01
    first = surrogate(step)
    calls = surrogate.stats["native_calls"]
    assert first == surrogate(step)
    _check(surrogate, step)
    _check(surrogate, StepSpec("decode", (1030,)))
    assert surrogate.stats["fallback_shapes"] == 1
    assert surrogate.stats["native_intervals"] == ["mix"]
    assert surrogate.stats["weighted_error"] < 0.01
    assert surrogate.stats["native_calls"] == calls
    assert not surrogate.stats["low_surrogate_confidence"]
    surrogate.deadline = 0.0
    surrogate(replace(step, decode_contexts=(1031,)))
    assert surrogate.stats["low_surrogate_confidence"]
    assert surrogate.stats["weighted_error"] > 0.01
    assert surrogate.stats["native_calls"] == calls
    with pytest.raises(TimeoutError):
        AdaptiveStepSurrogate(StepCostOracle(_DENSE).backend, deadline=0.0)


def test_unverified_table_is_not_published(tmp_path, monkeypatch):
    native = AdaptiveStepSurrogate._probe

    def expire_during_validation(self, step):
        if step == StepSpec("prefill", (320,)):
            self.deadline = 0.0
        return native(self, step)

    monkeypatch.setattr(AdaptiveStepSurrogate, "_probe", expire_during_validation)
    path = tmp_path / "physics.json"
    partial = AdaptiveStepSurrogate(StepCostOracle(_DENSE, cache_path=path).backend)
    assert partial.stats["low_surrogate_confidence"]
    assert partial(StepSpec("decode", (32,))).memory_ms > 0
    assert partial.stats["weighted_error"] is None
    assert not path.exists()


def test_step_frequency_weighting_on_continuous_batching():
    surrogate = AdaptiveStepSurrogate(StepCostOracle(_DENSE).backend)
    surrogate(StepSpec("prefill", (100,)))
    surrogate.reset_frequencies()
    shapes = []

    def price(step):
        shapes.append(step)
        return surrogate(step)

    result = simulate(
        {"profile": "short", "concurrency": 8},
        SchedulerSpec(4, 4096, 256),
        price,
        block_size=16,
        capacity_blocks=None,
        calibration=CalibrationProfile(),
    )
    stats = surrogate.stats
    assert stats["frequencies"]["mix"] > 0 and stats["frequencies"]["decode"] > 0
    assert sum(stats["frequencies"].values()) == result.stats["steps"]
    errors = []
    for step, cost in zip(shapes, result.costs, strict=True):
        expected = surrogate.backend.predict_raw_step(step)
        device = sum(expected[k] for k in _COMPONENTS)
        errors.append(abs((cost.compute_ms + cost.memory_ms + cost.comm_ms) / device - 1))
    assert mean(errors) < 0.01 and stats["weighted_error"] < 0.01
