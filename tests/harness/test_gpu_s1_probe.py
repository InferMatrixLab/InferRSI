"""Round-0 paired measurements and separation of device and scheduler time."""

import json
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from gpu_screening import prepare, probe

from inferrsi.harness.executor.serving import gpu_s1
from inferrsi.harness.executor.serving.gpu_s1 import (
    CalibrationProfile,
    DeploymentSpec,
    SchedulerSpec,
    StepCost,
    StepSpec,
    collect_probe,
    fit_des,
    probe_anchors,
    simulate,
)
from inferrsi.harness.executor.serving.gpu_s1.micro_probe import step_observation

_DEP = DeploymentSpec("qwen3-8b", "RTX_4060_Laptop", cudagraph_capture_sizes=(4, 1))
_PREFILL = StepSpec("prefill", (256,))
_DECODE = StepSpec("decode", (128, 512))
_MIX = StepSpec("mix", prefill_tokens=(64,), decode_contexts=(512,))


def _settings(dep=_DEP):
    config = dict(
        gpu_sku=dep.sku,
        hardware_profile=dict(model=dep.model, devices=dep.tp, parallelism=dict(tp=dep.tp)),
        cudagraph_capture_sizes=list(dep.cudagraph_capture_sizes),
    )
    return dict(protocol_id="gpu", conditions=dict(runtime="vllm_cuda", effective_config=config))


def _probe(host_ms=12):
    rows = []
    for step, width, target in (
        (_PREFILL, 0, 11),
        (_DECODE, 0, 5),
        (_DECODE, 4, 5.5),
        (_MIX, 0, 8),
    ):
        samples = [dict(device_ms=t, host_ms=host_ms) for t in (target, target + 90, target - 1)]
        rows.append(dict(step=step.to_dict(), capture_width=width, samples=samples))
    return dict(deployment=_DEP.to_dict(), measurements=rows, elapsed_seconds=1.5)


def _cost(dep, step):
    graph = dep.cuda_graph and step.phase == "decode"
    work = {"decode": 1.5 if graph else 1, "prefill": 4, "mix": 2.5}[step.phase]
    return StepCost(work, 1, 0, 0.5, graph)


def test_paired_events_fit_only_device_time_and_des_adds_scheduler_once():
    anchors = probe_anchors(_probe(), _DEP)
    assert anchors == probe_anchors(_probe(host_ms=0.001), _DEP)
    observed = step_observation(_DEP, anchors, _cost)
    assert [(cost.cuda_graph_hit, t) for cost, t, _ in observed.anchors] == [
        (False, 11),
        (False, 5),
        (True, 5.5),
        (False, 8),
    ]
    prior = CalibrationProfile(step_host_ms=0.7)
    fit = fit_des([observed], {}, prior)
    assert fit.step_host_ms == 0.7
    assert fit.alpha_req_start_ms == fit.alpha_req_tail_ms == 0
    assert fit.alpha_eager_launch_ms == pytest.approx(1)
    assert fit.alpha_graph_ms == pytest.approx(0.5)
    assert fit.beta_compute == fit.beta_memory == pytest.approx(2)
    assert fit.anchor_count == 4
    run = simulate(
        dict(profile="short", concurrency=4, top_k=5),
        SchedulerSpec(1),
        lambda step: _cost(_DEP, step),
        block_size=16,
        capacity_blocks=None,
        calibration=fit,
    )
    assert run.rows[0]["first"] == pytest.approx(11.7)
    assert next(iter(run.buckets.values()))["tpot"] == pytest.approx(6.2)


def test_isolated_launch_with_fixed_device_scale_follows_measured_residuals():
    # A constant device column cannot be distinguished from a mode intercept.
    cost = StepCost(0, 10, 0, 1, False)
    anchors = [dict(step=_PREFILL.to_dict(), observed_ms=t) for t in (18, 22)]
    observed = step_observation(_DEP, anchors, lambda dep, step: cost)
    fit = fit_des([observed], {}, CalibrationProfile())
    expected = sum(1 / t for t in (18, 22)) / sum(1 / t**2 for t in (18, 22))
    assert fit.beta_memory == 1
    assert cost.duration(fit) == pytest.approx(expected)


@pytest.mark.parametrize("memory", [1.2, 2.0])
def test_fixed_unequal_multipliers_do_not_shift_launch(memory):
    cost = StepCost(0, 10, 0, 1, False)
    anchor = dict(step=_PREFILL.to_dict(), observed_ms=10 * memory + 5)
    observed = step_observation(_DEP, [anchor], lambda dep, step: cost)
    fit = fit_des([observed], {}, CalibrationProfile(beta_memory=memory))
    assert (fit.beta_compute, fit.beta_memory) == (1, memory)
    assert fit.alpha_eager_launch_ms == pytest.approx(5)
    assert cost.duration(fit) == pytest.approx(anchor["observed_ms"])


def test_explicit_anchor_defaults_to_deployment_mode():
    row = dict(step=_DECODE.to_dict(), observed_ms=2.5, weight=0.8)
    for enabled in (True, False):
        dep = replace(_DEP, cuda_graph=enabled)
        assert step_observation(dep, [row], _cost).anchors == [(_cost(dep, _DECODE), 2.5, 0.8)]
    for invalid in (
        dict(weight=0),
        dict(capture_width=2),
        dict(capture_width=True),
        dict(step=_PREFILL.to_dict(), capture_width=4),
    ):
        with pytest.raises(ValueError):
            step_observation(_DEP, [row | invalid], _cost)


@pytest.mark.parametrize(
    "patch",
    [
        dict(device_ms=0),
        dict(host_ms=-1),
        dict(device_ms=float("nan")),
        dict(host_ms=float("inf")),
        dict(host_ms=None),
    ],
)
def test_invalid_probe_sample_is_not_silently_dropped(patch):
    probe = _probe()
    probe["measurements"][0]["samples"][0].update(patch)
    with pytest.raises(ValueError, match="paired"):
        probe_anchors(probe, _DEP)


def test_probe_requires_matching_deployment_and_preparation_cost():
    with pytest.raises(ValueError, match="deployment"):
        probe_anchors(_probe(), replace(_DEP, quantization="fp8"))
    with pytest.raises(ValueError, match="preparation"):
        probe_anchors(dict(_probe(), elapsed_seconds=-1), _DEP)
    duplicate = _probe()
    duplicate["measurements"].append(duplicate["measurements"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        probe_anchors(duplicate, _DEP)
    with pytest.raises(ValueError, match="repetition"):
        collect_probe(_DEP, [_DECODE], None, repetitions=0)


def test_probe_rejects_a_known_device_mismatch_on_collection_and_import(monkeypatch):
    device = "NVIDIA A100-SXM4-80GB"
    cuda = SimpleNamespace(
        is_available=lambda: True,
        Stream=lambda: SimpleNamespace(device=3),
        get_device_name={3: device}.__getitem__,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    with pytest.raises(ValueError, match="device mismatch"):
        collect_probe(_DEP, [_DECODE], None)
    with pytest.raises(ValueError, match="device mismatch"):
        probe_anchors(dict(_probe(), device=device), _DEP)
    for sku in ("A100_80G", "generic", "Custom Card"):
        dep = replace(_DEP, sku=sku)
        assert probe_anchors(dict(_probe(), deployment=dep.to_dict(), device=device), dep)


def test_probe_and_prepare_infer_the_same_deployment(tmp_path, monkeypatch):
    dep = replace(_DEP, tp=2)
    settings = _settings(dep)
    case = dict(reuse=1, steps=[_DECODE.to_dict()])
    evaluation, shapes, output, factory = (
        tmp_path / name for name in ("evaluation.json", "case.json", "probe.json", "factory.py")
    )
    evaluation.write_text(json.dumps(settings))
    shapes.write_text(json.dumps(case))
    factory.write_text("build_step = None\n")
    monkeypatch.setattr(
        sys, "argv", ["probe", *map(str, (evaluation, shapes, output)), "--factory", str(factory)]
    )

    def collect(deployment, steps, build_step, **kwargs):
        assert deployment == dep and steps == [_DECODE]
        return dict(
            _probe(), deployment=deployment.to_dict(), measurements=_probe()["measurements"][1:3]
        )

    monkeypatch.setattr(gpu_s1, "collect_probe", collect)
    monkeypatch.setattr(gpu_s1, "backend_available", lambda: False)
    probe.main()
    policy = prepare.prepare(settings, case, probe=json.loads(output.read_bytes()))
    assert policy["identity"]["tp"] == 2
    assert policy["calibration_prior"] == policy["calibration"] == CalibrationProfile().to_dict()
    assert policy["unavailable"] == "missing_gpu_s1_extra"


def test_prepare_validates_combined_modes_without_genz(monkeypatch):
    monkeypatch.setattr(gpu_s1, "backend_available", lambda: False)
    anchor = dict(step=_DECODE.to_dict(), observed_ms=2)
    for invalid in (
        dict(weight=0),
        dict(weight=None),
        dict(capture_width=2),
        dict(capture_width=True),
    ):
        with pytest.raises(ValueError, match="capture width|weight"):
            prepare.prepare(_settings(), dict(reuse=1, step_anchors=[anchor | invalid]))
    mixed = dict(step=replace(_MIX, lengths=(64, 512)).to_dict(), observed_ms=4)
    for rows, grid in (
        ([anchor, dict(anchor, capture_width=4)], None),
        ([anchor], _probe()),
        ([mixed], _probe()),
    ):
        with pytest.raises(ValueError, match="Duplicate"):
            prepare.prepare(_settings(), dict(reuse=1, step_anchors=rows), probe=grid)
    prepared = prepare.prepare(_settings(), dict(reuse=1, step_anchors=[anchor]))
    assert prepared["step_anchors"][0]["capture_width"] == 4


@pytest.mark.skipif(not gpu_s1.backend_available(), reason="requires inferrsi[gpu-s1]")
def test_matrix_keeps_prior_and_skips_table_when_probe_exceeds_budget():
    settings = dict(_settings(), sampling=dict(s4=dict(profile="short", concurrency=4, top_k=5)))
    case = dict(reuse=1, history=dict(cold=[1]), deployment=dict(entry="deployment.json"))
    policy = prepare.prepare(
        settings,
        case,
        probe=_probe(),
        calibration=dict(step_host_ms=0.4),
        kineto_summary={"gemm": 5},
    )
    assert "steps" not in policy and not policy["table"]
    assert policy["preparation_seconds"] >= 1.5
    prior, fit = policy["calibration_prior"], policy["calibration"]
    assert prior["step_host_ms"] == fit["step_host_ms"] == 0.4
    assert prior["hotspot_shares"]["gemm"] == fit["hotspot_shares"]["gemm"] == 1
    assert prior["anchor_count"] == 0 and fit["anchor_count"] == 4


@pytest.mark.skipif(not gpu_s1.backend_available(), reason="requires inferrsi[gpu-s1]")
@pytest.mark.parametrize("include_prefill", [False, True])
def test_prepare_reuses_mixed_step_with_implicit_lengths(monkeypatch, include_prefill):
    dep = replace(_DEP, sku="A100_80G")
    grid = dict(_probe(), deployment=dep.to_dict())
    grid["measurements"] = grid["measurements"][-1:]
    anchors = [dict(step=_PREFILL.to_dict(), observed_ms=10)] if include_prefill else []
    case = dict(reuse=10, history=dict(cold=[100]), step_anchors=anchors)
    settings = _settings(dep)
    policy = prepare.prepare(settings, case, probe=grid)
    assert len(policy["table"]) == 1 + len(anchors)
    assert policy["table"][-1]["lengths"] == [64, 512]
    assert policy["steps"][-1]["lengths"] == [64, 512]
    monkeypatch.setattr(prepare, "predict", lambda _: pytest.fail("unexpected table rebuild"))
    cached = json.loads(json.dumps(policy))
    assert prepare.prepare(settings, case, probe=grid, cached=cached)["table"] == policy["table"]


@pytest.mark.skipif(os.getenv("INFERRSI_TEST_CUDA") != "1", reason="requires explicit CUDA opt-in")
def test_cuda_graph_and_eager_record_paired_samples_on_real_device():
    import torch

    calls = []

    def build_step(dep, step, width):
        calls.append((step.phase, width))
        source = torch.ones((width or 2, 65536), device="cuda")
        return lambda: source.add_(1)

    dep = replace(_DEP, sku=torch.cuda.get_device_name())
    result = collect_probe(dep, [_PREFILL, _DECODE, _DECODE, _MIX], build_step, repetitions=3)
    assert result["device"] == dep.sku
    assert calls == [("prefill", 0), ("decode", 0), ("decode", 4), ("mix", 0)]
    assert all(len(row["samples"]) == 3 for row in result["measurements"])
    assert len(probe_anchors(result, dep)) == 4
