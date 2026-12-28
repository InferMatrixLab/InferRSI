"""Offline Round-0 device measurements. Online screening never initializes CUDA."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import cache
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter_ns

from .contracts import (
    AnchorSample,
    DeploymentSpec,
    MicroProbeGrid,
    ProbeStep,
    ProbeTiming,
    StepCost,
    StepSpec,
    is_nonnegative_finite,
    is_positive_finite,
)
from .des_calibrator import Observation, fit_des
from .specs import get_hardware_spec
from .step_oracle import StepCostOracle
from .worker import is_pd, parse_deployment


def case_target(case, *, custom_hw_path=None, hf_config_path=None):
    """Pass only explicit overrides to the serving policy's deployment resolver."""
    target = {k: case[k] for k in ("model", "sku", "tp", "pp", "dp", "ep") if k in case}
    sku = target.get("sku", "generic")
    if not isinstance(sku, str) or not sku.strip() or sku.strip().casefold().startswith("ascend"):
        raise ValueError("Expected a non-Ascend GPU target")
    for key, path in (("custom_hw_path", custom_hw_path), ("hf_config_path", hf_config_path)):
        if path or case.get(key):
            target[key] = str(Path(path or case[key]).absolute())
    return target


def probe_deployment(identity, custom_hw_path=None):
    if is_pd(identity):
        raise ValueError("Round-0 step anchors require a single prefill/decode deployment")
    return parse_deployment(identity, custom_hw_path=custom_hw_path)


def _check_device(sku, device):
    """Reject mismatches only when the hardware catalog recognizes both devices."""
    try:
        expected = get_hardware_spec(sku).sku
        measured = get_hardware_spec(device).sku
    except ValueError:
        # Custom aliases and new device names have no reliable common identifier.
        return
    if "generic" not in (expected, measured) and expected != measured:
        raise ValueError(f"Round-0 device mismatch: expected {expected}, measured {measured}")


def _measure(torch, stream, operation, capture, warmup, repetitions) -> list[ProbeTiming]:
    for _ in range(warmup):
        operation()
    stream.synchronize()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            operation()
        operation = graph.replay
        operation()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    # Prime lazy event allocation outside both measured intervals.
    start.record(stream)
    end.record(stream)
    end.synchronize()
    samples: list[ProbeTiming] = []
    for _ in range(repetitions):
        start.record(stream)
        before = perf_counter_ns()
        operation()
        enqueue_ns = perf_counter_ns() - before
        end.record(stream)
        end.synchronize()
        samples.append(dict(device_ms=start.elapsed_time(end), host_ms=enqueue_ns / 1e6))
    return samples


def collect_probe(
    deployment: DeploymentSpec,
    steps: Iterable[StepSpec],
    build_step: Callable[[DeploymentSpec, StepSpec, int], Callable[[], object]],
    *,
    warmup: int = 3,
    repetitions: int = 9,
) -> MicroProbeGrid:
    """Build each isolated forward outside timing. Width zero denotes eager execution."""
    started = monotonic()
    if type(warmup) is not int or warmup < 1 or type(repetitions) is not int or repetitions < 1:
        raise ValueError("Expected positive warmup and repetition counts")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Round-0 measurement requires a CUDA device")
    sizes = sorted(deployment.cudagraph_capture_sizes) if deployment.cuda_graph else []
    rows: list[ProbeStep] = []
    stream = torch.cuda.Stream()
    device = torch.cuda.get_device_name(stream.device)
    _check_device(deployment.sku, device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(stream):
        for step in dict.fromkeys(steps):
            step.validate()
            width = step.capture_width(sizes)
            for bucket in (0, width) if width else (0,):
                operation = build_step(deployment, step, bucket)
                samples = _measure(torch, stream, operation, bucket, warmup, repetitions)
                rows.append(dict(step=step.to_dict(), capture_width=bucket, samples=samples))
                del operation
    if not rows:
        raise ValueError("Expected at least one step to probe")
    return dict(
        deployment=deployment.to_dict(),
        device=device,
        measurements=rows,
        elapsed_seconds=monotonic() - started,
    )


def _probe_rows(probe, deployment):
    """Reduce paired device samples. Host enqueue overlaps the device timeline."""
    if probe.get("deployment") != deployment.to_dict():
        raise ValueError("Round-0 deployment mismatch")
    if "device" in probe:
        _check_device(deployment.sku, probe["device"])
    if not probe.get("measurements") or not is_nonnegative_finite(probe.get("elapsed_seconds")):
        raise ValueError("Missing Round-0 measurements or preparation time")
    for row in probe["measurements"]:
        samples = row.get("samples")
        if not samples or any(
            not is_positive_finite(s.get("device_ms"))
            or not is_nonnegative_finite(s.get("host_ms"))
            for s in samples
        ):
            raise ValueError("Invalid paired Round-0 timings")
        yield dict(
            step=row["step"],
            capture_width=row["capture_width"],
            observed_ms=median(s["device_ms"] for s in samples),
            source="cuda_event",
        )


def probe_anchors(probe: MicroProbeGrid, deployment: DeploymentSpec) -> list[dict]:
    """Return validated, portable device measurements for one deployment."""
    return [sample.to_dict() for _, sample in anchor_modes(deployment, (), probe=probe)]


def anchor_modes(deployment, anchors, *, probe=None, unique=True):
    """Keep eager and captured observations distinct even at the same active width."""
    if probe is not None:
        anchors = [*anchors, *_probe_rows(probe, deployment)]
    sizes = sorted(deployment.cudagraph_capture_sizes) if deployment.cuda_graph else []
    eager = replace(deployment, cuda_graph=False)
    seen = set()
    rows = []
    for row in anchors:
        sample = AnchorSample.from_dict(row)
        width = sample.step.capture_width(sizes)
        measured = width if sample.capture_width is None else sample.capture_width
        if measured not in (0, width):
            raise ValueError("Invalid step anchor capture width")
        sample = replace(sample, step=sample.step.with_explicit_lengths(), capture_width=measured)
        if unique:
            key = sample.step, measured
            if key in seen:
                raise ValueError("Duplicate Round-0 step and capture width")
            seen.add(key)
        rows.append((eager if width and not measured else deployment, sample))
    return rows


def _observation(modes, price):
    rows = [(price(dep, a.step), a.observed_ms, a.weight) for dep, a in modes]
    return Observation(None, [], rows)


def step_observation(deployment, anchors, price):
    """Fitting can include independent repetitions of the same shape and mode."""
    return _observation(anchor_modes(deployment, anchors, unique=False), price)


def fit_step_anchors(modes, prior, *, noise, custom_hw_path, hf_config_path):
    """Price the measured steps with native physics before any S4 traces exist."""

    @cache
    def backend(dep):
        return StepCostOracle(
            dep, custom_hw_path=custom_hw_path, hf_config_path=hf_config_path
        ).backend

    def price(dep, step):
        return StepCost.from_raw(backend(dep).predict_raw_step(step))

    observation = _observation(modes, price)
    return fit_des([observation], {}, prior, noise=noise)
