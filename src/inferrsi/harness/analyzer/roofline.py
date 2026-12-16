"""Per-rank compute, memory and optional interconnect lower-bound diagnostics."""

import math


def _positive(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def calibrate_cuda(torch):
    """Measure attainable BF16 GEMM TFLOP/s and copy TB/s on the caller's device.

    Invoke outside scoring. Copy traffic includes both read and write bytes.
    The runtime is supplied by the worker, so CPU analysis never imports torch.
    """

    def rate(operation, work):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(3):
            operation()
        start.record()
        for _ in range(10):
            operation()
        end.record()
        end.synchronize()
        ms = _positive("CUDA elapsed time", start.elapsed_time(end))
        return _positive("calibrated rate", 10 * work / ms / 1e9)

    x = torch.ones((4096, 4096), device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    compute = rate(lambda: torch.mm(x, x, out=y), 2 * 4096**3)
    a = torch.zeros(128 * 1024**2, device="cuda", dtype=torch.uint8)
    b = torch.empty_like(a)
    bandwidth = rate(lambda: b.copy_(a), 2 * a.numel())
    return {"source": "calibrated", "gemm_tflops": compute, "copy_tbps": bandwidth}


def estimate_roofline(
    *,
    flops,
    weight_bytes,
    gemm_tflops,
    copy_tbps,
    activation_bytes=0,
    communication_bytes=0,
    link_tbps=None,
    measured_us=None,
    source="specification",
):
    """Model one workload using decimal TFLOP/s and TB/s at the same scope.

    The caller supplies traffic and work per rank. The ideal assumes full
    overlap and omits launch and dependency delays. Calibrated rates are
    empirical, so a measured-to-ideal ratio below one is possible.
    """
    if source not in ("specification", "calibrated"):
        raise ValueError("unknown rate source")
    for count in (flops, weight_bytes, activation_bytes, communication_bytes):
        if type(count) is not int or count < 0:
            raise ValueError("work and byte counts must be nonnegative integers")
    if communication_bytes or link_tbps is not None:
        _positive("link_tbps", link_tbps)
    times = {
        "compute": flops / _positive("gemm_tflops", gemm_tflops) / 1e6,
        "memory": (weight_bytes + activation_bytes) / _positive("copy_tbps", copy_tbps) / 1e6,
        "communication": communication_bytes / link_tbps / 1e6 if communication_bytes else 0,
    }
    bound = max(times, key=times.get)
    ideal = _positive("ideal_us", times[bound])
    result = {
        "source": source,
        "gemm_tflops": gemm_tflops,
        "copy_tbps": copy_tbps,
        "link_tbps": link_tbps,
        "flops": flops,
        "weight_bytes": weight_bytes,
        "activation_bytes": activation_bytes,
        "communication_bytes": communication_bytes,
        **{f"{name}_us": value for name, value in times.items()},
        "bound_by": bound,
        "ideal_us": ideal,
    }
    if measured_us is not None:
        result["measured_us"] = _positive("measured_us", measured_us)
        result["measured_to_ideal"] = _positive("measured_to_ideal", measured_us / ideal)
    return result
