"""In-process capture over a worker-supplied profiler and activity set."""

from .decoders import decode_bytes


class InprocCapture:
    def __init__(self, profiler, activities):
        self.session = profiler.profile(activities=activities)

    def start(self):
        self.trace = self.session.__enter__()

    def stop(self):
        self.session.__exit__(None, None, None)
        return self.trace

    def export(self, path, decoder_version):
        self.trace.export_chrome_trace(str(path))
        from ..records.optimization_log import read_regular
        from ..records.profile_evidence import raw_limit

        return decode_bytes(read_regular(path, raw_limit(decoder_version)), decoder_version)


def _kernel_family(name):
    # Only these fixed labels leave the worker. Kernel symbols can contain
    # source paths, template arguments, and user-defined identifiers.
    lower = name.lower()
    for family, markers in (
        ("communication", ("nccl", "rccl", "allreduce", "all_reduce")),
        ("attention", ("attention", "fmha", "flash_fwd")),
        ("matmul", ("gemm", "matmul", "cublas", "cutlass")),
        ("normalization", ("norm", "rms", "adaln")),
        ("rotary", ("rope", "rotary")),
        ("activation", ("silu", "swiglu", "gelu")),
        ("elementwise", ("elementwise", "vectorized", "pointwise")),
        ("reduction", ("reduce", "reduction")),
    ):
        if any(marker in lower for marker in markers):
            return family
    return "other"


def capture_summary(work, torch):
    """Profile one untimed CUDA workload, returning only rank-local diagnostics.

    Device categories partition elapsed time. The top five kernel families
    sum event durations, which can overlap across streams. Neither is a score.
    """
    from collections import Counter
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ..records.optimization_log import read_regular
    from ..records.profile_evidence import DecoderVersion, raw_limit
    from ..records.profile_timeline import iter_profile_events
    from .summary import _member_device_active_us

    profiler = torch.profiler
    activity = profiler.ProfilerActivity
    capture = InprocCapture(profiler, [activity.CPU, activity.CUDA])
    torch.cuda.synchronize()
    capture.start()
    try:
        work()
        torch.cuda.synchronize()
    finally:
        capture.stop()

    version = DecoderVersion.KINETO_SUMMARY
    with TemporaryDirectory() as directory:
        path = Path(directory) / "profile.json"
        summary = capture.export(path, version)
        devices = summary["devices"]
        if len(devices) != 1 or "incomplete_device_activity" in summary["coverage"]["notes"]:
            raise ValueError("expected one complete CUDA device trace")
        # Kineto's operator summary truncates high-cardinality profiles. Count
        # all complete GPU kernels using the same bounded trace reader.
        raw = read_regular(path, raw_limit(version))
    calls, totals = Counter(), Counter()
    for event in iter_profile_events(raw, compressed=False):
        if event.get("cat") == "kernel":
            family = _kernel_family(str(event.get("name", "")))
            calls[family] += 1
            totals[family] += event["dur"]
    if not calls:
        raise ValueError("CUDA trace has no kernels")
    return {
        "decoder_version": version.value,
        "device_active_us": _member_device_active_us(devices),
        "category_us": devices[0]["category_us"],
        "kernel_count": sum(calls.values()),
        "kernel_launches": summary["counters"].get("kernel_launches"),
        "top_kernels": [
            {"family": key, "calls": calls[key], "total_us": value}
            for key, value in totals.most_common(5)
        ],
    }
