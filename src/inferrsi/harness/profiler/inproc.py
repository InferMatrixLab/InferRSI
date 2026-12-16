"""In-process capture over a worker-supplied profiler and activity set."""

import hashlib
import math
import re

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


_MARKERS = {
    "communication": ("nccl", "rccl", "allreduce", "all_reduce"),
    "attention": ("attention", "fmha", "flash_fwd"),
    "matmul": ("gemm", "matmul", "cublas", "cutlass"),
    "normalization": ("norm", "rms", "adaln"),
    "rotary": ("rope", "rotary"),
    "activation": ("silu", "swiglu", "gelu"),
    "elementwise": ("elementwise", "vectorized", "pointwise"),
    "reduction": ("reduce", "reduction"),
}


def _kernel_family(name):
    lower = name.lower()
    for family, markers in _MARKERS.items():
        if any(marker in lower for marker in markers):
            return family
    return "other"


def _kernel_index(summary):
    # A caller can supply a saved baseline. Never project its arbitrary labels.
    rows = summary.get("kernels")
    if not isinstance(rows, list) or not rows:
        raise ValueError("profile lacks kernel details")
    index = {}
    for row in rows:
        if not isinstance(row, dict) or not {"id", "family", "calls", "total_us"} <= row.keys():
            raise ValueError("missing kernel detail")
        key = row["id"]
        total = row["total_us"]
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{64}", key)
            or key in index
            or row["family"] not in (*_MARKERS, "other")
            or type(row["calls"]) is not int
            or row["calls"] <= 0
            or type(total) not in (int, float)
            or not math.isfinite(total)
            or total <= 0
        ):
            raise ValueError("invalid kernel detail")
        index[key] = row
    count = summary.get("kernel_count")
    if type(count) is not int or sum(row["calls"] for row in rows) != count:
        raise ValueError("incomplete kernel summary")
    return index


def compare_kernels(baseline, candidate):
    """Compare matching rank/workload captures, including added and removed symbols.

    Positive delta_us means greater summed device duration in the candidate.
    Different streams may overlap and these deltas do not measure wall time.
    """
    if not baseline.get("decoder_version") or baseline["decoder_version"] != candidate.get(
        "decoder_version"
    ):
        raise ValueError("incompatible kernel decoders")
    before, after = _kernel_index(baseline), _kernel_index(candidate)
    changes = []
    for key in before.keys() | after.keys():
        old, new = before.get(key, {}), after.get(key, {})
        if old and new and old["family"] != new["family"]:
            raise ValueError("inconsistent kernel family")
        old_us, new_us = old.get("total_us", 0), new.get("total_us", 0)
        changes.append(
            {
                "id": key,
                "family": (old or new)["family"],
                "before_calls": old.get("calls", 0),
                "after_calls": new.get("calls", 0),
                "before_us": old_us,
                "after_us": new_us,
                "delta_us": new_us - old_us,
            }
        )
    return sorted(changes, key=lambda row: (-abs(row["delta_us"]), row["id"]))


def capture_summary(work, torch, *, baseline=None):
    """Profile one untimed CUDA workload, returning only rank-local diagnostics.

    The kernel ID is a digest of the exact symbol. Symbols, paths, and arguments
    stay private. Device categories partition elapsed time. Per-symbol and family
    totals can overlap across streams. Use a baseline from the same rank and
    workload for a differential report. Neither report is a score.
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
    kernels = {}
    for event in iter_profile_events(raw, compressed=False):
        if event.get("cat") == "kernel":
            name = event.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("missing kernel symbol")
            if name not in kernels:
                key = hashlib.sha256(name.encode("utf-8", errors="surrogatepass")).hexdigest()
                kernels[name] = dict(id=key, family=_kernel_family(name), calls=0, total_us=0)
            row = kernels[name]
            row["calls"] += 1
            row["total_us"] += event["dur"]
            family = row["family"]
            calls[family] += 1
            totals[family] += event["dur"]
    if not calls:
        raise ValueError("CUDA trace has no kernels")
    result = {
        "decoder_version": version.value,
        "kernels": sorted(kernels.values(), key=lambda row: (-row["total_us"], row["id"])),
        "device_active_us": _member_device_active_us(devices),
        "category_us": devices[0]["category_us"],
        "kernel_count": sum(calls.values()),
        "kernel_launches": summary["counters"].get("kernel_launches"),
        "top_kernels": [
            {"family": key, "calls": calls[key], "total_us": value}
            for key, value in totals.most_common(5)
        ],
    }
    if baseline is not None:
        result["kernel_delta"] = compare_kernels(baseline, result)
    return result
