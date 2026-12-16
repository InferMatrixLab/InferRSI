"""Use the actual Kineto decoder without importing a device runtime."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.profiler.inproc import capture_summary, compare_kernels


class Capture:
    def __init__(self, events):
        self.events = events
        self.stopped = False
        self.exported = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stopped = True

    def export_chrome_trace(self, name):
        assert self.stopped
        self.exported = Path(name)
        self.exported.write_text(json.dumps({"traceEvents": self.events}), encoding="utf-8")


def runtime(capture):
    def profile(*, activities):
        assert activities == ["cpu", "cuda"]
        return capture

    return SimpleNamespace(
        profiler=SimpleNamespace(
            profile=profile, ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda")
        ),
        cuda=SimpleNamespace(synchronize=lambda: None),
    )


def test_capture_summary_redacts_symbols_and_preserves_overlaps():
    path = Path(__file__).parents[1] / "fixtures/profile/single-trace.json"
    events = json.loads(path.read_text(encoding="utf-8"))["traceEvents"]
    capture = Capture(events)
    summary = capture_summary(lambda: None, runtime(capture))
    assert capture.stopped and not capture.exported.parent.exists()
    assert summary == {
        "decoder_version": "kineto-summary-v1",
        "device_active_us": 11,
        "category_us": {"compute": 5, "copy": 1, "overlap": 3, "idle": 7, "communication": 2},
        "kernel_count": 2,
        "kernel_launches": 1,
        "kernels": [
            {
                "family": family,
                "calls": 1,
                "total_us": duration,
                "id": hashlib.sha256(name.encode()).hexdigest(),
            }
            for name, family, duration in [
                ("matmul", "matmul", 8),
                ("ncclAllReduce", "communication", 2),
            ]
        ],
        "top_kernels": [
            {"family": "matmul", "calls": 1, "total_us": 8},
            {"family": "communication", "calls": 1, "total_us": 2},
        ],
    }


def test_count_is_not_limited_to_the_top_32_operators():
    capture = Capture(
        [
            {
                "ph": "X",
                "cat": "kernel",
                "name": f"private_name_{i}",
                "ts": i,
                "dur": 1,
                "pid": 0,
                "tid": 0,
            }
            for i in range(64)
        ]
    )
    summary = capture_summary(lambda: None, runtime(capture))
    assert summary["kernel_count"] == 64
    assert len({kernel["id"] for kernel in summary["kernels"]}) == 64
    assert summary["top_kernels"] == [{"family": "other", "calls": 64, "total_us": 64}]
    assert "private_name" not in json.dumps(summary)


def test_failed_workload_still_closes_capture():
    capture = Capture([])
    with pytest.raises(ZeroDivisionError):
        capture_summary(lambda: 1 / 0, runtime(capture))
    assert capture.stopped and capture.exported is None


@pytest.mark.parametrize(
    "event",
    [
        {"cat": "cpu_op", "ph": "X", "name": "op", "pid": 0, "tid": 0, "ts": 0, "dur": 1},
        {"cat": "kernel", "ph": "X", "name": "incomplete"},
        {"cat": "gpu_memset", "ph": "X", "name": "mem", "pid": 0, "tid": 0, "ts": 0, "dur": 1},
    ],
)
def test_invalid_or_empty_device_capture_is_not_reported(event):
    capture = Capture([event])
    with pytest.raises(ValueError):
        capture_summary(lambda: None, runtime(capture))
    assert capture.stopped and not capture.exported.exists()


def _capture(entries, **kwargs):
    events = [
        dict(
            cat="kernel",
            ph="X",
            pid=0,
            tid=7,
            name=name,
            dur=duration,
            ts=i * 10,
            args={"tag": "private_argument"},
        )
        for i, (name, duration) in enumerate(entries)
    ]
    return capture_summary(lambda: None, runtime(Capture(events)), **kwargs)


def test_kernel_comparison_keeps_symbols_separate_in_one_family():
    before = _capture([("gemm_private_A", 3), ("gemm_private_B", 9), ("gemm_private_A", 2)])
    after = _capture([("gemm_private_A", 2), ("gemm_private_C", 7)], baseline=before)
    assert "private" not in json.dumps([before, after])
    assert after["kernel_delta"] == compare_kernels(before, after)
    assert [
        (
            k["family"],
            k["before_calls"],
            k["after_calls"],
            k["before_us"],
            k["after_us"],
            k["delta_us"],
        )
        for k in after["kernel_delta"]
    ] == [("matmul", 1, 0, 9, 0, -9), ("matmul", 0, 1, 0, 7, 7), ("matmul", 2, 1, 5, 2, -3)]


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s.update(decoder_version="unsupported"),
        lambda s: s["kernels"].append(s["kernels"][0]),
        lambda s: s["kernels"][0].update(family="private"),
        lambda s: s["kernels"][0].update(id="private"),
        lambda s: s["kernels"][0].update(total_us=float("nan")),
        lambda s: s["kernels"][0].update(calls=True),
        lambda s: s["kernels"][0].pop("calls"),
        lambda s: s.update(kernel_count=2),
    ],
)
def test_compare_rejects_inconsistent_or_unredacted_kernel_data(fault):
    before = _capture([("private", 3)])
    fault(before)
    with pytest.raises(ValueError):
        compare_kernels(before, _capture([("private", 4)]))
