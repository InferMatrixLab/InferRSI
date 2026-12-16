"""Use the actual Kineto decoder without importing a device runtime."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.harness.profiler.inproc import capture_summary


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
