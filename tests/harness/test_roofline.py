"""CPU checks for a workload-independent, per-rank timing estimate."""

from types import SimpleNamespace

import pytest

from inferrsi.harness.analyzer.roofline import calibrate_cuda, estimate_roofline

WORK = dict(flops=8_000_000, weight_bytes=1_000_000, gemm_tflops=2, copy_tbps=1)


def test_compute_memory_and_communication_use_the_same_clock():
    compute = estimate_roofline(**WORK, measured_us=8)
    assert compute["source"] == "specification"
    assert compute["bound_by"] == "compute"
    assert compute["compute_us"] == compute["ideal_us"] == 4
    assert compute["memory_us"] == 1 and compute["communication_us"] == 0
    assert compute["measured_to_ideal"] == 2

    memory = estimate_roofline(**WORK, activation_bytes=6_000_000)
    assert memory["bound_by"] == "memory"
    assert memory["ideal_us"] == 7
    assert "measured_to_ideal" not in memory

    link = estimate_roofline(**WORK, communication_bytes=1_000_000, link_tbps=0.2)
    assert link["bound_by"] == "communication"
    assert link["ideal_us"] == 5


@pytest.mark.parametrize(
    "bad",
    [
        {"flops": -1},
        {"flops": 0, "weight_bytes": 0},
        {"weight_bytes": False},
        {"communication_bytes": 1},
        {"link_tbps": 0},
        {"gemm_tflops": float("inf")},
        {"copy_tbps": float("nan")},
        {"measured_us": True},
        {"source": "unknown"},
    ],
)
def test_invalid_calibration_or_work_is_not_reported(bad):
    with pytest.raises(ValueError):
        estimate_roofline(**{**WORK, **bad})


def test_injected_cuda_runtime_calibrates_outside_scored_work():
    ops = []

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.step = len(ops)

        def synchronize(self):
            self.done = True

        def elapsed_time(self, end):
            assert end.done and end.step - self.step == 10
            return 10

    runtime = SimpleNamespace(
        cuda=SimpleNamespace(Event=Event),
        bfloat16="bf16",
        uint8="uint8",
        ones=lambda shape, **_: object(),
        zeros=lambda size, **_: SimpleNamespace(numel=lambda: size),
        empty_like=lambda _: SimpleNamespace(copy_=lambda _: ops.append("copy")),
        mm=lambda *args, **kwargs: ops.append("mm"),
    )
    rates = calibrate_cuda(runtime)
    assert ops == ["mm"] * 13 + ["copy"] * 13
    assert rates["gemm_tflops"] == pytest.approx(2 * 4096**3 / 1e9)
    assert rates["copy_tbps"] == pytest.approx(2 * 128 * 1024**2 / 1e9)
    assert estimate_roofline(**{**WORK, **rates})["source"] == "calibrated"
