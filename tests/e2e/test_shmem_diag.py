"""CPU checks for the temporary SHMEM probe."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import shmem_diag as probe


def test_shmem_pipeline_is_opt_in():
    path = Path(__file__).resolve().parents[2] / ".buildkite/upload_pipeline.py"
    pipeline = runpy.run_path(str(path))["pipeline_for"]
    normal = pipeline({"NIGHTLY": "1"})
    assert "shmem-diag" not in str(normal)
    assert pipeline({"NIGHTLY": "1", "HUNYUAN_SHMEM_DIAG": "0"}) == normal
    build, job = pipeline({"NIGHTLY": "1", "HUNYUAN_SHMEM_DIAG": "1"})["steps"]
    assert build == normal["steps"][0]["steps"][0]
    assert job["depends_on"] == build["key"]
    assert job["agents"]["queue"] == "910B2_4"
    assert job["command"] == "python3 tests/e2e/shmem_diag.py"
    assert set(job["secrets"]) == {"SWR_USERNAME", "SWR_PASSWORD"}
    assert "publish" not in str(job)
    with pytest.raises(ValueError, match="HUNYUAN_SHMEM_DIAG"):
        pipeline({"HUNYUAN_SHMEM_DIAG": "true"})


def test_probe_brackets_async_work():
    events = []
    workspace = SimpleNamespace(_check_stream=lambda: None, _fence=lambda: events.append("fence"),
                                close=lambda: events.append("close"))
    profiler = SimpleNamespace(start=lambda: events.append("start"),
                               step=lambda: events.append("save"),
                               stop=lambda: events.append("stop"))
    probe.run_probe(workspace, profiler, lambda: events.append("sync"), lambda _: None,
                    lambda label, shift: events.append(label))
    assert events == [
        "fence", "sync", "warmup", "sync", "start", *(["fence"] * 32), "sync",
        "round0", "round1", "round2", "round3", "sync", "save", "stop",
        "fence", "sync", "close",
    ]


def test_trace_needs_timed_events_for_each_requested_activity(tmp_path):
    path = tmp_path / "trace.json"
    cpu = {"ph": "X", "name": "aten::copy_", "dur": 1}
    device = {"ph": "M", "name": "process_name", "pid": 3, "args": {"name": "Ascend Hardware"}}
    kernel = {"ph": "X", "pid": 3, "dur": "1.2"}
    path.write_text(json.dumps({"traceEvents": [cpu, device, kernel]}))
    assert probe.trace_counts(path, ("CPU", "NPU")) == {"CPU": 1, "NPU": 1}
    path.write_text(json.dumps([cpu, device, dict(kernel, dur=0)]))
    with pytest.raises(ValueError, match="Missing timed events"):
        probe.trace_counts(path, ("CPU", "NPU"))
    assert probe.trace_counts(path, ("CPU",))["CPU"] == 1
    path.write_text(json.dumps([device, kernel]))
    assert probe.trace_counts(path, ("NPU",))["NPU"] == 1
    with pytest.raises(ValueError, match="Missing timed events"):
        probe.trace_counts(path, ("CPU",))


def test_check_exchange_detects_bad_forward_even_if_reverse_matches():
    torch = SimpleNamespace(equal=lambda a, b: a is b)

    def tensors():
        return [SimpleNamespace(dtype="bf16") for _ in range(3)]

    forward, reverse = tensors(), tensors()
    for t in forward + reverse:
        t.cpu = lambda t=t: t
    pair = (forward, reverse)
    rotated = (forward[1:] + forward[:1], reverse[1:] + reverse[:1])
    probe.check_exchange(torch, [pair, rotated], reverse, forward)
    with pytest.raises(ValueError, match="Exchange 1 forward Q"):
        probe.check_exchange(torch, [pair, pair], reverse, forward)
    with pytest.raises(ValueError, match="forward Q"):
        probe.check_exchange(torch, [(reverse, reverse)], reverse, forward)
    with pytest.raises(ValueError, match="reverse Q"):
        probe.check_exchange(torch, [(forward, forward)], reverse, forward)


@pytest.mark.parametrize("failed", ["off", "combined", None])
def test_probe_summary(tmp_path, monkeypatch, failed):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **kw: "fixture")

    def launch(mode, output):
        for rank in range(4):
            event = "probe0.enter" if mode == failed and rank == 2 else "complete"
            (output / f"{mode}-rank{rank}.jsonl").write_text(json.dumps({"event": event}))
        return int(mode == failed)

    monkeypatch.setattr(probe, "launch", launch)
    assert probe.main() == int(failed is not None)
    summary = json.loads(Path("buildkite-artifacts/shmem-diag/summary.json").read_bytes())
    assert list(summary["modes"]) == (["off"] if failed == "off" else list(probe.MODES))
    if failed:
        assert summary["modes"][failed]["last"]["2"] == "probe0.enter"
