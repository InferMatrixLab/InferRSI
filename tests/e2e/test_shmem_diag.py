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


def test_probe_brackets_fences():
    events = []
    workspace = SimpleNamespace(_check_stream=lambda: None, _fence=lambda: events.append("fence"),
                                close=lambda: events.append("close"))
    profiler = SimpleNamespace(start=lambda: events.append("start"),
                               stop=lambda: events.append("stop"))
    probe.run_barriers(workspace, profiler, lambda: events.append("sync"), lambda _: None)
    assert events == [
        "fence", "sync", "start", "fence", "sync", "fence", "sync", "stop",
        "fence", "sync", "close",
    ]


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
