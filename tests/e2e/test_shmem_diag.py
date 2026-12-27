"""CPU checks for the temporary SHMEM probe."""

import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import shmem_diag as probe
import shmem_worker as hooks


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


@pytest.mark.parametrize("mode", ["off", "http", "sync", "worker"])
def test_real_worker_controls(tmp_path, mode, monkeypatch):
    calls = []
    marker = tmp_path / "ready"
    config = dict(output=str(tmp_path), mode=mode, marker=str(marker), requests=2)
    monkeypatch.setattr(hooks, "settings", lambda: config)
    npu = SimpleNamespace(current_device=lambda: 0, synchronize=lambda: calls.append("sync"),
                          current_stream=lambda: SimpleNamespace(stream_id=1))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=npu))

    class Workspace:
        rank = 0
        stream = npu.current_stream()
        capacity_bytes = 100

        def _fence(self):
            calls.append("fence")

    class Worker:
        rank = 0
        workspace = Workspace()

        def profile(self, start, **kwargs):
            calls.append("start" if start else "stop")

        def execute_model(self):
            self.workspace._fence()

        execute_model_batch = execute_model

    hooks.install(Worker)
    hooks.instrument_fence(Workspace)
    worker = Worker()
    worker.execute_model()
    if mode in ("http", "sync"):
        worker.profile(is_start=True)
    else:
        marker.touch()
    worker.execute_model()
    worker.execute_model_batch()
    if mode in ("http", "sync"):
        worker.profile(is_start=False)
    sync = ["sync"] if mode == "sync" else []
    if mode == "off":
        assert calls == ["fence"] * 3
    else:
        assert calls == ["fence", *sync, "start", *sync, "fence", "fence", *sync, "stop", *sync]
    log = tmp_path / f"{mode}-rank0.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [e["phase"] for e in events if e["event"] == "fence"] == [
        "warmup", "request0", "request1",
    ]


def test_local_warmup_is_separate(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    monkeypatch.setattr(hooks, "settings", lambda: {"marker": str(marker)})
    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path / "reports"))
    calls = []

    def bench(*, args, num_prompt, num_warmups):
        calls.append((args[-1], num_prompt, marker.exists()))
        return {"completed": num_prompt}

    module = SimpleNamespace(run_benchmark=bench)
    finish = []
    hooks.pytest_runtest_call(SimpleNamespace(module=module, addfinalizer=finish.append))
    module.run_benchmark(args=["--num-prompts", "2"], num_prompt=2, num_warmups=0)
    assert calls == [("1", 1, False), ("2", 2, True)]
    finish[0]()
    assert module.run_benchmark is bench


def test_summary_rejects_missing_rank_or_kernel_evidence(tmp_path):
    events = [{"event": name} for name in ("warmup.done", "start.done", "request0.done",
                                           "request1.done", "stop.done")]
    events.insert(2, {"event": "fence", "phase": "request0"})
    for rank in range(4):
        (tmp_path / f"http-rank{rank}.jsonl").write_text("\n".join(map(json.dumps, events)))
    result = tmp_path / "result.json"
    result.write_text(json.dumps({"completed": 2}))
    assert not probe.summarize("http", tmp_path, tmp_path, 0, 2)["ok"]
    result.write_text(json.dumps({"completed": 2, "kernels": 1}))
    assert probe.summarize("http", tmp_path, tmp_path, 0, 2)["ok"]
    (tmp_path / "http-rank1.jsonl").write_text('{"event":"request0.enter"}\n{')
    logs = tmp_path / "case"
    logs.mkdir()
    (logs / "server.log").write_text("Segfault aclshmemi_call_barrier_on_stream_kernel")
    summary = probe.summarize("http", tmp_path, tmp_path, 1, 2)
    assert not summary["ok"] and summary["ranks"][1]["last"] == "request0.enter"
    assert "Segfault" in summary["signals"]


@pytest.mark.skipif(sys.platform == "win32", reason="Upstream runner needs POSIX symlinks")
@pytest.mark.parametrize("mode", ["off", "worker"])
def test_local_replay_uses_real_runner(tmp_path, monkeypatch, mode):
    from inferrsi.benchmark.omni_http import omni_profile, upstream_omni

    frozen = tmp_path / "frozen"
    for path in ("worker/diffusion_worker.py", "distributed/ulysses_symmetric_memory_npu.py"):
        file = frozen / "vllm_omni/diffusion" / path
        file.parent.mkdir(parents=True)
        file.touch()
    case = {"test_name": "test_fixture", "server_params": {},
            "benchmark_params": [{"num_prompts": [16], "num_warmups": 2,
                                  "max_concurrency": [1], "baseline": {}}]}
    (frozen / "cases.json").write_text(json.dumps([case]))
    (frozen / "pyproject.toml").touch()
    runner = frozen / upstream_omni.RUNNER
    runner.parent.mkdir(parents=True)
    runner.with_name("conftest.py").write_text(
        'def pytest_addoption(parser):\n'
        '    parser.addoption("--test-config-file")\n'
        '    parser.addoption("--run-level")\n'
    )
    runner.write_text("""
import json
import os
from pathlib import Path

def run_benchmark(*, args, num_prompt, num_warmups):
    assert num_warmups == 0
    out = Path(os.environ["BENCHMARK_DIR"])
    result = dict(completed=num_prompt, num_prompts=num_prompt, failed=0, max_concurrency=1)
    (out / "result_1.json").write_text(json.dumps(result))
    return result

def test_replay():
    root = Path(os.environ["INFERRSI_OMNI_RECEIPTS"])
    (root / "service-source-1.json").touch()
    case, = json.loads((root / "case.json").read_bytes())
    params, = case["benchmark_params"]
    assert "baseline" not in params
    count, = params["num_prompts"]
    run_benchmark(args=["--num-prompts", str(count)], num_prompt=count,
                  num_warmups=params["num_warmups"])
""")
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("PYTEST_PLUGINS", "")
    monkeypatch.setenv("ASCEND_WORK_PATH", "")
    monkeypatch.setattr(omni_profile, "read_kernels", lambda *a: ({}, {"kernel": 3}))
    probe.run(mode, tmp_path, tmp_path)
    assert (frozen / "measuring").exists()
    result = json.loads((tmp_path / "result.json").read_bytes())
    assert result["completed"] == 2
    assert result.get("kernels") == (3 if mode == "worker" else None)


@pytest.mark.skipif(sys.platform == "win32", reason="Buildkite host hooks use Bash")
def test_agent_prepares_shmem_directory_only_for_diagnostics(tmp_path):
    hook = Path(__file__).resolve().parents[2] / ".buildkite/hooks/pre-command"
    path = tmp_path / "buildkite-artifacts/shmem-diag"

    def prepare(key):
        return subprocess.run(
            ["bash", str(hook)], cwd=tmp_path, capture_output=True, text=True,
            env={"BUILDKITE_NPU_RESERVED": "3,5,6,7", "BUILDKITE_STEP_KEY": key},
        )

    assert prepare("hunyuan-image-3-agent-a2").returncode == 0
    assert not path.exists()
    assert prepare("hunyuan-shmem-diag").returncode == 0
    assert path.is_dir()
    path.rmdir()
    path.symlink_to(tmp_path, target_is_directory=True)
    result = prepare("hunyuan-shmem-diag")
    assert result.returncode != 0 and "Refusing a symlink" in result.stderr
