import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import omni_profile
import pytest
import upstream_omni


@pytest.mark.skipif(sys.platform == "win32", reason="Nightly runner requires Linux symlinks")
def test_vllm_shim_loads_candidate_and_records_source(tmp_path, monkeypatch):
    frozen = tmp_path / "frozen"
    candidate = tmp_path / "candidate"
    output = tmp_path / "attempt"
    for root in (frozen, candidate):
        package = root / "vllm_omni"
        cli = package / "entrypoints" / "cli"
        cli.mkdir(parents=True)
        (package / "__init__.py").touch()
        (cli / "main.py").write_text(f"print({root.name!r})\n", encoding="utf-8")
    (frozen / "tests").mkdir()
    (frozen / "pyproject.toml").touch()
    case = {
        "test_name": "t2i",
        "server_params": {},
        "benchmark_params": [{"max_concurrency": [1], "num_prompts": [1]}],
    }
    (frozen / "cases.json").write_text(json.dumps([case]), encoding="utf-8")
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture-model")
    run = subprocess.run

    def run_pytest(command, *, cwd, env, **kwargs):
        assert command[1:3] == ["-m", "pytest"]
        shim = Path(env["PATH"].split(os.pathsep)[0]) / "vllm"
        launched = run(
            [sys.executable, str(shim), "serve"],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert launched.stdout.strip() == "candidate"
        mismatched = run(
            [sys.executable, str(shim), "serve"],
            cwd=cwd,
            env={**env, "INFERRSI_OMNI_SOURCE": str(frozen)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert mismatched.returncode == 2
        assert "did not resolve to the requested source snapshot" in mismatched.stderr
        Path(command[command.index("--junitxml") + 1]).write_text(
            "<testsuite><testcase /></testsuite>",
            encoding="utf-8",
        )
        (Path(env["BENCHMARK_DIR"]) / "result_fixture.json").write_text(
            '{"max_concurrency":1,"completed":1,"num_prompts":1,"failed":0}',
            encoding="utf-8",
        )

    monkeypatch.setattr(upstream_omni.subprocess, "run", run_pytest)
    assert "t2i.c1" in upstream_omni.run_upstream(candidate, output, frozen, collect_only=False)
    (receipt,) = (output / "t2i").glob("service-source-*.json")
    assert json.loads(receipt.read_text(encoding="utf-8"))["snapshot"] == str(candidate.resolve())


def test_freeze_tts_throughput_selects_c64_and_two_stages(tmp_path, monkeypatch):
    project = tmp_path / "project"
    config = project / upstream_omni.CONFIGS / "test_tts.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            [
                {
                    "test_name": "test_qwen3_tts_base",
                    "server_params": {
                        "model": "tts",
                        "stage_overrides": {"1": {"devices": "1", "other": True}},
                    },
                    "benchmark_params": [
                        {"eval_phase": "latency", "max_concurrency": [1], "num_prompts": [20]},
                        {
                            "eval_phase": "quality",
                            "enabled": False,
                            "max_concurrency": [4],
                            "num_prompts": [200],
                        },
                        {
                            "eval_phase": "throughput",
                            "max_concurrency": [8, 16, 64],
                            "num_prompts": [80, 128, 128],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    def git_output(command, *, cwd):
        assert cwd == project
        return (
            b""
            if command[1] == "status"
            else os.fsencode(config.relative_to(project).as_posix()) + b"\0"
        )

    monkeypatch.setattr(upstream_omni.subprocess, "check_output", git_output)
    frozen = tmp_path / "frozen"
    upstream_omni.freeze_runner(
        project,
        frozen,
        ["test_qwen3_tts_base"],
        "tts",
        phase="throughput",
        concurrency=64,
        stage_overrides={"0": {"devices": "0"}, "1": {"devices": "1"}},
    )
    (case,) = json.loads((frozen / "cases.json").read_text(encoding="utf-8"))
    assert case["benchmark_params"] == [
        {"eval_phase": "throughput", "max_concurrency": [64], "num_prompts": [128]}
    ]
    assert case["server_params"]["stage_overrides"] == {
        "0": {"devices": "0"},
        "1": {"devices": "1", "other": True},
    }


def test_diagnostic_profile_brackets_upstream_benchmark(monkeypatch):
    events = []
    finalizers = []

    def measure(**kwargs):
        events.append("benchmark")
        raise ValueError("request failed")

    def control(request, *, timeout):
        assert request.get_method() == "POST"
        events.append(request.full_url.rsplit("/", 1)[-1])
        return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(omni_profile, "urlopen", control)
    module = SimpleNamespace(run_benchmark=measure)
    item = SimpleNamespace(module=module, addfinalizer=finalizers.append)
    omni_profile.pytest_runtest_call(item)
    with pytest.raises(ValueError, match="request failed"):
        module.run_benchmark(args=["--host", "127.0.0.1", "--port", "8091"])
    assert events == ["start_profile", "benchmark", "stop_profile"]
    finalizers[0]()
    assert module.run_benchmark is measure
