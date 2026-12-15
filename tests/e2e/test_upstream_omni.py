import json
import os
import subprocess
import sys
from pathlib import Path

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
        "benchmark_params": [{"max_concurrency": [1], "num_prompts": [1], "num_warmups": 8}],
    }
    (frozen / "cases.json").write_text(json.dumps([case]), encoding="utf-8")
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture-model")
    run = subprocess.run

    def run_pytest(command, *, cwd, env, **kwargs):
        assert command[1:3] == ["-m", "pytest"]
        shim = Path(env["PATH"].split(os.pathsep)[0]) / "vllm"
        launched = run(
            [sys.executable, str(shim), "serve"], cwd=cwd, env=env,
            capture_output=True, text=True, check=True,
        )
        assert launched.stdout.strip() == "candidate"
        mismatched = run(
            [sys.executable, str(shim), "serve"], cwd=cwd,
            env={**env, "INFERRSI_OMNI_SOURCE": str(frozen)},
            capture_output=True, text=True, check=False,
        )
        assert mismatched.returncode == 2
        assert "did not resolve to the requested source snapshot" in mismatched.stderr
        Path(command[command.index("--junitxml") + 1]).write_text(
            "<testsuite><testcase /></testsuite>", encoding="utf-8",
        )
        (Path(env["BENCHMARK_DIR"]) / "result_fixture.json").write_text(
            '{"max_concurrency":1,"completed":1,"num_prompts":1,"failed":0}',
            encoding="utf-8",
        )

    monkeypatch.setattr(upstream_omni.subprocess, "run", run_pytest)
    reports = upstream_omni.run_upstream(candidate, output, frozen, collect_only=False)
    assert reports["t2i.c1"]["configured_warmups"] == 8
    receipt, = (output / "t2i").glob("service-source-*.json")
    assert json.loads(receipt.read_text(encoding="utf-8"))["snapshot"] == str(candidate.resolve())
