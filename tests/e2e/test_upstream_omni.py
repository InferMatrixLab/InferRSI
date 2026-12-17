import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent_measurement import _ready_for_retest
from test_direct_codex_optimization import _authorized_ci_revision, _retest_verdict

from inferrsi.benchmark.omni_http import omni_profile, upstream_omni
from inferrsi.benchmark.omni_http.trial import compare_metrics, performance_gate


@pytest.mark.parametrize(("latency", "throughput", "score", "passed"), [
    (100, 100, 1.0, False), (96, 100, 1.04, False),
    (95, 100, 1.05, True), (90, 99, 1.0, False),
])
def test_search_score_and_final_gate(latency, throughput, score, passed):
    def scenario(ms, rate):
        return compare_metrics(
            {"ms": ms, "rate": rate}, {"ms": 100, "rate": 100},
            {"ms": "minimize", "rate": "maximize"},
        )

    gate = performance_gate(
        {"generation": scenario(90, 100), "edit": scenario(latency, throughput)},
        0, primary_metric="ms", min_improvement_pct=5,
    )
    assert gate["score"] == pytest.approx(score)
    assert gate["passed"] is passed
    status = {"no_candidate_selected": score == 1, "best": {"score": score},
              "allocated_rounds": 1, "round_limit": 4, "remaining_search_seconds": 10}
    assert _ready_for_retest(status, 1.05) is passed
    status["allocated_rounds"] = 4
    assert _ready_for_retest(status, 1.05) is (score > 1)


def test_retest_requires_both_gains_to_exceed_large_baseline_spread():
    rows = [{"edit": {"ms": n}, "generation": {"ms": 100}} for n in [97, 100, 103]]
    gains = {"generation": 6, "edit": 8}
    gate = {"primary_metric": "ms", "min_improvement_pct": 5,
            "primary_improvement_pct": gains, "passed": True}
    assert _retest_verdict(rows, gate) == ("INCONCLUSIVE", {"edit": 6, "generation": 0})
    gains["generation"] = 7
    assert _retest_verdict(rows, gate)[0] == "PASS"


def test_direct_policy_authorizes_branch_and_job_selects_upstream():
    head, upstream = "a" * 40, "b" * 40
    env = {"BUILDKITE_COMMIT": head, "BUILDKITE_BRANCH": "main",
           "INFERRSI_E2E_OMNI_COMMIT": upstream,
           "INFERRSI_E2E_DIRECT_CODEX_POLICY_JSON": json.dumps({
               "schema_version": 1, "enabled": True, "expires_at": None,
               "inferrsi_branch": "main",
           })}
    assert _authorized_ci_revision(env, head) == upstream
    env["INFERRSI_E2E_OMNI_COMMIT"] = "c" * 40
    assert _authorized_ci_revision(env, head) == "c" * 40
    env["BUILDKITE_BRANCH"] = "unapproved"
    with pytest.raises(ValueError, match="authorization"):
        _authorized_ci_revision(env, head)
    env["BUILDKITE_BRANCH"] = "main"
    env["INFERRSI_E2E_OMNI_COMMIT"] = "main"
    with pytest.raises(ValueError, match="fixed vLLM-Omni commit"):
        _authorized_ci_revision(env, head)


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


@pytest.mark.parametrize("stop_fails", [False, True])
def test_diagnostic_profile_brackets_upstream_benchmark(monkeypatch, stop_fails):
    events = []
    finalizers = []

    def measure(**kwargs):
        events.append("benchmark")
        raise ValueError("request failed")

    def control(request, *, timeout):
        assert request.get_method() == "POST"
        action = request.full_url.rsplit("/", 1)[-1]
        events.append(action)
        if stop_fails and action == "stop_profile":
            raise OSError("stop failed")
        return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(omni_profile, "urlopen", control)
    module = SimpleNamespace(run_benchmark=measure)
    item = SimpleNamespace(module=module, addfinalizer=finalizers.append)
    omni_profile.pytest_runtest_call(item)
    with pytest.raises(ValueError, match="request failed") as error:
        module.run_benchmark(args=["--host", "127.0.0.1", "--port", "8091"])
    if stop_fails:
        assert isinstance(error.value.__cause__, OSError)
    assert events == ["start_profile", "benchmark", "stop_profile"]
    finalizers[0]()
    assert module.run_benchmark is measure
