import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import test_direct_codex_optimization as direct
from agent_measurement import _ready_for_retest
from optimization_artifacts import metric_prefix
from test_agent_optimization import _check_image_policy
from test_direct_codex_optimization import (
    _authorized_ci_revision,
    _check_direct_image,
    _retest_verdict,
)

from inferrsi.benchmark.omni_http import omni_profile, trial, upstream_omni
from inferrsi.benchmark.omni_http.trial import compare_metrics, performance_gate


def test_hunyuan_freezes_c1_and_accuracy_helpers(tmp_path):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    benchmark = task["omni_bench"]
    params = dict(benchmark["expected_params"], num_prompts=[16, 32], max_concurrency=[1, 4])
    source = tmp_path / "source"
    cases = source / upstream_omni.CONFIGS
    cases.mkdir(parents=True)
    helper = Path("benchmarks/accuracy/common.py")
    (source / helper).parent.mkdir(parents=True)
    (source / helper).write_text("frozen")
    (cases / "test_hunyuan_image3_dit_sp4.json").write_text(json.dumps([{
        "test_name": benchmark["upstream_cases"][0],
        "server_params": {"model": task["model"]["repo_id"]},
        "benchmark_params": [params],
    }]))
    for args in (["init", "-q"], ["add", "."], [
        "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "fixture",
    ]):
        subprocess.run(["git", *args], cwd=source, check=True)

    def freeze(destination, expected):
        upstream_omni.freeze_runner(
            source, destination, benchmark["upstream_cases"], task["model"]["repo_id"],
            concurrency=benchmark["concurrency"], expected_params=expected, image_accuracy=True,
        )

    frozen = tmp_path / "protocol"
    freeze(frozen, benchmark["expected_params"])
    case, = json.loads((frozen / "cases.json").read_bytes())
    assert case["benchmark_params"] == [{**benchmark["expected_params"], "max_concurrency": [1]}]
    assert (frozen / helper).read_text() == "frozen"
    with pytest.raises(ValueError, match="num_warmups"):
        freeze(tmp_path / "drift", {**benchmark["expected_params"], "num_warmups": 0})


def test_metric_prefix_uses_beijing_start_date_and_step(monkeypatch):
    started = datetime(2026, 12, 16, 16, 0, tzinfo=timezone.utc)
    monkeypatch.delenv("BUILDKITE_STEP_KEY", raising=False)
    assert metric_prefix("task/model.json", started=started) == "model_20261217_"
    monkeypatch.setenv("BUILDKITE_STEP_KEY", "direct")
    assert metric_prefix("task/model.json", started=started) == "model_20261217_direct_"


@pytest.mark.parametrize("key", ["../foo", "step:1", "step*", "step\\1"])
def test_metric_prefix_rejects_unsafe_step_keys(monkeypatch, key):
    monkeypatch.setenv("BUILDKITE_STEP_KEY", key)
    with pytest.raises(ValueError, match="step key"):
        metric_prefix("task/model.json")


def test_profile_retry_log_redacts_and_preserves_diagnostics(tmp_path):
    output = tmp_path / "profile.log"
    retry = tmp_path / "retry/edit/pytest.log"
    retry.parent.mkdir(parents=True)
    with direct._stream_measurement_logs(
        tmp_path, ["retry/*/pytest.log"], ["private-marker"], profile_errors=output,
    ):
        retry.write_text("Failed to start service: private-marker")
    text = output.read_text()
    assert "Failed to start service" in text and "private-marker" not in text


@pytest.mark.parametrize("failure", [
    "missing", "partial", "persistent", "exit", "invalid", "timeout", "expired", "always_exit",
])
def test_profile_retries_only_incomplete_scenario(tmp_path, monkeypatch, failure):
    frozen = tmp_path / "upstream-omni"
    frozen.mkdir()
    (frozen / "cases.json").write_text('[{"test_name":"t2i"},{"test_name":"edit"}]')
    (tmp_path / "diagnostic-profiling.json").write_text('{"requests":2}')
    calls = []
    now = 100
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))

    def replay(snapshot, output, protocol, *, collect_only, profile, deadline, profile_case):
        nonlocal now
        assert deadline == 123 and profile["requests"] == 2 and not collect_only
        calls.append(profile_case)
        traces = output / profile_case / "traces"
        traces.mkdir(parents=True)
        if profile_case == "edit" and (calls.count("edit") == 1 or failure == "always_exit"):
            if failure in ("exit", "always_exit"):
                raise subprocess.CalledProcessError(1, ["pytest"])
            if failure == "invalid":
                raise upstream_omni.UpstreamReportError("No upstream server source receipt")
            if failure == "expired":
                now = deadline
                raise subprocess.TimeoutExpired(["pytest"], 23)
            if failure == "timeout":
                raise TimeoutError("Transient timeout")
            if failure != "partial":
                return
            (traces.parent / "pytest.log").write_text(
                "[ERROR] profiler.py: Task [KernelViewParser] run failed."
            )
        duration = "nan" if profile_case == "edit" and failure == "persistent" else "12"
        (traces / "kernel_details.csv").write_text(f"Name,Duration(us)\nMatMul,{duration}\n")

    monkeypatch.setattr(trial, "run_upstream", replay)
    if failure == "expired":
        with pytest.raises(TimeoutError, match="deadline expired"):
            trial.profile_snapshot(tmp_path, tmp_path, tmp_path, 123)
        assert calls == ["t2i", "edit"]
        return
    if failure in ("persistent", "always_exit"):
        with pytest.raises(ValueError, match="after retry: edit"):
            trial.profile_snapshot(tmp_path, tmp_path, tmp_path, 123)
    else:
        result = trial.profile_snapshot(tmp_path, tmp_path, tmp_path, 123)
        assert set(result["scenarios"]) == {"t2i", "edit"}
        assert result["kernels"] == [{"name": "MatMul", "count": 2, "total_us": 24}]
    assert calls == ["t2i", "edit", "edit"]


@pytest.mark.parametrize("failure", [
    "exit", "receipt", "report", "timing", "programming", "timeout", "permission",
])
def test_profile_runner_retries_only_collection_failures(tmp_path, monkeypatch, failure):
    frozen = tmp_path / "upstream-omni"
    (frozen / "tests").mkdir(parents=True)
    (frozen / "pyproject.toml").touch()
    cases = [
        {"test_name": name, "server_params": {},
         "benchmark_params": [{"max_concurrency": [1], "num_prompts": [20]}]}
        for name in ("edit", "t2i")
    ]
    (frozen / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "diagnostic-profiling.json").write_text('{"requests":2}')
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    calls = []

    def pytest_run(command, *, env, check, **kwargs):
        assert check and "omni_profile" in command
        case = Path(env["INFERRSI_OMNI_RECEIPTS"])
        calls.append(case.name)
        first = len(calls) == 1
        if first and failure == "programming":
            raise ValueError("unexpected runner bug")
        if first and failure == "permission":
            raise PermissionError("read-only directory")
        if first and failure == "timeout":
            raise TimeoutError("collection timed out")
        if first and failure == "exit":
            raise subprocess.CalledProcessError(1, command)
        (case / "pytest.xml").write_text("<testsuite><testcase /></testsuite>")
        if first and failure == "receipt":
            return
        if first and failure == "report":
            (case / "service-source-1.json").write_text("{}")
            (case / "reports/result_1.json").write_text("{")
            return
        (case / "service-source-1.json").write_text("{}")
        (case / "reports/result_1.json").write_text(
            '{"max_concurrency":1,"completed":2,"num_prompts":2,"failed":0}'
        )
        (case / "traces").mkdir()
        duration = "invalid" if first and failure == "timing" else "12"
        (case / "traces/kernel_details.csv").write_text(f"Name,Duration(us)\nMatMul,{duration}\n")

    monkeypatch.setattr(upstream_omni.subprocess, "run", pytest_run)
    if failure in ("programming", "permission"):
        error = PermissionError if failure == "permission" else ValueError
        with pytest.raises(error):
            trial.profile_snapshot(tmp_path, tmp_path / "profiles", tmp_path, None)
        assert calls == ["edit"]
        return
    summary = trial.profile_snapshot(tmp_path, tmp_path / "profiles", tmp_path, None)
    assert calls == ["edit", "t2i", "edit"]
    assert set(summary["scenarios"]) == {"edit", "t2i"}


def test_direct_retry_reuses_profile_and_remembers_previous_turns(tmp_path, monkeypatch):
    session = json.loads(direct.TASK.read_text(encoding="utf-8"))["session"]
    limit = session["evaluation_timeout_seconds"]
    search = session["max_minutes"] * 60 - session["final_reserve_seconds"]
    clock = [0]
    monkeypatch.setattr(direct, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    for key in ("BUILDKITE", "BUILDKITE_BUILD_ID", "INFERRSI_CODEX_BASE_URL",
                "INFERRSI_CODEX_MODEL", "INFERRSI_CODEX_API_KEY", "YIBU_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("INFERRSI_TEST_DIRECT_CODEX_COMMIT", "a" * 40)
    monkeypatch.setenv("TEST_SECRET", "private-marker")
    monkeypatch.setattr(direct, "_find_omni_checkout", lambda: tmp_path)
    monkeypatch.setattr(direct, "_checkout", lambda repo, rev, dst, *args: dst)
    monkeypatch.setattr(direct, "freeze_runner", lambda _, dst, *a, **kw: dst.mkdir(parents=True))
    monkeypatch.setattr(direct, "_model_environment",
                        lambda _: {"INFERRSI_E2E_MODEL_SNAPSHOT": "mock"})
    prompts, profiles = [], []
    monkeypatch.setattr(direct, "_candidate_patch",
                        lambda *_: b"patch" if len(prompts) >= 2 else b"")

    def run(command, **kwargs):
        if command[0] == "codex":
            clock[0] = search - 30
            prompts.append(kwargs["input"].decode())
            event = {"type": "item.completed", "item": {
                "type": "agent_message", "text": f"idea-{len(prompts)} private-marker",
            }}
            kwargs["stdout"].write(json.dumps(event).encode() + b"\n")
            return
        path = Path(command[command.index("--snapshot") - 1])
        assert float(command[command.index("--timeout-seconds") + 1]) == kwargs["timeout"]
        remaining = (session["max_minutes"] * 60 if path.parent.name.startswith("final-")
                     else search) - clock[0]
        if "profile-snapshot" in command:
            profiles.append(path.parent.name)
            assert kwargs["timeout"] == remaining
        else:
            assert kwargs["timeout"] == min(remaining, limit)
        latency = 100 if "baseline" in path.parent.name else 90
        metrics = {"case": {"mean_e2el_ms": latency, "request_throughput": 1}}
        path.write_text(json.dumps({"metrics": metrics, "benchmark_metrics": metrics}))

    monkeypatch.setattr(direct, "subprocess", SimpleNamespace(
        run=run, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired,
        CalledProcessError=subprocess.CalledProcessError,
    ))
    direct.test_direct_codex_optimization(tmp_path, monkeypatch)
    assert profiles == ["round-profile-1", "round-profile-2"]
    assert len(prompts) == 2 + direct.MAX_AGENT_ATTEMPTS
    assert "idea-1" in prompts[1] and "private-marker" not in prompts[1]
    assert "idea-2" in prompts[2] and '"outcome": "retained"' in prompts[2]
    summaries = list(tmp_path.glob(f"{direct.TASK.stem}_????????_*optimization-metrics.json"))
    assert len(summaries) == 1
    prefix = summaries[0].name.removesuffix("optimization-metrics.json")
    for name in (
        "agent-usage", "direct-final", "direct-metrics-initial-baseline", "round-profile-1",
    ):
        assert (tmp_path / f"{prefix}{name}.json").is_file()
    result = json.loads(summaries[0].read_text())
    assert result["benchmark_summary"]["submitted_steps"] == 1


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


def test_image_branch_must_match_the_selected_policy():
    policy = json.dumps({"rules": {"nightly": {}, "test": {"upstream_ref": "refs/heads/a/b"}}})
    _check_image_policy(policy, "nightly", "main", None)
    _check_image_policy(policy, "test", "a/b", "a" * 40)
    with pytest.raises(ValueError, match="upstream_ref"):
        _check_image_policy(policy, "test", "main", "a" * 40)
    with pytest.raises(ValueError, match="pinned"):
        _check_image_policy(policy, "test", "a/b", None)
    with pytest.raises(ValueError, match="missing-rule"):
        _check_image_policy(policy, "missing-rule", "main", None)


def test_direct_image_requires_shared_source_and_honors_explicit_restrictions():
    url = "https://example.org/omni.git"
    baseline = {"enabled": True, "upstream_repository": url, "upstream_ref": "refs/heads/a/b"}
    direct = {}

    def check(origin=url, branch="a/b"):
        policy = {"rules": {"direct": direct, "qwen-a2-baseline": baseline}}
        _check_direct_image({"INFERRSI_E2E_CI_RULE": "direct",
                             "INFERRSI_E2E_CI_POLICY_JSON": json.dumps(policy)}, origin, branch)

    check()
    with pytest.raises(ValueError, match="upstream_repository"):
        check(origin=url + ".other")
    with pytest.raises(ValueError, match="upstream_ref"):
        check(branch="main")
    for key in ("upstream_repository", "upstream_ref"):
        direct[key] = "different"
        with pytest.raises(ValueError, match=key):
            check()
        direct[key] = baseline[key]
    check()
    baseline["enabled"] = False
    with pytest.raises(ValueError, match="enabled"):
        check()


def test_direct_policy_only_authorizes_the_selected_rule():
    head, upstream = "a" * 40, "b" * 40
    direct = {"enabled": True, "expires_at": None, "inferrsi_commit": head}
    rules = {
        "direct": direct,
        "disabled": {**direct, "enabled": False},
        "expired": {**direct, "expires_at": "2020-01-01T00:00:00Z"},
        "rsi": {"enabled": True, "expires_at": None, "launch_scope_sha256": "a" * 64},
    }
    env = {
        "BUILDKITE_COMMIT": head,
        "INFERRSI_E2E_OMNI_COMMIT": upstream,
        "INFERRSI_E2E_CI_POLICY_JSON": json.dumps({"schema_version": 1, "rules": rules}),
    }
    with pytest.raises(ValueError, match="authorization"):
        _authorized_ci_revision(env, head)
    for key in ("disabled", "expired", "rsi", "missing"):
        env["INFERRSI_E2E_CI_RULE"] = key
        with pytest.raises(ValueError, match="authorization"):
            _authorized_ci_revision(env, head)
    env["INFERRSI_E2E_CI_RULE"] = "direct"
    assert _authorized_ci_revision(env, head) == upstream
    with pytest.raises(ValueError, match="authorization"):
        _authorized_ci_revision(env, "c" * 40)


def test_direct_policy_authorizes_branch_and_job_selects_upstream():
    head, upstream = "a" * 40, "b" * 40
    env = {"BUILDKITE_COMMIT": head, "BUILDKITE_BRANCH": "main",
           "INFERRSI_E2E_OMNI_COMMIT": upstream,
           "INFERRSI_E2E_CI_RULE": "direct",
           "INFERRSI_E2E_CI_POLICY_JSON": json.dumps({
               "schema_version": 1, "rules": {"direct": {
                   "enabled": True, "expires_at": None, "inferrsi_branch": "main",
               }},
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
        "benchmark_params": [{"max_concurrency": [1], "num_prompts": [1]}],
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
    assert "t2i.c1" in upstream_omni.run_upstream(candidate, output, frozen, collect_only=False)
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
