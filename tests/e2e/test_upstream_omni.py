import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent_measurement import _ready_for_retest, stream_measurement_logs
from optimization_artifacts import metric_prefix

from inferrsi.benchmark.omni_http import omni_profile, trial, upstream_omni
from inferrsi.benchmark.omni_http.trial import compare_metrics, performance_gate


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
    first = tmp_path / "edit/pytest.log"
    first.parent.mkdir()
    retry = tmp_path / "retry/edit/pytest.log"
    retry.parent.mkdir(parents=True)
    with stream_measurement_logs(
        tmp_path, ["*/pytest.log", "retry/*/pytest.log"], ["private-marker"], profile_errors=output,
    ):
        first.write_text("[omni-profile] Stopped stage-2, kernel_details.csv files=0\n")
        retry.write_text("Failed to start service: private-marker")
    text = output.read_text()
    assert "stage-2, kernel_details.csv files=0" in text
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
        args = json.loads((case / "case.json").read_bytes())[0]["server_params"]["extra_cli_args"]
        assert args[0] == "--profiler-config" and "--stage-overrides" not in args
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


@pytest.mark.parametrize("incomplete", [None, "missing", "empty", "zero", "persistent", "report"])
def test_minicpm_scopes_profiler_to_stages_only_during_replay(
    tmp_path, monkeypatch, capsys, incomplete,
):
    task = json.loads((Path(__file__).parent / "task/minicpmo-4-5-agent.json").read_bytes())
    bench = task["omni_bench"]
    (name,) = bench["upstream_cases"]
    frozen = tmp_path / "upstream-omni"
    (frozen / "tests").mkdir(parents=True)
    (frozen / "pyproject.toml").touch()
    server = {
        "extra_cli_args": ["--deploy-config", "deploy.yaml"], "update": bench["deploy_updates"],
    }
    params = {**bench["expected_params"], "max_concurrency": [bench["concurrency"]]}
    case = {"test_name": name, "server_params": server, "benchmark_params": [params]}
    (frozen / "cases.json").write_text(json.dumps([case]))
    (tmp_path / "diagnostic-profiling.json").write_text(json.dumps(task["profiling"]))
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    attempts = []

    def pytest_run(command, *, env, **kwargs):
        directory = Path(env["INFERRSI_OMNI_RECEIPTS"])
        (config,) = json.loads((directory / "case.json").read_bytes())
        launch = config["server_params"]
        args = launch["extra_cli_args"]
        assert launch["update"] == server["update"]
        if "omni_profile" not in command:
            assert args == server["extra_cli_args"]
            assert config["benchmark_params"] == [params]
            assert params["require_speculative_stage"] == 0
            return
        attempts.append(directory)
        assert [arg for arg in command if arg.startswith("--inferrsi-profile-stage=")] == [
            f"--inferrsi-profile-stage={stage}" for stage in (0, 1, 2)
        ]
        assert args[:-1] == [*server["extra_cli_args"], "--stage-overrides"]
        overrides = json.loads(args[-1])
        assert set(overrides) == {"0", "1", "2"}
        for stage, options in overrides.items():
            trace = directory / "traces" / f"stage-{stage}"
            assert options["profiler_config"]["torch_profiler_dir"] == str(trace)
            assert options["profiler_config"]["profiler"] == "torch"
            row = "MatMul,5\n"
            reports = directory / "reports" / f"stage-{stage}"
            reports.mkdir()
            if not (stage == "0" and incomplete == "report" and len(attempts) == 1):
                (reports / "result_1.json").write_text(
                    '{"max_concurrency":64,"completed":2,"num_prompts":2,"failed":0}'
                )
            if stage == "2" and (incomplete == "persistent" or (
                len(attempts) == 1 and incomplete in ("missing", "empty", "zero")
            )):
                if incomplete in ("missing", "persistent"):
                    continue
                row = "" if incomplete == "empty" else "MatMul,0\n"
            trace = trace / "worker"
            trace.mkdir(parents=True)
            (trace / "kernel_details.csv").write_text("Name,Duration(us)\n" + row)
        (replay,) = config["benchmark_params"]
        assert replay["num_prompts"] == [2] and replay["max_concurrency"] == [64]
        assert "seed_tts_wer_eval" not in replay
        assert "require_speculative_stage" not in replay
        (directory / "pytest.xml").write_text("<testsuite><testcase /></testsuite>")
        (directory / "service-source-1.json").write_text("{}")

    monkeypatch.setattr(upstream_omni.subprocess, "run", pytest_run)
    if incomplete == "persistent":
        with pytest.raises(ValueError, match="after retry"):
            trial.profile_snapshot(tmp_path, tmp_path / "profiles", tmp_path, None)
        assert len(attempts) == 2
        assert "stage-2" in capsys.readouterr().out
        return
    summary = trial.profile_snapshot(tmp_path, tmp_path / "profiles", tmp_path, None)
    assert len(attempts) == (2 if incomplete else 1)
    assert summary["kernels"] == [{"name": "MatMul", "count": 3, "total_us": 15}]
    upstream_omni.run_upstream(tmp_path, tmp_path / "normal", frozen, collect_only=True)


@pytest.mark.parametrize("fail_stage", [None, 1])
def test_profile_windows_isolate_devices_and_restore_reports(tmp_path, monkeypatch, fail_stage):
    events = []
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(reports))
    monkeypatch.setenv("INFERRSI_OMNI_RECEIPTS", str(tmp_path))

    def control(request, *, timeout):
        stage, = json.loads(request.data)["stages"]
        events.append((request.full_url.rsplit("/", 1)[-1], stage))
        return nullcontext(SimpleNamespace(status=200))

    def measure(**kwargs):
        stage = events[-1][1]
        assert Path(os.environ["BENCHMARK_DIR"]) == reports / f"stage-{stage}"
        events.append(("measure", stage))
        if stage == fail_stage:
            raise ValueError("replay failed")
        return {"completed": 2}

    monkeypatch.setattr(omni_profile, "urlopen", control)
    module = SimpleNamespace(run_benchmark=measure)
    item = SimpleNamespace(module=module, addfinalizer=lambda fn: None,
                           config=SimpleNamespace(getoption=lambda _: [0, 1, 2]))
    omni_profile.pytest_runtest_call(item)
    args = ["--host", "127.0.0.1", "--port", "8091"]
    if fail_stage is None:
        assert module.run_benchmark(args=args) == {"completed": 2}
    else:
        with pytest.raises(ValueError, match="replay failed"):
            module.run_benchmark(args=args)
    assert events == [
        (action, stage) for stage in range(3 if fail_stage is None else fail_stage + 1)
        for action in ("start_profile", "measure", "stop_profile")
    ]
    assert os.environ["BENCHMARK_DIR"] == str(reports)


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


def test_project_rejects_missing_job_identity(monkeypatch, tmp_path):
    import test_agent_optimization as driver

    task = tmp_path / "task.json"
    task.write_text("{}")
    monkeypatch.setenv("INFERRSI_TEST_AGENT_TASK", str(task))
    monkeypatch.delenv("INFERRSI_JOB_OIDC", raising=False)
    with pytest.raises(ValueError, match="signed Buildkite job"):
        driver.test_agent_optimization(tmp_path)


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
        assert json.loads(request.data) == {}
        action = request.full_url.rsplit("/", 1)[-1]
        events.append(action)
        if stop_fails and action == "stop_profile":
            raise OSError("stop failed")
        return nullcontext(SimpleNamespace(status=200))

    monkeypatch.setattr(omni_profile, "urlopen", control)
    module = SimpleNamespace(run_benchmark=measure)
    item = SimpleNamespace(module=module, addfinalizer=finalizers.append,
                           config=SimpleNamespace(getoption=lambda _: []))
    omni_profile.pytest_runtest_call(item)
    with pytest.raises(ValueError, match="request failed") as error:
        module.run_benchmark(args=["--host", "127.0.0.1", "--port", "8091"])
    if stop_fails:
        assert isinstance(error.value.__cause__, OSError)
    assert events == ["start_profile", "benchmark", "stop_profile"]
    finalizers[0]()
    assert module.run_benchmark is measure
