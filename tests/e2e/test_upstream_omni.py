import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent_measurement import _ready_for_retest, stream_measurement_logs
from optimization_artifacts import metric_prefix

from inferrsi.benchmark.omni_http import omni_profile, omni_server_logs, trial, upstream_omni
from inferrsi.benchmark.omni_http.trial import compare_metrics, performance_gate


def _quality_protocol(root, task_name, repetitions=1):
    from test_agent_optimization import _managed_session_options

    task = json.loads((Path(__file__).parent / "task" / task_name).read_bytes())
    options = _managed_session_options(task)
    assert options["--quality-order"] == "after_performance"
    config = task["omni_bench"]
    (root / "omni-bench.json").write_text(json.dumps({**config, "repetitions": repetitions}))
    params = {"num_prompts": [2], **config.get("expected_params", {}),
              "max_concurrency": [config["concurrency"]]}
    cases = [{"test_name": name, "benchmark_params": [params]} for name in config["upstream_cases"]]
    (root / "upstream-omni").mkdir()
    (root / "upstream-omni/cases.json").write_text(json.dumps(cases))
    return config, options["--quality-key"]


@pytest.mark.parametrize("wer,similarity,expected", [
    (0, 0.9, True), (0, 0.95, True), (0.01, 0.9, False), (0, 0.89, False),
])
@pytest.mark.parametrize("task", ["minicpmo-4-5-agent.json", "qwen3-omni-agent.json"])
def test_audio_quality_checks_every_scored_sample(
    tmp_path, monkeypatch, wer, similarity, expected, task,
):
    config, key = _quality_protocol(tmp_path, task, repetitions=2)
    assert key == "quality.seed_tts_passed"
    load = f"{config['upstream_cases'][0]}.c{config['concurrency']}"
    report = {
        **dict.fromkeys(config["metrics"], 1), "seed_tts_content_error_mean": 0,
        "seed_tts_sim_mean": 0.9, "seed_tts_content_evaluated": 1088,
        "seed_tts_sim_evaluated": 1088, "max_concurrency": config["concurrency"],
        "num_prompts": 1088,
        "completed": 1088, "failed": 0,
    }
    reference = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    calls = []

    def measure(snapshot, *args, **kwargs):
        calls.append(snapshot)
        return {load: report.copy()}

    monkeypatch.setattr(trial, "run_upstream", measure)
    for side in (reference, candidate):
        evidence = {}
        for i in (1, 2):
            if side == candidate and i == 2:
                report.update(seed_tts_content_error_mean=wer, seed_tts_sim_mean=similarity)
            path = tmp_path / "execution" / f"measurement-{i:03d}-{side.name}" / "result.json"
            path.parent.mkdir(parents=True)
            trial.run_trial(side, path, tmp_path, reference=reference, campaign=tmp_path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            evidence[path.relative_to(tmp_path).as_posix()] = digest
        result = tmp_path / "execution" / f"quality-{side.name}" / "result.json"
        result.parent.mkdir()
        trial.validate_snapshot(side, result, tmp_path, reference, tmp_path)
        quality = json.loads(result.read_bytes())["quality"]
        assert len(quality["measurements"]) == 2
        if side == reference:
            assert quality["seed_tts_passed"]
            observation = json.dumps({"assessment": {"evidence_files": evidence}}).encode()
            (tmp_path / "observation.json").write_bytes(observation)
            (tmp_path / "state.json").write_text(json.dumps({
                "initial_reference": {"observation": "observation.json", "attempt_id": "base"},
                "attempts": [{"attempt_id": "base",
                              "observation_sha256": hashlib.sha256(observation).hexdigest()}],
            }))
        else:
            assert quality["seed_tts_passed"] is expected
            assert bool(quality["regressions"]) is not expected
    assert calls == [reference, reference, candidate, candidate]


@pytest.mark.parametrize("damage", ["coverage", "failed", "missing", "dataset", "score"])
def test_audio_quality_rejects_incomplete_evidence(tmp_path, damage):
    config, _ = _quality_protocol(tmp_path, "minicpmo-4-5-agent.json")
    load = config["upstream_cases"][0] + ".c64"
    report = {"seed_tts_content_error_mean": 0, "seed_tts_sim_mean": 0.9,
              "seed_tts_content_evaluated": 1088, "seed_tts_sim_evaluated": 1088,
              "max_concurrency": 64, "num_prompts": 1088, "completed": 1088, "failed": 0}
    if damage == "coverage":
        report["seed_tts_sim_evaluated"] = 1087
    if damage == "failed":
        report["seed_tts_asr_failed"] = 1
    if damage == "score":
        report["seed_tts_content_error_mean"] = None
    sample = {"dataset": "wrong" if damage == "dataset" else config["dataset_id"],
              "benchmark_metrics": {load: report}, "metrics": {load: report}}
    path = tmp_path / "measurement-001-baseline" / "result.json"
    path.parent.mkdir()
    if damage != "missing":
        path.write_text(json.dumps(sample))
    result = tmp_path / "quality-baseline" / "result.json"
    result.parent.mkdir()
    with pytest.raises((ValueError, FileNotFoundError)):
        trial.validate_snapshot(tmp_path, result, tmp_path, tmp_path, tmp_path)
    assert not result.exists()


def test_image_quality_needs_both_scenarios_and_uses_current_parent(tmp_path):
    config, key = _quality_protocol(tmp_path, "qwen-image-21-turbo-agent.json")
    assert key == "quality.requests_complete"
    reports = {name + ".c1": {"completed": 2, "num_prompts": 2, "failed": 0, "max_concurrency": 1}
               for name in config["upstream_cases"]}
    sample = {"dataset": config["dataset_id"], "benchmark_metrics": reports}
    result = tmp_path / "parent-quality-candidate" / "result.json"
    result.parent.mkdir()
    path = tmp_path / "parent-measurement-001-candidate" / "result.json"
    path.parent.mkdir()
    path.write_text(json.dumps(sample))
    trial.validate_snapshot(tmp_path / "candidate", result, tmp_path, tmp_path, tmp_path)
    assert json.loads(result.read_bytes())["quality"]["requests_complete"]
    result.unlink()
    reports.popitem()
    path.write_text(json.dumps(sample))
    with pytest.raises(upstream_omni.UpstreamReportError):
        trial.validate_snapshot(tmp_path / "candidate", result, tmp_path, tmp_path, tmp_path)
    assert not result.exists()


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
    archive = tmp_path / "task_server.log"
    first = tmp_path / "edit/pytest.log"
    first.parent.mkdir()
    retry = tmp_path / "retry/edit/pytest.log"
    retry.parent.mkdir(parents=True)
    with stream_measurement_logs(
        tmp_path, ["*/pytest.log", "retry/*/pytest.log"], ["private-marker"], profile_errors=output,
        server_log=archive,
    ):
        first.write_text("[omni-profile] stage-2 worker-1 [ERROR] CANN fault private-marker\n")
        first.with_name("server.log").write_text(
            "Segfault encountered private-marker\nDiffusion worker exit codes: [(17, -11)]\n"
        )
        retry.write_text("Failed to start service: private-marker")
        retry.with_name("server.log").write_text("worker replay private-marker")
    text = output.read_text()
    assert "stage-2 worker-1 [ERROR] CANN fault [redacted]" in text
    assert "Failed to start service" in text and "private-marker" not in text
    assert "Segfault encountered [redacted]" in text
    assert "Diffusion worker exit codes: [(17, -11)]" in text
    assert "worker replay [redacted]" in archive.read_text()
    assert "Failed to start service" not in archive.read_text()


@pytest.mark.parametrize("failure", [
    "missing", "partial", "persistent", "exit", "invalid", "timeout", "expired", "always_exit",
    "dirty",
])
def test_profile_retries_only_incomplete_scenario(tmp_path, monkeypatch, failure):
    frozen = tmp_path / "upstream-omni"
    frozen.mkdir()
    (frozen / "cases.json").write_text('[{"test_name":"t2i"},{"test_name":"edit"}]')
    (tmp_path / "diagnostic-profiling.json").write_text('{"requests":2}')
    calls = []
    now = 100
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))

    def replay(snapshot, output, protocol, *, profile, deadline, profile_case):
        nonlocal now
        assert deadline == 123 and profile["requests"] == 2
        calls.append(profile_case)
        traces = output / profile_case / "traces"
        traces.mkdir(parents=True)
        if profile_case == "edit" and (calls.count("edit") == 1 or failure == "always_exit"):
            if failure in ("exit", "always_exit", "dirty"):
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
            (traces.parent / "server.log").write_text(
                "[ERROR] profiler.py: Task [KernelViewParser] run failed."
            )
        duration = "nan" if profile_case == "edit" and failure == "persistent" else "12"
        (traces / "kernel_details.csv").write_text(f"Name,Duration(us)\nMatMul,{duration}\n")

    monkeypatch.setattr(trial, "run_upstream", replay)
    if failure == "dirty":
        def cleanup():
            if "edit" in calls:
                raise RuntimeError("Profiling cleanup incomplete")

        monkeypatch.setattr(trial, "_check_profile_cleanup", cleanup)
        with pytest.raises(RuntimeError, match="cleanup incomplete"):
            trial.profile_snapshot(tmp_path, tmp_path, tmp_path, 123)
        assert calls == ["t2i", "edit"]
        return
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
        assert json.loads(args[1])["torch_profiler_record_shapes"] is True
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


@pytest.mark.parametrize("incomplete", [
    None, "missing", "duplicate", "empty", "zero", "persistent", "report", "parser", "no_csv",
])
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
        "extra_cli_args": ["--deploy-config", "deploy.yaml"],
        "update": {"platforms.npu.stages.0.kv_cache_memory_bytes": 12 * 1024**3},
    }
    params = {**bench["expected_params"], "max_concurrency": [bench["concurrency"]],
              "dataset_source": {"manifest": "en/meta.lst"}, "result_validation": {"smoke": True}}
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", "inherited")
    case = {"test_name": name, "server_params": server, "benchmark_params": [params]}
    (frozen / "cases.json").write_text(json.dumps([case]))
    (tmp_path / "diagnostic-profiling.json").write_text(json.dumps(task["profiling"]))
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    attempts = []
    parsed = []
    monkeypatch.setenv("ASCEND_WORK_PATH", "inherited")

    def pytest_run(command, *, env=None, **kwargs):
        if "-I" in command:
            assert "max_process_number=1" in command[-2]
            worker = Path(command[-1])
            assert (attempts[-1] / "pytest.xml").is_file()
            assert worker.is_relative_to(attempts[-1] / "traces")
            stage = worker.parent.parent.name
            parsed.append(stage)
            row = "MatMul,5\n"
            if len(attempts) == 1 and stage == "stage-1" and worker.name.startswith("host_2_"):
                if incomplete == "no_csv":
                    return
                if incomplete == "parser":
                    kwargs["stdout"].write(b"Task [CANNTimelineParser] run failed\n")
                    (worker / "logs").mkdir()
                    (worker / "logs/profiler.log").write_text("[ERROR] missing flow events\n")
                if incomplete in ("empty", "zero"):
                    row = "" if incomplete == "empty" else "MatMul,0\n"
            output = worker / "ASCEND_PROFILER_OUTPUT"
            output.mkdir()
            (output / "kernel_details.csv").write_text("Name,Duration(us)\n" + row)
            return
        directory = Path(env["INFERRSI_OMNI_RECEIPTS"])
        (config,) = json.loads((directory / "case.json").read_bytes())
        assert env["ACC_BENCH_RESULT_DIR"] == "inherited"
        launch = config["server_params"]
        args = launch["extra_cli_args"]
        assert launch["update"] == server["update"]
        if "omni_profile" not in command:
            assert env["ASCEND_WORK_PATH"] == "inherited"
            assert args == server["extra_cli_args"]
            assert config["benchmark_params"] == [params]
            assert params["require_speculative_stage"] == 0
            assert "--collect-only" not in command
            (directory / "pytest.xml").write_text("<testsuite><testcase /></testsuite>")
            (directory / "service-source-1.json").write_text("{}")
            (directory / "reports/result_1.json").write_text(json.dumps({
                "max_concurrency": 64, "completed": 1088, "num_prompts": 1088, "failed": 0,
                "seed_tts_content_evaluated": 1088, "seed_tts_sim_evaluated": 1088,
            }))
            return
        attempts.append(directory)
        assert Path(env["ASCEND_WORK_PATH"]) == directory / "traces"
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
            reports = directory / "reports" / f"stage-{stage}"
            reports.mkdir()
            if not (stage == "0" and incomplete == "report" and len(attempts) == 1):
                (reports / "result_1.json").write_text(
                    '{"max_concurrency":64,"completed":8,"num_prompts":8,"failed":0}'
                )
            (trace / "raw/host_1_100_ascend_pt").mkdir(parents=True)
            if stage != "0":
                if stage == "2" and (incomplete == "persistent" or (
                        len(attempts) == 1 and incomplete == "missing")):
                    continue
                pid = 1 if incomplete == "duplicate" and len(attempts) == 1 else 2
                (trace / f"raw/host_{pid}_101_ascend_pt").mkdir()
        (replay,) = config["benchmark_params"]
        assert replay["num_prompts"] == [8] and replay["max_concurrency"] == [64]
        assert "seed_tts_wer_eval" not in replay
        assert "require_speculative_stage" not in replay
        assert replay["result_validation"] == params["result_validation"]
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
    assert "reduced_counters" not in summary and "npu_level0" not in summary
    assert parsed[-5:] == ["stage-0", "stage-1", "stage-1", "stage-2", "stage-2"]
    if incomplete == "parser":
        log = (attempts[0] / "pytest.log").read_text()
        assert "[omni-profile] stage-1 worker-1 [ERROR] missing flow events" in log
    assert summary["kernels"] == [{"name": "MatMul", "count": 5, "total_us": 25}]
    upstream_omni.run_upstream(tmp_path, tmp_path / "normal", frozen)


def test_offline_analysis_respects_remaining_deadline(tmp_path, monkeypatch):
    raw = tmp_path / "traces/stage-1/raw"
    for pid in (1, 2):
        (raw / f"host_{pid}_100_ascend_pt").mkdir(parents=True)
    (tmp_path / "pytest.log").touch()
    now = iter((100, 105))
    monkeypatch.setattr(omni_profile, "time", SimpleNamespace(monotonic=lambda: next(now)))

    def analyse(command, *, cwd, timeout, **kwargs):
        assert timeout == 5 and cwd.name == "host_1_100_ascend_pt"
        output = cwd / "ASCEND_PROFILER_OUTPUT"
        output.mkdir()
        (output / "kernel_details.csv").write_text("Name,Duration(us)\nMatMul,5\n")

    monkeypatch.setattr(omni_profile.subprocess, "run", analyse)
    with pytest.raises(TimeoutError, match="deadline expired"):
        omni_profile.read_kernels(tmp_path, {"stages": [1], "replicas": {"1": 2}}, 105)


@pytest.mark.parametrize("fail_stage", [None, 1])
def test_profile_windows_isolate_devices_and_restore_reports(tmp_path, monkeypatch, fail_stage):
    events = []
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setenv("BENCHMARK_DIR", str(reports))
    traces = tmp_path / "traces"
    monkeypatch.setenv("ASCEND_WORK_PATH", str(traces))

    def control(request, *, timeout):
        payload = json.loads(request.data)
        stage, = payload.pop("stages")
        action = request.full_url.rsplit("/", 1)[-1]
        events.append((action, stage))
        if action == "start_profile":
            assert payload == {"profiler_kwargs": {"on_trace_ready": None}}
            assert not (traces / "profiling_data").exists()
        else:
            assert payload == {}
            (traces / f"profiling_data/host_{stage}_100_ascend_pt").mkdir(parents=True)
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
    for stage in range(3 if fail_stage is None else fail_stage):
        assert (traces / f"stage-{stage}/raw/host_{stage}_100_ascend_pt").is_dir()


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
    assert not _ready_for_retest(status, search_deadline=float("inf"))
    status["allocated_rounds"] = 4
    assert _ready_for_retest(status, search_deadline=float("inf")) is (score > 1)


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
    assert "t2i.c1" in upstream_omni.run_upstream(candidate, output, frozen)
    receipt, = (output / "t2i").glob("service-source-*.json")
    assert json.loads(receipt.read_text(encoding="utf-8"))["snapshot"] == str(candidate.resolve())


def test_server_diagnostics_are_best_effort_and_only_run_on_failed_start(tmp_path, monkeypatch):
    calls = []

    def unavailable():
        calls.append(1)
        raise FileNotFoundError()

    class Server:
        def __enter__(self):
            if self.fail:
                raise RuntimeError("original startup error")
            return self

    monkeypatch.setattr(omni_server_logs, "_memory_snapshot", unavailable)
    monkeypatch.setattr(omni_server_logs, "_cann_errors", unavailable)
    path = tmp_path / "server.log"
    with path.open("w") as stream:
        server = omni_server_logs._logged_server(Server, stream)()
        server.fail = False
        assert server.__enter__() is server and not calls
        server.fail = True
        with pytest.raises(RuntimeError, match="original startup error"):
            server.__enter__()
    assert path.read_text().count("unavailable (FileNotFoundError)") == 2


@pytest.mark.skipif(sys.platform == "win32", reason="Nightly runner requires Linux symlinks")
def test_server_startup_failure_preserves_first_error_and_redacts_artifact(
    tmp_path, monkeypatch, capsys,
):
    from test_agent_optimization import _stream_upstream_logs

    frozen = tmp_path / "frozen"
    runner = frozen / upstream_omni.RUNNER
    runner.parent.mkdir(parents=True)
    (frozen / "pyproject.toml").touch()
    (frozen / "cases.json").write_text('[{"test_name":"t2i","server_params":{}}]')
    (frozen / "tests/conftest.py").write_text(
        'def pytest_addoption(parser):\n'
        '    parser.addoption("--test-config-file")\n'
        '    parser.addoption("--run-level")\n'
    )
    runner.write_text("""
import subprocess
from collections import deque

class OmniServer:
    def _record_server_stderr_line(self, line):
        self.tail.append(line)

    def __enter__(self):
        self.tail = deque(maxlen=100)
        server = subprocess.run(["vllm", "serve"], stderr=subprocess.PIPE, text=True)
        for line in server.stderr.splitlines(keepends=True):
            self._record_server_stderr_line(line)
        assert len(self.tail) == 100
        raise RuntimeError("worker failed before ready")

def test_start():
    print("pytest-only marker")
    OmniServer().__enter__()
""")
    candidate = tmp_path / "candidate"
    cli = candidate / "vllm_omni/entrypoints/cli"
    cli.mkdir(parents=True)
    (candidate / "vllm_omni/__init__.py").touch()
    (cli / "main.py").write_text("""
import os, sys
from pathlib import Path
print("service stdout")
print("first worker error private-marker", file=sys.stderr)
for i in range(120):
    print(f"later line {i}", file=sys.stderr)
plog = Path(os.environ["ASCEND_PROCESS_LOG_PATH"]) / "plog"
plog.mkdir()
(plog / "worker.log").write_text("[INFO] unrelated\\n[ERROR] CANN fault private-marker\\n")
""")
    smi = tmp_path / "npu-smi"
    smi.write_text("#!/bin/sh\necho '| 5  910B | OK | 0 |'\n"
                   "echo '| 0 | 0000:00:00.0 | 0   0 / 0   1024 / 32768 |'\n"
                   "echo 'Process table unrelated'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture-model")
    monkeypatch.setenv("TEST_API_KEY", "private-marker")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    archive = tmp_path / "task_server.log"
    output = tmp_path / "baseline/attempt-test/execution/measurement-001-baseline"
    with _stream_upstream_logs(tmp_path, "baseline/attempt-*", server_log=archive):
        with pytest.raises(subprocess.CalledProcessError):
            upstream_omni.run_upstream(candidate, output, frozen)
    console = capsys.readouterr().out
    assert "worker failed before ready" in console, console
    assert "pytest-only marker" in console
    saved = archive.read_text()
    assert "pytest-only marker" not in saved and "unrelated" not in saved
    for text in (console, saved):
        assert "service stdout" in text
        assert "first worker error [redacted]" in text and "private-marker" not in text
        assert "later line 119" in text
        assert "device 5 memory at failure (MB) used=1024 total=32768" in text
        assert "[startup failure][CANN] [ERROR] CANN fault [redacted]" in text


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


def test_hunyuan_profile_sync_in_worker_process(tmp_path, monkeypatch):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    assert task["profiling"]["synchronize_npu_on_profile"] is True
    frozen = tmp_path / "frozen"
    (frozen / "tests").mkdir(parents=True)
    (frozen / "pyproject.toml").touch()
    (frozen / "cases.json").write_text("[]")
    source = tmp_path / "vllm_omni/diffusion/worker"
    source.mkdir(parents=True)
    for package in (source, source.parent, source.parent.parent):
        (package / "__init__.py").touch()
    worker = source / "diffusion_worker.py"
    code = """
class DiffusionWorker:
    def profile(self, is_start=True, *, profiler_kwargs=None):
        import torch
        torch.calls.append("start" if is_start else "stop")
        return profiler_kwargs
"""
    worker.write_text(code)
    check = """
import sys
from types import SimpleNamespace
calls = []
sys.modules["torch"] = SimpleNamespace(
    calls=calls, npu=SimpleNamespace(synchronize=lambda: calls.append("sync")))
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
worker = DiffusionWorker()
assert not calls
assert worker.profile(True, profiler_kwargs={"on_trace_ready": None}) == {"on_trace_ready": None}
worker.profile(is_start=False)
print(",".join(calls))
"""
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    for name, profile, expected in (
        ("timed", None, "start,stop"),
        ("other", {"requests": 2}, "start,stop"),
        ("hunyuan", task["profiling"], "sync,start,sync,sync,stop,sync"),
    ):
        output = tmp_path / name
        upstream_omni.run_upstream(tmp_path, output, frozen, profile=profile)
        runner = output / "upstream-runner"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (tmp_path, runner)))}
        result = subprocess.check_output([sys.executable, "-c", check], env=env, text=True)
        assert result.strip() == expected
        assert worker.read_text() == code


def test_hunyuan_profile_retry_disables_only_shape_recording(tmp_path, monkeypatch, capsys):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    frozen = tmp_path / "upstream-omni"
    (frozen / "tests").mkdir(parents=True)
    (frozen / "pyproject.toml").touch()
    (name,) = task["omni_bench"]["upstream_cases"]
    case = {"test_name": name, "server_params": {},
            "benchmark_params": [{"num_prompts": [16], "max_concurrency": [1]}]}
    (frozen / "cases.json").write_text(json.dumps([case]))
    config = tmp_path / "diagnostic-profiling.json"
    config.write_text(json.dumps(task["profiling"]))
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())
    attempts = []

    def fail_capture(command, *, env, **kwargs):
        directory = Path(env["INFERRSI_OMNI_RECEIPTS"])
        (replay,) = json.loads((directory / "case.json").read_bytes())
        args = replay["server_params"]["extra_cli_args"]
        settings = json.loads(args[args.index("--profiler-config") + 1])
        attempts.append(settings["torch_profiler_record_shapes"])
        assert (Path(kwargs["cwd"]) / "npu_profile_sync.py").is_file()
        assert "--inferrsi-warmup-before-profile" in command
        assert "--inferrsi-offline-profile" in command
        assert "--inferrsi-npu-level0" in command
        assert replay["benchmark_params"][0]["num_prompts"] == [2]
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(upstream_omni.subprocess, "run", fail_capture)
    with pytest.raises(ValueError, match="after retry"):
        trial.profile_snapshot(tmp_path, tmp_path / "profiles", tmp_path, None)
    assert attempts == [True, False]
    assert json.loads(config.read_bytes()) == task["profiling"]
    log = capsys.readouterr().out
    assert "attempt=1 record_shapes=True requests=2" in log
    assert "attempt=2 record_shapes=False requests=2" in log


def test_freeze_runner_preserves_shared_baselines_at_c64(tmp_path, monkeypatch):
    source = tmp_path / "source"
    config = source / upstream_omni.CONFIGS / "example.json"
    config.parent.mkdir(parents=True)
    params = {
        "max_concurrency": [1, 64], "num_prompts": [8, 1088],
        "baseline": {"perf": {"latency": [10, 20.5]}, "quality": {"sim": 0.8, "errors": 0}},
    }
    config.write_text(json.dumps([{
        "test_name": "example", "server_params": {"model": "model"}, "benchmark_params": [params],
    }]))
    tracked = os.fsencode(config.relative_to(source))
    monkeypatch.setattr(
        subprocess, "check_output", lambda args, **kw: tracked if "ls-files" in args else b"",
    )
    frozen = tmp_path / "protocol"
    upstream_omni.freeze_runner(source, frozen, ["example"], "model", concurrency=64)
    case, = json.loads((frozen / "cases.json").read_bytes())
    assert case["benchmark_params"] == [{
        "max_concurrency": [64], "num_prompts": [1088],
        "baseline": {"perf": {"latency": [20.5]}, "quality": {"sim": 0.8, "errors": 0}},
    }]


@pytest.mark.parametrize("value", [
    True, None, "1", {}, float("inf"), [1], [1, False], [1, float("nan")],
])
def test_invalid_baseline_identifies_case_and_metric(value):
    with pytest.raises(ValueError, match=r"example baseline perf\.latency"):
        upstream_omni._select_baseline({"perf": {"latency": value}}, 1, 2, "example")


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


@pytest.mark.parametrize("completed", [0, 1])
def test_hunyuan_warms_up_before_profile(tmp_path, monkeypatch, completed):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    reports = tmp_path / "reports"
    monkeypatch.setenv("BENCHMARK_DIR", str(reports))
    events = []

    def control(request, *, timeout):
        events.append(request.full_url.rsplit("/", 1)[-1])
        start = events[-1] == "start_profile"
        kwargs = {"on_trace_ready": None, "experimental_config": None}
        expected = {"profiler_kwargs": kwargs} if start else {}
        assert json.loads(request.data) == expected
        return nullcontext(SimpleNamespace(status=200))

    def measure(*, args, num_prompt, num_warmups):
        assert args[-1] == str(num_prompt) and num_warmups == 0
        events.append((num_prompt, Path(os.environ["BENCHMARK_DIR"])))
        return {"completed": completed if num_prompt == 1 else num_prompt}

    options = {"--inferrsi-profile-stage": [], "--inferrsi-offline-profile": True,
               "--inferrsi-npu-level0": task["profiling"]["npu_level0"],
               "--inferrsi-warmup-before-profile": task["profiling"]["warmup_before_profile"]}
    monkeypatch.setattr(omni_profile, "urlopen", control)
    module = SimpleNamespace(run_benchmark=measure)
    item = SimpleNamespace(module=module, addfinalizer=lambda fn: None,
                           config=SimpleNamespace(getoption=options.__getitem__))
    omni_profile.pytest_runtest_call(item)
    args = ["--host", "localhost", "--port", "8091", "--num-prompts", "2"]
    expected = [(1, tmp_path / "profile-warmup")]
    if completed:
        assert module.run_benchmark(args=args, num_prompt=2, num_warmups=0) == {"completed": 2}
        expected.extend(["start_profile", (2, reports), "stop_profile"])
    else:
        with pytest.raises(RuntimeError, match="warmup request failed"):
            module.run_benchmark(args=args, num_prompt=2, num_warmups=0)
    assert events == expected
    assert os.environ["BENCHMARK_DIR"] == str(reports)
    assert args[-1] == "2"


def test_hunyuan_profile_marks_reduced_counters(tmp_path, monkeypatch):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    frozen = tmp_path / "upstream-omni"
    frozen.mkdir()
    (frozen / "cases.json").write_text('[{"test_name": "sample"}]')
    (tmp_path / "diagnostic-profiling.json").write_text(json.dumps(task["profiling"]))
    monkeypatch.setattr(trial, "run_upstream", lambda *args, **kw: None)
    monkeypatch.setattr(trial, "_check_profile_cleanup", lambda: None)
    timings = Counter(MatMul=12), Counter(MatMul=4)
    monkeypatch.setattr(omni_profile, "read_kernels", lambda *args: timings)
    result = tmp_path / "profile.json"
    monkeypatch.setattr(sys, "argv", [
        "trial", "profile-snapshot", str(result), "--snapshot", str(tmp_path),
        "--protocol", str(tmp_path),
    ])
    trial.main()
    summary = json.loads(result.read_bytes())
    assert summary["npu_level0"] is True and summary["reduced_counters"] is True
    assert summary["kernels"] == [{"name": "MatMul", "count": 4, "total_us": 12}]


@pytest.mark.parametrize("count", [3, 4, 5])
def test_hunyuan_offline_worker_timings(tmp_path, monkeypatch, count):
    task = json.loads((Path(__file__).parent / "task/hunyuan-image-3-agent.json").read_bytes())
    profile = task["profiling"]
    assert profile["offline_workers"] == task["device"]["count"] == 4
    (tmp_path / "pytest.log").write_text(
        "The profiling data cannot be parsed during the daemon process"
    )
    raw = tmp_path / "traces/profiling_data"
    for index in range(count):
        (raw / f"host_{index}_100_ascend_pt").mkdir(parents=True)

    def analyse(command, *, cwd, **kwargs):
        assert "analyse(" in command[-2] and command[-1] == str(cwd)
        output = cwd / "ASCEND_PROFILER_OUTPUT"
        output.mkdir()
        (output / "kernel_details.csv").write_text("Name,Duration(us)\nMatMul,3\n")

    monkeypatch.setattr(omni_profile.subprocess, "run", analyse)
    if count != 4:
        with pytest.raises(omni_profile.KernelTimingError, match="expected 4 workers"):
            omni_profile.read_kernels(tmp_path, profile, None)
        return
    durations, calls = omni_profile.read_kernels(tmp_path, profile, None)
    assert durations == {"MatMul": 12} and calls == {"MatMul": 4}


@pytest.mark.parametrize("variant", ["upstream", "dataset_source", "missing_coverage"])
def test_minicpm_freezes_upstream_seed_tts_c64(tmp_path, monkeypatch, variant):
    task = json.loads((Path(__file__).parent / "task/minicpmo-4-5-agent.json").read_bytes())
    bench = task["omni_bench"]
    source = tmp_path / "source"
    config = source / upstream_omni.CONFIGS / "test_minicpmo_4_5_a3_2card.json"
    config.parent.mkdir(parents=True)
    params = {
        "dataset_name": "seed-tts", "dataset_path": "zhaochenyang20/seed-tts-eval",
        "backend": "openai-chat-omni", "endpoint": "/v1/chat/completions",
        "num_prompts": [1088], "max_concurrency": [64],
        "metadata": ["session_mode=turn", "ttft_event=first_streamed_text_delta"],
        "no_oversample": True, "disable_shuffle": True, "trust_remote_code": True,
        "seed_tts_locale": "en",
        "extra_body": {"modalities": ["text", "audio"], "chat_template_kwargs": {
            "enable_thinking": False, "use_tts_template": True,
        }},
        "percentile-metrics": "ttft,e2el,audio_ttfp,audio_rtf,audio_duration,audio_icl",
        "require_speculative_stage": 0, "seed_tts_wer_eval": True,
        "require_seed_tts_sim_coverage": True,
        "benchmark_env": {
            "SEED_TTS_WER_EVAL": "1", "SEED_TTS_SIM_EVAL": "1", "SEED_TTS_UTMOS_EVAL": "0",
            "SEED_TTS_EVAL_DEVICE": "npu:0", "SEED_TTS_SIM_DEVICE": "npu:0",
        },
        "baseline": {"A3": {
            "request_throughput": 15.898, "mean_audio_ttfp_ms": 2182.9001, "mean_audio_rtf": 0.9549,
        }},
    }
    if variant == "dataset_source":
        params["dataset_source"] = {"manifest": "en/meta.lst"}
    if variant == "missing_coverage":
        del params["require_seed_tts_sim_coverage"]
    config.write_text(json.dumps([{
        "test_name": "test_minicpmo_4_5_a3_2card",
        "server_params": {"model": "openbmb/MiniCPM-o-4_5"},
        "benchmark_params": [{"max_concurrency": [1, 16, 32]}, params],
    }]))
    tracked = os.fsencode(config.relative_to(source))
    monkeypatch.setattr(
        subprocess, "check_output", lambda args, **kw: tracked if "ls-files" in args else b"",
    )
    frozen = tmp_path / "protocol"

    def freeze():
        upstream_omni.freeze_runner(
            source, frozen, bench["upstream_cases"], task["model"]["repo_id"],
            concurrency=bench["concurrency"], expected_params=bench["expected_params"],
        )

    if variant == "missing_coverage":
        with pytest.raises(ValueError, match="Unexpected require_seed_tts_sim_coverage"):
            freeze()
        return
    freeze()
    case, = json.loads((frozen / "cases.json").read_bytes())
    assert case["benchmark_params"] == [params]


def test_qwen3_omni_freezes_scored_c32_and_profiles_only_generation(tmp_path, monkeypatch):
    task = json.loads((Path(__file__).parent / "task/qwen3-omni-agent.json").read_bytes())
    bench = task["omni_bench"]
    name, = bench["upstream_cases"]
    assert task["profiling"] == {"requests": 8, "stages": [0, 1, 2], "replicas": {"0": 2}}
    params = dict(bench["expected_params"], max_concurrency=[32])
    del params["require_seed_tts_sim_coverage"]
    params["benchmark_env"] = {**params["benchmark_env"], "ACC_BENCH_RESULT_DIR": "accuracy"}
    params["dataset_source"] = {
        "repo": "zhaochenyang20/seed-tts-eval", "manifest": "en/meta.lst", "count": 1088,
    }
    validation = {
        "accuracy": True, "require_audio": True,
        "accuracy_baseline": {"max_seed_tts_mean_wer": 0.05, "min_seed_tts_mean_sim": 0.75},
    }
    params["result_validation"] = validation
    source = tmp_path / "source"
    cases = source / upstream_omni.CONFIGS
    cases.mkdir(parents=True)
    (source / "pyproject.toml").touch()
    config = cases / "test_qwen3_omni_non_full_duplex.json"
    case = {
        "test_name": name, "server_params": {"model": task["model"]["repo_id"]},
        "benchmark_params": [{"max_concurrency": [64]}, params],
    }
    subprocess.run(["git", "init", "-q"], cwd=source, check=True)

    def freeze(dest):
        config.write_text(json.dumps([case]))
        subprocess.run(["git", "add", "."], cwd=source, check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "commit", "-qm", "fixture"], cwd=source, check=True)
        upstream_omni.freeze_runner(
            source, dest, [name], task["model"]["repo_id"], concurrency=bench["concurrency"],
            expected_params=bench["expected_params"],
        )

    frozen = tmp_path / "frozen"
    freeze(frozen)
    original = (frozen / "cases.json").read_bytes()
    selected, = json.loads(original)[0]["benchmark_params"]
    assert "ACC_BENCH_RESULT_DIR" not in selected["benchmark_env"]
    assert "ACC_BENCH_RESULT_DIR" in json.loads(config.read_bytes())[0][
        "benchmark_params"][1]["benchmark_env"]
    assert selected == {**params, "require_seed_tts_sim_coverage": True,
                        "benchmark_env": bench["expected_params"]["benchmark_env"]}
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", "inherited")
    monkeypatch.setenv("INFERRSI_E2E_MODEL_SNAPSHOT", "fixture")
    if sys.platform == "win32":
        monkeypatch.setattr(Path, "symlink_to", lambda self, *a, **kw: self.mkdir())

    def inspect_replay(command, *, env, **kwargs):
        assert "ACC_BENCH_RESULT_DIR" not in env
        directory = Path(env["INFERRSI_OMNI_RECEIPTS"])
        if "omni_profile" not in command:
            measured, = json.loads((directory / "case.json").read_bytes())[0]["benchmark_params"]
            assert measured == selected
            assert measured["benchmark_env"]["SEED_TTS_WER_EVAL"] == "1"
            assert measured["benchmark_env"]["SEED_TTS_SIM_EVAL"] == "1"
            (directory / "pytest.xml").write_text("<testsuite><testcase /></testsuite>")
            (directory / "service-source-1.json").write_text("{}")
            (directory / "reports/result_1.json").write_text(json.dumps({
                "max_concurrency": 32, "completed": 1088, "num_prompts": 1088, "failed": 0,
                "seed_tts_content_evaluated": 1088, "seed_tts_sim_evaluated": 1088,
                "seed_tts_content_error_mean": 0.03, "seed_tts_sim_mean": 0.82,
            }))
            return
        replay, = json.loads((directory / "case.json").read_bytes())[0]["benchmark_params"]
        assert replay["num_prompts"] == [8] and replay["max_concurrency"] == [32]
        assert replay["result_validation"] == {
            "accuracy": False, "require_audio": True, "accuracy_baseline": {},
        }
        assert replay["benchmark_env"]["SEED_TTS_WER_EVAL"] == "0"
        assert replay["benchmark_env"]["SEED_TTS_SIM_EVAL"] == "0"
        assert "require_seed_tts_sim_coverage" not in replay
        raise TimeoutError("inspected replay")

    with monkeypatch.context() as patch:
        patch.setattr(upstream_omni.subprocess, "run", inspect_replay)
        reports = upstream_omni.run_upstream(source, tmp_path / "measurement", frozen)
        assert reports[f"{name}.c32"]["seed_tts_sim_evaluated"] == 1088
        assert os.environ["ACC_BENCH_RESULT_DIR"] == "inherited"
        with pytest.raises(TimeoutError, match="inspected replay"):
            upstream_omni.run_upstream(source, tmp_path / "profile", frozen,
                                       profile=task["profiling"])
    assert (frozen / "cases.json").read_bytes() == original
    validation["accuracy"] = False
    with pytest.raises(ValueError, match="full English"):
        freeze(tmp_path / "unscored")
