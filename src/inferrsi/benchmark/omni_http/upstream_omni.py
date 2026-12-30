"""Freeze and invoke the performance runner shipped by vLLM-Omni."""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from xml.etree import ElementTree

RUNNER = "tests/dfx/perf/scripts/run_benchmark.py"
CONFIGS = "tests/dfx/perf/tests"

SOURCE_CHECK = '''
import importlib.util
import json
import os
import sys
from pathlib import Path

args = sys.orig_argv
if "vllm_omni.entrypoints.cli.main" in args and "serve" in args:
    root = Path(os.environ["INFERRSI_OMNI_SOURCE"]).resolve()
    spec = importlib.util.find_spec("vllm_omni")
    source = Path(spec.origin).resolve() if spec and spec.origin else None
    if source is None or not source.is_relative_to(root):
        sys.stderr.write("Omni server did not resolve to the requested source snapshot\\n")
        os._exit(2)
    directory = Path(os.environ["INFERRSI_OMNI_RECEIPTS"])
    if os.environ.get("INFERRSI_CAPTURE_SERVER_STDOUT") == "1":
        # The service and its workers inherit stdout. Keep pytest's own output separate.
        try:
            fd = os.open(directory / "server.log", os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
            try:
                os.dup2(fd, 1)
            finally:
                os.close(fd)
        except OSError as error:
            sys.stderr.write(f"Server stdout capture unavailable ({type(error).__name__})\\n")
    (directory / f"service-source-{os.getpid()}.json").write_text(
        json.dumps({"snapshot": str(root), "module": source.relative_to(root).as_posix()})
    )
'''


def _select_baseline(baseline, index, count, case_name):
    """Slice per-concurrency arrays and preserve shared numeric scalars."""
    if not isinstance(baseline, dict):
        raise ValueError(f"Invalid baseline in {case_name}")
    for group, metrics in baseline.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"Invalid baseline group {group} in {case_name}")
        for name, value in metrics.items():
            field = f"{case_name} baseline {group}.{name}"
            if isinstance(value, list):
                if len(value) != count:
                    raise ValueError(f"{field} must have {count} entries")
                value = value[index]
                metrics[name] = [value]
            if type(value) is not int and not (type(value) is float and math.isfinite(value)):
                raise ValueError(f"{field} must be numeric and finite")


def _require_pinned_audio(params):
    # Pinned Seed-TTS suites express coverage through result_validation instead
    # of the older runner flag. Keep both upstream and local checks active.
    source = params.get("dataset_source", {})
    validation = params.get("result_validation", {})
    limits = validation.get("accuracy_baseline", {})
    if (source.get("repo") != "zhaochenyang20/seed-tts-eval"
            or source.get("manifest") != "en/meta.lst"
            or [source.get("count")] != params["num_prompts"]
            or validation.get("accuracy") is not True or validation.get("smoke", False)
            or validation.get("require_audio") is not True
            or not {"max_seed_tts_mean_wer", "min_seed_tts_mean_sim"} <= limits.keys()):
        raise ValueError("Expected full English Seed-TTS accuracy validation")
    # Keep seed_tts_* scores in the performance JSON read by _read_reports.
    params.get("benchmark_env", {}).pop("ACC_BENCH_RESULT_DIR", None)
    params.setdefault("require_seed_tts_sim_coverage", True)


def freeze_runner(project, destination, names, model_id, *, serve_args=None, concurrency=None,
                  deploy_updates=None, expected_params=None, image_accuracy=False):
    if not names or len(set(names)) != len(names) or any(
        not re.fullmatch(r"[A-Za-z0-9_]+", name) for name in names
    ):
        raise ValueError("Specify unique upstream pytest test_name values")
    paths = ["tests", "vllm_omni", "pyproject.toml"]
    if image_accuracy:
        paths += ["benchmarks/__init__.py", "benchmarks/accuracy/__init__.py",
                  "benchmarks/accuracy/common.py"]
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *paths], cwd=project,
    )
    if changes:
        raise ValueError("The upstream test and engine checkout must be clean before freezing")
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=project)
    for relative in os.fsdecode(tracked).split("\0"):
        if not relative:
            continue
        source = project / relative
        if source.is_symlink():
            raise ValueError(f"Unexpected symlink in upstream test inputs: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    cases = {}
    for file in sorted((destination / CONFIGS).glob("*.json")):
        tests = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(tests, list):
            continue
        for test in tests:
            if isinstance(test, dict) and test.get("test_name") in names:
                name = test["test_name"]
                if name in cases or test["server_params"]["model"] != model_id:
                    raise ValueError(f"Ambiguous or unexpected model for upstream case {name}")
                cases[name] = test
    if cases.keys() != set(names):
        raise ValueError(f"Missing upstream test cases: {sorted(set(names) - cases.keys())}")
    for case in cases.values():
        if serve_args:
            case["server_params"].setdefault("serve_args", {}).update(serve_args)
        if deploy_updates:
            server = case["server_params"]
            if "--deploy-config" not in server.get("extra_cli_args", []):
                raise ValueError(f"Missing upstream deploy config for {case['test_name']}")
            server.setdefault("update", {}).update(deploy_updates)
        if concurrency is not None:
            selected = [
                (params, index) for params in case["benchmark_params"]
                if params.get("enabled", True)
                for index, load in enumerate(params["max_concurrency"]) if load == concurrency
            ]
            if len(selected) != 1:
                raise ValueError(f"Expected one enabled C{concurrency} in {case['test_name']}")
            params, index = selected[0]
            _select_baseline(params.get("baseline", {}), index, len(params["max_concurrency"]),
                             case["test_name"])
            params["max_concurrency"] = [concurrency]
            params["num_prompts"] = [params["num_prompts"][index]]
            case["benchmark_params"] = [params]
        if expected_params:
            for params in case["benchmark_params"]:
                if (expected_params.get("require_seed_tts_sim_coverage") is True
                        and "dataset_source" in params):
                    _require_pinned_audio(params)
                for key, value in expected_params.items():
                    if params.get(key) != value:
                        raise ValueError(f"Unexpected {key} in {case['test_name']}")
    (destination / "cases.json").write_text(
        json.dumps([cases[name] for name in names]), encoding="utf-8",
    )


class UpstreamReportError(ValueError):
    """An upstream run produced missing or invalid evidence."""


def _profiler_args(profile, traces):
    def config(directory):
        return {"profiler": "torch", "torch_profiler_dir": str(directory),
                "torch_profiler_record_shapes": profile.get("record_shapes", True)}

    if "stages" not in profile:
        return ["--profiler-config", json.dumps(config(traces))]
    stages = profile["stages"]
    if (not isinstance(stages, list) or not stages
            or any(type(stage) is not int or stage < 0 for stage in stages)
            or len(set(stages)) != len(stages)):
        raise ValueError("profiling.stages must list unique non-negative stage IDs")
    replicas = profile.get("replicas", {})
    if (not isinstance(replicas, dict) or not replicas.keys() <= set(map(str, stages))
            or any(type(count) is not int or count < 1 for count in replicas.values())):
        raise ValueError("profiling.replicas must map configured stage IDs to positive counts")
    # A flat profiler flag is ambiguous when multiple engines own it.
    overrides = {
        str(stage): {"profiler_config": config(traces / f"stage-{stage}")}
        for stage in stages
    }
    return ["--stage-overrides", json.dumps(overrides)]


def stage_upstream_runner(snapshot, frozen, runner):
    """Stage frozen tests and bind the server to the selected engine."""
    shutil.copytree(frozen / "tests", runner / "tests")
    shutil.copyfile(frozen / "pyproject.toml", runner / "pyproject.toml")
    (runner / "vllm_omni").symlink_to(snapshot / "vllm_omni", target_is_directory=True)
    (runner / "sitecustomize.py").write_text(SOURCE_CHECK, encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("omni_server_logs.py"), runner / "omni_server_logs.py")


def run_upstream(snapshot, output, frozen, *, profile=None, deadline=None,
                 profile_case=None):
    cases = json.loads((frozen / "cases.json").read_text(encoding="utf-8"))
    if profile_case is not None:
        if profile is None:
            raise ValueError("Only diagnostic runs may retry individual cases")
        cases = [case for case in cases if case["test_name"] == profile_case]
        if len(cases) != 1:
            raise ValueError("Expected exactly one frozen profile scenario")
    # Separate the runner workspaces as well as the logs for each diagnostic replay.
    runner = output / "upstream-runner"
    if profile_case is not None:
        runner = runner / profile_case
    stage_upstream_runner(snapshot, frozen, runner)
    if profile and profile.get("synchronize_npu_on_profile"):
        # Install only in this replay's Python processes. Keep the engine snapshot intact.
        shutil.copyfile(Path(__file__).with_name("npu_profile_sync.py"),
                        runner / "npu_profile_sync.py")
        with (runner / "sitecustomize.py").open("a", encoding="utf-8") as startup:
            startup.write("from npu_profile_sync import WorkerProfileSync\n"
                          "sys.meta_path.insert(0, WorkerProfileSync())\n")
    bin_dir = runner / "bin"
    bin_dir.mkdir()
    shim = bin_dir / "vllm"
    shim.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"os.chdir({str(runner)!r})\n"
        f"os.environ['PYTHONPATH'] = {os.pathsep.join((str(snapshot), str(runner)))!r}\n"
        "os.execv(sys.executable, [sys.executable, '-m', "
        "'vllm_omni.entrypoints.cli.main', *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    shim.chmod(0o755)
    reports = {}
    for case in cases:
        name = case["test_name"]
        directory = output / name
        directory.mkdir()
        model = os.environ["INFERRSI_E2E_MODEL_SNAPSHOT"]
        case["server_params"]["model"] = model
        profile_args = []
        stages = ()
        if profile is not None:
            traces = directory / "traces"
            server = case["server_params"]
            server.setdefault("extra_cli_args", []).extend(_profiler_args(profile, traces))
            for params in case["benchmark_params"]:
                params["num_prompts"] = [
                    min(count, profile["requests"]) for count in params["num_prompts"]
                ]
                params["num_warmups"] = 0
                params.pop("baseline", None)
                # A short replay may accept zero draft tokens. Keep decoding
                # enabled and enforce token acceptance on the scored run only.
                params.pop("require_speculative_stage", None)
                # The diagnostic replay profiles generation only. Scoring models
                # would add unrelated operators to the generation trace.
                if params.pop("seed_tts_wer_eval", False):
                    params.pop("require_seed_tts_sim_coverage", None)
                    if "result_validation" in params:
                        # A short profile is never a full-dataset accuracy run.
                        params["result_validation"].update(accuracy=False, accuracy_baseline={})
                    params["benchmark_env"].update(SEED_TTS_WER_EVAL="0", SEED_TTS_SIM_EVAL="0")
            shutil.copyfile(Path(__file__).with_name("omni_profile.py"), runner / "omni_profile.py")
            profile_args = ["-p", "omni_profile"]
            if profile.get("warmup_before_profile"):
                profile_args.append("--inferrsi-warmup-before-profile")
            stages = profile.get("stages", ())
            profile_args.extend(f"--inferrsi-profile-stage={stage}" for stage in stages)
        config = directory / "case.json"
        config.write_text(json.dumps([case]), encoding="utf-8")
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(snapshot), str(runner))),
            "PATH": os.pathsep.join((str(bin_dir), os.environ["PATH"])),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "BENCHMARK_DIR": str(directory / "reports"),
            "INFERRSI_OMNI_SOURCE": str(snapshot.resolve()),
            "INFERRSI_OMNI_RECEIPTS": str(directory),
        }
        if any(p.get("dataset_name") == "seed-tts" and "dataset_source" in p
               for p in case.get("benchmark_params", ())):
            # The upstream runner also checks the inherited process environment.
            environment.pop("ACC_BENCH_RESULT_DIR", None)
        offline = profile is not None and "offline_workers" in profile
        if offline:
            workers = profile["offline_workers"]
            if stages or type(workers) is not int or workers < 1:
                raise ValueError("offline_workers requires a positive count and a single engine")
            profile_args.append("--inferrsi-offline-profile")
            if profile.get("npu_level0"):
                profile_args.append("--inferrsi-npu-level0")
        if stages or offline:
            # Without a trace callback torch_npu retains raw captures only when
            # ASCEND_WORK_PATH is set. Never share it across attempts.
            traces.mkdir()
            environment["ASCEND_WORK_PATH"] = str(traces)
        Path(environment["BENCHMARK_DIR"]).mkdir()
        junit = directory / "pytest.xml"
        timeout = None if deadline is None else deadline - time.monotonic()
        if timeout is not None and timeout <= 0:
            raise TimeoutError("Omni benchmark deadline expired before the next scenario")
        with (directory / "pytest.log").open("wb") as log, tempfile.TemporaryDirectory(
            ignore_cleanup_errors=True,
        ) as cann:
            environment.update(ASCEND_PROCESS_LOG_PATH=cann, ASCEND_SLOG_PRINT_TO_STDOUT="0")
            subprocess.run(
                [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
                 "-p", "omni_server_logs", "-sv", *profile_args, RUNNER,
                 "--test-config-file", str(config),
                 "--run-level", "full_model",
                 "--junitxml", str(junit)],
                cwd=runner, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True,
                timeout=timeout,
            )
        executed = ElementTree.parse(junit).findall(".//testcase")
        if not executed or any(item.find("skipped") is not None for item in executed):
            raise UpstreamReportError(f"The upstream test was not executed for {name}")
        if not list(directory.glob("service-source-*.json")):
            raise UpstreamReportError(f"No upstream server source receipt for {name}")
        report_dir = Path(environment["BENCHMARK_DIR"])
        if stages:
            for stage in stages:
                label = f"stage-{stage}"
                _read_reports(report_dir / label, f"{name}.{label}", case, reports)
        else:
            _read_reports(report_dir, name, case, reports)
    return reports


def _read_reports(directory, name, case, reports):
    for path in directory.glob("result_*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise UpstreamReportError(f"Malformed report: {path.name}") from exc
        fields = {"max_concurrency", "completed", "num_prompts", "failed"}
        if not isinstance(report, dict) or not fields.issubset(report):
            raise UpstreamReportError(f"Incomplete upstream benchmark report: {path.name}")
        key = f"{name}.c{report['max_concurrency']}"
        if key in reports or report["completed"] != report["num_prompts"] or report["failed"]:
            raise UpstreamReportError(f"Invalid upstream benchmark report: {path.name}")
        reports[key] = report
    validate_case_reports(name, case, reports)


def validate_case_reports(name, case, reports):
    """Check both live reports and the retained numeric measurement evidence."""
    if not case["benchmark_params"]:
        raise UpstreamReportError(f"Missing benchmark parameters for {name}")
    for params in case["benchmark_params"]:
        if not params["max_concurrency"]:
            raise UpstreamReportError(f"Missing concurrency for {name}")
        for load, count in zip(params["max_concurrency"], params["num_prompts"], strict=True):
            if type(count) is not int or count <= 0:
                raise UpstreamReportError(f"Invalid request count for {name}")
            report = reports.get(f"{name}.c{load}")
            expected = {"max_concurrency": load, "completed": count, "num_prompts": count,
                        "failed": 0}
            if not isinstance(report, dict) or any(
                type(report.get(key)) is not int or report[key] != value
                for key, value in expected.items()
            ):
                raise UpstreamReportError(f"Missing complete upstream result for {name} C{load}")
            if params.get("require_seed_tts_sim_coverage"):
                validate_seed_tts_coverage(report, count)


def validate_seed_tts_coverage(report, count):
    """Require a scored English turn per request before comparing quality."""
    for key in ("seed_tts_content_evaluated", "seed_tts_sim_evaluated"):
        if type(report.get(key)) is not int or report[key] != count:
            raise UpstreamReportError(f"Incomplete {key}: expected {count}")
    for key in ("seed_tts_eval_setup_error", "seed_tts_no_pcm", "seed_tts_empty_audio",
                "seed_tts_asr_failed", "seed_tts_sim_failed", "seed_tts_sim_skipped_no_ref"):
        if report.get(key):
            raise UpstreamReportError(f"Invalid Seed-TTS audio evidence: {key}")
