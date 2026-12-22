"""Device-free contract tests for the Qwen-Image HTTP task and managed sessions."""

import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import benchmark_compare
from inferrsi.benchmark.registry import protocol_resources
from inferrsi.harness.executor import prepare_task_protocol, run_task_protocol

NAME = "vllm-omni-qwen-image-npu"
TASK = Path(__file__).resolve().parents[2] / "src/inferrsi/benchmark/tasks" / NAME
SPEC = json.loads((TASK / "task.json").read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(root, name, obj):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")


def fixture_ci(path, model, *, latency=5, ssim=0.99, psnr=40, skip=False, patch="", offload=False):
    passed = ssim >= 0.99 and float(psnr) >= 40
    problem = "" if passed else "<failure/>"
    path.mkdir(parents=True)
    (path / "pytest.xml").write_text(
        '<testsuites><testsuite><testcase name="test_turbo_http_performance">'
        + ("<skipped/>" if skip else "") + '</testcase>'
        '<testcase name="test_qwen_image_21_matches_reference">' + problem
        + '</testcase></testsuite></testsuites>', encoding="utf-8")
    status = "M  vllm_omni/a.py" if patch else ""
    if offload:
        suite = Path(SPEC["entrypoint"]).parent.as_posix()
        status = f"M {suite}/http_server.py\n M {suite}/run_reference.py\n{status}".strip()
    for file in ("performance/server.json", "accuracy/native/server.json"):
        put(path, file, {"commit": SPEC["revision"], "status": status,
                         "checkout": "/engine", "import": "/engine/vllm_omni/__init__.py",
                         "command": ["python", "-m", "vllm_omni.entrypoints.cli.main", "serve",
                                     str(model), "--omni", "--host", "127.0.0.1", "--port", "8000",
                                     "--served-model-name", SPEC["model"], "--enforce-eager",
                                     "--dtype", "bfloat16", "--num-gpus", "1",
                                     "--tensor-parallel-size", "1", "--usp", "1",
                                     "--max-num-seqs", "1",
                                     *(["--enable-cpu-offload"] if offload else [])]})
    counts = {"completed_requests": 6, "failed_requests": 0}
    put(path, "performance/summary.json", {
        **counts, "model": SPEC["model"], "latency_median_s": latency,
        "png_level": 6, "output_compression": 33})
    client = {**counts, "latency_median": latency, "model": SPEC["model"],
              "endpoint": "/v1/images/generations", "task": "t2i"}
    put(path, "performance/prompts.json", client)
    put(path, "performance/warmup.json", {**client, "completed_requests": 2})
    assets = {"path": str(model)}
    put(path, "performance/protocol.json", {"assets": assets, "sigmas": SPEC["sigmas"]})
    put(path, "performance/manifest.json",
        [{"seed": seed, "size": [1024, 1024], "mode": "RGBA"} for seed in range(42, 48)])
    put(path, "accuracy/accuracy.json", {
        "model": SPEC["model"], "case": "t2i", "metrics": {"ssim": ssim, "psnr_db": psnr},
        "accuracy_passed": passed})
    put(path, "accuracy/reference/reference.json", {
        "assets": assets, "device": "Ascend910B4" if offload else "Ascend910B1",
        "versions": {"diffusers": "0.42.0"}, "cpu_offload": offload,
        "generator_device": "cpu", "use_kv_cache": True,
        "sigmas": SPEC["sigmas"], "requests": [SPEC["case"]]})
    if patch is not None:
        put(path, "receipt.json", {
            "checkout": "/engine", "status": status, "tree": "1" * 40,
            "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
            "files": {name: digest(path / name) for name in SPEC["reference_files"]
                      if name != "receipt.json"}})


@pytest.fixture
def protocol(tmp_path):
    model = tmp_path / "model"
    put(model, "model_index.json", {})
    fixture_ci(tmp_path / "clean", model)
    args = ["--reference", str(tmp_path / "clean"), "--model", str(model),
            "--repo", str(tmp_path)]
    module = runpy.run_path(str(TASK / "optimization.py"))
    return module, args


def test_910b4_freezes_offload_across_baseline_and_candidates(tmp_path, protocol):
    mod, args = protocol
    with pytest.raises(ValueError, match="910B4"):
        mod["validate_arguments"]([*args, "--cpu-offload"])
    args[1] = str(tmp_path / "b4")
    fixture_ci(tmp_path / "b4", tmp_path / "model", offload=True)
    settings = mod["validate_arguments"]([*args, "--cpu-offload"])
    assert "--cpu-offload" in mod["arguments"](tmp_path / "candidate.py", tmp_path, settings)
    with pytest.raises(ValueError):
        mod["validate_arguments"](args)
    fixture_ci(tmp_path / "changed", tmp_path / "model", offload=True, patch="x")
    result = mod["inspect_ci"](tmp_path / "changed", patch=b"x", cpu_offload=True)
    assert result["device"] == "Ascend910B4"


def test_inferrsi_compare_freezes_qwen_protocol_and_budget(tmp_path, protocol, capsys):
    _, args = protocol
    command = ["benchmarks", "compare", "--focus", "inferrsi", "--task", NAME,
               "--evaluation-args", NAME + "=" + " ".join("'" + x + "'" for x in args)]
    assert main(command) == 0
    config = json.loads(capsys.readouterr().out)["resolved_config"]
    assert config["rounds"] == 2 and config["repeats"] == 1
    with pytest.raises(SystemExit):
        main([*command, "--rounds", "9"])
    assert "at most 8" in capsys.readouterr().err
    root = tmp_path / "comparison"
    assert main([*command, "--environment-id", "fixture", "--output", str(root),
                 "--rounds", "8"]) == 0
    plan = json.loads((root / "experiment.json").read_bytes())
    assert plan["config"]["rounds"] == 8
    assert [t["condition"] for t in plan["trials"]] == ["inferrsi", "plain"]
    assert plan["task_settings"][NAME]["settings"]["reference_files"] == {
        name: digest(tmp_path / "clean" / name) for name in SPEC["reference_files"]}
    assert plan["task_settings"][NAME]["files"]["candidate_errors.py"] == digest(
        TASK.parents[1] / "candidate_errors.py"
    )
    for trial in plan["trials"]:
        task = root / trial["workspace"] / "runtime/inferrsi/benchmark/tasks" / NAME
        assert digest(task / "optimization.py") == digest(TASK / "optimization.py")


def test_managed_task_and_round_ceiling(tmp_path, protocol, capsys):
    _, args = protocol
    target = tmp_path / "managed"
    command = ["session", "start", "benchmark", NAME, "--session", str(target),
               "--evaluation-args", " ".join("'" + x + "'" for x in args),
               "--condition", "smoke", "--max-minutes", "10",
               "--evaluation-timeout-seconds", "60", "--rounds"]
    with pytest.raises(SystemExit) as error:
        main([*command, "9"])
    assert error.value.code == 2
    assert "at most 8" in capsys.readouterr().err
    with pytest.raises(ValueError, match="at most 8"):
        benchmark_compare._validate_config({
            "schema_version": 1, "rounds": 9, "repeats": 1, "tasks": [NAME],
            "max_minutes": 10, "evaluation_timeout_seconds": 120, "final_reserve_seconds": 180,
            "job_max_minutes": 12, "task_arguments": {NAME: ""}})
    assert not target.exists()
    assert main([*command, "4"]) == 0
    plan = json.loads((target / "plan.json").read_bytes())
    assert plan["task_source"] == "benchmark" and plan["round_limit"] == 4
    shared = TASK.parents[1] / "candidate_errors.py"
    assert plan["frozen_files"]["candidate_errors.py"] == digest(shared)
    assert digest(target / "frozen/candidate_errors.py") == digest(shared)
    assert plan["knowledge_allowed"] is True
    assert plan["selection"]["metric"] == "speedup"
    assert (target / "work/candidate.py").read_bytes() == (TASK / "baseline.py").read_bytes()


@pytest.mark.parametrize("latency,ssim,psnr,valid,hit", [
    (2.5, 0.99, 40, True, True), (2.51, 1, "inf", True, False),
    (2.0, 0.989, 45, False, False), (2.0, 1, 39.99, False, False),
])
def test_replay_candidate(tmp_path, protocol, latency, ssim, psnr, valid, hit):
    mod, args = protocol
    settings = mod["validate_arguments"](args)
    out = tmp_path / "measurement"
    shutil.copytree(tmp_path / "clean", out / "baseline")
    patch = ("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
             "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n@@ -1 +1 @@\n-x\n+y\n")
    fixture_ci(out / "ci", tmp_path / "model", latency=latency, ssim=ssim, psnr=psnr, patch=patch)
    (out / "engine.patch").write_bytes(patch.encode())
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(patch), encoding="utf-8")
    result = mod["evaluate"](out, candidate, settings)
    put(out, "result.json", result)
    assessment = run_task_protocol(
        TASK, digest(TASK / "optimization.py"), "assess",
        directory=tmp_path, settings=settings, execution={"status": "completed", "returncode": 0},
    )
    assert assessment["target_met"] is hit and assessment["quality_passed"] is valid
    assert assessment["score"] == (5 / latency if valid else None)
    assert assessment["eligible"] is valid
    put(out, "result.json", {**result, "speedup": 99})
    with pytest.raises(ValueError, match="mismatch"):
        mod["assess"](tmp_path, settings, {"returncode": 0, "status": "completed"})
    (out / "baseline/pytest.xml").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Baseline changed"):
        mod["evaluate"](out, candidate, settings)


def test_baseline_retest_and_swapped_measurement(tmp_path, protocol):
    mod, args = protocol
    settings = mod["validate_arguments"](args)
    out = tmp_path / "measurement"
    shutil.copytree(tmp_path / "clean", out / "baseline")
    fixture_ci(out / "ci", tmp_path / "model", latency=2, patch="")
    candidate = tmp_path / "candidate.py"
    candidate.write_text('""')
    (out / "engine.patch").write_bytes(b"")
    shutil.copytree(tmp_path / "clean", out / "ci", dirs_exist_ok=True)
    with pytest.raises(ValueError, match="reused"):
        mod["evaluate"](out, candidate, settings)
    fresh = tmp_path / "fresh"
    fixture_ci(fresh, tmp_path / "model", latency=2, patch="")
    shutil.copytree(fresh, out / "ci", dirs_exist_ok=True)
    result = mod["evaluate"](out, candidate, settings)
    assert result["speedup"] == 1 and result["raw_speedup"] == 2.5
    assert not result["target_met"]
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate.write_text(repr(patch))
    (out / "engine.patch").write_bytes(patch.encode())
    with pytest.raises(ValueError, match="measured checkout"):
        mod["evaluate"](out, candidate, settings)


def test_skipped_and_incomplete_evidence(tmp_path, protocol):
    mod, args = protocol
    fixture_ci(tmp_path / "skip", tmp_path / "model", skip=True)
    with pytest.raises(ValueError, match="Skipped"):
        mod["inspect_ci"](tmp_path / "skip")
    put(tmp_path / "clean", "performance/warmup.json", {
        "completed_requests": 1, "failed_requests": 1})
    with pytest.raises(ValueError, match="measured checkout"):
        mod["validate_arguments"](args)


@pytest.mark.parametrize("source", ['"""', "print('should not execute')", "123", "'not a patch'"])
def test_malformed_patch_is_a_candidate_failure(tmp_path, protocol, source):
    mod, args = protocol
    settings = mod["validate_arguments"](args)
    candidate = tmp_path / "candidate.py"
    candidate.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="Expected a Git patch"):
        mod["read_patch"](candidate)
    output = tmp_path / "measurement"
    execution = {"status": "failed", "returncode": 2}
    assert mod["assess"](tmp_path, settings, execution)["status"] == "infrastructure_failure"
    proc = subprocess.run([sys.executable, str(TASK / "benchmark.py"), *args,
                           "--output-dir", output, "--candidate", candidate],
                          capture_output=True, text=True)
    assert proc.returncode == 2 and "Expected a Git patch" in proc.stderr
    assert "should not execute" not in proc.stdout
    assert not (output / "ci").exists()
    assessment = run_task_protocol(
        TASK, digest(TASK / "optimization.py"), "assess",
        directory=tmp_path, settings=settings, execution=execution,
    )
    assert assessment["status"] == "candidate_failure" and assessment["score"] is None
    assert assessment["reason"] == "invalid_patch_encoding" and not assessment["eligible"]
    assert assessment["candidate_sha256"] == digest(candidate)
    with pytest.raises(ValueError, match="mismatch"):
        mod["assess"](tmp_path, settings, {"status": "failed", "returncode": 1})
    candidate.write_text('""', encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        mod["assess"](tmp_path, settings, execution)
    put(output, "result.json", mod["rejection"](candidate, "invalid_patch_encoding"))
    with pytest.raises(ValueError, match="Valid patch encoding"):
        mod["assess"](tmp_path, settings, execution)


@pytest.mark.parametrize("fault", [
    "NameError", "KeyError", "RuntimeError", "ModuleNotFoundError", "ImportError",
    "OutOfMemoryError", "unrelated_runtime", "unmodified", "other", "external_key_error",
])
def test_broken_engine_requires_matching_startup_evidence(tmp_path, protocol, monkeypatch, fault):
    _, args = protocol
    frozen = tmp_path / "frozen"
    plan = prepare_task_protocol(TASK, frozen, args, shared_resources=protocol_resources(NAME))
    mod = runpy.run_path(str(frozen / "optimization.py"))
    settings = plan["evaluation_settings"]
    monkeypatch.syspath_prepend(str(TASK))
    bench = runpy.run_path(str(TASK / "benchmark.py"))
    output = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    error = "OutOfMemoryError" if fault == "OutOfMemoryError" else "NameError"
    lookup = ('cached_key = branch_cache["key"]', "KeyError: 'private'")
    code, message = {
        "KeyError": lookup,
        "external_key_error": lookup,
        "RuntimeError": ("out = x * cos",
                         "RuntimeError: Expected all tensors to be on the same device. private"),
        "unrelated_runtime": ("out = x * cos", "RuntimeError: device unavailable"),
        "ModuleNotFoundError": ("from vllm.attention import AttentionMetadata",
                                "ModuleNotFoundError: No module named 'vllm.attention'"),
        "ImportError": ("from vllm import Missing",
                        "ImportError: cannot import name 'Missing' from 'vllm' (private)"),
    }.get(fault, ("cached = getattr(self, _cache, None)", f"{error}: private"))
    patch = ("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
             "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n@@ -1,2 +1,2 @@\n"
             f" unchanged()\n-x\n+{code}\n")
    candidate.write_text(repr(patch), encoding="utf-8")
    log = output / ("ci/accuracy/native/server.log" if fault == "KeyError"
                    else "ci/performance/server.log")

    def measure(*args, **kwargs):
        log.parent.mkdir(parents=True)
        row = 1 if fault == "unmodified" else 2
        external = fault in ("other", "external_key_error")
        inner = 'File "/lib/external.py", line 7\n' if external else ""
        prefix = "(DiffusionWorker pid=1) ERROR [diffusion_worker.py:1890] "
        log.write_text(f'{prefix}  File "/engine/vllm_omni/a.py", line {row}, in forward\n'
                       f"{prefix}    {code}\n{prefix}    ^^^^^\n{inner}{prefix}{message}\n")
        return subprocess.CompletedProcess([], 1)

    monkeypatch.setitem(bench["run"].__globals__, "measure", measure)
    parsed = mod["parser"]().parse_args(args)
    parsed.output_dir, parsed.candidate = output, candidate
    if fault not in ("NameError", "KeyError", "RuntimeError", "ModuleNotFoundError", "ImportError"):
        with pytest.raises(RuntimeError, match="before producing a receipt"):
            bench["run"](parsed)
        assert not (output / "result.json").exists()
        return
    with pytest.raises(SystemExit) as exc:
        bench["run"](parsed)
    assert exc.value.code == 3
    execution = {"status": "failed", "returncode": 3}
    assessment = run_task_protocol(frozen, plan["frozen_files"]["optimization.py"], "assess",
                                   directory=tmp_path, settings=settings, execution=execution)
    assert assessment["status"] == "candidate_failure" and not assessment["eligible"]
    assert assessment["score"] is None and assessment["verdict"] == "FAIL"
    assert assessment["diagnostic"] == f"{fault} at vllm_omni/a.py:2"
    assert "private" not in json.dumps(assessment)
    # Matching hashes cannot turn an unrelated log into candidate evidence.
    log.write_text("different failure")
    record = json.loads((output / "result.json").read_bytes())
    record["log_sha256"] = digest(log)
    (output / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](tmp_path, settings, execution)


@pytest.mark.parametrize("case", [
    "both", "one", "different", "untouched", "external", "operator", "index",
    "different_error", "different_leaf", "external_library", "out_of_memory", "timeout",
])
def test_unchanged_consumer_needs_same_failure_in_two_launches(
    tmp_path, protocol, monkeypatch, case,
):
    _, args = protocol
    frozen = tmp_path / "frozen"
    plan = prepare_task_protocol(TASK, frozen, args, shared_resources=protocol_resources(NAME))
    mod = runpy.run_path(str(frozen / "optimization.py"))
    settings = plan["evaluation_settings"]
    monkeypatch.syspath_prepend(str(TASK))
    bench = runpy.run_path(str(TASK / "benchmark.py"))
    output = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    patch = ("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
             "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n@@ -1,2 +1,2 @@\n"
             "-x = source()\n+x = packed()\n out = x * cos\n")
    candidate.write_text(repr(patch), encoding="utf-8")
    logs = [output / "ci/performance/server.log", output / "ci/accuracy/native/server.log"]

    def measure(*args, **kwargs):
        source = {"untouched": "vllm_omni/b.py", "external": "lib/b.py"}.get(
            case, "vllm_omni/a.py")
        for index, log in enumerate(logs):
            if index and case == "one":
                break
            line = 3 if index and case == "different" else 2
            log.parent.mkdir(parents=True)
            stack = f'File "/engine/{source}", line {line}, in forward\n'
            message = "RuntimeError: Expected all tensors to be on the same device. private"
            if case == "index":
                message = "IndexError: private"
            elif case in ("operator", "different_error", "different_leaf", "external_library",
                          "out_of_memory", "timeout"):
                leaf = 40 if index and case == "different_leaf" else 39
                library = "unrelated" if case == "external_library" else "torch/nn"
                stack += ('    return self.img_norm1(x)\n'
                          'File "/lib/torch/nn/modules/module.py", line 9, in _call_impl\n'
                          f'File "/lib/{library}/functional.py", line {leaf}, in layer_norm\n'
                          '    return torch.layer_norm(x)\n')
                width = 32 if index and case == "different_error" else 64
                message = (f"RuntimeError: Given normalized_shape=[4096], expected input "
                           f"with shape [*, 4096], but got input of size[1, 1024, {width}]")
                if case == "out_of_memory":
                    message = "RuntimeError: NPU out of memory for tensor of size 8192"
                if case == "timeout":
                    message = "TimeoutError: private"
            prefix = f"(DiffusionWorker pid={index + 1}) ERROR "
            log.write_text("".join(prefix + text + "\n" for text in (stack + message).splitlines()))
        return subprocess.CompletedProcess([], 1)

    monkeypatch.setitem(bench["run"].__globals__, "measure", measure)
    parsed = mod["parser"]().parse_args(args)
    parsed.output_dir, parsed.candidate = output, candidate
    if case not in ("both", "operator", "index"):
        with pytest.raises(RuntimeError, match="before producing a receipt"):
            bench["run"](parsed)
        return
    with pytest.raises(SystemExit) as exc:
        bench["run"](parsed)
    assert exc.value.code == 3
    execution = {"status": "failed", "returncode": 3}
    assessment = run_task_protocol(frozen, plan["frozen_files"]["optimization.py"], "assess",
                                   directory=tmp_path, settings=settings, execution=execution)
    assert assessment["status"] == "candidate_failure" and assessment["score"] is None
    kind = "IndexError" if case == "index" else "RuntimeError"
    assert assessment["diagnostic"] == f"{kind} at vllm_omni/a.py:2"
    assert "private" not in json.dumps(assessment)
    for log in logs:
        assert assessment["evidence_files"][log.relative_to(tmp_path).as_posix()] == digest(log)
    logs[0].write_text("tampered")
    record = json.loads((output / "result.json").read_bytes())
    record["corroborating_log_sha256"] = digest(logs[0])
    (output / "result.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Invalid candidate failure evidence"):
        mod["assess"](tmp_path, settings, execution)


def test_model_integrity(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TASK))
    bench = runpy.run_path(str(TASK / "benchmark.py"))
    (tmp_path / "test").write_bytes(b"weights")
    monkeypatch.setitem(bench["SPEC"], "model_sha256", {"test": digest(tmp_path / "test")})
    bench["verify_model"](tmp_path)
    (tmp_path / "test").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        bench["verify_model"](tmp_path)


def test_container_deadline_requires_run_id(tmp_path, monkeypatch):
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    monkeypatch.setenv("QWEN_DEADLINE", "1")
    monkeypatch.delenv("QWEN_RUN_ID", raising=False)
    script = TASK.parents[4] / "tools/experiments/qwen_http_container.sh"
    proc = subprocess.run([bash, str(script), "run"], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 2 and "32 lowercase hex digits in QWEN_RUN_ID" in proc.stderr
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("mode,copy_rc", [
    ("baseline", 0), ("candidate", 0), ("shell", 0), ("shell", 1)])
def test_disposable_container(tmp_path, mode, copy_rc):
    """Stub host hardware and Docker, leaving scheduling, export and cleanup in the runner."""
    bash = shutil.which("bash")
    if not bash:
        pytest.skip("Bash unavailable")
    script = (TASK.parents[4] / "tools/experiments/qwen_http_container.sh").read_text("utf-8")
    script = "\n".join(s for s in script.splitlines() if not s.startswith("[[ -S /run/canhazgpu/"))
    for name in ("weights/model_index.json", "runtime/inferrsi/__main__.py", "base/pytest.xml",
                 "base/receipt.json", "candidate.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test", encoding="utf-8")
    (tmp_path / "engine").mkdir()
    # Bash functions keep this test independent of the Docker client and any daemon.
    prelude = r"""
QWEN_IMAGE=test QWEN_PRIVILEGED=1 QWEN_REPO=engine QWEN_MODEL=weights QWEN_RUNTIME=runtime
git() { echo "$rev"; }
timeout() { shift; "$@"; }
docker() {
    printf '%s\n' "$*" >> calls
    case "$1" in
        create) printf '%064d\n' 1 > "$3"; cat "$3" ;;
        cp) return "$COPY_RC" ;;
    esac
}
"""
    args = {"baseline": [], "candidate": ["candidate.py", "base"], "shell": ["--shell", "base"]}
    result = subprocess.run([bash, "-c", prelude + f"COPY_RC={copy_rc}\n" + script,
                             "runner", "run", *args[mode]], cwd=tmp_path)
    calls = (tmp_path / "calls").read_text("utf-8")
    assert result.returncode == copy_rc
    assert "--privileged=true" in calls and "--network=none" in calls
    assert ("dst=/input/baseline,readonly" in calls) == (mode != "baseline")
    assert ("dst=/input/candidate.py,readonly" in calls) == (mode == "candidate")
    assert ("QWEN_EVAL_PREFIX=npu run" in calls) == (mode == "shell")
    cid = (tmp_path / "run/container-id").read_text("utf-8").strip()
    assert f"cp {cid}:/work/result" in calls
    if copy_rc:
        assert (tmp_path / "run/copy-pending").exists() and "rm -f" not in calls
    else:
        assert calls.index(f"cp {cid}:") < calls.index(f"rm -f {cid}")
