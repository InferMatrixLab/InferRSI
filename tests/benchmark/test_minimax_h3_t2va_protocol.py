"""Device-free contract tests for the MiniMax-H3 T2VA benchmark package."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.harness.executor import run_task_protocol
from inferrsi.benchmark.registry import task_resources
from tests.benchmark.engineering_task_support import load_task_module

NAME = "minimax-h3-t2va"
TASK = Path(str(task_resources(NAME)))
SPEC = json.loads((TASK / "task.json").read_bytes())
PROTOCOL = load_task_module(NAME, "optimization")
TASK_DIGEST = hashlib.sha256((TASK / "optimization.py").read_bytes()).hexdigest()
SCENARIOS = [item["id"] for item in SPEC["scenarios"]]


def benchmark_module():
    spec = importlib.util.spec_from_file_location("minimax_h3_t2va_benchmark",
                                                  TASK / "benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return path


def git_repo(path):
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=path, check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.email", "t@example.com"],
                   check=True)
    subprocess.run(["git", "-C", str(path), "config", "user.name", "t"], check=True)
    (path / "vllm_omni").mkdir()
    (path / "vllm_omni" / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    (path / "README.md").write_text("engine\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-q", "-m", "base"], check=True)
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                     text=True).strip()
    return path, commit


def repo_patch(repo, edits):
    for rel, content in edits.items():
        target = repo / rel
        if content is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    diff = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--cached", "--no-renames"], text=True)
    subprocess.run(["git", "-C", str(repo), "reset", "-q", "--hard"], check=True)
    subprocess.run(["git", "-C", str(repo), "clean", "-qfd"], check=True)
    return diff


def make_reference(root, commit, *, e2e=None, **overrides):
    reference = root / "reference"
    videos = {}
    for name in SCENARIOS:
        rel = f"reference/{name}_run1.mp4"
        (reference / rel).parent.mkdir(parents=True, exist_ok=True)
        (reference / rel).write_bytes(b"fake-reference-" + name.encode())
        videos[name] = rel
    document = {
        "schema_version": 1,
        "e2e": e2e or {"8step": 100.0, "50step": 200.0},
        "measured_at": "2026-12-21T00:00:00+00:00",
        "host": "test-host",
        "workload_sha256": PROTOCOL.workload_sha256(),
        "model_revision": "model-tree:test",
        "devices": ["npu:0"],
        "build": {"commit": commit, "describe": commit[:12]},
        "serve_args": dict(SPEC["serve_defaults"]),
        "reference_videos": videos,
    }
    document.update(overrides)
    write_json(reference / "reference.json", document)
    return reference


def run_record(e2e, valid=True):
    return {"e2e_s": e2e, "rc": 0, "http_code": 200, "stderr": "",
            "mp4": {"exists": True, "size_bytes": 10, "valid_decode": valid,
                    "streams": [], "error": None}}


def quality_entry(psnr=45.0, ssim=0.995, determinism="inf"):
    thresholds = SPEC["quality"]["tiers"]["strict"]
    reasons = []
    if thresholds["require_deterministic"] and determinism != "inf":
        reasons.append("nondeterministic")
    if psnr < thresholds["psnr_db"]:
        reasons.append("psnr_below_threshold")
    if ssim < thresholds["ssim"]:
        reasons.append("ssim_below_threshold")
    return {"determinism_psnr_db": determinism, "psnr_db": psnr, "ssim": ssim,
            "passed": not reasons, "reasons": reasons}


def build_measurement(directory, candidate_text, patch, medians, *, quality=None,
                      raw_runs=None):
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / "candidate.py"
    candidate.write_text(candidate_text, encoding="utf-8")
    measurement = directory / "measurement"
    snapshot = measurement / "snapshot"
    snapshot.mkdir(parents=True)
    shutil.copyfile(candidate, snapshot / "candidate.py")
    for name in PROTOCOL.TASK_FILES:
        shutil.copyfile(TASK / name, snapshot / name)
    identity = {path.name: sha(path) for path in sorted(snapshot.iterdir())}
    write_json(measurement / "identity.json", identity)
    (measurement / "engine.patch").write_bytes(patch)
    raw = measurement / "raw"
    raw.mkdir()
    for name in SCENARIOS:
        runs = raw_runs.get(name) if raw_runs else None
        if runs is None:
            runs = [run_record(value) for value in medians[name]]
        document = {"scenario": name, "warmups": [run_record(30.0)], "runs": runs,
                    "failure": "candidate_failure" if not all(
                        run.get("mp4", {}).get("valid_decode") for run in runs) else None}
        if document["failure"] is None:
            del document["failure"]
        write_json(raw / f"{name}_measure.json", document)
    scenarios = {}
    for name in SCENARIOS:
        entry = dict((quality or {}).get(name) or quality_entry())
        if entry.get("failure") == "candidate_failure":
            entry.update({"determinism_psnr_db": None, "psnr_db": None, "ssim": None,
                          "passed": False, "reasons": ["invalid_output"]})
            write_json(raw / f"{name}_quality1.json",
                       {"scenario": name, "runs": [run_record(1.0, valid=False)]})
        else:
            for index in (1, 2):
                write_json(raw / f"{name}_quality{index}.json",
                           {"scenario": name, "runs": [run_record(1.0)]})
        scenarios[name] = {"reference_video": f"reference/{name}_run1.mp4", **entry}
    write_json(measurement / "quality.json", {
        "dataset": SPEC["quality"]["dataset"], "tier": "strict",
        "thresholds": SPEC["quality"]["tiers"]["strict"], "scenarios": scenarios,
        "passed": all(entry["passed"] for entry in scenarios.values())})
    return candidate


def settings_for(tmp_path, reference, repo, model, *extra):
    return run_task_protocol(
        TASK, TASK_DIGEST, "validate_arguments",
        arguments=["--repo", str(repo), "--model", str(model), "--reference", str(reference),
                   *extra])


@pytest.fixture
def engine(tmp_path):
    repo, commit = git_repo(tmp_path / "repo")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    reference = make_reference(tmp_path, commit)
    return repo, commit, model, reference


def test_validate_arguments_freezes_the_reference_and_arguments(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    assert settings["reference"] == str(reference.resolve())
    assert settings["reference_files"]["reference.json"] == sha(reference / "reference.json")
    for name in SCENARIOS:
        rel = f"reference/{name}_run1.mp4"
        assert settings["reference_files"][rel] == sha(reference / rel)
    output = tmp_path / "attempt" / "measurement"
    argv = run_task_protocol(
        TASK, TASK_DIGEST, "arguments", candidate=tmp_path / "candidate.py",
        output=output, settings=settings)
    assert argv[:2] == ["--candidate", str(tmp_path / "candidate.py")]
    assert "--output-dir" in argv and "--reference" in argv and "--tier" in argv


@pytest.mark.parametrize("damage", ["workload", "video", "commit", "e2e"])
def test_validate_arguments_rejects_a_broken_reference(engine, damage):
    repo, commit, model, reference = engine
    if damage == "workload":
        document = json.loads((reference / "reference.json").read_bytes())
        document["workload_sha256"] = "0" * 64
        write_json(reference / "reference.json", document)
    elif damage == "video":
        (reference / "reference/8step_run1.mp4").unlink()
    elif damage == "commit":
        document = json.loads((reference / "reference.json").read_bytes())
        document["build"]["commit"] = "1" * 40
        write_json(reference / "reference.json", document)
    else:
        document = json.loads((reference / "reference.json").read_bytes())
        document["e2e"]["50step"] = 0
        write_json(reference / "reference.json", document)
    with pytest.raises(Exception):
        settings_for(tmp_path, reference, repo, model)


def test_complete_candidate_is_recomputed_and_assessed(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        tmp_path / "attempt", repr(patch),
        patch.encode(), {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "completed" and result["verdict"] == "PASS"
    assert result["gate_ratio"] == pytest.approx(0.9)
    assert result["score"] == pytest.approx(1 / 0.9)
    assert result["speedup"] == pytest.approx(1 / 0.9)
    assert result["quality_passed"] is True and result["eligible"] is True
    write_json(tmp_path / "attempt/measurement/result.json", result)
    assessed = run_task_protocol(
        TASK, TASK_DIGEST, "assess", directory=tmp_path / "attempt", settings=settings,
        execution={"status": "completed", "returncode": 0})
    assert assessed["status"] == "completed"
    assert assessed["score"] == pytest.approx(1 / 0.9)
    assert "measurement/result.json" in assessed["evidence_files"]
    assert "measurement/raw/8step_measure.json" in assessed["evidence_files"]


def test_empty_baseline_patch_is_completed_but_not_eligible(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    candidate = build_measurement(
        tmp_path / "attempt", '""', b"",
        {"8step": [95.0, 95.0, 95.0], "50step": [190.0, 190.0, 190.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "completed" and result["score"] == pytest.approx(1 / 0.95)
    assert result["eligible"] is False


def test_cap_exceeded_and_quality_rejected_are_candidate_failures(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        tmp_path / "cap", repr(patch), patch.encode(),
        {"8step": [101.0, 101.0, 101.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "cap" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "cap_exceeded_8step"
    assert result["violations"] == ["8step"]
    assert result["gate_ratio"] == pytest.approx(1.01)
    assert result["score"] is None and result["quality_passed"] is None
    write_json(tmp_path / "cap/measurement/result.json", result)
    assessed = run_task_protocol(
        TASK, TASK_DIGEST, "assess", directory=tmp_path / "cap", settings=settings,
        execution={"status": "failed", "returncode": 2})
    assert assessed["status"] == "candidate_failure"
    assert assessed["reason"] == "cap_exceeded_8step"

    quality = {name: quality_entry() for name in SCENARIOS}
    quality["50step"] = quality_entry(psnr=35.0)
    candidate = build_measurement(
        tmp_path / "quality", repr(patch), patch.encode(),
        {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]}, quality=quality)
    result = PROTOCOL.evaluate(tmp_path / "quality" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "quality_rejected_50step"
    assert result["quality_passed"] is False and result["score"] is None


def test_invalid_output_is_a_candidate_failure(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    runs = {"8step": [run_record(90.0), run_record(90.0), run_record(90.0, valid=False)]}
    candidate = build_measurement(
        tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3}, raw_runs=runs)
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "invalid_output_8step"


def test_tampered_evidence_cannot_be_assessed(engine, tmp_path):
    repo, _, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    write_json(tmp_path / "attempt/measurement/result.json", result)
    # Changing the candidate invalidates the snapshot binding.
    (tmp_path / "attempt" / "candidate.py").write_text(repr(patch + "#x") + "\n")
    with pytest.raises(Exception):
        run_task_protocol(
            TASK, TASK_DIGEST, "assess", directory=tmp_path / "attempt", settings=settings,
            execution={"status": "completed", "returncode": 0})


def test_static_patch_failures_are_classified_and_reproduced(engine, tmp_path):
    repo, commit, model, reference = engine
    settings = settings_for(tmp_path, reference, repo, model)

    def attempt(name, text, edits, expected, execution):
        candidate = tmp_path / name / "candidate.py"
        candidate.parent.mkdir()
        candidate.write_text(text, encoding="utf-8")
        if edits is not None:
            diff = repo_patch(repo, edits)
            candidate.write_text(repr(diff), encoding="utf-8")
        result = PROTOCOL.static_patch_result(candidate, expected)
        write_json(tmp_path / name / "measurement/result.json", result)
        assessed = run_task_protocol(
            TASK, TASK_DIGEST, "assess", directory=tmp_path / name, settings=settings,
            execution=execution)
        assert assessed["status"] == "candidate_failure" and assessed["reason"] == expected

    # Invalid string literal.
    candidate = tmp_path / "invalid" / "candidate.py"
    candidate.parent.mkdir()
    candidate.write_text("not a literal", encoding="utf-8")
    write_json(tmp_path / "invalid/measurement/result.json",
               PROTOCOL.invalid_patch_result(candidate))
    assessed = run_task_protocol(
        TASK, TASK_DIGEST, "assess", directory=tmp_path / "invalid", settings=settings,
        execution={"status": "failed", "returncode": 2})
    assert assessed["reason"] == "invalid_patch_encoding"

    attempt("scope", "", {"README.md": "changed\n"}, "patch_scope_violation",
            {"status": "failed", "returncode": 2})
    attempt("syntax", "", {"vllm_omni/a.py": "def broken(:\n"}, "patch_syntax_error",
            {"status": "failed", "returncode": 2})
    attempt("override", "", {".h3-serve.json": '{"not-allowed": "1"}\n'},
            "invalid_serve_override", {"status": "failed", "returncode": 2})
    attempt("apply", repr("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
                          "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n"
                          "@@ -1 +1 @@\n-OLD\n+NEW\n"), None, "patch_apply_failed",
            {"status": "failed", "returncode": 2})

    # A recorded static failure with the wrong process status is rejected.
    with pytest.raises(Exception):
        run_task_protocol(
            TASK, TASK_DIGEST, "assess", directory=tmp_path / "scope", settings=settings,
            execution={"status": "completed", "returncode": 0})


def test_static_checkout_allows_scoped_patch_and_serve_override(engine, tmp_path):
    repo, commit, model, reference = engine
    patch = repo_patch(repo, {
        "vllm_omni/a.py": "VALUE = 2\n",
        ".h3-serve.json": '{"num-gpus": "2", "enforce-eager": true}\n',
    })
    engine_dir = tmp_path / "clone"
    PROTOCOL.checkout_engine(repo, commit, patch.encode(), engine_dir)
    assert (engine_dir / "vllm_omni/a.py").read_text() == "VALUE = 2\n"
    assert PROTOCOL.serve_overrides(engine_dir) == {"num-gpus": "2", "enforce-eager": True}

    bench = benchmark_module()
    argv, effective = bench.serve_argv(sys.executable, engine_dir, model, 19700)
    assert effective["num-gpus"] == "2"
    assert "--enforce-eager" in argv
    assert argv[argv.index("--usp") + 1] == "4"


def test_reference_mode_and_candidate_run_with_stubs(engine, tmp_path, monkeypatch):
    repo, commit, model, _ = engine
    bench = benchmark_module()
    times = {}

    def fake_request(port, out_path, spec, timeout=3600):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp4")
        queue = times[spec["id"]]
        return {"e2e_s": queue.pop(0), "rc": 0, "http_code": 200, "stderr": "",
                "mp4": {"exists": True, "size_bytes": 8, "valid_decode": True,
                        "streams": [], "error": None}}

    monkeypatch.setattr(bench, "start_server", lambda *a, **k: (object(), {"num-gpus": "4"}))
    monkeypatch.setattr(bench, "stop_server", lambda proc: None)
    monkeypatch.setattr(bench, "run_request", fake_request)
    monkeypatch.setattr(bench, "device_uuids", lambda: ["npu:0"])
    monkeypatch.setattr(bench, "host_name", lambda: "test-host")
    monkeypatch.setattr(bench, "ffmpeg_metric",
                        lambda reference, candidate, name, pattern: (
                            float("inf") if name == "psnr" and "quality2" in str(candidate)
                            else (0.995 if name == "ssim" else 45.0)))
    reference_dir = tmp_path / "frozen-reference"
    times.update({"8step": [100.0, 100.0, 100.0, 100.0],
                  "50step": [200.0, 200.0, 200.0, 200.0]})
    sys.argv = ["benchmark.py", "--repo", str(repo), "--model", str(model),
                "--output-dir", str(reference_dir), "--python", sys.executable]
    assert bench.main() == 0
    document = json.loads((reference_dir / "reference.json").read_bytes())
    assert document["e2e"] == {"8step": 100.0, "50step": 200.0}
    assert document["build"]["commit"] == commit
    assert document["devices"] == ["npu:0"]
    assert set(document["reference_videos"]) == set(SCENARIOS)

    patch = repo_patch(repo, {"vllm_omni/a.py": "VALUE = 2\n"})
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(patch), encoding="utf-8")
    output = tmp_path / "measurement"
    times.update({"8step": [10.0, 90.0, 90.0, 90.0, 90.0, 90.0],
                  "50step": [10.0, 180.0, 180.0, 180.0, 180.0, 180.0]})
    sys.argv = ["benchmark.py", "--candidate", str(candidate), "--output-dir", str(output),
                "--repo", str(repo), "--model", str(model), "--reference", str(reference_dir),
                "--python", sys.executable]
    assert bench.main() == 0
    result = json.loads((output / "result.json").read_bytes())
    assert result["status"] == "completed" and result["verdict"] == "PASS"
    assert result["gate_ratio"] == pytest.approx(0.9)
    assert result["score"] == pytest.approx(1 / 0.9)

    settings = settings_for(tmp_path, reference_dir, repo, model)
    assessed = run_task_protocol(
        TASK, TASK_DIGEST, "assess", directory=tmp_path, settings=settings,
        execution={"status": "completed", "returncode": 0})
    assert assessed["status"] == "completed"
    assert assessed["score"] == pytest.approx(1 / 0.9)


def test_model_revision_binds_weight_bytes(tmp_path, monkeypatch):
    bench = benchmark_module()
    model = tmp_path / "model"
    model.mkdir()
    weight = model / "model-00001.safetensors"
    weight.write_bytes(b"a" * 4096)
    before = bench.model_revision(model)
    assert before.startswith("model-tree:")
    weight.write_bytes(b"b" * 4096)
    assert bench.model_revision(model) != before

    monkeypatch.setattr(bench, "device_uuids", lambda: ["GPU-0"])
    recorded = {"host": "h3-host", "devices": ["GPU-0"],
                "workload_sha256": PROTOCOL.workload_sha256(),
                "model_revision": bench.model_revision(model)}
    monkeypatch.setattr(bench, "reference_identity", lambda root: dict(recorded))
    bench.verify_reference(recorded, model)
    monkeypatch.setattr(bench, "reference_identity",
                        lambda root: {**recorded, "devices": ["GPU-1"]})
    with pytest.raises(SystemExit):
        bench.verify_reference(recorded, model)


def test_device_identity_accepts_cuda_or_ascend_lease(monkeypatch):
    bench = benchmark_module()
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1,0")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert bench.device_uuids() == ["npu:0", "npu:1"]


def test_import_and_help_need_no_device_libraries():
    script = """
import importlib.util, runpy, sys
from pathlib import Path
task = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("task_optimization", task / "optimization.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
blocked = {"torch", "torch_npu", "vllm", "vllm_omni", "diffusers", "transformers"}
assert not blocked & sys.modules.keys(), blocked & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", script, str(TASK)], check=True, timeout=30)
    result = subprocess.run(
        [sys.executable, "-m", "inferrsi", "benchmarks", "run", NAME, "--help"],
        capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--candidate" in result.stdout and "--reference" in result.stdout


def test_managed_session_start_freezes_task_and_baseline(engine, tmp_path, capsys):
    from inferrsi.apps.cli import main

    repo, _, model, reference = engine
    target = tmp_path / "managed"
    evaluation_args = f"--repo {repo} --model {model} --reference {reference}"
    command = ["session", "start", "benchmark", NAME, "--session", str(target),
               "--evaluation-args", evaluation_args, "--condition", "smoke",
               "--max-minutes", "10", "--evaluation-timeout-seconds", "60", "--rounds"]
    with pytest.raises(SystemExit) as error:
        main([*command, str(SPEC["max_rounds"] + 1)])
    assert error.value.code == 2
    assert f"at most {SPEC['max_rounds']}" in capsys.readouterr().err
    assert not target.exists()
    assert main([*command, "3"]) == 0
    plan = json.loads((target / "plan.json").read_bytes())
    assert plan["task_source"] == "benchmark" and plan["round_limit"] == 3
    assert plan["evaluation_settings"]["reference"] == str(reference.resolve())
    assert (target / "work/candidate.py").read_bytes() == (TASK / "baseline.py").read_bytes()
    assert (target / "frozen/optimization.py").is_file()
