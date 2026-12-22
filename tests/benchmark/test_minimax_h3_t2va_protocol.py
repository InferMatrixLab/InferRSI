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

from inferrsi.benchmark.registry import task_resources
from inferrsi.harness.executor import run_task_protocol
from tests.benchmark.engineering_task_support import load_task_module

NAME = "minimax-h3-t2va"
TASK = Path(str(task_resources(NAME)))
SPEC = json.loads((TASK / "task.json").read_bytes())
PROTOCOL = load_task_module(NAME, "optimization")
TASK_DIGEST = hashlib.sha256((TASK / "optimization.py").read_bytes()).hexdigest()
SCENARIOS = [item["id"] for item in SPEC["scenarios"]]
AUDIO = {name: hashlib.sha256(("pcm-" + name).encode()).hexdigest() for name in SCENARIOS}
NPU_DEVICES = ["npu:0", "npu:1", "npu:2", "npu:3"]
GPU_DEVICES = [f"GPU-abcdef{index:02d}-0000-0000-0000-000000000000" for index in range(4)]
FIXED_REVISION = "ddb644a2d157af48fbddad33ca4e112cd8918763"
FIXED_MODEL_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"


def load_benchmark(task):
    """Load benchmark.py against its own directory, isolated from other optimization modules."""
    path = task / "benchmark.py"
    saved_path = list(sys.path)
    saved = sys.modules.pop("optimization", None)
    try:
        sys.path.insert(0, str(task))
        spec = importlib.util.spec_from_file_location("minimax_h3_t2va_benchmark_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        sys.modules.pop("optimization", None)
        if saved is not None:
            sys.modules["optimization"] = saved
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
    (path / "vllm_omni").mkdir()
    (path / "vllm_omni" / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    (path / "README.md").write_text("engine\n", encoding="utf-8")
    subprocess.run(["git", "add", "--", "vllm_omni/a.py", "README.md"], cwd=path, check=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "fixture", "GIT_COMMITTER_NAME": "fixture",
           "GIT_AUTHOR_EMAIL": "fixture@example.com", "GIT_COMMITTER_EMAIL": "fixture@example.com"}
    subprocess.run(["git", "commit", "-q", "-m", "base"], env=env, cwd=path, check=True)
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


def task_copy(root, commit):
    """A frozen copy of the task pinned to a synthetic repository commit."""
    target = root / "task"
    target.mkdir(parents=True)
    for name in PROTOCOL.TASK_FILES:
        shutil.copyfile(TASK / name, target / name)
    document = json.loads((target / "task.json").read_bytes())
    document["revision"] = commit
    write_json(target / "task.json", document)
    return target


def make_model(root):
    for name in PROTOCOL.SPEC["model_sha256"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
    return root


def make_reference(root, task, commit, *, e2e=None, **overrides):
    reference = root / "reference"
    videos = {}
    e2e = e2e or {"8step": 100.0, "50step": 200.0}
    for name in SCENARIOS:
        rel = f"reference/{name}_run1.mp4"
        (reference / rel).parent.mkdir(parents=True, exist_ok=True)
        (reference / rel).write_bytes(b"fake-reference-" + name.encode())
        videos[name] = rel
        write_json(reference / "raw" / f"{name}_measure.json", {
            "scenario": name, "warmups": [run_record(300.0, name)],
            "runs": [run_record(e2e[name] + offset, name) for offset in (-1, 0, 1)]})
    document = {
        "schema_version": 1,
        "e2e": e2e,
        "measured_at": "2026-12-21T00:00:00+00:00",
        "host": "host-sha256:test-host",
        "runtime_id": "native:test-runtime",
        "workload_sha256": PROTOCOL.workload_sha256(),
        "model_revision": PROTOCOL.SPEC["model_revision"],
        "devices": list(NPU_DEVICES),
        "build": {"commit": commit, "describe": commit[:12]},
        "serve_args": PROTOCOL.serve_defaults("ascend"),
        "reference_videos": videos,
        "audio_sha256": dict(AUDIO),
    }
    document.update(overrides)
    write_json(reference / "reference.json", document)
    return reference


def run_record(e2e, scenario, valid=True, audio_sha256=None):
    record = {"e2e_s": e2e, "rc": 0, "http_code": 200, "stderr": "",
              "mp4": {"exists": True, "size_bytes": 10, "valid_decode": valid,
                      "streams": [], "error": None, "has_video": True, "has_audio": valid,
                      "audio_sha256": None, "audio": None, "layout": None}}
    if valid:
        audio = {"channels": 1, "sample_rate": 48000, "layout": "mono",
                 "samples": 48000, "complete": True}
        record["mp4"].update({
            "audio_sha256": audio_sha256 or AUDIO[scenario],
            "audio": audio,
            "layout": {"width": 1344, "height": 768, "fps": "24", "frames": 209,
                       "sample_rate": 48000, "channels": 1, "channel_layout": "mono"},
        })
    return record


def quality_entry(psnr=45.0, ssim=0.995, determinism="inf", audio_ok=True):
    thresholds = SPEC["quality"]["tiers"]["strict"]
    reasons = PROTOCOL.quality_reasons(
        thresholds, determinism_psnr_db=determinism, psnr_db=psnr, ssim=ssim,
        audio_ok=audio_ok)
    return {"determinism_psnr_db": determinism, "psnr_db": psnr, "ssim": ssim,
            "passed": not reasons, "reasons": reasons}


def invalid_quality_entry():
    return {"failure": "candidate_failure", "determinism_psnr_db": None, "psnr_db": None,
            "ssim": None, "passed": False, "reasons": ["invalid_output"]}


def build_measurement(task, directory, candidate_text, patch, medians, *, quality=None,
                      raw_runs=None, quality_runs=None):
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / "candidate.py"
    candidate.write_text(candidate_text, encoding="utf-8")
    measurement = directory / "measurement"
    snapshot = measurement / "snapshot"
    snapshot.mkdir(parents=True)
    shutil.copyfile(candidate, snapshot / "candidate.py")
    for name in PROTOCOL.TASK_FILES:
        shutil.copyfile(task / name, snapshot / name)
    identity = {path.name: sha(path) for path in sorted(snapshot.iterdir())}
    write_json(measurement / "identity.json", identity)
    (measurement / "engine.patch").write_bytes(patch)
    raw = measurement / "raw"
    raw.mkdir()
    for name in SCENARIOS:
        runs = raw_runs.get(name) if raw_runs else None
        if runs is None:
            runs = [run_record(value, name) for value in medians[name]]
        document = {"scenario": name, "warmups": [run_record(30.0, name)], "runs": runs}
        if not all(run.get("mp4", {}).get("valid_decode") for run in runs):
            document["failure"] = "candidate_failure"
        write_json(raw / f"{name}_measure.json", document)
    scenarios = {}
    for name in SCENARIOS:
        entry = dict((quality or {}).get(name) or quality_entry())
        if quality_runs is not None:
            records = quality_runs.get(name) or [run_record(1.0, name), run_record(1.0, name)]
        elif entry.get("failure") == "candidate_failure":
            entry = invalid_quality_entry()
            records = [run_record(1.0, name, valid=False)]
        else:
            records = [run_record(1.0, name), run_record(1.0, name)]
        for index, record in enumerate(records, 1):
            write_json(raw / f"{name}_quality{index}.json",
                       {"scenario": name, "runs": [record]})
        scenarios[name] = {"reference_video": f"reference/{name}_run1.mp4", **entry}
    write_json(measurement / "quality.json", {
        "dataset": SPEC["quality"]["dataset"], "tier": "strict",
        "thresholds": SPEC["quality"]["tiers"]["strict"], "scenarios": scenarios,
        "passed": all(entry["passed"] for entry in scenarios.values())})
    return candidate


def settings_for(task, reference, repo, model, *extra):
    digest = sha(task / "optimization.py")
    return run_task_protocol(
        task, digest, "validate_arguments",
        arguments=["--repo", str(repo), "--model", str(model), "--reference", str(reference),
                   *extra])


@pytest.fixture
def engine(tmp_path, monkeypatch):
    repo, commit = git_repo(tmp_path / "repo")
    task = task_copy(tmp_path, commit)
    monkeypatch.setitem(PROTOCOL.SPEC, "revision", commit)
    monkeypatch.setattr(PROTOCOL, "TASK_DIR", task)
    model = make_model(tmp_path / "model")
    reference = make_reference(tmp_path, task, commit)
    return tmp_path, repo, commit, task, model, reference


def test_task_pins_revision_model_and_backend_defaults():
    assert SPEC["revision"] == FIXED_REVISION
    assert SPEC["model_revision"] == FIXED_MODEL_REVISION
    assert PROTOCOL.SPEC["revision"] == FIXED_REVISION
    assert SPEC["devices"] == 4 and SPEC["backends"] == ["cuda", "ascend"]
    assets = json.loads((TASK / "model-assets.json").read_bytes())
    assert assets == PROTOCOL.SPEC["model_sha256"]
    assert len(assets) == 81 and any(name.startswith("FL2VA/") for name in assets)
    assert "model-assets.json" in PROTOCOL.TASK_FILES
    assert SPEC["provenance"]["license"] == "Apache-2.0"
    assert SPEC["provenance"]["model_license"] == "minimax-h3-community-license-agreement"
    ascend = PROTOCOL.serve_defaults("ascend")
    cuda = PROTOCOL.serve_defaults("cuda")
    assert ascend["num-gpus"] == cuda["num-gpus"] == "4"
    assert ascend["enforce-eager"] == "1"
    assert ascend["diffusion-offload-config"]
    assert ascend["diffusion-attention-backend"] == "FLASH_ATTN"
    assert "enforce-eager" not in cuda and "diffusion-offload-config" not in cuda
    assert "diffusion-attention-backend" not in cuda
    assert "cache-config" in cuda and "cache-config" in ascend
    with pytest.raises(ValueError, match="unknown backend"):
        PROTOCOL.serve_defaults("rocm")


def test_serve_override_keeps_topology_and_validates_values(engine):
    root = engine[0] / "engine-override"
    root.mkdir()
    for value, message in [
        ("num-gpus", "frozen whitelist"),
        ("tensor-parallel-size", "frozen whitelist"),
        ("vae-parallel-mode", "must be one of"),
    ]:
        payload = {value: "2" if value != "vae-parallel-mode" else "wide"}
        (root / ".h3-serve.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(PROTOCOL.ServeOverrideError, match=message):
            PROTOCOL.serve_overrides(root)
    (root / ".h3-serve.json").write_text(
        json.dumps({"vae-parallel-mode": "batch", "enforce-eager": True}), encoding="utf-8")
    assert PROTOCOL.serve_overrides(root)["vae-parallel-mode"] == "batch"
    effective = PROTOCOL.effective_serve_args(
        "ascend", {"vae-parallel-mode": "batch", "enforce-eager": True})
    assert effective["vae-parallel-mode"] == "batch" and effective["enforce-eager"] == "1"
    assert effective["num-gpus"] == "4"


def test_validate_devices_requires_four_unique_same_backend_identities():
    assert PROTOCOL.validate_devices(NPU_DEVICES) == "ascend"
    assert PROTOCOL.validate_devices(GPU_DEVICES) == "cuda"
    for devices, message in [
        (NPU_DEVICES[:3], "exactly 4"),
        (["npu:0", "npu:1", "npu:2", "npu:01"], "unique"),
        ([GPU_DEVICES[0].upper(), *GPU_DEVICES[:3]], "unique"),
        (["npu:0", "npu:1", "npu:2", "GPU-00000000-0000-0000-0000-000000000000"], "all be"),
        (["npu:0", "npu:1", "npu:2", "npu:3", "npu:4"], "exactly 4"),
    ]:
        with pytest.raises(ValueError, match=message):
            PROTOCOL.validate_devices(devices)


def test_validate_arguments_freezes_the_reference_and_arguments(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    assert settings["reference"] == str(reference.resolve())
    assert settings["reference_files"]["reference.json"] == sha(reference / "reference.json")
    for name in SCENARIOS:
        rel = f"reference/{name}_run1.mp4"
        assert settings["reference_files"][rel] == sha(reference / rel)
    argv = run_task_protocol(
        task, sha(task / "optimization.py"), "arguments", candidate=tmp_path / "candidate.py",
        output=tmp_path / "attempt" / "measurement", settings=settings)
    assert argv[:2] == ["--candidate", str(tmp_path / "candidate.py")]
    assert "--output-dir" in argv and "--reference" in argv and "--tier" in argv


@pytest.mark.parametrize("damage,message", [
    ("workload", "another workload"),
    ("video", "missing retained reference video"),
    ("commit", "pinned baseline build commit"),
    ("e2e", "finite positive e2e"),
    ("inflated", "reference timing"),
    ("incomplete", "reference measurement"),
    ("model_revision", "another model revision"),
    ("devices", "exactly 4"),
    ("runtime", "provenance field runtime_id"),
    ("audio", "decoded PCM sha256"),
    ("serve_args", "serve_args disagree"),
])
def test_validate_arguments_rejects_a_broken_reference(engine, damage, message):
    _, repo, commit, task, model, reference = engine
    document = json.loads((reference / "reference.json").read_bytes())
    if damage == "workload":
        document["workload_sha256"] = "0" * 64
    elif damage == "video":
        (reference / "reference/8step_run1.mp4").unlink()
    elif damage == "commit":
        document["build"]["commit"] = "1" * 40
    elif damage == "e2e":
        document["e2e"]["50step"] = 0
    elif damage == "inflated":
        document["e2e"]["50step"] *= 10
    elif damage == "incomplete":
        path = reference / "raw/50step_measure.json"
        raw = json.loads(path.read_bytes())
        raw["runs"].pop()
        write_json(path, raw)
    elif damage == "model_revision":
        document["model_revision"] = "0" * 40
    elif damage == "devices":
        document["devices"] = NPU_DEVICES[:3]
    elif damage == "runtime":
        del document["runtime_id"]
    elif damage == "audio":
        document["audio_sha256"]["8step"] = "not-a-digest"
    elif damage == "serve_args":
        document["serve_args"] = {**document["serve_args"], "num-gpus": "2"}
    if damage != "video":
        write_json(reference / "reference.json", document)
    with pytest.raises(ValueError, match=message):
        settings_for(task, reference, repo, model)
    if damage == "commit":
        # The pinned commit must be the task revision, not just any commit.
        document["build"]["commit"] = commit
        write_json(reference / "reference.json", document)
        assert settings_for(task, reference, repo, model)["repo"] == str(repo.resolve())


def test_complete_candidate_is_recomputed_and_assessed(engine):
    tmp_path, repo, commit, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "completed" and result["verdict"] == "PASS"
    assert result["revision"] == commit
    assert result["gate_ratio"] == pytest.approx(0.9)
    assert result["score"] == pytest.approx(1 / 0.9)
    assert result["speedup"] == pytest.approx(1 / 0.9)
    assert result["quality_passed"] is True and result["eligible"] is True
    write_json(tmp_path / "attempt/measurement/result.json", result)
    assessed = run_task_protocol(
        task, sha(task / "optimization.py"), "assess", directory=tmp_path / "attempt",
        settings=settings, execution={"status": "completed", "returncode": 0})
    assert assessed["status"] == "completed"
    assert assessed["score"] == pytest.approx(1 / 0.9)
    assert "measurement/result.json" in assessed["evidence_files"]
    assert "measurement/raw/8step_measure.json" in assessed["evidence_files"]


def test_empty_baseline_patch_is_completed_but_not_eligible(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    candidate = build_measurement(
        task, tmp_path / "attempt", '""', b"",
        {"8step": [95.0, 95.0, 95.0], "50step": [190.0, 190.0, 190.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "completed" and result["score"] == pytest.approx(1 / 0.95)
    assert result["eligible"] is False


def test_cap_exceeded_and_quality_rejected_are_candidate_failures(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        task, tmp_path / "cap", repr(patch), patch.encode(),
        {"8step": [101.0, 101.0, 101.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "cap" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "cap_exceeded_8step"
    assert result["violations"] == ["8step"]
    assert result["gate_ratio"] == pytest.approx(1.01)
    assert result["score"] is None and result["quality_passed"] is None
    write_json(tmp_path / "cap/measurement/result.json", result)
    assessed = run_task_protocol(
        task, sha(task / "optimization.py"), "assess", directory=tmp_path / "cap",
        settings=settings, execution={"status": "failed", "returncode": 2})
    assert assessed["status"] == "candidate_failure"
    assert assessed["reason"] == "cap_exceeded_8step"

    quality = {name: quality_entry() for name in SCENARIOS}
    quality["50step"] = quality_entry(psnr=35.0)
    candidate = build_measurement(
        task, tmp_path / "quality", repr(patch), patch.encode(),
        {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]}, quality=quality)
    result = PROTOCOL.evaluate(tmp_path / "quality" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "quality_rejected_50step"
    assert result["quality_passed"] is False and result["score"] is None


def test_invalid_output_is_a_candidate_failure(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    runs = {"8step": [run_record(90.0, "8step"), run_record(90.0, "8step"),
                      run_record(90.0, "8step", valid=False)]}
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3}, raw_runs=runs)
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "invalid_output_8step"


def test_measurement_audio_mismatch_is_a_candidate_failure(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    wrong = hashlib.sha256(b"other-pcm").hexdigest()
    runs = {"8step": [run_record(90.0, "8step", audio_sha256=wrong)] * 3}
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3}, raw_runs=runs)
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "invalid_output_8step"


@pytest.mark.parametrize("field,bad", [("frames", 1), ("fps", "12"), ("sample_rate", 8000)])
def test_layout_drift_fails_even_with_identical_pcm(engine, field, bad):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    record = run_record(90.0, "8step")
    record["mp4"]["layout"][field] = bad
    candidate = build_measurement(
        task, tmp_path / "attempt", '""', b"", {"8step": [90.0] * 3, "50step": [180.0] * 3},
        raw_runs={"8step": [record] * 3})
    result = PROTOCOL.evaluate(tmp_path / "attempt/measurement", candidate, settings)
    assert result["reason"] == "invalid_output_8step" and result["score"] is None


def test_swapped_scenario_evidence_is_rejected(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3})
    swapped = tmp_path / "attempt/measurement/raw/8step_measure.json"
    document = json.loads(swapped.read_bytes())
    document["scenario"] = "50step"
    write_json(swapped, document)
    with pytest.raises(ValueError, match="does not belong to scenario 8step"):
        PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)


def test_second_quality_failure_is_a_candidate_failure_not_conflict(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    quality = {"50step": invalid_quality_entry()}
    quality_runs = {"50step": [run_record(1.0, "50step"),
                               run_record(1.0, "50step", valid=False)]}
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3},
        quality=quality, quality_runs=quality_runs)
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "quality_rejected_50step"
    assert result["quality"]["scenarios"]["50step"]["reasons"] == ["invalid_output"]
    write_json(tmp_path / "attempt/measurement/result.json", result)
    assessed = run_task_protocol(
        task, sha(task / "optimization.py"), "assess", directory=tmp_path / "attempt",
        settings=settings, execution={"status": "failed", "returncode": 2})
    assert assessed["status"] == "candidate_failure"


def test_quality_rejection_requires_exactly_one_legal_failure_pattern(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    quality = {"50step": invalid_quality_entry()}
    (tmp_path / "both-valid").mkdir()
    candidate = build_measurement(
        task, tmp_path / "both-valid", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3},
        quality=quality,
        quality_runs={"50step": [run_record(1.0, "50step"), run_record(1.0, "50step")]})
    with pytest.raises(ValueError, match="disagrees with run evidence"):
        PROTOCOL.evaluate(tmp_path / "both-valid" / "measurement", candidate, settings)
    (tmp_path / "after-first").mkdir()
    candidate = build_measurement(
        task, tmp_path / "after-first", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3},
        quality=quality,
        quality_runs={"50step": [run_record(1.0, "50step", valid=False),
                                 run_record(1.0, "50step", valid=False)]})
    with pytest.raises(ValueError, match="disagrees with run evidence"):
        PROTOCOL.evaluate(tmp_path / "after-first" / "measurement", candidate, settings)


def test_quality_audio_mismatch_is_reported_by_shared_reasons(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    wrong = hashlib.sha256(b"other-pcm").hexdigest()
    quality = {"50step": quality_entry(audio_ok=False)}
    quality_runs = {"50step": [run_record(1.0, "50step"),
                               run_record(1.0, "50step", audio_sha256=wrong)]}
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3},
        quality=quality, quality_runs=quality_runs)
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    assert result["status"] == "candidate_failure"
    assert result["reason"] == "quality_rejected_50step"
    assert result["quality"]["scenarios"]["50step"]["reasons"] == ["audio_mismatch"]


@pytest.mark.parametrize("field,value,message", [
    ("psnr_db", float("inf"), "Invalid quality metric"),
    ("psnr_db", float("nan"), "Invalid quality metric"),
    ("determinism_psnr_db", float("inf"), "Invalid quality metric"),
    ("determinism_psnr_db", "nan", "Invalid quality metric"),
    ("ssim", float("inf"), "Invalid quality metric"),
    ("psnr_db", "inf", None),
])
def test_quality_metrics_accept_only_string_inf(engine, field, value, message):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    entry = quality_entry()
    entry[field] = value
    entry["reasons"] = []
    entry["passed"] = True
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0] * 3, "50step": [180.0] * 3}, quality={"50step": entry})
    if message is None:
        result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
        assert result["status"] == "completed" and result["quality_passed"] is True
    else:
        with pytest.raises(ValueError, match=message):
            PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)


def test_tampered_evidence_cannot_be_assessed(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    patch = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
    candidate = build_measurement(
        task, tmp_path / "attempt", repr(patch), patch.encode(),
        {"8step": [90.0, 90.0, 90.0], "50step": [180.0, 180.0, 180.0]})
    result = PROTOCOL.evaluate(tmp_path / "attempt" / "measurement", candidate, settings)
    write_json(tmp_path / "attempt/measurement/result.json", result)
    (tmp_path / "attempt" / "candidate.py").write_text(repr(patch + "#x") + "\n")
    with pytest.raises(ValueError, match="bound to another candidate"):
        run_task_protocol(
            task, sha(task / "optimization.py"), "assess", directory=tmp_path / "attempt",
            settings=settings, execution={"status": "completed", "returncode": 0})


def test_static_patch_failures_are_classified_and_reproduced(engine):
    tmp_path, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)

    def attempt(name, edits, expected, execution):
        candidate = tmp_path / name / "candidate.py"
        candidate.parent.mkdir()
        if edits is None:
            candidate.write_text(repr("diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"
                                      "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n"
                                      "@@ -1 +1 @@\n-OLD\n+NEW\n"), encoding="utf-8")
        else:
            candidate.write_text(repr(repo_patch(repo, edits)), encoding="utf-8")
        result = PROTOCOL.static_patch_result(candidate, expected)
        write_json(tmp_path / name / "measurement/result.json", result)
        assessed = run_task_protocol(
            task, sha(task / "optimization.py"), "assess", directory=tmp_path / name,
            settings=settings, execution=execution)
        assert assessed["status"] == "candidate_failure" and assessed["reason"] == expected

    candidate = tmp_path / "invalid" / "candidate.py"
    candidate.parent.mkdir()
    candidate.write_text("not a literal", encoding="utf-8")
    write_json(tmp_path / "invalid/measurement/result.json",
               PROTOCOL.invalid_patch_result(candidate))
    assessed = run_task_protocol(
        task, sha(task / "optimization.py"), "assess", directory=tmp_path / "invalid",
        settings=settings, execution={"status": "failed", "returncode": 2})
    assert assessed["reason"] == "invalid_patch_encoding"

    attempt("scope", {"README.md": "changed\n"}, "patch_scope_violation",
            {"status": "failed", "returncode": 2})
    attempt("syntax", {"vllm_omni/a.py": "def broken(:\n"}, "patch_syntax_error",
            {"status": "failed", "returncode": 2})
    attempt("override", {".h3-serve.json": '{"not-allowed": "1"}\n'},
            "invalid_serve_override", {"status": "failed", "returncode": 2})
    attempt("apply", None, "patch_apply_failed", {"status": "failed", "returncode": 2})

    with pytest.raises(ValueError, match="process status mismatch"):
        run_task_protocol(
            task, sha(task / "optimization.py"), "assess", directory=tmp_path / "scope",
            settings=settings, execution={"status": "completed", "returncode": 0})


def test_static_checkout_allows_scoped_patch_and_serve_override(engine):
    tmp_path, repo, commit, task, model, _ = engine
    patch = repo_patch(repo, {
        "vllm_omni/a.py": "VALUE = 2\n",
        ".h3-serve.json": '{"vae-parallel-mode": "batch", "enforce-eager": true}\n',
    })
    engine_dir = tmp_path / "clone"
    PROTOCOL.checkout_engine(repo, commit, patch.encode(), engine_dir)
    assert (engine_dir / "vllm_omni/a.py").read_text() == "VALUE = 2\n"
    assert PROTOCOL.serve_overrides(engine_dir) == {
        "vae-parallel-mode": "batch", "enforce-eager": True}

    bench = load_benchmark(task)
    argv, effective = bench.serve_argv(
        sys.executable, engine_dir, model, 19700, backend="ascend", devices=NPU_DEVICES)
    assert effective["vae-parallel-mode"] == "batch"
    assert "--enforce-eager" in argv
    assert "--vae-use-tiling" in argv
    assert argv[argv.index("--num-gpus") + 1] == "4"
    cuda_argv, _ = bench.serve_argv(
        sys.executable, engine_dir, model, 19700, overrides={}, backend="cuda",
        devices=GPU_DEVICES)
    assert "--cache-config" in cuda_argv and "--enforce-eager" not in cuda_argv
    assert "--diffusion-offload-config" not in cuda_argv


def test_reference_and_candidate_cli_run_with_stubbed_service(engine, monkeypatch):
    tmp_path, repo, commit, task, model, _ = engine
    bench = load_benchmark(task)
    first = next(iter(bench.SPEC["model_sha256"]))
    monkeypatch.setitem(bench.SPEC, "model_sha256", {
        first: sha(model / first)})
    monkeypatch.setattr(bench, "device_uuids", lambda: list(NPU_DEVICES))
    monkeypatch.setattr(bench, "host_name", lambda: "host-sha256:test-host")
    monkeypatch.setattr(bench, "runtime_id", lambda: "native:test-runtime")
    monkeypatch.setattr(bench, "require_media_tools", lambda: None)
    times = {}

    def fake_probe(path):
        name = next((item for item in SCENARIOS if item in str(path)), SCENARIOS[0])
        return {"exists": True, "size_bytes": 8, "valid_decode": True, "streams": [],
                "error": None, "has_video": True, "has_audio": True,
                "audio_sha256": AUDIO[name],
                "audio": {"channels": 1, "sample_rate": 48000, "layout": "mono",
                          "samples": 48000, "complete": True},
                "layout": {"width": 1344, "height": 768, "fps": "24", "frames": 209,
                           "sample_rate": 48000, "channels": 1, "channel_layout": "mono"}}

    def fake_request(port, out_path, spec, timeout=3600):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake-mp4")
        return run_record(times[spec["id"]].pop(0), spec["id"])

    monkeypatch.setattr(bench, "probe_mp4", fake_probe)
    monkeypatch.setattr(bench, "start_server", lambda *a, **k: (
        object(), PROTOCOL.serve_defaults(k.get("backend") or "ascend")))
    monkeypatch.setattr(bench, "stop_server", lambda proc: None)
    monkeypatch.setattr(bench, "run_request", fake_request)
    monkeypatch.setattr(bench, "ffmpeg_metric",
                        lambda reference, candidate, filter_name, pattern: (
                            "inf" if filter_name == "psnr" and "quality2" in str(candidate)
                            else (0.995 if filter_name == "ssim" else 45.0)))
    reference_dir = tmp_path / "frozen-reference"
    times.update({"8step": [100.0, 100.0, 100.0, 100.0],
                  "50step": [200.0, 200.0, 200.0, 200.0]})
    sys.argv = ["benchmark.py", "--repo", str(repo), "--model", str(model),
                "--output-dir", str(reference_dir), "--python", sys.executable]
    assert bench.main() == 0
    document = json.loads((reference_dir / "reference.json").read_bytes())
    assert document["e2e"] == {"8step": 100.0, "50step": 200.0}
    assert document["build"]["commit"] == commit
    assert document["devices"] == NPU_DEVICES
    assert document["audio_sha256"] == AUDIO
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

    settings = settings_for(task, reference_dir, repo, model)
    assessed = run_task_protocol(
        task, sha(task / "optimization.py"), "assess", directory=tmp_path,
        settings=settings, execution={"status": "completed", "returncode": 0})
    assert assessed["status"] == "completed"
    assert assessed["score"] == pytest.approx(1 / 0.9)


def test_device_identity_accepts_ascend_lease_in_assigned_order(monkeypatch):
    bench = load_benchmark(TASK)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "3,1,0,2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    physical = ["npu:7", "npu:5", "npu:4", "npu:6"]
    monkeypatch.setattr(bench, "_ascend_devices", lambda: physical)
    assert bench.device_uuids() == physical
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(bench.InfrastructureError, match="both set"):
        bench.device_uuids()


def test_import_and_help_need_no_device_libraries():
    script = """
import importlib.util, sys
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


def test_managed_session_start_freezes_task_and_baseline(engine, monkeypatch, capsys):
    from inferrsi.apps.cli import main

    tmp_path, repo, _, task, model, reference = engine
    monkeypatch.setattr("inferrsi.benchmark.registry.task_resources", lambda name: task)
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
