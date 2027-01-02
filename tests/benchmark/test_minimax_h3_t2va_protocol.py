"""Device-free contract tests for the MiniMax-H3 T2VA benchmark package."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from inferrsi.benchmark.registry import task_resources
from inferrsi.harness.executor import run_task_protocol
from tests.benchmark.engineering_task_support import load_task_module

NAME = "minimax-h3-t2va"
TASK = Path(str(task_resources(NAME)))
SPEC = json.loads((TASK / "task.json").read_bytes())
PROTOCOL = load_task_module(NAME, "optimization")
SCENARIOS = [item["id"] for item in SPEC["scenarios"]]
AUDIO = {name: hashlib.sha256(("pcm-" + name).encode()).hexdigest() for name in SCENARIOS}
NPU_DEVICES = ["npu:0", "npu:1", "npu:2", "npu:3"]
GPU_DEVICES = [f"GPU-abcdef{index:02d}-0000-0000-0000-000000000000" for index in range(4)]
ASCEND_ENV = {"HCCL_DETERMINISTIC": "true", "MINDIE_SD_FA_TYPE": "ascend_laser_attention"}
FIXED_REVISION = "06a28821a7f72bdb436c3df656b10f67fded0846"
FIXED_MODEL_REVISION = "12253298adb81e36757eabebb81d2ba1c0cc70cc"


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setitem(sys.modules, "optimization", PROTOCOL)
    return load_task_module(NAME, "benchmark")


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
    (path / "vllm_omni" / "__init__.py").touch()
    (path / "vllm_omni" / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    (path / "README.md").write_text("engine\n", encoding="utf-8")
    subprocess.run(["git", "add", "--", "vllm_omni", "README.md"], cwd=path, check=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "fixture", "GIT_COMMITTER_NAME": "fixture",
           "GIT_AUTHOR_EMAIL": "fixture@example.com", "GIT_COMMITTER_EMAIL": "fixture@example.com"}
    subprocess.run(["git", "commit", "-q", "-m", "base"], env=env, cwd=path, check=True)
    commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"],
                                     text=True).strip()
    return path, commit


def repo_patch(repo, edits):
    for rel, content in edits.items():
        (repo / rel).write_text(content, encoding="utf-8")
    subprocess.run(["git", "add", "--", *edits], cwd=repo, check=True)
    return subprocess.check_output(["git", "diff", "--cached", "--no-renames"], cwd=repo, text=True)


def make_reference(root, commit, medians=(100., 200.)):
    reference = root / "reference"
    videos = {}
    e2e = dict(zip(SCENARIOS, medians, strict=True))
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
        "workload_sha256": PROTOCOL.workload_sha256("ascend"),
        "model_revision": PROTOCOL.SPEC["model_revision"],
        "devices": list(NPU_DEVICES),
        "build": {"commit": commit, "describe": commit[:12]},
        "serve_args": PROTOCOL.serve_defaults("ascend"),
        "serve_env": ASCEND_ENV,
        "reference_videos": videos,
        "audio_sha256": dict(AUDIO),
    }
    write_json(reference / "reference.json", document)
    return reference


def run_record(e2e, scenario, valid=True, audio_sha256=None):
    media = {"valid_decode": valid, "has_video": True, "has_audio": valid,
             "audio_sha256": audio_sha256 or AUDIO[scenario],
             "audio": {"channels": 1, "sample_rate": 48000, "layout": "mono",
                       "samples": 48000, "complete": True},
             "layout": {"width": 1344, "height": 768, "fps": "24",
                        "frames": 209 if scenario == "8step" else 124,
                        "sample_rate": 48000, "channels": 1, "channel_layout": "mono"}}
    return {"e2e_s": e2e, "rc": 0, "http_code": 200, "mp4": media}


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


def settings_for(task, reference, repo, model, *extra):
    digest = sha(task / "optimization.py")
    return run_task_protocol(
        task, digest, "validate_arguments",
        arguments=["--repo", str(repo), "--model", str(model), "--reference", str(reference),
                   *extra])


@pytest.fixture
def engine(tmp_path, monkeypatch):
    repo, commit = git_repo(tmp_path / "repo")
    task = tmp_path / "task"
    task.mkdir()
    for name in PROTOCOL.TASK_FILES:
        shutil.copyfile(TASK / name, task / name)
    write_json(task / "task.json", {**SPEC, "revision": commit})
    monkeypatch.setitem(PROTOCOL.SPEC, "revision", commit)
    monkeypatch.setattr(PROTOCOL, "TASK_DIR", task)
    monkeypatch.setitem(PROTOCOL.TASK_BYTES, "task.json", (task / "task.json").read_bytes())
    model = tmp_path / "model"
    for name in PROTOCOL.SPEC["model_sha256"]:
        path = model / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
    reference = make_reference(tmp_path, commit)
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
    settings = settings_for(task, reference, repo, model, "--target-speedup", "1.2")
    assert settings["target_speedup"] == 1.2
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
    assert argv[argv.index("--target-speedup") + 1] == "1.2"


@pytest.mark.parametrize("value", ["1", "0.5", "nan", "inf"])
def test_target_must_be_a_finite_speedup(engine, value):
    _, repo, _, _, model, reference = engine
    args = PROTOCOL.parser().parse_args(["--repo", str(repo), "--model", str(model),
                                         "--reference", str(reference), "--target-speedup", value])
    with pytest.raises(ValueError, match="target-speedup"):
        PROTOCOL.check_inputs(args)


@pytest.mark.parametrize("key,value,message", [
    ("workload_sha256", "0" * 64, "another workload"),
    ("build.commit", "1" * 40, "pinned baseline build commit"),
    ("e2e.50step", 0, "finite positive e2e"),
    ("e2e.50step", 2000, "reference timing"),
    ("model_revision", "0" * 40, "another model revision"),
    ("devices", NPU_DEVICES[:3], "exactly 4"),
    ("runtime_id", None, "provenance field runtime_id"),
    ("audio_sha256.8step", "not-a-digest", "decoded PCM sha256"),
    ("serve_args.num-gpus", "2", "serve_args disagree"),
    ("serve_env.HCCL_DETERMINISTIC", "false", "serve_env"),
])
def test_invalid_reference(engine, key, value, message):
    _, repo, _, task, model, reference = engine
    path = reference / "reference.json"
    original = path.read_bytes()
    document = json.loads(original)
    section, _, field = key.rpartition(".")
    target = document[section] if section else document
    target[field] = value
    write_json(path, document)
    with pytest.raises(ValueError, match=message):
        settings_for(task, reference, repo, model)
    path.write_bytes(original)
    assert settings_for(task, reference, repo, model)["repo"] == str(repo.resolve())


def workload_digest(serve_env=None):
    keys = ("request", "scenarios", "serve_defaults", "serve_by_backend")
    workload = {k: SPEC[k] for k in keys}
    if serve_env:
        workload["serve_env"] = serve_env
        if serve_env == ASCEND_ENV:
            workload["task_files"] = {
                name: hashlib.sha256(PROTOCOL.TASK_BYTES[name]).hexdigest()
                for name in PROTOCOL.TASK_FILES
            }
    canonical = json.dumps(workload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def test_task_file_fingerprint_is_ascend_only(monkeypatch):
    ascend = PROTOCOL.workload_sha256("ascend")
    cuda = PROTOCOL.workload_sha256("cuda")
    monkeypatch.setitem(PROTOCOL.TASK_BYTES, "TASK.md", PROTOCOL.TASK_BYTES["TASK.md"] + b"\n")
    assert PROTOCOL.workload_sha256("ascend") != ascend
    assert PROTOCOL.workload_sha256("cuda") == cuda


def test_legacy_workload_is_valid_only_for_cuda(engine):
    _, _, _, _, _, reference = engine
    path = reference / "reference.json"
    doc = json.loads(path.read_bytes())
    doc.pop("serve_env", None)
    # Before the HCCL pin, both backends used this same fingerprint.
    doc["workload_sha256"] = workload_digest()
    assert doc["workload_sha256"] != PROTOCOL.workload_sha256("ascend")
    write_json(path, doc)
    with pytest.raises(ValueError, match="regenerate"):
        PROTOCOL.reference_static(reference)
    doc.update(devices=GPU_DEVICES, serve_args=PROTOCOL.serve_defaults("cuda"))
    write_json(path, doc)
    assert PROTOCOL.reference_static(reference)["devices"] == GPU_DEVICES


@pytest.mark.parametrize("damage", ["old_hash", "missing_selector", "conflict", "empty", "old"])
def test_ascend_reference_rejected_before_workload(engine, bench, monkeypatch, capsys, damage):
    root, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    path = reference / "reference.json"
    doc = json.loads(path.read_bytes())
    if damage in ("old_hash", "old"):
        doc["workload_sha256"] = workload_digest({"HCCL_DETERMINISTIC": "true"})
    if damage in ("missing_selector", "old"):
        del doc["serve_env"]["MINDIE_SD_FA_TYPE"]
    if damage in ("conflict", "empty"):
        doc["serve_env"]["MINDIE_SD_FA_TYPE"] = "fused_attn_score" if damage == "conflict" else ""
    write_json(path, doc)
    before = sha(path)
    with pytest.raises(ValueError, match="regenerate the reference"):
        settings_for(task, reference, repo, model)

    output, candidate = root / "measurement", root / "candidate.py"
    candidate.write_text("''")
    argv = ["benchmark.py", "--repo", str(repo), "--model", str(model), "--reference",
            str(reference), "--candidate", str(candidate), "--output-dir", str(output)]
    monkeypatch.setattr(bench, "require_media_tools", lambda: pytest.fail("reached preflight"))
    monkeypatch.setattr(bench, "start_server", lambda *a, **kw: pytest.fail("started a server"))
    for extra in ([], ["--diagnostic-only"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        with pytest.raises(SystemExit) as exc:
            bench.main()
        assert exc.value.code == 1 and "regenerate the reference" in capsys.readouterr().err
        assert not output.exists() and sha(path) == before
    assert_inconclusive(PROTOCOL.assess(root, settings, {"status": "failed", "returncode": 1}))


def test_missing_reference_inputs(engine):
    _, repo, _, task, model, reference = engine
    path = reference / "raw/50step_measure.json"
    raw = json.loads(path.read_bytes())
    raw["runs"].pop()
    write_json(path, raw)
    with pytest.raises(ValueError, match="reference measurement"):
        settings_for(task, reference, repo, model)
    (reference / "reference/8step_run1.mp4").unlink()
    with pytest.raises(ValueError, match="missing retained reference video"):
        settings_for(task, reference, repo, model)


def test_wrong_frame_count_cannot_become_the_reference(engine):
    _, repo, _, task, model, reference = engine
    path = reference / "raw/50step_measure.json"
    raw = json.loads(path.read_bytes())
    for record in raw["warmups"] + raw["runs"]:
        record["mp4"]["layout"]["frames"] = 1
    write_json(path, raw)
    with pytest.raises(ValueError, match="Wrong reference video layout for 50step"):
        settings_for(task, reference, repo, model)


@pytest.fixture
def measured(engine, bench, monkeypatch):
    root, repo, commit, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    attempt = root / "attempt"
    output = attempt / "measurement"

    def retain(record, filename):
        path = output / "mp4" / filename
        path.write_text(json.dumps(record["mp4"]))
        return dict(record, mp4_sha256=sha(path))

    def fake_probe(path):
        data = path.read_bytes()
        if data.startswith(b"fake-reference-"):
            return run_record(1., data.removeprefix(b"fake-reference-").decode())["mp4"]
        return json.loads(data)

    monkeypatch.setattr(PROTOCOL, "probe_mp4", fake_probe)

    def make(*, patch="diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n", medians=(90., 180.),
             quality=None, repeats=None, runs=None):
        (output / "mp4").mkdir(parents=True)
        candidate = attempt / "candidate.py"
        candidate.write_text(repr(patch), encoding="utf-8")
        bench.write_snapshot(output, candidate)
        (output / "engine.patch").write_bytes(patch.encode())
        raw, entries = output / "raw", {}
        for name, value in zip(SCENARIOS, medians, strict=True):
            samples = runs if name == "8step" and runs else [run_record(value, name)] * 3
            data = {"scenario": name,
                    "warmups": [retain(run_record(30., name), f"measure_{name}_warmup1.mp4")],
                    "runs": [retain(r, f"measure_{name}_run{i}.mp4")
                             for i, r in enumerate(samples, 1)]}
            if not samples[-1]["mp4"]["valid_decode"]:
                data["failure"] = "candidate_failure"
            write_json(raw / f"{name}_measure.json", data)
            records = repeats if name == "50step" and repeats else [run_record(1., name)] * 2
            for i, record in enumerate(records, 1):
                row = retain(record, f"quality{i}_{name}_run1.mp4")
                write_json(raw / f"{name}_quality{i}.json", {"scenario": name, "runs": [row]})
            entry = quality if name == "50step" and quality else quality_entry()
            entries[name] = {"reference_video": f"reference/{name}_run1.mp4", **entry}
        write_json(output / "quality.json", {
            "dataset": SPEC["quality"]["dataset"], "tier": "strict", "scenarios": entries,
            "thresholds": SPEC["quality"]["tiers"]["strict"],
            "passed": all(entry["passed"] for entry in entries.values())})

        def fake_metrics(source, first, second):
            entry = entries[source.name.split("_")[0]]
            return {k: entry[k] for k in ("psnr_db", "ssim", "determinism_psnr_db")}

        monkeypatch.setattr(PROTOCOL, "quality_metrics", fake_metrics)
        return candidate

    def assess(result):
        write_json(output / "result.json", result)
        accepted = result["status"] == "completed"
        execution = {"status": "completed" if accepted else "failed",
                     "returncode": 0 if accepted else 2}
        return PROTOCOL.assess(attempt, settings, execution)

    return make, lambda c: PROTOCOL.evaluate(output, c, settings), assess, commit


def assert_inconclusive(result):
    assert result["verdict"] == "INCONCLUSIVE" and result["status"] == "infrastructure_failure"
    assert result["score"] is None and result["eligible"] is False


@pytest.mark.parametrize("damage", ["truncated", "false_terminal", "malformed", "missing_warmup"])
def test_incomplete_timing_is_not_a_candidate_failure(measured, damage):
    make, evaluate, assess, _ = measured
    candidate = make()
    result = evaluate(candidate)
    path = candidate.parent / "measurement/raw/8step_measure.json"
    raw = json.loads(path.read_bytes())
    if damage == "malformed":
        raw["runs"][-1] = {}
    elif damage == "missing_warmup":
        raw["warmups"].clear()
    else:
        raw["runs"].pop()
        if damage == "false_terminal":
            raw["failure"] = "candidate_failure"
    write_json(path, raw)
    with pytest.raises(ValueError, match="measurement|response"):
        evaluate(candidate)
    result["scenarios"]["8step"] = {"failure": "candidate_failure"}
    result.pop("quality")
    result.update(status="candidate_failure", verdict="FAIL", eligible=False, score=None,
                  reason="invalid_output_8step", quality_passed=None, speedup=None, gate_ratio=None)
    assert_inconclusive(assess(result))


@pytest.mark.parametrize("stage,index,code,reason", [
    ("warmup", 1, 500, "http_error"), ("run", 2, 200, "decode_error"),
])
def test_observed_terminal_error_still_rejects_candidate(measured, stage, index, code, reason):
    make, evaluate, assess, _ = measured
    failed = run_record(90., "8step", valid=False)
    failed["http_code"] = code
    candidate = make(medians=(90., 202.), runs=[run_record(90., "8step"), failed])
    if stage == "warmup":
        output = candidate.parent / "measurement"
        path = output / "raw/8step_measure.json"
        raw = json.loads(path.read_bytes())
        raw["warmups"], raw["runs"] = [raw["runs"][-1]], []
        shutil.copyfile(output / "mp4/measure_8step_run2.mp4",
                        output / "mp4/measure_8step_warmup1.mp4")
        write_json(path, raw)
    result = assess(evaluate(candidate))
    assert result["verdict"] == "FAIL" and result["reason"] == "invalid_output_8step"
    assert result["violations"] == ["50step"]
    rejected = result["scenarios"]["8step"]
    assert "raw_median_s" not in rejected
    assert rejected["request_failures"] == [
        {"stage": stage, "index": index, "http_code": code, "reasons": [reason]},
    ]


@pytest.fixture
def real_replay(engine, bench, monkeypatch):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("requires FFmpeg and ffprobe")
    root, repo, _, task, model, reference = engine
    clip = root / "sample.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x36:r=24:d=0.25",
                    "-f", "lavfi", "-i", "sine=d=0.25", "-c:v", "mpeg4", "-c:a", "aac", str(clip)],
                   check=True, timeout=30)
    media = bench.probe_mp4(clip)
    assert media["valid_decode"] and media["layout"]["frames"] == 6
    manifest = json.loads((task / "task.json").read_bytes())
    manifest["request"].update(width=64, height=36)
    manifest["quality"]["expected_frames"] = dict.fromkeys(SCENARIOS, 6)
    write_json(task / "task.json", manifest)
    for key in ("request", "quality"):
        monkeypatch.setitem(PROTOCOL.SPEC, key, manifest[key])
    monkeypatch.setitem(PROTOCOL.TASK_BYTES, "task.json", (task / "task.json").read_bytes())
    settings = {"reference": str(reference), "tier": "strict"}
    output = root / "measurement"
    (output / "mp4").mkdir(parents=True)
    candidate = root / "candidate.py"
    patch = repo_patch(repo, {"vllm_omni/a.py": "VALUE = 2\n"})
    candidate.write_text(repr(patch))
    bench.write_snapshot(output, candidate)
    (output / "engine.patch").write_bytes(patch.encode())
    ref = json.loads((reference / "reference.json").read_bytes())
    ref["workload_sha256"] = PROTOCOL.workload_sha256("ascend")
    record = {"http_code": 200, "rc": 0, "mp4": media, "mp4_sha256": sha(clip), "e2e_s": 10}
    for name in SCENARIOS:
        shutil.copyfile(clip, reference / ref["reference_videos"][name])
        ref["audio_sha256"][name] = media["audio_sha256"]
        for folder, latency in ((reference, ref["e2e"][name]), (output, 10)):
            row = dict(record, e2e_s=latency)
            write_json(folder / f"raw/{name}_measure.json",
                       {"scenario": name, "warmups": [row], "runs": [row] * 3})
        for tag in ("warmup1", "run1", "run2", "run3"):
            shutil.copyfile(clip, output / f"mp4/measure_{name}_{tag}.mp4")
    write_json(reference / "reference.json", ref)
    settings["reference_files"] = PROTOCOL.collect_tree_hashes(reference)

    def request(port, path, spec):
        shutil.copyfile(clip, path)
        return record

    monkeypatch.setattr(bench, "run_request", request)
    quality = bench.quality_check(output, 19701, "strict", PROTOCOL.reference_static(reference),
                                  reference)
    write_json(output / "quality.json", quality)
    result = PROTOCOL.evaluate(output, candidate, settings)
    write_json(output / "result.json", result)

    def replay():
        return run_task_protocol(
            task, sha(task / "optimization.py"), "assess", directory=root, settings=settings,
            execution={"status": "completed", "returncode": 0})

    return output, clip, settings, quality, result, replay


def test_real_media_replay(real_replay):
    output, clip, _, quality, result, replay = real_replay
    accepted = replay()
    assert accepted["eligible"] and accepted["score"] == pytest.approx((10 * 20) ** 0.5)
    target = output / "mp4/quality2_50step_run1.mp4"
    target.unlink()
    assert_inconclusive(replay())
    target.write_bytes(clip.read_bytes() + b"changed")
    assert_inconclusive(replay())
    shutil.copyfile(clip, target)
    target = output / "mp4/measure_8step_run3.mp4"
    target.rename(target.with_suffix(".renamed"))
    assert_inconclusive(replay())
    shutil.copyfile(clip, target)
    for field, value in (("psnr_db", 45), ("ssim", .999)):
        for doc in (quality, result["quality"]):
            doc["scenarios"]["8step"][field] = value
        write_json(output / "quality.json", quality)
        write_json(output / "result.json", result)
        assert_inconclusive(replay())
        for doc in (quality, result["quality"]):
            doc["scenarios"]["8step"][field] = "inf" if field == "psnr_db" else 1.
    sealed = {k: v for k, v in accepted["evidence_files"].items() if k.endswith(".mp4")}
    assert len(sealed) == 12 and set(sealed.values()) == {sha(clip)}
    write_json(output / "quality.json", quality)
    write_json(output / "result.json", result)
    assert replay()["eligible"]


@pytest.mark.parametrize("side", ["candidate", "reference"])
@pytest.mark.parametrize("operation", ["probe_mp4", "quality_metrics"])
def test_replay_pins_media_during_ffmpeg(real_replay, monkeypatch, side, operation):
    output, clip, settings, quality, result, replay = real_replay
    execution = {"status": "completed", "returncode": 0}
    assert PROTOCOL.assess(output.parent, settings, execution)["eligible"]
    reference = Path(settings["reference"])
    rel = quality["scenarios"]["50step"]["reference_video"]
    target = output / "mp4/quality2_50step_run1.mp4" if side == "candidate" else reference / rel
    # Keep the layout but change only PCM for decode, or only pixels for comparison.
    decode = operation == "probe_mp4"
    video = "testsrc2=s=64x36:r=24:d=0.25" if decode else "color=blue:s=64x36:r=24:d=0.25"
    audio = "sine=f=880:d=0.25" if decode else "sine=d=0.25"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", video,
                    "-f", "lavfi", "-i", audio, "-c:v", "mpeg4", "-c:a", "aac", str(target)],
                   check=True, timeout=30)
    changed = PROTOCOL.probe_mp4(target)
    media = PROTOCOL.probe_mp4(clip)
    assert changed["layout"] == media["layout"] and sha(target) != sha(clip)
    assert (changed["audio_sha256"] != media["audio_sha256"]) == decode
    if side == "candidate":
        raw = output / "raw/50step_quality2.json"
        second = json.loads(raw.read_bytes())
        result["media_sha256"][target.name] = second["runs"][0]["mp4_sha256"] = sha(target)
        write_json(raw, second)
        write_json(output / "result.json", result)
    else:
        settings["reference_files"][rel] = sha(target)
    assert_inconclusive(replay())

    # Show the good clip only while FFmpeg runs, restoring the bad bytes before the final hash.
    retained, run = target.read_bytes(), getattr(PROTOCOL, operation)
    inputs = set()

    def swap(*paths):
        inputs.update(paths)
        shutil.copyfile(clip, target)
        try:
            return run(*paths)
        finally:
            target.write_bytes(retained)

    monkeypatch.setattr(PROTOCOL, operation, swap)
    assert_inconclusive(PROTOCOL.assess(output.parent, settings, execution))
    assert inputs and not any(path.exists() for path in inputs)


@pytest.mark.parametrize("time50,target,met", [
    (19.9999, "1.5", True), (20., "1.5", True), (20.0001, "1.5", False),
    (21., "1.4638501094227998", False),  # Rounded score equals target; exact gain is lower.
])
def test_geometric_target_boundary(measured, engine, time50, target, met):
    # (15 / 11) * (33 / 20) == 9 / 4, but dividing in float first rounds down.
    make, _, _, _ = measured
    root, repo, commit, task, model, _ = engine
    reference = make_reference(root, commit, (15., 33.))
    settings = settings_for(task, reference, repo, model, "--target-speedup", target)
    candidate = make(medians=(11., time50))
    output = candidate.parent / "measurement"
    result = PROTOCOL.evaluate(output, candidate, settings)
    write_json(output / "result.json", result)
    execution = {"status": "completed", "returncode": 0}
    replay = PROTOCOL.assess(candidate.parent, settings, execution)
    for observation in (result, replay):
        assert observation["status"] == "completed" and observation["eligible"] is True
        assert observation["target_met"] is met
        assert observation["verdict"] == ("PASS" if met else "FAIL")
        if time50 == 20.:
            assert observation["score"] == 1.5


@pytest.mark.parametrize("patch,medians,ratio,eligible", [
    ("change", (90, 180), .9, True), ("change", (65, 190), .95, True),
    ("change", (100, 180), 1., True), ("", (95, 190), .95, False)])
def test_scoring_replay(measured, patch, medians, ratio, eligible):
    make, evaluate, assess, commit = measured
    options = {} if patch else {"patch": ""}
    result = evaluate(make(medians=medians, **options))
    assert result["status"] == "completed" and result["verdict"] == "PASS"
    assert result["revision"] == commit and result["gate_ratio"] == pytest.approx(ratio)
    geometric = ((100 / medians[0]) * (200 / medians[1])) ** 0.5
    assert result["score"] == result["speedup"] == pytest.approx(geometric if patch else 1.)
    assert "target_met" not in result
    assert result["quality_passed"] is True and result["eligible"] is eligible
    checked = assess(result)
    assert checked["status"] == "completed" and checked["score"] == result["score"]
    assert {"measurement/result.json", "measurement/raw/8step_measure.json"} <= set(
        checked["evidence_files"])


@pytest.mark.parametrize("medians,failed", [((101, 180), "8step"), ((80, 202), "50step")])
def test_either_slow_scenario_rejects_the_patch(measured, medians, failed):
    make, evaluate, assess, _ = measured
    result = evaluate(make(medians=medians))
    assert result["violations"] == [failed] and result["gate_ratio"] == pytest.approx(1.01)
    assert result["score"] is result["speedup"] is result["quality_passed"] is None
    checked = assess(result)
    assert checked["status"] == "candidate_failure"
    assert checked["reason"] == "cap_exceeded_" + failed


def test_mixed_failure_reports_requests_and_preserves_other_cap_violation(measured, engine):
    make, evaluate, assess, _ = measured
    candidate = make(medians=(101., 195.))
    output = candidate.parent / "measurement"
    path = output / "raw/50step_measure.json"
    data = json.loads(path.read_bytes())
    data["warmups"][0]["mp4"]["audio_sha256"] = "0" * 64
    data["runs"][1]["mp4"]["layout"]["frames"] -= 1
    for tag, record in (("warmup1", data["warmups"][0]), ("run2", data["runs"][1])):
        clip = output / f"mp4/measure_50step_{tag}.mp4"
        record["mp4_sha256"] = sha(write_json(clip, record["mp4"]))
    write_json(path, data)

    gate = PROTOCOL.timing_gate(output, PROTOCOL.reference_static(engine[-1]))
    result = evaluate(candidate)
    checked = assess(result)
    assert gate.items() <= checked.items()
    assert checked["verdict"] == "FAIL" and checked["reason"] == "invalid_output_50step"
    assert checked["violations"] == ["8step"]
    assert checked["score"] is checked["speedup"] is checked["gate_ratio"] is None
    assert not checked["eligible"]
    rejected = checked["scenarios"]["50step"]
    assert "median_s" not in rejected and "over_cap" not in rejected
    assert rejected["raw_median_s"] == 195.
    assert rejected["request_failures"] == [
        {"stage": "warmup", "index": 1, "http_code": 200, "reasons": ["audio_mismatch"]},
        {"stage": "run", "index": 2, "http_code": 200, "reasons": ["layout_mismatch"]},
    ]
    result["scenarios"]["50step"]["request_failures"].clear()
    assert_inconclusive(assess(result))


@pytest.mark.parametrize("field,bad", [("frames", 1), ("fps", "12"), ("sample_rate", 8000),
                                       ("valid_decode", False), ("audio_sha256", "0" * 64)])
def test_invalid_output_rejected_even_in_last_timed_run(measured, field, bad):
    make, evaluate, _, _ = measured
    runs = [run_record(90., "8step") for _ in range(3)]
    mp4 = runs[-1]["mp4"]
    target = mp4 if field in mp4 else mp4["layout"]
    target[field] = bad
    result = evaluate(make(runs=runs))
    assert result["status"] == "candidate_failure" and result["score"] is None
    assert result["reason"] == "invalid_output_8step"


def test_swapped_scenario_evidence_is_rejected(measured):
    make, evaluate, _, _ = measured
    candidate = make()
    path = candidate.parent / "measurement/raw/8step_measure.json"
    write_json(path, {**json.loads(path.read_bytes()), "scenario": "50step"})
    with pytest.raises(ValueError, match="does not belong to scenario 8step"):
        evaluate(candidate)


@pytest.mark.parametrize("reason", ["psnr_below_threshold", "audio_mismatch", "invalid_output"])
def test_quality_rejection_is_reproducible(measured, reason):
    make, evaluate, assess, _ = measured
    first, second = run_record(1., "50step"), run_record(1., "50step")
    if reason == "audio_mismatch":
        second["mp4"]["audio_sha256"] = "a" * 64
        entry = quality_entry(audio_ok=False)
    elif reason == "invalid_output":
        second = run_record(1., "50step", valid=False)
        entry = invalid_quality_entry()
    else:
        entry = quality_entry(psnr=35.)
    result = evaluate(make(quality=entry, repeats=[first, second]))
    assert result["status"] == "candidate_failure" and result["score"] is None
    assert result["quality_passed"] is False and result["reason"] == "quality_rejected_50step"
    decision = result["quality"]["scenarios"]["50step"]
    assert decision["reasons"] == [reason]
    if reason == "audio_mismatch":
        assert decision["request_failures"] == [
            {"stage": "quality", "index": 2, "http_code": 200, "reasons": ["audio_mismatch"]},
        ]
    assert assess(result)["status"] == "candidate_failure"


@pytest.mark.parametrize("valid", [True, False])
def test_rejection_requires_one_terminal_invalid_run(measured, valid):
    make, evaluate, _, _ = measured
    repeats = [run_record(1., "50step", valid=valid)] * 2
    candidate = make(quality=invalid_quality_entry(), repeats=repeats)
    with pytest.raises(ValueError, match="disagrees with run evidence"):
        evaluate(candidate)


@pytest.mark.parametrize("field,value", [
    ("psnr_db", float("inf")), ("psnr_db", float("nan")), ("determinism_psnr_db", float("inf")),
    ("determinism_psnr_db", "nan"), ("ssim", float("inf")), ("ssim", 1.1), ("passed", 1)])
def test_invalid_quality_evidence(measured, field, value):
    make, evaluate, _, _ = measured
    candidate = make(quality={**quality_entry(), field: value})
    with pytest.raises(ValueError, match="Invalid quality"):
        evaluate(candidate)


@pytest.mark.parametrize("changed", [
    "engine.patch", "snapshot/candidate.py", "raw/8step_measure.json",
    "mp4/quality1_8step_run1.mp4",
])
def test_replay_rejects_late_evidence_drift(measured, monkeypatch, changed):
    make, evaluate, assess, _ = measured
    candidate = make()
    result = evaluate(candidate)
    stable = assess(result)
    assert stable["verdict"] == "PASS"
    assert stable["evidence_files"]["measurement/engine.patch"] == result["patch_sha256"]
    metrics = PROTOCOL.quality_metrics

    def replace_during_replay(*args):
        (candidate.parent / "measurement" / changed).write_bytes(b"")
        return metrics(*args)

    monkeypatch.setattr(PROTOCOL, "quality_metrics", replace_during_replay)
    assert_inconclusive(assess(result))


@pytest.mark.parametrize("name", [
    "quality.json", "raw/50step_measure.json", "raw/8step_quality1.json",
])
@pytest.mark.parametrize("transient", [False, True])
def test_replay_never_scores_a_late_document(measured, monkeypatch, name, transient):
    make, evaluate, assess, _ = measured
    candidate = make()
    result = evaluate(candidate)
    path = candidate.parent / "measurement" / name
    content = path.read_bytes()
    path.unlink()
    probe, metrics = PROTOCOL.probe_mp4, PROTOCOL.quality_metrics

    def restore(clip):
        monkeypatch.setattr(PROTOCOL, "probe_mp4", probe)
        path.write_bytes(content)
        return probe(clip)

    def compare(*args):
        if transient:
            path.unlink(missing_ok=True)
        return metrics(*args)

    monkeypatch.setattr(PROTOCOL, "probe_mp4", restore)
    monkeypatch.setattr(PROTOCOL, "quality_metrics", compare)
    assert_inconclusive(assess(result))


def test_tampered_candidate_cannot_be_assessed(measured):
    make, evaluate, assess, _ = measured
    candidate = make(quality=quality_entry(psnr="inf"))
    result = evaluate(candidate)
    assert result["quality_passed"] is True
    candidate.write_text(repr("diff --git a/b b/b\n"))
    with pytest.raises(ValueError, match="bound to another candidate"):
        evaluate(candidate)
    assert_inconclusive(assess(result))


@pytest.mark.parametrize("edits,reason", [
    ({"README.md": "changed\n"}, "patch_scope_violation"),
    ({"vllm_omni/a.py": "def broken(:\n"}, "patch_syntax_error"),
    ({".h3-serve.json": '{"not-allowed":"1"}\n'}, "invalid_serve_override"),
    ({"vllm_omni/a.so": "binary"}, "patch_scope_violation"),
    (None, "invalid_patch_encoding"), ({}, "patch_apply_failed"),
])
def test_static_patch_failures_are_reproduced(engine, edits, reason):
    root, repo, _, task, model, reference = engine
    settings = settings_for(task, reference, repo, model)
    candidate = root / "candidate.py"
    text = "not a literal"
    if edits is not None:
        text = repr(repo_patch(repo, edits) if edits else "diff --git a/absent b/absent\n")
    candidate.write_text(text, encoding="utf-8")
    write_json(root / "measurement/result.json", PROTOCOL.static_patch_result(candidate, reason))
    args = (task, sha(task / "optimization.py"), "assess")
    result = run_task_protocol(*args, directory=root, settings=settings,
                               execution={"status": "failed", "returncode": 2})
    assert result["status"] == "candidate_failure" and result["reason"] == reason
    with pytest.raises(ValueError, match="process status mismatch"):
        run_task_protocol(*args, directory=root, settings=settings,
                          execution={"status": "completed", "returncode": 0})


def test_static_checkout_allows_scoped_patch_and_serve_override(engine, bench):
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

    argv, effective = bench.serve_argv(
        sys.executable, engine_dir, model, 19700, backend="ascend")
    assert effective["vae-parallel-mode"] == "batch"
    assert "--enforce-eager" in argv
    assert "--vae-use-tiling" in argv
    assert argv[argv.index("--num-gpus") + 1] == "4"
    cuda_argv, _ = bench.serve_argv(
        sys.executable, engine_dir, model, 19700, overrides={}, backend="cuda")
    assert "--cache-config" in cuda_argv and "--enforce-eager" not in cuda_argv
    assert "--diffusion-offload-config" not in cuda_argv


@pytest.fixture
def cli_inputs(engine, bench, monkeypatch):
    _, _, _, _, model, _ = engine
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
        return run_record(1, name)["mp4"]

    def fake_request(port, out_path, spec, timeout=3600):
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(spec["id"].encode())
        return dict(run_record(times[spec["id"]].pop(0), spec["id"]), mp4_sha256=sha(out_path))

    monkeypatch.setattr(bench, "probe_mp4", fake_probe)
    monkeypatch.setattr(PROTOCOL, "probe_mp4", fake_probe)
    monkeypatch.setattr(bench, "run_request", fake_request)

    def fake_metric(reference, candidate, filter_name, pattern):
        if filter_name == "ssim":
            return 0.995
        return "inf" if reference == candidate or candidate.name.startswith("quality2_") else 45.

    monkeypatch.setattr(PROTOCOL, "ffmpeg_metric", fake_metric)
    return times


@pytest.fixture
def cli_service(bench, monkeypatch, cli_inputs):
    start = Mock(side_effect=lambda *a, **k: (object(), PROTOCOL.serve_defaults(k["backend"])))
    monkeypatch.setattr(bench, "start_server", start)
    monkeypatch.setattr(bench, "stop_server", lambda proc: None)
    return start, cli_inputs


@pytest.mark.parametrize("initial,retest", [
    (None, "fused_attn_score"), ("ascend_laser_attention", ""),
    ("fused_attn_score", None), ("", "ascend_laser_attention"),
])
def test_cli_ascend_and_cuda_child_environments(
        engine, bench, monkeypatch, cli_inputs, initial, retest):
    root, repo, _, _, model, _ = engine
    candidate = root / "candidate.py"
    candidate.write_text(repr(repo_patch(repo, {"vllm_omni/a.py": "VALUE = 2\n"})))
    port = 19800
    observed = []
    popen = subprocess.Popen

    def settings(env):
        return {key: env[key] for key in ASCEND_ENV if key in env}

    def launch(argv, **options):
        if argv[0] != sys.executable:
            return popen(argv, **options)  # Git
        child = settings(options["env"])
        if argv[1:3] == ["-B", "-c"]:
            observed.append(("import", child))
            return popen(argv, **options)  # Real import probe against the fixture checkout.
        assert argv[1:4] == ["-m", "vllm_omni.entrypoints.cli.main", "serve"]
        observed.append((int(argv[argv.index("--port") + 1]), child))
        return Mock(pid=1234)

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(bench, "_PROC", root)
    monkeypatch.setattr(bench, "require_free_port", lambda port: None)
    monkeypatch.setattr(bench, "_wait_ready", lambda *a: None)
    monkeypatch.setattr(bench, "stop_server", lambda proc: shutil.rmtree(proc._h3_ipc_root))
    monkeypatch.setenv("HCCL_DETERMINISTIC", "false")
    for phase, inherited, requests, ports in [
        ("reference", initial, 4, [port]),
        ("round", initial, 6, [port, port + 1]),
        ("diagnostic", initial, 1, [port]),
        ("retest", retest, 6, [port, port + 1]),
    ]:
        if inherited is None:
            monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
        else:
            monkeypatch.setenv("MINDIE_SD_FA_TYPE", inherited)
        parent = settings(os.environ)
        for backend, devices in (("ascend", NPU_DEVICES), ("cuda", GPU_DEVICES)):
            monkeypatch.setattr(bench, "device_uuids", Mock(return_value=devices))
            reference, output = root / backend / "reference", root / backend / phase
            argv = ["benchmark.py", "--repo", str(repo), "--model", str(model),
                    "--output-dir", str(output), "--port", str(port)]
            if phase != "reference":
                argv.extend(["--candidate", str(candidate), "--reference", str(reference)])
            if phase == "diagnostic":
                argv.append("--diagnostic-only")
            monkeypatch.setattr(sys, "argv", argv)
            cli_inputs.update({name: [100. if phase == "reference" else 90.] * requests
                               for name in SCENARIOS})
            observed.clear()
            assert bench.main() == 0 and not any(cli_inputs.values())
            expected = ASCEND_ENV if backend == "ascend" else parent
            assert observed == [(step, expected) for p in ports for step in ("import", p)]
            assert settings(os.environ) == parent
            doc = json.loads((reference / "reference.json").read_bytes())
            if backend == "ascend":
                assert doc["serve_env"] == ASCEND_ENV
                assert doc["workload_sha256"] == workload_digest(ASCEND_ENV)
            else:
                assert "serve_env" not in doc and doc["workload_sha256"] == workload_digest()
            if phase in ("round", "retest"):
                assert json.loads((output / "result.json").read_bytes())["eligible"]


def test_reference_and_candidate_cli_run_with_stubbed_service(
        engine, bench, monkeypatch, cli_service):
    tmp_path, repo, commit, task, model, _ = engine
    start, times = cli_service
    reference_dir = tmp_path / "frozen-reference"
    times.update({"8step": [100.0, 100.0, 100.0, 100.0],
                  "50step": [200.0, 200.0, 200.0, 200.0]})
    monkeypatch.setattr(sys, "argv", [])
    sys.argv = ["benchmark.py", "--repo", str(repo), "--model", str(model),
                "--output-dir", str(reference_dir), "--python", sys.executable]

    checkout = Mock(wraps=bench.checkout_engine)
    monkeypatch.setattr(bench, "checkout_engine", checkout)
    assert bench.main() == 0
    checkout.assert_called_once()
    assert checkout.call_args.args[:3] == (repo.resolve(), commit, b"")
    document = json.loads((reference_dir / "reference.json").read_bytes())
    assert document["e2e"] == {"8step": 100.0, "50step": 200.0}
    assert document["build"]["commit"] == commit
    assert document["devices"] == NPU_DEVICES
    assert document["serve_env"] == ASCEND_ENV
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
                "--python", sys.executable, "--target-speedup", "1.2"]
    assert bench.main() == 0
    # Reference, candidate timing and quality must all receive the device backend.
    assert [call.kwargs["backend"] for call in start.call_args_list] == ["ascend"] * 3
    result = json.loads((output / "result.json").read_bytes())
    # The independent goal must not prevent adopting a valid, smaller improvement.
    assert result["status"] == "completed" and result["verdict"] == "FAIL"
    assert result["target_met"] is False and result["eligible"] is True
    assert result["gate_ratio"] == pytest.approx(0.9)
    assert result["score"] == pytest.approx(1 / 0.9)

    settings = settings_for(task, reference_dir, repo, model, "--target-speedup", "1.2")
    assessed = PROTOCOL.assess(tmp_path, settings, {"status": "completed", "returncode": 0})
    assert assessed["status"] == "completed"
    assert assessed["score"] == pytest.approx(1 / 0.9)
    settings["target_speedup"] = 1.05
    execution = {"status": "completed", "returncode": 0}
    assert_inconclusive(PROTOCOL.assess(tmp_path, settings, execution))
    assert PROTOCOL.evaluate(output, candidate, settings)["target_met"] is True

    # A diagnostic uses both real request shapes but is never a reference or an assessment.
    separate = tmp_path / "diagnostic"
    sys.argv[sys.argv.index("--output-dir") + 1] = str(separate)
    sys.argv.append("--diagnostic-only")
    times.update({name: [5.] for name in SCENARIOS})
    assert bench.main() == 0 and not any(times.values())
    assert not (separate / "result.json").exists()
    assert not (separate / "reference.json").exists()
    assert json.loads((separate / "diagnostic.json").read_bytes()) == {
        "candidate_sha256": sha(candidate),
        "reference_sha256": sha(reference_dir / "reference.json"),
        "scenarios": SCENARIOS,
    }


@pytest.mark.parametrize("phase", ["reference", "measure", "quality", "diagnostic"])
@pytest.mark.parametrize("error", ["InfrastructureError", "ServiceStartError"])
def test_unverified_listener_blocks_workload_and_scoring(
        engine, bench, cli_service, monkeypatch, capsys, phase, error):
    root, repo, _, task, model, reference = engine
    start, times = cli_service
    output, port = root / "measurement", 19800
    argv = ["benchmark.py", "--repo", str(repo), "--model", str(model),
            "--output-dir", str(output), "--port", str(port)]
    if phase != "reference":
        settings = settings_for(task, reference, repo, model, "--port", str(port))
        candidate = root / "candidate.py"
        candidate.write_text(repr(repo_patch(repo, {"vllm_omni/a.py": "VALUE = 2\n"})))
        argv.extend(["--candidate", str(candidate), "--reference", str(reference)])
    if phase == "diagnostic":
        argv.append("--diagnostic-only")
    monkeypatch.setattr(sys, "argv", argv)

    def launch(python, engine, model, service_port, log_path, **options):
        if phase == "quality" and service_port == port:
            return object(), PROTOCOL.serve_defaults(options["backend"])
        # Even a traceback pointing to the edited line cannot establish candidate fault.
        log_path.parent.mkdir(exist_ok=True)
        log_path.write_text('Traceback (most recent call last):\n'
                            '  File "vllm_omni/a.py", line 1\nValueError: synthetic failure\n')
        raise getattr(bench, error)("unverified listener")

    start.side_effect = launch
    times.update({name: [10.] * 4 for name in SCENARIOS})
    requests = Mock(wraps=bench.run_request)
    monkeypatch.setattr(bench, "run_request", requests)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1 and "unverified listener" in capsys.readouterr().err
    quality = phase == "quality"
    ports = [call.args[3] for call in start.call_args_list]
    assert ports == ([port, port + 1] if quality else [port])
    assert [call.args[0] for call in requests.call_args_list] == ([port] * 8 if quality else [])
    for name in ("reference.json", "result.json", "quality.json", "diagnostic.json"):
        assert not (output / name).exists()
    raw = {p.name for p in (output / "raw").glob("*.json")}
    assert raw == ({f"{name}_measure.json" for name in SCENARIOS} if quality else set())
    if quality:
        gate = PROTOCOL.timing_gate(output, PROTOCOL.reference_static(reference))
        assert gate["reason"] is None and gate["speedup"] is None
    if phase != "reference":
        PROTOCOL.verify_reference(reference, settings["reference_files"])
    if phase in ("measure", "quality"):
        result = run_task_protocol(
            task, sha(task / "optimization.py"), "assess", directory=root, settings=settings,
            execution={"status": "failed", "returncode": exc.value.code})
        assert_inconclusive(result)
        assert result["reason"] == "missing_task_result" and result["quality_passed"] is None


def test_quality_pins_reference_across_alias_switch(engine, bench, monkeypatch, cli_service):
    root, repo, _, _, model, reference = engine
    alias = root / "active-reference"
    try:
        alias.symlink_to(reference, target_is_directory=True)
    except OSError:
        pytest.skip("requires directory symlinks")
    other = shutil.copytree(reference, root / "other-reference")
    with (other / "reference.json").open("ab") as stream:
        stream.write(b"\n")  # Distinguish receipts without changing the workload.
    _, times = cli_service
    for name in SCENARIOS:
        times[name] = [1.] * 6
        (other / "reference" / f"{name}_run1.mp4").write_bytes(name.encode())
    quality = bench.quality_check

    def switch(*args):
        alias.unlink()
        alias.symlink_to(other, target_is_directory=True)
        return quality(*args)

    def metrics(source, first, second):
        same = source.read_bytes() == first.read_bytes()
        return {"psnr_db": "inf" if same else 18., "ssim": 1., "determinism_psnr_db": "inf"}

    candidate, output = root / "candidate.py", root / "measurement"
    candidate.write_text("''")
    monkeypatch.setattr(bench, "quality_check", switch)
    monkeypatch.setattr(bench, "quality_metrics", metrics)
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--candidate", str(candidate),
                                     "--repo", str(repo), "--model", str(model),
                                     "--reference", str(alias), "--output-dir", str(output)])
    assert bench.main() == 2
    result = json.loads((output / "result.json").read_bytes())
    assert result["quality_passed"] is False and result["score"] is None
    assert result["reference_sha256"] == sha(reference / "reference.json")


@pytest.mark.parametrize("drift", ["malformed", "candidate", "snapshot/task.json", "engine.patch",
                                   "reference", "task_seed", "rejected_candidate",
                                   "stable_rejection"])
def test_standalone_receipt_requires_the_checked_inputs(engine, bench, monkeypatch, drift):
    root, repo, _, task, model, reference = engine
    candidate, output = root / "candidate.py", root / "measurement"
    candidate.write_text("malformed" if drift == "malformed" else "''")
    argv = ["benchmark.py", "--candidate", str(candidate), "--output-dir", str(output),
            "--repo", str(repo), "--model", str(model), "--reference", str(reference)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(bench, "require_media_tools", lambda: None)
    ref = reference / "reference.json"

    def identity(_):
        doc = json.loads(ref.read_bytes())
        if drift == "reference":
            write_json(ref, {**doc, "host": "changed-host"})
        elif drift == "task_seed":
            path = task / "task.json"
            changed = json.loads(path.read_bytes())
            changed["request"]["seed"] += 1
            write_json(path, changed)
        return {k: doc[k] for k in ("host", "devices", "model_revision", "runtime_id",
                                     "workload_sha256", "serve_env")}

    monkeypatch.setattr(bench, "reference_identity", identity)
    if drift in ("rejected_candidate", "stable_rejection"):
        candidate.write_text(repr("diff --git a/absent b/absent\n"))
        checkout = bench.checkout_engine

        def reject(*args):
            if drift == "rejected_candidate":
                candidate.write_text("''")
            return checkout(*args)

        monkeypatch.setattr(bench, "checkout_engine", reject)
        if drift == "stable_rejection":
            assert bench.main() == 2
            recorded = json.loads((output / "result.json").read_bytes())
            assert recorded == PROTOCOL.static_patch_result(candidate, "patch_apply_failed")
            return
    else:
        argv.append("--diagnostic-only")
        monkeypatch.setattr(bench, "start_server", lambda *a, **k: (object(), {}))
        monkeypatch.setattr(bench, "run_request",
                            lambda port, clip, spec: run_record(1, spec["id"]))

        def stop(_):
            if drift == "candidate":
                candidate.write_text("'changed'")
            elif drift in ("snapshot/task.json", "engine.patch"):
                (output / drift).write_text("changed")

        monkeypatch.setattr(bench, "stop_server", stop)
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1
    assert not (output / "result.json").exists()
    assert not (output / "diagnostic.json").exists()
    if drift in ("reference", "task_seed"):
        assert not output.exists()  # Reject before launching a server.


def test_device_identity_accepts_ascend_lease_in_assigned_order(monkeypatch, bench):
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
