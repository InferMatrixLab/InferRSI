"""CPU checks for the MiniMax-H3 nightly protocol under workloads/minimax_h3_nightly.

These exercise the measurement, gating and quality result paths with stubbed server and
client calls, and the real project freeze. No GPU, model, ffmpeg or device is used.
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.harness.evaluator.project import assess_project_baseline, assess_project_sequential
from tests.fixtures.campaign_intake import approved_start

REPOSITORY = Path(__file__).resolve().parents[2]
PROTOCOL = REPOSITORY / "workloads" / "minimax_h3_nightly" / "protocol"
sys.path.insert(0, str(PROTOCOL))

h3bench = importlib.import_module("h3bench")
measure = importlib.import_module("measure")
quality = importlib.import_module("quality")

IDENTITY_KEYS = ("host", "workload_sha256", "model_revision", "devices")

# The frozen project contract, reduced to what the evaluator reads.
SETTINGS = {
    "quality_command": ["{python}", "quality.py"],
    "measure_command": ["{python}", "measure.py"],
    "warmups": 0,
    "repetitions": 1,
    "metric_key": "gate_ratio",
    "metric_unit": "ratio",
    "direction": "minimize",
    "min_improvement_pct": 5.0,
    "quality_benchmark": "h3-cpu-test",
    "quality_key": "passed",
    "quality_bound": None,
    "scope": "cpu",
}


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def test_candidate_failure_is_a_result_not_infrastructure(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()

    def run_scenario(python, name, port, out_dir, tag):
        if name == "8step":
            return {"failure": "candidate_failure", "returncode": 3}
        return {"median_s": 10.0, "mean_s": 10.0, "samples_s": [10.0]}

    monkeypatch.setattr(h3bench, "model_root", lambda explicit=None: root)
    monkeypatch.setattr(h3bench, "start_server", lambda *args, **kwargs: (None, {}))
    monkeypatch.setattr(h3bench, "stop_server", lambda proc: None)
    monkeypatch.setattr(h3bench, "run_scenario", run_scenario)

    result = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "measure.py",
            "--project",
            str(tmp_path),
            "--result",
            str(result),
            "--model-root",
            str(root),
            "--no-gate",
        ],
    )

    assert measure.main() == 0
    document = json.loads(result.read_text(encoding="utf-8"))
    assert document["status"] == "candidate_failure"
    assert document["reason"] == "invalid_output_8step"
    assert document["scenarios"]["8step"]["returncode"] == 3


def measure_document(monkeypatch, tmp_path, samples, caps):
    """Run the real measure.py with a stub server/client and return its result document."""
    root = tmp_path / "model"
    root.mkdir(exist_ok=True)
    write_json(tmp_path / "reference.json",
               {"e2e": {name: 100.0 for name in h3bench.scenario_ids()}})
    caps_path = write_json(tmp_path / "caps.json", caps)
    monkeypatch.setattr(h3bench, "PROTOCOL", tmp_path)
    monkeypatch.setattr(measure, "verify_reference", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3bench, "start_server", lambda *args, **kwargs: (object(), {}))
    monkeypatch.setattr(h3bench, "stop_server", lambda server: None)
    monkeypatch.setattr(h3bench, "run_scenario",
                        lambda python, name, *args, **kwargs: {"median_s": samples[name]})
    result = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["measure.py", "--project", str(root),
                                      "--result", str(result), "--model-root", str(root),
                                      "--caps", str(caps_path)])
    assert measure.main() == 0
    return json.loads(result.read_text(encoding="utf-8"))


def write_side(directory, side, document):
    """Lay out the quality and measurement receipts the evaluator reads for one side."""
    for step, payload in (
        (f"quality-{side}", {"status": "completed", "passed": True,
                             "dataset": SETTINGS["quality_benchmark"]}),
        (f"measurement-001-{side}", document),
    ):
        target = directory / "execution" / step
        target.mkdir(parents=True)
        write_json(target / "result.json", payload)


def execution_for(side):
    steps = [f"quality-{side}", f"measurement-001-{side}"]
    return {
        "steps": [{"id": step, "status": "completed", "cleanup_verified": True}
                  for step in steps],
        "source_checks": [{"step": step, "verified": True} for step in steps],
    }


CAPS = {"8step": 0.80, "50step": 0.80}


def test_an_over_cap_incumbent_is_incomparable_not_a_pass(monkeypatch, tmp_path):
    # The reviewer's counterexample: a penalized incumbent turns a 0.0999 % gain into
    # a 99.9 % "improvement". The cap must decide eligibility first.
    incumbent = measure_document(
        monkeypatch, tmp_path, {"8step": 80.08, "50step": 80.0}, CAPS)
    assert incumbent["status"] == "candidate_failure"
    assert incumbent["violations"] == ["8step"]
    # The comparison ratio keeps its unpenalized value.
    assert incumbent["gate_ratio"] == pytest.approx(1.001)

    candidate = measure_document(
        monkeypatch, tmp_path, {"8step": 80.0, "50step": 80.0}, CAPS)
    assert candidate.get("status") != "candidate_failure"

    baseline = tmp_path / "baseline"
    write_side(baseline, "baseline", incumbent)
    rejected = assess_project_baseline(baseline, SETTINGS, execution_for("baseline"),
                                       side="baseline")
    assert rejected["verdict"] == "INCONCLUSIVE"
    assert rejected["reason"] == "baseline_check_rejected"

    # Even if it were compared, the unpenalized ratio is a 0.0999 % change, not 99.9 %.
    candidate_dir = tmp_path / "candidate"
    write_side(candidate_dir, "candidate", candidate)
    assessed = assess_project_sequential(
        candidate_dir, SETTINGS, execution_for("candidate"),
        parent_value=incumbent["gate_ratio"], initial_value=incumbent["gate_ratio"],
        cumulative_regression_limit=0.0)
    assert assessed["verdict"] == "FAIL"
    assert assessed["improvement_pct"] == pytest.approx(0.0999, abs=1e-3)


@pytest.mark.parametrize(("candidate_samples", "verdict"), [
    ({"8step": 83.0, "50step": 76.0}, "FAIL"),    # past the 8step cap
    ({"8step": 75.0, "50step": 75.0}, "PASS"),    # 6.25 % better, both compliant
])
def test_the_cap_decides_before_the_ratio(monkeypatch, tmp_path, candidate_samples, verdict):
    incumbent = measure_document(
        monkeypatch, tmp_path, {"8step": 80.0, "50step": 80.0}, CAPS)
    assert incumbent.get("status") != "candidate_failure"
    candidate = measure_document(monkeypatch, tmp_path, candidate_samples, CAPS)

    directory = tmp_path / "candidate"
    write_side(directory, "candidate", candidate)
    assessed = assess_project_sequential(
        directory, SETTINGS, execution_for("candidate"),
        parent_value=incumbent["gate_ratio"], initial_value=incumbent["gate_ratio"],
        cumulative_regression_limit=0.0)
    assert assessed["verdict"] == verdict
    if verdict == "FAIL":
        assert candidate["status"] == "candidate_failure"
        assert candidate["violations"] == ["8step"]
        assert assessed["reason"] == "candidate_check_rejected"


def test_model_revision_and_reference_bind_the_weight_bytes(monkeypatch, tmp_path):
    plain = tmp_path / "plain-model"
    plain.mkdir()
    weight = plain / "model-00001.safetensors"
    weight.write_bytes(b"a" * 4096)
    before = h3bench.model_revision(plain)
    assert before.startswith("model-tree:")
    weight.write_bytes(b"b" * 4096)      # same size, different bytes
    assert h3bench.model_revision(plain) != before

    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob = blobs / ("a" * 64)
    blob.write_bytes(b"weights")
    snapshot = tmp_path / "snapshots" / "commit-abc"
    snapshot.mkdir(parents=True)
    link = snapshot / "model.safetensors"
    try:
        link.symlink_to(Path("..") / ".." / "blobs" / blob.name)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this host")

    monkeypatch.setattr(h3bench, "device_uuids", lambda: ["GPU-0"])
    recorded = measure.reference_identity(snapshot)
    assert recorded["model_revision"].startswith("hf-snapshot:commit-abc:")
    measure.verify_reference(recorded, snapshot)

    revision = recorded["model_revision"]
    blob.write_bytes(b"WEIGHTS")         # same length and name, different bytes
    assert h3bench.model_revision(snapshot) != revision
    with pytest.raises(SystemExit):
        measure.verify_reference(recorded, snapshot)

    blob.unlink()                        # a deleted target cannot match
    with pytest.raises(SystemExit):
        measure.verify_reference(recorded, snapshot)


def test_reference_provenance_rejects_a_different_device_set(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    recorded = {
        "host": "h3-host",
        "devices": ["GPU-0", "GPU-2"],
        "workload_sha256": h3bench.workload_sha256(),
        "model_revision": root.name,
    }
    monkeypatch.setattr(
        measure, "reference_identity", lambda path: {**recorded, "devices": ["GPU-1"]}
    )

    with pytest.raises(SystemExit) as failure:
        measure.verify_reference(recorded, root)
    assert failure.value.code == 1


def test_reference_provenance_accepts_the_measured_machine(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    recorded = {
        "host": "h3-host",
        "devices": ["GPU-0", "GPU-2"],
        "workload_sha256": h3bench.workload_sha256(),
        "model_revision": root.name,
    }
    monkeypatch.setattr(measure, "reference_identity", lambda path: dict(recorded))

    measure.verify_reference(recorded, root)


def test_reference_provenance_requires_every_field():
    with pytest.raises(SystemExit) as failure:
        measure.verify_reference({"host": "h3-host"}, Path("/nonexistent"))
    assert failure.value.code == 1


DRIVER = REPOSITORY / "workloads" / "minimax_h3_nightly" / "nightly.sh"
SCOPE = "4 GPU, every scenario in workload.json, client e2e"


def driver_env(tmp_path, campaign, model, stamp):
    return {
        **os.environ,
        "H3_PROJECT": str(tmp_path / "incumbent"),
        "H3_CAMPAIGN_ROOT": str(campaign),
        "H3_PROTOCOL": str(PROTOCOL),
        "H3_PYTHON": sys.executable,
        "H3_MODEL_ROOT": str(model),
        "H3_DEVICE_SCOPE": "4xH100 NVLink",
        "H3_STAMP": stamp,
        "H3_QUALITY_TIER": "strict",
    }


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None,
                    reason="The nightly driver is a bash script")
def test_the_driver_stages_caps_then_freezes_the_reviewed_protocol(tmp_path):
    """The review must be calibrated against the staged protocol, caps included."""
    repo = tmp_path / "incumbent"
    (repo / "vllm_omni").mkdir(parents=True)
    (repo / "vllm_omni" / "__init__.py").write_text("", encoding="utf-8")
    campaign = tmp_path / "campaign"
    model = tmp_path / "model"
    model.mkdir()
    guard = write_json(tmp_path / "guard.json", {"max_age_seconds": 90000})
    stamp = "20261205-010000"
    env = driver_env(tmp_path, campaign, model, stamp)
    env["H3_REFERENCE_GUARD"] = str(guard)
    # A private source copy, so a later edit of the source cannot touch the example tree.
    source = tmp_path / "source-protocol"
    shutil.copytree(PROTOCOL, source)
    env["H3_PROTOCOL"] = str(source)

    staged_run = subprocess.run(["bash", str(DRIVER)], env=env, cwd=tmp_path,
                                capture_output=True, text=True)
    assert staged_run.returncode == 0, staged_run.stderr
    staged = campaign / f"protocol-{stamp}"
    # No accepted result yet: an empty map means every cap defaults to 1.0.
    assert json.loads((staged / "caps.json").read_text()) == {}
    assert not (campaign / f"session-{stamp}").exists()

    # The driver passes these with the literal {python} placeholder, so the review must
    # record the same argv, not a resolved interpreter path.
    measure_command = (
        '"{python}" "{protocol}/measure.py" --project "{candidate}" '
        '--result "{result}" --model-root "' + str(model) + '" '
        '--caps "{protocol}/caps.json"')
    quality_command = (
        '"{python}" "{protocol}/quality.py" --project "{candidate}" '
        '--reference "{baseline}" --result "{result}" --model-root "' + str(model) + '" '
        '--tier "strict"')
    dataset = json.loads(
        (staged / "quality-policy.json").read_text(encoding="utf-8"))["dataset"]
    argv = [
        "session", "start", "project", "--session", str(tmp_path / "calibration-session"),
        "--repo", str(repo), "--include", "vllm_omni",
        "--protocol", str(staged),
        "--instructions", str(staged / "task.md"),
        "--reference-guard", str(guard),
        "--measure-command", measure_command,
        "--quality-command", quality_command,
        "--metric-key", "gate_ratio", "--metric-unit", "ratio", "--direction", "minimize",
        "--quality-key", "passed", "--quality-benchmark", dataset, "--scope", SCOPE,
        "--min-improvement-pct", "5",
        "--warmups", "0", "--repetitions", "1", "--decision", "point",
        "--round-mode", "up_to", "--rounds", "6", "--max-minutes", "180",
        "--evaluation-timeout-seconds", "1200",
        "--python", sys.executable, "--knowledge", "on",
        "--device-scope", "4xH100 NVLink",
    ]
    invocation = approved_start(argv)
    env["H3_TARGET_REVIEW"] = invocation[invocation.index("--target-review") + 1]
    env["H3_INTAKE"] = invocation[invocation.index("--intake") + 1]

    # The review is calibrated against the staged copy. Editing the source protocol after
    # that point must not change what the launch records, or the recorded benchmark would
    # name a dataset the scoring protocol no longer uses.
    policy = json.loads((source / "quality-policy.json").read_text(encoding="utf-8"))
    policy["dataset"] = "edited-after-staging"
    write_json(source / "quality-policy.json", policy)

    started = subprocess.run(["bash", str(DRIVER)], env=env, cwd=tmp_path,
                             capture_output=True, text=True)
    assert started.returncode == 0, started.stderr
    session = campaign / f"session-{stamp}"
    assert session.is_dir()
    plan = json.loads((session / "plan.json").read_text(encoding="utf-8"))
    assert plan["evaluation_settings"]["quality_benchmark"] == dataset


def run_night(tmp_path, campaign, protocol, stamp, state):
    """Run the real driver once, with the session start CLI replaced by a stub."""
    write_json(campaign / "state.json", state)
    capture = tmp_path / "capture"
    capture.mkdir(exist_ok=True)
    stub = tmp_path / "python-stub"
    if not stub.exists():
        stub.write_text(
            "#!/usr/bin/env bash\n"
            "set -e\n"
            'if [ "$1" = "-m" ] && [ "$2" = "inferrsi" ]; then\n'
            "  shift 2\n"
            '  printf "%s\\n" "$@" > "$H3_TEST_CAPTURE/argv-$1-$2-$3"\n'
            "  exit 0\n"
            "fi\n"
            'exec "$H3_TEST_PYTHON" "$@"\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)
    env = {
        **os.environ,
        "H3_PROJECT": str(tmp_path / "incumbent"),
        "H3_CAMPAIGN_ROOT": str(campaign),
        "H3_PROTOCOL": str(protocol),
        "H3_PYTHON": str(stub),
        "H3_MODEL_ROOT": str(tmp_path / "model"),
        "H3_TARGET_REVIEW": str(tmp_path / "review.json"),
        "H3_DEVICE_SCOPE": "4xH100 NVLink",
        "H3_INTAKE": str(tmp_path / "intake.json"),
        "H3_REFERENCE_GUARD": str(tmp_path / "guard.json"),
        "H3_STAMP": stamp,
        "H3_TEST_CAPTURE": str(capture),
        "H3_TEST_PYTHON": sys.executable,
    }
    completed = subprocess.run(["bash", str(DRIVER)], env=env, cwd=tmp_path,
                               capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    return campaign / f"protocol-{stamp}"


def measure_at(monkeypatch, tmp_path, protocol_dir, caps_path, median):
    """Run measure.py against one night's frozen protocol and caps."""
    root = tmp_path / "model"
    root.mkdir(exist_ok=True)
    monkeypatch.setattr(h3bench, "PROTOCOL", protocol_dir)
    monkeypatch.setattr(measure, "verify_reference", lambda *args, **kwargs: None)
    monkeypatch.setattr(h3bench, "start_server", lambda *args, **kwargs: (object(), {}))
    monkeypatch.setattr(h3bench, "stop_server", lambda server: None)
    monkeypatch.setattr(h3bench, "run_scenario", lambda *args, **kwargs: {"median_s": median})
    result = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["measure.py", "--project", str(root),
                                      "--result", str(result), "--model-root", str(root),
                                      "--caps", str(caps_path)])
    assert measure.main() == 0
    return json.loads(result.read_text(encoding="utf-8"))


@pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None,
                    reason="The nightly driver is a bash script")
def test_two_nights_keep_their_own_caps(monkeypatch, tmp_path):
    protocol = tmp_path / "protocol"
    shutil.copytree(PROTOCOL, protocol)
    write_json(protocol / "reference.json",
               {"e2e": {name: 100.0 for name in h3bench.scenario_ids()}})
    campaign = tmp_path / "campaign"
    campaign.mkdir()

    first = run_night(tmp_path, campaign, protocol, "20261205-010000",
                      {"best": {"8step": 0.80, "50step": 0.80}})
    second = run_night(tmp_path, campaign, protocol, "20261205-020000",
                       {"best": {"8step": 0.75, "50step": 0.75}})
    third = run_night(tmp_path, campaign, protocol, "20261205-030000",
                      {"best": {"8step": 0.80, "50step": 0.80}})

    assert json.loads((first / "caps.json").read_text()) == {"8step": 0.80, "50step": 0.80}
    assert json.loads((second / "caps.json").read_text()) == {"8step": 0.75, "50step": 0.75}
    # A later state file cannot loosen the cap the driver already issued.
    assert json.loads((third / "caps.json").read_text()) == {"8step": 0.75, "50step": 0.75}

    # The first night's frozen caps still decide the same way after later nights ran,
    # and the second night decides against the cap its own run selected.
    early = measure_at(monkeypatch, tmp_path, first, first / "caps.json", 78.0)
    assert early.get("status") != "candidate_failure"
    assert early["gate_ratio"] == pytest.approx(0.975)
    late = measure_at(monkeypatch, tmp_path, second, second / "caps.json", 78.0)
    assert late["status"] == "candidate_failure"
    assert late["gate_ratio"] == pytest.approx(1.04)
    assert late["violations"] == ["50step", "8step"]


def prepare_quality(monkeypatch, tmp_path, videos):
    policy = {
        "dataset": "minimax-h3-test",
        "reference_videos": {},
        "tiers": {"strict": {"psnr_db": 40.0, "ssim": 0.99, "require_deterministic": True}},
    }
    for name, filename in videos.items():
        target = tmp_path / filename
        target.write_bytes(b"fake mp4")
        policy["reference_videos"][name] = filename
    write_json(tmp_path / "quality-policy.json", policy)
    monkeypatch.setattr(h3bench, "PROTOCOL", tmp_path)

    root = tmp_path / "model"
    root.mkdir()
    monkeypatch.setattr(h3bench, "model_root", lambda explicit=None: root)
    monkeypatch.setattr(h3bench, "start_server", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(h3bench, "stop_server", lambda proc: None)


def stub_quality_runs(monkeypatch, tmp_path):
    def run_scenario_once(python, name, port, out_dir, tag):
        output = tmp_path / f"{tag}_{name}.mp4"
        output.write_bytes(b"candidate")
        return {"mp4_run1": str(output), "samples_s": [1.0]}

    def metric(reference, candidate, filter_name, pattern):
        candidate_name = Path(candidate).name
        if "quality2_" in candidate_name:
            return float("inf")
        return 50.0 if "8step" in candidate_name else 35.0

    monkeypatch.setattr(h3bench, "run_scenario_once", run_scenario_once)
    monkeypatch.setattr(quality, "ffmpeg_metric", metric)


def test_quality_gates_every_workload_scenario(monkeypatch, tmp_path):
    prepare_quality(monkeypatch, tmp_path, {"8step": "8step.mp4", "50step": "50step.mp4"})
    stub_quality_runs(monkeypatch, tmp_path)
    result = tmp_path / "quality.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quality.py",
            "--project",
            str(tmp_path),
            "--result",
            str(result),
            "--model-root",
            str(tmp_path / "model"),
            "--tier",
            "strict",
        ],
    )

    assert quality.main() == 0
    document = json.loads(result.read_text(encoding="utf-8"))
    assert set(document["scenarios"]) == set(h3bench.scenario_ids())
    assert document["scenarios"]["8step"]["passed"] is True
    assert document["scenarios"]["50step"]["passed"] is False
    assert document["scenarios"]["50step"]["reasons"] == ["psnr_below_threshold"]
    assert document["passed"] is False


def test_quality_refuses_to_skip_a_scenario_without_a_reference_video(monkeypatch, tmp_path):
    prepare_quality(monkeypatch, tmp_path, {"8step": "8step.mp4"})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "quality.py",
            "--project",
            str(tmp_path),
            "--result",
            str(tmp_path / "quality.json"),
            "--model-root",
            str(tmp_path / "model"),
            "--tier",
            "strict",
        ],
    )

    with pytest.raises(SystemExit) as failure:
        quality.main()
    assert failure.value.code == 1
