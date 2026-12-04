"""CPU checks for the MiniMax-H3 nightly protocol under examples/minimax_h3_nightly.

These exercise the measurement and quality result paths with stubbed server and client
calls. No GPU, model, ffmpeg or device is used.
"""

import importlib
import json
import sys
from pathlib import Path

import pytest

PROTOCOL = Path(__file__).resolve().parents[2] / "examples" / "minimax_h3_nightly" / "protocol"
sys.path.insert(0, str(PROTOCOL))

h3bench = importlib.import_module("h3bench")
measure = importlib.import_module("measure")
quality = importlib.import_module("quality")

IDENTITY_KEYS = ("host", "gpus", "workload_sha256", "model_index_sha256")


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def test_candidate_failure_is_a_result_not_infrastructure(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    write_json(root / "model_index.json", {"model": "MiniMax-H3"})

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


def test_reference_provenance_rejects_a_different_device_set(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    write_json(root / "model_index.json", {"model": "MiniMax-H3"})
    recorded = {
        "host": "h3-host",
        "gpus": ["H100", "H100"],
        "workload_sha256": h3bench.workload_sha256(),
        "model_index_sha256": h3bench.sha256_file(root / "model_index.json"),
    }
    monkeypatch.setattr(
        measure, "reference_identity", lambda path: {**recorded, "gpus": ["B200", "B200"]}
    )

    with pytest.raises(SystemExit) as failure:
        measure.verify_reference(recorded, root)
    assert failure.value.code == 1


def test_reference_provenance_accepts_the_measured_machine(monkeypatch, tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    write_json(root / "model_index.json", {"model": "MiniMax-H3"})
    recorded = {
        "host": "h3-host",
        "gpus": ["H100", "H100"],
        "workload_sha256": h3bench.workload_sha256(),
        "model_index_sha256": h3bench.sha256_file(root / "model_index.json"),
    }
    monkeypatch.setattr(measure, "reference_identity", lambda path: dict(recorded))

    measure.verify_reference(recorded, root)


def test_reference_provenance_requires_every_field():
    with pytest.raises(SystemExit) as failure:
        measure.verify_reference({"host": "h3-host"}, Path("/nonexistent"))
    assert failure.value.code == 1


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
