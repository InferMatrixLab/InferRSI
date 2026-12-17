"""CPU coverage of Buildkite job selection and the Qwen4 benchmark driver."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest
import run_qwen4_ttft as ttft
import test_direct_codex_optimization as direct

ROOT = Path(__file__).resolve().parents[2]
pipeline_for = runpy.run_path(str(ROOT / ".buildkite/upload_pipeline.py"))["pipeline_for"]


def test_weak_direct_uses_pinned_image_and_reaches_authorization(monkeypatch, tmp_path):
    groups = pipeline_for({"NIGHTLY": "1"})["steps"]
    jobs = {job["key"]: job for group in groups for job in group["steps"]}
    normal = jobs["qwen-image-direct-codex-a2"]
    weak = jobs["qwen-image-direct-codex-weak-a2"]
    assert weak["plugins"] == normal["plugins"]
    assert weak["command"] == normal["command"]
    model = jobs["qwen-image-rsi-test-weak-a2"]["env"]["INFERRSI_CODEX_MODEL"]
    assert weak["env"] == {**normal["env"], "INFERRSI_CODEX_MODEL": model}
    monkeypatch.setenv("BUILDKITE", "true")
    monkeypatch.setenv("BUILDKITE_STEP_KEY", weak["key"])
    monkeypatch.setenv("DIRECT_CODEX", "1")
    monkeypatch.delenv("INFERRSI_E2E_OMNI_COMMIT", raising=False)
    monkeypatch.setattr(direct, "_git", lambda *_: b"a" * 40)
    with pytest.raises(ValueError, match="fixed vLLM-Omni"):
        direct.test_direct_codex_optimization(tmp_path, monkeypatch)


def test_qwen4_joins_rsi_test_without_requiring_an_omni_build():
    nightly = pipeline_for({"NIGHTLY": "1"})
    assert "QWEN4_TTFT_IMAGE" not in str(nightly)
    groups = pipeline_for({"QWEN4_TTFT": "1", "NIGHTLY": "1"})["steps"]
    assert len(groups) == len(nightly["steps"]) == 2
    rsi = next(group for group in groups if group["group"] == "RSI Test")
    job, = [step for step in rsi["steps"] if step["key"] == "qwen4-35b-ttft-a2"]
    assert job["agents"]["queue"] == "910B4_2"
    assert job["depends_on"] == "upload-nightly-pipeline"
    assert "secrets" not in job


@pytest.mark.parametrize("paired", [False, True])
def test_qwen4_runs_real_prepare_and_checks_each_baseline(tmp_path, monkeypatch, paired):
    env = {
        "QWEN4_TTFT_IMAGE": "example.invalid/test@sha256:" + "a" * 64,
        "QWEN4_TTFT_REPO": str(tmp_path),
        "QWEN4_TTFT_MODEL": str(tmp_path),
        "QWEN4_TTFT_COMMIT": "b" * 40,
        "QWEN4_TTFT_MIN_GAIN_PCT": "3",
    }
    if paired:
        env["QWEN4_TTFT_CANDIDATE"] = str(tmp_path / "candidate")
        (tmp_path / "candidate").mkdir()
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.setattr(subprocess, "check_output", lambda args, **kw:
                        env["QWEN4_TTFT_COMMIT"] if "rev-parse" in args else b"")
    real_run = subprocess.run
    actions = []
    trials = []

    def run(args, **kwargs):
        action = args[6]
        actions.append(action)
        if action == "prepare":
            return real_run(args, **kwargs)
        if action == "assess":
            for flag, expected in (("--baseline", ("0-baseline", "3-baseline")),
                                   ("--candidate", ("1-candidate", "2-candidate"))):
                pos = args.index(flag) + 1
                assert tuple(Path(p).name for p in args[pos:pos + 2]) == expected
                pos = args.index(flag + "-identity") + 1
                assert tuple(Path(p).stem for p in args[pos:pos + 2]) == expected
        return subprocess.CompletedProcess(args, 0, json.dumps({"verdict": "PASS"}))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(ttft, "measure", lambda p, s, m, t, i: trials.append(t.name))
    report = {}
    ttft.run(tmp_path, report, env)
    assert actions == ["prepare", "verify-baseline"] + (
        ["verify-baseline", "assess"] if paired else []
    )
    assert trials == ["0-baseline"] + (
        ["1-candidate", "2-candidate", "3-baseline"] if paired else []
    )
    if paired:
        assert report["verdict"] == "PASS"
    else:
        assert report["status"] == "baseline_verified"


def test_qwen4_stops_server_on_collection_error(tmp_path, monkeypatch):
    (tmp_path / "task.json").write_text(json.dumps({
        "hardware_profiles": {"a2": {"served_model_name": "fake"}},
    }))
    identity = tmp_path / "identity.json"
    identity.touch()
    calls = []

    class Server:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def terminate(self):
            calls.append("stop")

        def wait(self, timeout):
            calls.append("wait")

    def fail(args, **kwargs):
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: Server())
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        ttft.measure(tmp_path, tmp_path, tmp_path, tmp_path, identity)
    assert calls == ["stop", "wait"]
