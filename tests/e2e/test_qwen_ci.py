"""CPU coverage of Buildkite job selection and the Qwen4 benchmark driver."""

import json
import runpy
import subprocess
from pathlib import Path

import pytest
import run_qwen4_ttft as ttft
import test_direct_codex_optimization as direct

from inferrsi.benchmark.omni_http import upstream_omni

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


def test_tts_uses_rolling_image_on_dual_queue_with_separate_policy():
    rolling, _ = pipeline_for({"NIGHTLY": "1", "QWEN4_TTFT": "1"})["steps"]
    jobs = {job["key"]: job for job in rolling["steps"]}
    tts = jobs["qwen3-tts-agent-a2"]
    image = jobs["qwen-image-agent-a2"]
    assert tts["agents"]["queue"] == "910B4_2"
    assert tts["plugins"] == image["plugins"]
    assert tts["depends_on"] == image["depends_on"]
    assert tts["env"]["INFERRSI_E2E_CI_RULE"] == "qwen3-tts-a2"
    assert jobs["qwen-image-agent-a2-publish"]["depends_on"] == image["key"]
    task = json.loads((ROOT / tts["env"]["INFERRSI_TEST_AGENT_TASK"]).read_bytes())
    assert task["device"]["count"] == 2 and "upstream_pr" not in task


@pytest.mark.parametrize("drift", [None, "disabled", "duplicate", "locale", "count"])
def test_freeze_seed_tts_throughput(tmp_path, monkeypatch, drift):
    task = json.loads((ROOT / "tests/e2e/task/qwen3-tts-base-agent.json").read_bytes())
    bench = task["omni_bench"]
    params = {
        **bench["expected_params"], "eval_phase": "throughput", "max_concurrency": [8, 16, 64],
        "num_prompts": [80, 128, 64 if drift == "count" else 128],
        "seed_tts_locale": "zh" if drift == "locale" else "en", "enabled": drift != "disabled",
        "baseline": {"A3": {"mean_audio_rtf": [1, 2, 3]}},
    }
    phases = [{"eval_phase": "latency"}, {"eval_phase": "quality", "enabled": False}, params]
    if drift == "duplicate":
        phases.append(params)
    config = tmp_path / upstream_omni.CONFIGS / "test_tts.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps([{
        "test_name": "test_qwen3_tts_base", "benchmark_params": phases,
        "server_params": {"model": task["model"]["repo_id"],
                          "stage_overrides": {"1": {"other": True}}},
    }]))
    tracked = config.relative_to(tmp_path).as_posix().encode() + b"\0"
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw:
                        b"" if cmd[1] == "status" else tracked)
    frozen = tmp_path / "frozen"

    def freeze():
        upstream_omni.freeze_runner(
            tmp_path, frozen, bench["upstream_cases"], task["model"]["repo_id"],
            concurrency=bench["concurrency"], phase=bench["phase"],
            stage_overrides=bench["stage_overrides"], expected_params=bench["expected_params"],
        )

    if drift:
        with pytest.raises(ValueError, match="throughput|seed_tts_locale|num_prompts"):
            freeze()
        return
    freeze()
    case, = json.loads((frozen / "cases.json").read_bytes())
    selected, = case["benchmark_params"]
    assert selected["max_concurrency"] == [64] and selected["num_prompts"] == [128]
    assert selected["baseline"]["A3"]["mean_audio_rtf"] == [3]
    assert case["server_params"]["stage_overrides"] == {
        "0": {"devices": "0"}, "1": {"devices": "1", "other": True},
    }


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
