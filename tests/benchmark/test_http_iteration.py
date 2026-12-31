"""Exercise the packaged boundary with a CPU speech service and an upstream pytest runner."""

import difflib
import hashlib
import json
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

import pytest

from inferrsi.benchmark.registry import task_resources
from inferrsi.harness.executor._ordinary import execute_ordinary
from inferrsi.harness.executor._task_protocol import (
    TaskProtocolError,
    assess_packaged_task,
    prepare_task_protocol,
)

TTS = "qwen3-tts-npu"
OMNI = "omni-http-e2e"


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")


def _patch(name, original, new):
    lines = difflib.unified_diff(original.splitlines(True), new.splitlines(True),
                                 "a/" + name, "b/" + name)
    return repr(f"diff --git a/{name} b/{name}\n" + "".join(lines))


def _bundle(tmp_path, name):
    package = Path(str(task_resources(name)))
    source = tmp_path / "source"
    shutil.copytree(package, source, ignore=shutil.ignore_patterns("__pycache__"))
    shared = package.parents[1]
    shutil.copyfile(shared / "iteration_sources.py", source / "iteration_sources.py")
    if name == OMNI:
        for module in ("trial.py", "upstream_omni.py", "omni_server_logs.py"):
            shutil.copyfile(shared / "omni_http" / module, source / module)
    return source


def _run(root, source, arguments, candidate):
    directory = root / "attempt"
    _write(directory / "candidate.py", candidate)
    plan = {
        **prepare_task_protocol(source, root / "frozen", arguments),
        "task_source": "packaged", "python": sys.executable,
        "evaluation_prefix": [], "evaluation_timeout_seconds": 60,
    }
    execution = execute_ordinary(root, directory, plan, time.time() + 60)
    return directory, plan, execution


SYNTHESIS = '''
import struct
import time

class SynthesisModel:
    def __init__(self, model):
        self.speakers = {"ryan"}
        self.languages = {"english"}
        self.identity = {
            "runtime": {"model": "synthetic"}, "device": "cpu", "attention": "fixture",
            "runtime_source_sha256": {"model": "test"}, "dtype": "bfloat16",
            "engine_import_guard": "active", "engine_modules_loaded": [],
            "sampling": {"seed": 42},
        }

    def generate(self, payload):
        time.sleep(0.01)
        return {"pcm": struct.pack("<hh", 1, 2) * 1000, "sample_rate": 24000,
                "finish_reason": "stop", "codec_frames": 1}

    def close(self):
        pass
'''
SCORER = '''
import json, sys
from pathlib import Path

args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
scores = {"scorer_id": "synthetic"}
for side in ("baseline", "candidate"):
    report = json.loads((Path(args["--" + side]) / "result.json").read_bytes())
    scores[side] = [
        {"id": row["id"], "pcm_sha256": row["pcm_sha256"],
         "error_rate": 0, "speaker_similarity": 1, "transcript": "test"}
        for cohort in report["cohorts"] for row in cohort["requests"] + cohort["warmups"]
    ]
Path(args["--output"]).write_text(json.dumps(scores))
'''


def _tts_inputs(tmp_path):
    source = _bundle(tmp_path, TTS)
    _write(source / "inference.py", SYNTHESIS)
    _write(source / "workload.jsonl", {"input": "test", "language": "English", "voice": "Ryan"})
    _write(source / "model-assets.json", {"files": [
        {"path": "asset", "bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
    ]})
    _write(tmp_path / "model" / "asset", "x")
    _write(tmp_path / "score.py", SCORER)
    task = runpy.run_path(str(source / "benchmark.py"))
    task["prepare"](
        tmp_path / "prepared", concurrencies=[1], warmups=1, scorer_id="synthetic",
        gates={"min_improvement_pct": 0, "max_ttfa_regression_pct": 1000,
               "max_duration_change_pct": 0, "max_error_rate_increase": 0,
               "max_speaker_drop": 0},
    )
    return source, [
        "--prepared", str(tmp_path / "prepared"), "--model-path", str(tmp_path / "model"),
        "--quality-scorer", str(tmp_path / "score.py"), "--timeout-seconds", "10",
    ]


@pytest.mark.skipif(os.name != "posix", reason="The real service uses a SIGTERM shutdown")
def test_tts_service_pairs_and_independent_scorer(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    source, args = _tts_inputs(tmp_path)
    patch = _patch("inference.py", SYNTHESIS, SYNTHESIS.replace("sleep(0.01)", "sleep(0)"))
    directory, plan, execution = _run(tmp_path, source, args, patch)
    assert execution["status"] == "completed"
    result = assess_packaged_task(tmp_path, directory, plan, execution)
    assert result["quality_passed"] and result["changed"]
    assert len(result["pairs"]) == 2
    output = directory / "measurement"
    for order in ("ab", "ba"):
        receipts = json.loads((output / order / "launches.json").read_bytes())
        expected = ["baseline", "candidate"]
        assert [r["side"] for r in receipts] == (expected if order == "ab" else expected[::-1])
        for side in expected:
            assert (output / order / side / "c1-w0.wav").is_file()
    (output / "ba" / "quality.json").unlink()
    with pytest.raises(TaskProtocolError):
        assess_packaged_task(tmp_path, directory, plan, execution)


@pytest.mark.parametrize("candidate, reason", [
    ("raise RuntimeError()", "invalid_patch_encoding"),
    (_patch("baseline.py", "old\n", "new\n"), "patch_scope_violation"),
    (_patch("inference.py", SYNTHESIS, "if :\n"), "patch_syntax_error"),
])
def test_bad_submission_rejected_before_launch(tmp_path, candidate, reason):
    source, args = _tts_inputs(tmp_path)
    directory, plan, execution = _run(tmp_path, source, args, candidate)
    result = assess_packaged_task(tmp_path, directory, plan, execution)
    assert result["status"] == "candidate_failure" and result["score"] is None
    assert result["reason"] == reason
    assert set(result["evidence_files"]) == {"measurement/rejection.json"}
    _write(directory / "candidate.py", "other")
    with pytest.raises(TaskProtocolError):
        assess_packaged_task(tmp_path, directory, plan, {**execution, "returncode": True})


UPSTREAM = '''
import json, os, subprocess
from pathlib import Path

def test_observe():
    completed = subprocess.run(["vllm", "serve"], capture_output=True, check=True)
    report = {"max_concurrency": 1, "completed": 2, "failed": 0, "num_prompts": 2,
              "latency": int(completed.stdout)}
    (Path(os.environ["BENCHMARK_DIR"]) / "result_test.json").write_text(json.dumps(report))
'''


def _omni_inputs(tmp_path):
    source = _bundle(tmp_path, OMNI)
    engine = tmp_path / "snapshot" / "vllm_omni"
    _write(engine / "__init__.py", "LATENCY = 10\n")
    _write(engine / "entrypoints/cli/main.py", "import vllm_omni\nprint(vllm_omni.LATENCY)\n")
    protocol = tmp_path / "protocol"
    _write(protocol / "omni-bench.json", {
        "dataset_id": "test", "upstream_cases": ["test_case"], "repetitions": 1,
        "metrics": {"latency": "minimize"},
        "performance_gate": {"primary_metric": "latency", "max_regression_pct": 0},
    })
    runner = protocol / "upstream-omni"
    _write(runner / "pyproject.toml", "")
    _write(runner / "tests/dfx/perf/scripts/run_benchmark.py", UPSTREAM)
    _write(runner / "tests/conftest.py",
           "def pytest_addoption(parser):\n"
           "    parser.addoption('--test-config-file')\n"
           "    parser.addoption('--run-level')\n")
    _write(runner / "cases.json", [{
        "test_name": "test_case", "server_params": {"model": "fixture"},
        "benchmark_params": [{"max_concurrency": [1], "num_prompts": [2]}],
    }])
    _write(tmp_path / "model" / "asset", "x")
    return source, [
        "--model", str(tmp_path / "model"), "--protocol", str(protocol),
        "--snapshot", str(tmp_path / "snapshot"), "--timeout-seconds", "30",
    ]


@pytest.mark.skipif(os.name != "posix", reason="The upstream launch shim requires POSIX")
def test_omni_real_upstream_observer_and_replay(tmp_path):
    source, args = _omni_inputs(tmp_path)
    patch = _patch("vllm_omni/__init__.py", "LATENCY = 10\n", "LATENCY = 8\n")
    directory, plan, execution = _run(tmp_path, source, args, patch)
    assert execution["status"] == "completed"
    result = assess_packaged_task(tmp_path, directory, plan, execution)
    assert result["eligible"] and result["quality_passed"]
    assert result["score"] == pytest.approx(1.2)
    assert result["performance_gates"][0]["primary_improvement_pct"] == {"test_case.c1": 20}
    _write(tmp_path / "model" / "asset", "changed")
    with pytest.raises(TaskProtocolError):
        assess_packaged_task(tmp_path, directory, plan, execution)
