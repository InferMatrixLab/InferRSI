"""Exercise the frozen OneRec session on CPU, replacing only the device trial."""

import hashlib
import runpy
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.benchmark.registry import protocol_resources, task_resources
from inferrsi.harness.executor import TaskProtocolError, prepare_task_protocol, run_task_protocol
from tests.benchmark import test_onerec_npu_patch, test_onerec_npu_workload
from tests.benchmark.test_onerec_npu_grader import _case, _environment, _store, _write, grader
from tests.benchmark.test_onerec_npu_patch import MODIFY, RUNNER

NAME = "vllm-gr-onerec-npu"
source = test_onerec_npu_patch.source
config = test_onerec_npu_workload.config


def _trial(cmd, checkout, directory, *_, sequence, **kwargs):
    """Supply a completed device trial to the real launcher and receipt replay."""
    path, digest, slot, arm = cmd[-4:]
    plan = grader.read(Path(path))
    assert grader.source_hash(checkout) == plan["sources"][arm]
    assert kwargs["include_cleanup"] and digest == grader.sha256(Path(path))
    index, cycle = next(sequence)
    assert slot == ["001-baseline", "001-candidate", "002-candidate", "002-baseline"][index]
    patched = (
        arm == "candidate" and plan["patch_sha256"] == hashlib.sha256(MODIFY.encode()).hexdigest()
    )
    assert (checkout / RUNNER).read_bytes() == (b"VALUE = 2\n" if patched else b"VALUE = 1\n")
    raw = dict(
        uid=slot,
        slot=slot,
        start=2 * index + 1,
        end=2 * index + 2,
        init=1,
        plan_sha256=digest,
        source=plan["sources"][arm],
        env=_environment(plan),
        opts=plan["options"],
        cases={},
    )
    for batch, length in plan["shapes"]:
        key = f"b{batch}n{length}"
        latency = cycle - 50 if key == "b8n1024" else 10
        raw["cases"][key] = _case(batch, length, latency, plan["prompts"][key])
    directory.mkdir(parents=True)
    _store(directory, raw, cycle)
    receipt = dict(
        status="completed", returncode=0, cleanup_verified=True, metric=cycle, metric_error=None
    )
    _write(directory / "execution.json", receipt)
    return receipt


@pytest.fixture
def attempt(tmp_path, source, config):
    frozen = tmp_path / "frozen"
    fields = ("model", "gr_config", "prompts", "catalog", "constraint_table")
    args = ["--baseline", str(source)]
    for key in fields:
        args.extend(["--" + key.replace("_", "-"), str(config[key])])
    args.extend(
        "--warmup 1 --samples 2 --pairs 2 --timeout-seconds 60 --min-improvement-pct 1".split()
    )
    protocol = prepare_task_protocol(
        Path(str(task_resources(NAME))), frozen, args, shared_resources=protocol_resources(NAME)
    )
    assert {"artifacts.py", "metrics.py", "summary.py"} <= protocol["frozen_files"].keys()
    settings = protocol["evaluation_settings"]
    digest = protocol["frozen_files"]["optimization.py"]
    candidate, output = tmp_path / "candidate.py", tmp_path / "measurement"
    argv = run_task_protocol(
        frozen, digest, "arguments", candidate=candidate, output=output, settings=settings
    )

    def measure(change=MODIFY, second=98):
        if change is None:
            shutil.copyfile(frozen / "baseline.py", candidate)
        else:
            candidate.write_bytes(repr(change).encode())
        entry = str(frozen / "benchmark.py")
        with (
            patch.dict(sys.modules),
            patch.object(sys, "path", [str(frozen), *sys.path]),
            patch.object(sys, "argv", [entry, *argv]),
        ):
            for module in frozen.glob("*.py"):
                sys.modules.pop(module.stem, None)
            execute = partial(_trial, sequence=enumerate([100, 98, second, 100]))
            rc = runpy.run_path(entry)["main"](execute)
        assert (source / RUNNER).read_bytes() == b"VALUE = 1\n"

        def assess(code=rc):
            execution = dict(status="failed" if code else "completed", returncode=code)
            return run_task_protocol(
                frozen, digest, "assess", directory=tmp_path, settings=settings, execution=execution
            )

        return assess

    return measure


@pytest.mark.parametrize(
    ("change", "second", "reason"),
    [
        (None, 98, "no_change"),
        (MODIFY, 99, "target_not_reached"),
        (MODIFY, 98, "target_reached"),
    ],
)
def test_only_a_changed_engine_strictly_over_the_gate_is_eligible(
    tmp_path, attempt, change, second, reason
):
    assessment = attempt(change, second)()
    assert assessment["status"] == "completed" and assessment["quality_passed"] is True
    assert assessment["reason"] == reason
    accepted = reason == "target_reached"
    assert assessment["eligible"] is accepted
    assert assessment["verdict"] == ("PASS" if accepted else "FAIL")
    assert assessment["score"] == (1.0 if change is None else assessment["raw_speedup"])
    assert assessment["raw_speedup"] > 1.0
    assert assessment["candidate_sha256"] == grader.sha256(tmp_path / "candidate.py")
    assert assessment["patch_sha256"] == hashlib.sha256((change or "").encode()).hexdigest()
    files = assessment["evidence_files"]
    output = tmp_path / "measurement"
    assert files.keys() == {
        "measurement/plan.json",
        *(p.relative_to(tmp_path).as_posix() for p in output.glob("trials/*/*")),
    }
    assert all(grader.sha256(tmp_path / name) == digest for name, digest in files.items())


def test_frozen_worker_needs_no_installed_benchmark(tmp_path, attempt):
    frozen = tmp_path / "frozen"
    check = """
import sys
sys.path.insert(0, sys.argv[1])
import worker, artifacts
assert worker.atomic_write_json is artifacts.atomic_write_json
assert worker.sha256 is artifacts.sha256
"""
    subprocess.run([sys.executable, "-I", "-S", "-c", check, str(frozen)], check=True)


def test_partial_frozen_helpers_cannot_fall_back_to_installed_package(tmp_path, attempt):
    frozen = tmp_path / "frozen"
    (frozen / "metrics.py").unlink()
    with pytest.raises(ValueError, match="Incomplete frozen OneRec helpers"):
        runpy.run_path(str(frozen / "grader.py"))


@pytest.mark.parametrize("name", ["artifacts.py", "metrics.py", "summary.py"])
def test_replay_pins_frozen_helpers(tmp_path, attempt, name):
    assess = attempt()
    helper = tmp_path / "frozen" / name
    plan = grader.read(tmp_path / "measurement" / "plan.json")
    assert plan["protocol"] == grader.protocol()
    assert plan["protocol"][name] == grader.sha256(helper)
    helper.write_bytes(helper.read_bytes() + b"\n")
    with pytest.raises(TaskProtocolError, match="Frozen plan changed"):
        assess()


def test_replay_rejects_a_different_candidate(tmp_path, attempt):
    assess = attempt()
    (tmp_path / "candidate.py").write_bytes(repr(MODIFY).encode() + b"\n")
    with pytest.raises(TaskProtocolError, match="Frozen plan changed"):
        assess()


def test_replay_rejects_a_changed_input(config, attempt):
    assess = attempt()
    _write(config["prompts"], {"prompts": [[45, 56]]})
    with pytest.raises(TaskProtocolError, match="Frozen plan changed"):
        assess()


def test_replay_rejects_a_valid_archive_from_the_wrong_slot(tmp_path, attempt):
    assess = attempt()
    trials = tmp_path / "measurement/trials"
    for name in ("observations.json.gz", "result.json"):
        shutil.copyfile(trials / "001-candidate" / name, trials / "002-candidate" / name)
    with pytest.raises(TaskProtocolError, match="Wrong trial identity"):
        assess()


def test_faster_candidate_with_different_scores_is_ineligible(tmp_path, attempt):
    assess = attempt()
    slot = tmp_path / "measurement/trials/001-candidate"
    raw = grader.read(slot / "observations.json.gz")
    raw["cases"]["b1n128"]["samples"][0]["ranked"][0][0][1] -= 0.25
    _store(slot, raw, 98)
    result = assess()
    assert result["status"] == "candidate_failure" and result["reason"] == "quality_mismatch"
    assert result["score"] is None and result["eligible"] is False


def test_incomplete_execution_cannot_win(tmp_path, attempt):
    assess = attempt()
    result = assess(2)
    assert result["status"] == "infrastructure_failure" and result["score"] is None
    (tmp_path / "measurement/trials/002-baseline/execution.json").unlink()
    with pytest.raises(TaskProtocolError, match="execution.json"):
        assess()


def test_rejection_requires_the_matching_receipt(tmp_path, attempt):
    assess = attempt("not a git patch")
    assert assess()["status"] == "candidate_failure"
    _write(tmp_path / "measurement/rejection.json", {"reason": "another_failure"})
    assert assess()["status"] == "infrastructure_failure"


@pytest.mark.parametrize("fault", ["fallback", "compensated", "missing"])
def test_native_session_graph_failure_or_incomplete_proof(tmp_path, attempt, fault):
    assess = attempt()
    slot = tmp_path / "measurement/trials/001-candidate"
    raw = grader.read(slot / "observations.json.gz")
    case = raw["cases"]["b1n128"]
    if fault == "fallback":
        case["samples"][-1]["graph_after"]["fallbacks"] = 1
        case["after"]["fallbacks"] = 1
    elif fault == "compensated":
        case["samples"][0]["graph_after"]["replays"]["TND"] -= 1
    else:
        del case["samples"][0]["graph_after"]
    _store(slot, raw, 98)
    if fault == "missing":
        with pytest.raises(TaskProtocolError, match="Missing graph snapshot"):
            assess()
        return
    result = assess()
    assert result["verdict"] == "FAIL" and result["status"] == "candidate_failure"
    assert result["quality_passed"] is True and result["graph_passed"] is False
    assert result["reason"] == "graph_mismatch" and result["eligible"] is False
    assert result["score"] is None and result["raw_speedup"] is None


def test_baseline_only_retest_cannot_blame_a_candidate(tmp_path, attempt):
    assess = attempt(None)
    slot = tmp_path / "measurement/trials/002-candidate"
    raw = grader.read(slot / "observations.json.gz")
    raw["cases"]["b4n128"]["samples"][0]["ranked"][0][1][1] += 1e-5
    _store(slot, raw, 98)
    with pytest.raises(TaskProtocolError, match="Unstable baseline: 002-candidate"):
        assess()
