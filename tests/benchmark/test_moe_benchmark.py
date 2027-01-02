"""No-device contract tests; these do not claim NPU performance acceptance."""

import copy
import errno
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from inferrsi.benchmark.metrics import read_metric
from inferrsi.harness.executor.trials.external import execute_trial
from tests.benchmark.engineering_task_support import load_task_module

moe = load_task_module("moe-forward-npu", "benchmark")
# #412 R3: worker cleanup moved from the sibling processes.py into benchmark.py.
_moe_processes = moe


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def fixture_run(tmp_path):
    """A hand-authored two-case transcript with one timed sample per label.

    Rank 0 takes 10/5ms and rank 1 takes 12/6ms. The expected score is 2,
    and suite latency is 6, using rank MAX rather than rank-0 latency.
    """
    task = {"cases": [{"id": "timed", "measured": True, "rank_tokens": [2, 2]},
                      {"id": "edge", "measured": False, "rank_tokens": [0, 1]}],
            "tolerance": {"nrmse": 0.01},
            "measurement": {"warmups": 0, "samples_per_pair": 1}}
    _write(tmp_path / "task/task.json", task)
    cases = [{"id": "timed", "baseline_median_ms": 12.0, "candidate_median_ms": 6.0,
              "speedup": 2.0, "samples_ms": {"baseline": [12.0], "candidate": [6.0]}}]
    summary = {"completed": True, "correctness": "PASS", "cases": cases, "speedup": 2.0,
               "aggregation": "geometric_mean_case_speedups",
               "measurement_protocol":
                   "shape-matched-different-values-warmup-both-labels-before-paired-timing",
               "metrics": {"suite_latency_ms": 6.0}}
    ranks = []
    for rank in (0, 1):
        calls = []

        def add_calls(case, seed, phase, pair=None, sample=None):
            for label in ("baseline", "candidate"):
                calls.append({"case_id": case, "seed": seed, "label": label, "phase": phase,
                              "variant": "shape_warmup" if phase == "shape_warmup" else "standard",
                              "pair": pair, "sample": sample,
                              "included_in_score": phase == "measurement"})

        add_calls("timed", 100000, "correctness")
        add_calls("timed", 100001, "correctness")
        add_calls("timed", 100100, "shape_warmup", 0, 0)
        add_calls("timed", 100100, "measurement", 0, 0)
        add_calls("edge", 110000, "correctness")
        add_calls("edge", 110001, "correctness")
        samples = []
        for call in calls:
            latency = (10.0 + 2 * rank) / (2 if call["label"] == "candidate" else 1)
            data = f"{rank}-{call['seed']}-{call['variant']}".encode()
            if rank == 0 and call["case_id"] == "edge":
                data = b""
            call.update(all_ranks_correct=True, local_elapsed_ms=latency,
                        input_sha256=hashlib.sha256(data).hexdigest(),
                        checks={"shape_dtype_device": True, "finite": True, "values": True,
                                "nrmse_pass": True, "input_parameters_preserved": True,
                                "nrmse": 0.0, "max_abs_error": 0.0})
            if call["included_in_score"]:
                sample = {k: call[k] for k in ("case_id", "seed", "label", "pair", "sample",
                                               "local_elapsed_ms", "input_sha256")}
                sample["slowest_rank_elapsed_ms"] = 6.0 if call["label"] == "candidate" else 12.0
                samples.append(sample)
        record = {"rank": rank, "completed": True, "correctness": "PASS", "phase": "completed",
                  "calls": calls, "samples": samples, "cases": cases, "speedup": 2.0}
        ranks.append(record)
        _write(tmp_path / f"results/rank-{rank}.json", record)
    _write(tmp_path / "results/summary.json", summary)
    _write(tmp_path / "execution/result.json", summary)
    execution = {"status": "completed", "returncode": 0, "metric": 6.0, "metric_error": None}
    identity = moe._hashes(tmp_path, ["task/task.json"])
    return tmp_path, task, ranks, summary, execution, identity


def _adjudicate(fixture_run, **changes):
    root, _, _, _, execution, identity = fixture_run
    execution = {**execution, **changes}
    return moe._adjudicate(root, execution, {"verified": True}, identity, 1)


def test_complete_two_rank_result_is_recomputed(fixture_run):
    root = fixture_run[0]
    before = (root / "results/rank-0.json").read_bytes()
    result = _adjudicate(fixture_run)
    assert result["completed"] and result["correctness"] == "PASS"
    assert result["speedup"] == 2.0 and result["metrics"]["suite_latency_ms"] == 6.0
    assert (root / "results/rank-0.json").read_bytes() == before


def _check_unscored(fixture_run, rank):
    root, _, ranks, *_ = fixture_run
    _write(root / f"results/rank-{rank}.json", ranks[rank])
    result = _adjudicate(fixture_run)
    assert result["status"] == "infrastructure_failure"
    assert result["correctness"] == "INCONCLUSIVE"
    assert result["round_consumed"] is True
    assert result["speedup"] is None and result["metrics"] == {}
    return result["error"]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("change", [
    "different_input", "warmup_reused", "late_warmup", "flipped_warmup", "flipped_samples",
    "swapped_seeds", "wrong_variant", "bool_pair", "float_seed", "bool_sample",
])
def test_paired_forward_evidence_must_follow_the_grader(fixture_run, rank, change):
    record = fixture_run[2][rank]
    calls, samples = record["calls"], record["samples"]
    if change == "different_input":
        # The sample still agrees with its own call. Only its partner disagrees.
        calls[7]["input_sha256"] = samples[1]["input_sha256"] = "a" * 64
    elif change == "warmup_reused":
        for warm in calls[4:6]:
            warm["input_sha256"] = calls[6]["input_sha256"]
    elif change == "late_warmup":
        calls[4:8] = calls[6:8] + calls[4:6]
    elif change == "flipped_warmup":
        calls[4], calls[5] = calls[5], calls[4]
    elif change == "flipped_samples":
        samples.reverse()
    elif change == "swapped_seeds":
        calls[:4] = calls[2:4] + calls[:2]
    elif change == "wrong_variant":
        calls[4]["variant"] = "standard"
    elif change == "bool_pair":
        calls[6]["pair"] = False
    elif change == "float_seed":
        calls[0]["seed"] = float(calls[0]["seed"])
    elif change == "bool_sample":
        samples[1]["sample"] = False
    assert _check_unscored(fixture_run, rank)


@pytest.mark.parametrize("digest", [
    None, False, "a" * 63, "A" * 64, "x" * 64, "a" * 64 + "\n", hashlib.sha256(b"").hexdigest(),
])
def test_even_matching_nonempty_inputs_need_valid_digests(fixture_run, digest):
    for call in fixture_run[2][0]["calls"][:2]:
        call["input_sha256"] = digest
    assert "input" in _check_unscored(fixture_run, 0).lower()


@pytest.mark.parametrize("rank", [0, 1])
def test_only_zero_token_inputs_may_repeat(fixture_run, rank):
    # Like the frozen pack, only a correctness case can have an empty rank.
    calls = fixture_run[2][rank]["calls"]
    if rank == 0:
        for call in calls[-2:]:
            call["input_sha256"] = "a" * 64
    else:
        for call in calls[-2:]:
            call["input_sha256"] = calls[-4]["input_sha256"]
    assert "input" in _check_unscored(fixture_run, rank).lower()


@pytest.mark.parametrize("field", ["nrmse", "max_abs_error"])
@pytest.mark.parametrize("value", [None, True, -0.01, "0", math.nan, math.inf, 10**400])
def test_numeric_errors_must_support_the_pass_flags(fixture_run, field, value):
    fixture_run[2][1]["calls"][4]["checks"][field] = value
    assert _check_unscored(fixture_run, 1)


@pytest.mark.parametrize("field", ["nrmse", "max_abs_error"])
def test_correctness_only_calls_also_need_both_errors(fixture_run, field):
    del fixture_run[2][0]["calls"][-1]["checks"][field]
    assert field in _check_unscored(fixture_run, 0)


def test_input_freshness_is_local_to_each_case_and_rank(fixture_run):
    root, _, ranks, *_ = fixture_run
    # Equal digests outside the same rank and case are not proof of reuse.
    other_rank = ranks[0]["calls"][0]["input_sha256"]
    for call in ranks[1]["calls"][:2] + ranks[1]["calls"][-2:]:
        call["input_sha256"] = other_rank
    _write(root / "results/rank-1.json", ranks[1])
    assert _adjudicate(fixture_run)["speedup"] == 2.0


def test_only_nrmse_has_an_absolute_ceiling(fixture_run):
    root, task, ranks, *_ = fixture_run
    checks = ranks[1]["calls"][7]["checks"]
    limit = task["tolerance"]["nrmse"]
    checks.update(nrmse=limit, max_abs_error=0.1)
    _write(root / "results/rank-1.json", ranks[1])
    assert _adjudicate(fixture_run)["speedup"] == 2.0
    checks["nrmse"] = math.nextafter(limit, math.inf)
    assert "nrmse" in _check_unscored(fixture_run, 1).lower()


@pytest.mark.parametrize("status,returncode", [("timeout", 0), ("failed", 2), ("cancelled", -9)])
def test_failed_execution_cannot_reuse_successful_summary(fixture_run, status, returncode):
    result = _adjudicate(fixture_run, status=status, returncode=returncode)
    assert not result["completed"] and result["correctness"] == "INCONCLUSIVE"
    assert result["speedup"] is None and result["metrics"] == {}


@pytest.mark.parametrize("change", ["missing_rank", "duplicate_rank", "missing_call", "bad_check",
                                    "duplicate_sample", "wrong_max", "wrong_summary"])
def test_incomplete_or_inconsistent_evidence_has_no_score(fixture_run, change):
    root, _, ranks, summary, _, _ = fixture_run
    if change == "missing_rank":
        (root / "results/rank-1.json").unlink()
    elif change == "wrong_summary":
        summary["speedup"] = 99
        _write(root / "results/summary.json", summary)
    else:
        record = copy.deepcopy(ranks[1])
        if change == "duplicate_rank":
            record["rank"] = 0
        elif change == "missing_call":
            record["calls"].pop(0)
        elif change == "bad_check":
            record["calls"][0]["checks"]["finite"] = False
        elif change == "duplicate_sample":
            record["samples"].append(record["samples"][0])
        elif change == "wrong_max":
            record["samples"][0]["slowest_rank_elapsed_ms"] = 10.0
        _write(root / "results/rank-1.json", record)
    result = _adjudicate(fixture_run)
    assert not result["completed"] and result["speedup"] is None


@pytest.mark.parametrize("phase,kind,expected", [
    ("candidate_import", "", "FAIL"), ("candidate_measurement", "", "FAIL"),
    ("trusted_output_validation", "candidate_invalid_output", "FAIL"),
    ("baseline_import", "", "INCONCLUSIVE"),
    ("trusted_output_validation", "baseline_invalid_output", "INCONCLUSIVE"),
])
def test_candidate_failure_is_not_an_infrastructure_retry(fixture_run, phase, kind, expected):
    root, _, ranks, _, _, _ = fixture_run
    ranks[0].update(completed=False, calls=[], phase="trusted_rank_alignment_failure")
    _write(root / "results/rank-0.json", ranks[0])
    ranks[1].update(completed=False, correctness="INCONCLUSIVE", phase=phase, failure_kind=kind,
                    calls=[])
    _write(root / "results/rank-1.json", ranks[1])
    result = _adjudicate(fixture_run, status="failed", returncode=2)
    assert result["correctness"] == expected and result["speedup"] is None
    assert result["round_consumed"] is (expected == "FAIL")


def test_invalid_candidate_output_may_have_null_errors(fixture_run):
    root, _, ranks, *_ = fixture_run
    record = ranks[1]
    record.update(completed=False, correctness="FAIL", phase="trusted_output_validation",
                  failure_kind="candidate_invalid_output", samples=[], calls=record["calls"][:2])
    call = record["calls"][-1]
    call["all_ranks_correct"] = False
    call["checks"].update(shape_dtype_device=False, nrmse=None, max_abs_error=None)
    del call["checks"]["nrmse_pass"]
    _write(root / "results/rank-1.json", record)
    result = _adjudicate(fixture_run, status="failed", returncode=2)
    assert result["status"] == "candidate_failure" and result["correctness"] == "FAIL"
    assert result["round_consumed"] is True and result["speedup"] is None


def test_cleanup_failure_does_not_erase_consumed_candidate(fixture_run):
    root, _, ranks, _, execution, identity = fixture_run
    ranks[1].update(completed=False, phase="candidate_import", error="candidate exception")
    _write(root / "results/rank-1.json", ranks[1])
    result = moe._adjudicate(root, execution, {"verified": False}, identity, 1)
    assert result["round_consumed"] and result["correctness"] == "FAIL"
    assert not result["completed"] and result["speedup"] is None
    assert "cleanup" in result["error"]


@pytest.mark.parametrize("rank", [0, 1])
def test_malformed_peer_does_not_erase_consumed_candidate(fixture_run, rank):
    root = fixture_run[0]
    (root / f"results/rank-{rank}.json").write_text("{")
    result = _adjudicate(fixture_run, status="timeout", returncode=None)
    assert result["round_consumed"] and result["status"] == "infrastructure_failure"
    assert not result["completed"] and result["speedup"] is None


@pytest.mark.parametrize("status,exit_code", [("infrastructure_failure", 1),
                                             ("candidate_failure", 2)])
def test_exit_status_is_separate_from_consumed_attempt(monkeypatch, status, exit_code):
    monkeypatch.setattr(moe, "evaluate", lambda *args, **kwargs: {
        "status": status, "completed": False, "round_consumed": True})
    assert moe.main(["--candidate", "candidate.py", "--output-dir", "new-run",
                     "--pairs", "2", "--timeout-seconds", "10"]) == exit_code


def test_source_drift_and_failed_cleanup_invalidate_score(fixture_run):
    root, _, _, _, execution, identity = fixture_run
    result = moe._adjudicate(root, execution, {"verified": False}, identity, 1)
    assert result["speedup"] is None and not result["completed"]
    (root / "task/task.json").write_text("{}")
    result = _adjudicate(fixture_run)
    assert result["speedup"] is None and "changed" in result["error"]


@pytest.mark.parametrize("pairs,timeout", [(0, 10), (-1, 10), (True, 10), (1.5, 10),
                                         (1, 0), (1, -1), (1, float("nan")),
                                         (1, float("inf"))])
def test_invalid_limits_fail_before_output_creation(tmp_path, pairs, timeout):
    candidate = tmp_path / "implementation.py"
    candidate.write_text("def compute(*a, **kw): pass\n")
    with pytest.raises(ValueError):
        moe.evaluate(candidate, tmp_path / "run", pairs=pairs, timeout_seconds=timeout,
                     execute_trial=execute_trial)
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("visible", ["", "0", "0,0", "2,", "0,1,2", "bad,1"])
def test_bad_device_allocation_rejected_without_launch(tmp_path, monkeypatch, visible):
    candidate = tmp_path / "implementation.py"
    candidate.write_text("def compute(*a, **kw): pass\n")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: "")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", visible)
    with pytest.raises(ValueError, match="NPUs|VISIBLE"):
        moe.evaluate(candidate, tmp_path / "run", pairs=1, timeout_seconds=10,
                     execute_trial=execute_trial)
    assert not (tmp_path / "run").exists()


def test_existing_output_is_never_overwritten(tmp_path):
    candidate = tmp_path / "implementation.py"
    candidate.write_text("candidate evidence")
    with pytest.raises(FileExistsError):
        moe.evaluate(candidate, tmp_path, pairs=1, timeout_seconds=10,
                     execute_trial=execute_trial)
    assert candidate.read_text() == "candidate evidence"


def test_evaluate_freezes_input_uses_executor_and_retains_failure(tmp_path, monkeypatch):
    candidate = tmp_path / "implementation.py"
    candidate.write_text("raise RuntimeError('candidate import failed')\n")
    output = tmp_path / "run"
    monkeypatch.setattr(moe, "_preflight", lambda *args: None)
    monkeypatch.setattr(moe, "cleanup", lambda token: {"verified": True})
    before = time.monotonic()

    def execute(command, cwd, trial, deadline, metric_key, *, metric):
        assert cwd == output and trial == output / "execution"
        assert before < deadline <= time.monotonic() + 10
        assert metric_key == "metrics.suite_latency_ms" and metric is read_metric
        assert command[:2] == (sys.executable, "-B")
        identity = json.loads((output / "identity.json").read_text())
        assert moe._hashes(output, identity) == identity
        assert (output / "candidate/implementation.py").read_bytes() == candidate.read_bytes()
        _write(output / "results/rank-0.json", {
            "rank": 0, "phase": "candidate_import", "completed": False,
            "correctness": "INCONCLUSIVE", "error": "candidate import failed"})
        return {"status": "failed", "returncode": 2, "metric": None}

    result = moe.evaluate(candidate, output, pairs=2, timeout_seconds=10, execute_trial=execute)
    assert result["status"] == "candidate_failure" and result["round_consumed"]
    assert result["speedup"] is None
    assert json.loads((output / "result.json").read_text()) == result


def test_resources_stage_without_importing_candidate_or_device(tmp_path):
    candidate = tmp_path / "implementation.py"
    candidate.write_text("raise RuntimeError('must not import while staging')\n")
    output = tmp_path / "run"
    identity = moe._prepare(candidate, output, 2)
    task = json.loads((output / "task/task.json").read_text())
    assert task["world_size"] == 2 and task["num_experts"] == 8
    assert len(task["cases"]) == 7 and sum(c["measured"] for c in task["cases"]) == 3
    assert task["tolerance"] == {"atol": 0.03, "rtol": 0.03, "nrmse": 0.01, "frozen": True}
    assert moe._hashes(output, identity) == identity
    assert (output / "candidate/implementation.py").read_bytes() == candidate.read_bytes()
    assert json.loads((output / "request.json").read_text()) == {"repetitions": 2}


@pytest.mark.skipif(sys.platform != "linux", reason="MoE torchrun process lifecycle requires Linux")
def test_frozen_launcher_uses_generic_executor_and_fake_torchrun(tmp_path, monkeypatch):
    """Exercise the relocated launcher without importing torch or using a device."""
    candidate = tmp_path / "candidate.py"
    candidate.write_text("raise RuntimeError('fake torchrun must not import candidate')\n")
    output, receipt = tmp_path / "run", tmp_path / "torchrun-receipt.json"
    fake = tmp_path / "fake-runtime"
    distributed = fake / "torch" / "distributed"
    distributed.mkdir(parents=True)
    (fake / "torch" / "__init__.py").write_text("")
    (distributed / "__init__.py").write_text("")
    (distributed / "run.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        f"marker = os.environ.get({_moe_processes.MARKER!r})\n"
        "Path(os.environ['INFERRSI_FAKE_TORCHRUN_RECEIPT']).write_text(\n"
        "    json.dumps({'marker': marker, 'argv': sys.argv}))\n"
        "Path(os.environ['INFERRSI_RESULT_PATH']).write_text(\n"
        "    json.dumps({'metrics': {'suite_latency_ms': 1.0}}))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PYTHONPATH", str(fake) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("INFERRSI_FAKE_TORCHRUN_RECEIPT", str(receipt))
    monkeypatch.delenv(_moe_processes.MARKER, raising=False)
    monkeypatch.setattr(moe, "_preflight", lambda *args: None)
    monkeypatch.setattr(moe, "cleanup", lambda token: {"verified": True})
    result = moe.evaluate(candidate, output, pairs=1, timeout_seconds=20,
                          execute_trial=execute_trial)
    assert result["execution"]["status"] == "completed"
    assert result["execution"]["returncode"] == 0
    probe = json.loads(receipt.read_text())
    assert probe["marker"] and len(probe["marker"]) == 32
    assert "--nproc-per-node=2" in probe["argv"]
    assert probe["argv"][-2:] == ["--run-dir", str(output)]
    assert _moe_processes.MARKER not in os.environ
    # A completed process with no real rank samples cannot produce a valid score.
    assert result["status"] == "infrastructure_failure" and result["speedup"] is None


def _fake_proc_entry(proc, pid, marker, *, state="S", start_ticks=123):
    entry = proc / str(pid)
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "environ").write_bytes((_moe_processes.MARKER + "=" + marker + "\0").encode())
    fields = [state] + ["0"] * 18 + [str(start_ticks)]
    (entry / "stat").write_text(f"{pid} (python) " + " ".join(fields))
    return entry


def test_exact_marker_and_zombie_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getuid", lambda: (tmp_path.stat().st_uid), raising=False)
    _fake_proc_entry(tmp_path, "self", "", start_ticks=100)
    for pid, marker, state in ((111, "token", "S"), (222, "other", "S"), (333, "token", "Z")):
        _fake_proc_entry(tmp_path, pid, marker, state=state)
    assert _moe_processes._members("token", tmp_path) == [{"pid": 111, "start_ticks": 123}]


@pytest.mark.parametrize("start_ticks,verified", [(99, True), (100, False), (101, False)])
def test_unreadable_environment_only_excludes_strictly_older_process(
    tmp_path, monkeypatch, start_ticks, verified
):
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    _fake_proc_entry(tmp_path, "self", "", start_ticks=100)
    entry = _fake_proc_entry(tmp_path, 111, "other", start_ticks=start_ticks)
    read_bytes = Path.read_bytes

    def unreadable(path):
        if path == entry / "environ":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return read_bytes(path)

    members = _moe_processes._members
    monkeypatch.setattr(Path, "read_bytes", unreadable)
    monkeypatch.setattr(_moe_processes, "_members",
                        lambda token, **kw: members(token, tmp_path, **kw))
    guard = _moe_processes.cleanup("token", grace_seconds=0)
    assert guard["verified"] is verified, guard
    assert guard["signalled_pids"] == []
    if not verified:
        assert repr(str(entry / "environ")) in guard["error"]


def test_same_tick_owned_process_remains_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    _fake_proc_entry(tmp_path, "self", "", start_ticks=100)
    _fake_proc_entry(tmp_path, 111, "token", start_ticks=100)
    assert _moe_processes._members("token", tmp_path) == [{"pid": 111, "start_ticks": 100}]


@pytest.mark.parametrize("unreadable_start", [100, 101])
def test_unreadable_peer_does_not_prevent_known_worker_cleanup(tmp_path, monkeypatch,
                                                            unreadable_start):
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    monkeypatch.setattr(_moe_processes.signal, "SIGKILL", 9, raising=False)
    _fake_proc_entry(tmp_path, "self", "", start_ticks=100)
    owned = _fake_proc_entry(tmp_path, 990001, "token", start_ticks=101)
    unrelated = _fake_proc_entry(tmp_path, 990002, "other", start_ticks=unreadable_start)
    read_bytes, read_text, iterdir = Path.read_bytes, Path.read_text, Path.iterdir

    def unreadable(path):
        if path == unrelated / "environ":
            raise PermissionError("Unreadable unrelated process")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    monkeypatch.setattr(Path, "read_text", lambda path, *a, **kw:
                        read_text(owned / "stat" if str(path).replace('\\', '/') ==
                                  '/proc/990001/stat' else path, *a, **kw))
    monkeypatch.setattr(Path, "iterdir", lambda path:
                        iter([owned, unrelated]) if path == tmp_path else iterdir(path))
    members = _moe_processes._members
    monkeypatch.setattr(_moe_processes, "_members",
                        lambda token, **kw: members(token, tmp_path, **kw))
    signalled = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: signalled.append(pid))
    result = _moe_processes.cleanup("token", grace_seconds=0)
    assert signalled == [990001] and result["signalled_pids"] == [990001]
    assert not result["verified"] and "Unreadable unrelated" in result["error"]
    # The deadline scan sees the same unreadable peer again; retain one diagnosis.
    assert result["error"].count("Unreadable unrelated process") == 1


@pytest.mark.parametrize("key", ["phase", "failure_kind"])
def test_null_rank_fields_are_rejected_with_contract_error(fixture_run, key):
    root, _, ranks, *_ = fixture_run
    ranks[0][key] = None
    _write(root / "results/rank-0.json", ranks[0])
    result = _adjudicate(fixture_run)
    assert result["status"] == "infrastructure_failure"
    assert result["round_consumed"] and result["speedup"] is None
    assert result["error"] == "Malformed rank phase or failure_kind"


def test_reused_pid_is_not_signalled(monkeypatch):
    scans = iter([[{"pid": 111, "start_ticks": 123}], []])
    monkeypatch.setattr(_moe_processes, "_members", lambda token, **kw: next(scans))
    # The PID was reused after enumeration; its new start time must be checked
    # immediately before signalling even though the original marker matched.
    fields = ["S"] + ["0"] * 18 + ["124"]
    monkeypatch.setattr(Path, "read_text", lambda *a, **k: "111 (python) " + " ".join(fields))
    signalled = []
    monkeypatch.setattr(os, "kill", lambda *args: signalled.append(args))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    guard = _moe_processes.cleanup("token")
    assert guard["verified"] and not signalled, guard


@pytest.mark.skipif(sys.platform != "linux", reason="real /proc and detached process sessions")
# The cleanup scan reads every same-user process; another worker's ssh makes it unverifiable.
@pytest.mark.serial
def test_deadline_cleans_detached_workers_but_preserves_unrelated_process(tmp_path):
    token = uuid.uuid4().hex
    script = tmp_path / "fake_torchrun.py"
    script.write_text(
        "import json, os, pathlib, subprocess, sys, time\n"
        f"os.environ[{_moe_processes.MARKER!r}] = sys.argv[1]\n"
        "children = [subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
        "start_new_session=True) for _ in range(2)]\n"
        "pathlib.Path('workers.json').write_text(json.dumps([p.pid for p in children]))\n"
        "time.sleep(60)\n", encoding="utf-8")
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                 start_new_session=True)
    try:
        execution = execute_trial((sys.executable, str(script), token), tmp_path,
                                  tmp_path / "execution", time.monotonic() + 2, None)
        assert execution["status"] == "timeout"
        pids = json.loads((tmp_path / "workers.json").read_text())
        guard = _moe_processes.cleanup(token)
        assert guard["verified"], guard
        assert set(pids) <= set(guard["signalled_pids"]), guard
        assert not _moe_processes._members(token)
        assert unrelated.poll() is None
    finally:
        _moe_processes.cleanup(token)
        unrelated.kill()
        unrelated.wait(timeout=5)
