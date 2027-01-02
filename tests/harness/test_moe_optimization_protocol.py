"""No-device controls for the MoE iterative protocol and retained raw evidence."""

import copy
import hashlib
import json
import math
import statistics
from pathlib import Path

import pytest

from inferrsi.harness.executor import TaskProtocolError, prepare_task_protocol, run_task_protocol
from tests.benchmark.engineering_task_support import load_task_module

moe = load_task_module("moe-forward-npu", "benchmark")
protocol = load_task_module("moe-forward-npu", "optimization")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def transcript(tmp_path):
    return _transcript(tmp_path, 1)


def _transcript(tmp_path, pairs, *, speedup=2.0):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def compute(*args, **kwargs): pass\n", encoding="utf-8")
    output = tmp_path / "measurement"
    identity = moe._prepare(candidate, output, pairs)
    launcher = output / "runner/launch.py"
    launcher.write_bytes(protocol.LAUNCHER_SOURCE.encode("utf-8"))
    identity["runner/launch.py"] = hashlib.sha256(launcher.read_bytes()).hexdigest()
    write(output / "identity.json", identity)
    task = json.loads((output / "task/task.json").read_text(encoding="utf-8"))
    measure = task["measurement"]
    cases = []
    candidate_ms = 12.0 / speedup
    for case in task["cases"]:
        if case["measured"]:
            count = pairs * measure["samples_per_pair"]
            samples = {"baseline": [12.0] * count, "candidate": [candidate_ms] * count}
            cases.append({"id": case["id"], "baseline_median_ms": 12.0,
                          "candidate_median_ms": candidate_ms, "speedup": speedup,
                          "samples_ms": samples})
    suite_latency_ms = sum(c["candidate_median_ms"] for c in cases)
    summary = {"completed": True, "correctness": "PASS", "cases": cases, "speedup": speedup,
               "aggregation": "geometric_mean_case_speedups",
               "measurement_protocol":
                   "shape-matched-different-values-warmup-both-labels-before-paired-timing",
               "metrics": {"suite_latency_ms": suite_latency_ms}}
    for rank in (0, 1):
        calls, samples = [], []
        for index, case in enumerate(task["cases"]):
            base = 100000 + index * 10000
            phases = [(base + i, "correctness", "standard", None, None) for i in range(2)]
            if case["measured"]:
                phases += [(base + 10 + i, "warmup", "standard", None, None)
                           for i in range(measure["warmups"])]
                for pair in range(pairs):
                    for sample in range(measure["samples_per_pair"]):
                        seed = base + 100 + pair * 100 + sample
                        phases += [(seed, "shape_warmup", "shape_warmup", pair, sample),
                                   (seed, "measurement", "standard", pair, sample)]
            for seed, phase, variant, pair, sample in phases:
                labels = ["baseline", "candidate"]
                if pair is not None and pair % 2:
                    labels.reverse()
                data = f"{rank}-{seed}-{variant}".encode() if case["rank_tokens"][rank] else b""
                for label in labels:
                    latency = (10.0 + 2 * rank) / (speedup if label == "candidate" else 1)
                    call = {"case_id": case["id"], "seed": seed, "label": label,
                            "phase": phase, "variant": variant, "pair": pair, "sample": sample,
                            "included_in_score": phase == "measurement", "all_ranks_correct": True,
                            "local_elapsed_ms": latency,
                            "input_sha256": hashlib.sha256(data).hexdigest(),
                            "checks": {"shape_dtype_device": True, "finite": True, "values": True,
                                       "nrmse_pass": True, "input_parameters_preserved": True,
                                       "nrmse": 0.0, "max_abs_error": 0.0}}
                    calls.append(call)
                    if phase == "measurement":
                        samples.append({key: call[key] for key in (
                            "case_id", "seed", "label", "pair", "sample", "local_elapsed_ms",
                            "input_sha256")})
                        samples[-1]["slowest_rank_elapsed_ms"] = (
                            candidate_ms if label == "candidate" else 12.0)
        write(output / f"results/rank-{rank}.json", {
            "rank": rank, "completed": True, "correctness": "PASS", "phase": "completed",
            "calls": calls, "samples": samples, "cases": cases, "speedup": speedup,
        })
    write(output / "results/summary.json", summary)
    write(output / "execution/result.json", summary)
    inner = {"status": "completed", "returncode": 0, "metric": suite_latency_ms,
             "metric_error": None}
    write(output / "execution/execution.json", inner)
    settings = {"pairs": pairs, "timeout_seconds": 900.0}
    guard = {"verified": True, "remaining": [], "signalled_pids": []}
    result = protocol._adjudicate(output, inner, guard, identity, pairs)
    result.update(**settings, elapsed_seconds=2.0)
    write(output / "result.json", result)
    return tmp_path, settings


def assess(transcript, **changes):
    directory, settings = transcript
    return protocol.assess(directory, settings, {"status": "completed", "returncode": 0, **changes})


def document(transcript, name):
    path = transcript[0] / "measurement" / name
    return path, json.loads(path.read_text(encoding="utf-8"))


def rejection(transcript, *, cleanup=True, inner_status="failed", inner_code=1):
    for rank in (0, 1):
        path, value = document(transcript, f"results/rank-{rank}.json")
        value.update(completed=False, correctness="INCONCLUSIVE", error="candidate exception",
                     phase="candidate_import", calls=[], samples=[])
        write(path, value)
    inner = {"status": inner_status, "returncode": inner_code, "metric": None}
    directory, settings = transcript
    output = directory / "measurement"
    write(output / "execution/execution.json", inner)
    identity = json.loads((output / "identity.json").read_text(encoding="utf-8"))
    result = protocol._adjudicate(output, inner, {"verified": cleanup}, identity, settings["pairs"])
    result.update(pairs=1, timeout_seconds=900.0)
    write(output / "result.json", result)


def _isolated_assessment(transcript):
    directory, settings = transcript
    source = Path(protocol.__file__)
    return run_task_protocol(source.parent, hashlib.sha256(source.read_bytes()).hexdigest(),
                             "assess", directory=directory, settings=settings,
                             execution={"status": "completed", "returncode": 0})


def test_complete_raw_result_runs_in_isolated_protocol_child(transcript):
    result = _isolated_assessment(transcript)
    assert result["status"] == "completed" and result["score"] == 2.0
    assert result["quality_passed"] is True
    assert len(result["case_metrics"]) == 3
    for name in ("results/rank-0.json", "results/rank-1.json", "results/summary.json",
                 "execution/result.json", "execution/execution.json", "task/optimization.py",
                 "candidate/implementation.py"):
        assert "measurement/" + name in result["evidence_files"]


@pytest.mark.parametrize("case", [
    "unchanged", "one-up", "one-down", "material", "nonfinite", "sample",
    "two-down", "rank-disagrees", "outer-disagrees", "executor-disagrees", "executor-missing",
])
def test_aggregate_speedup_replay(transcript, monkeypatch, case):
    _, recorded = document(transcript, "result.json")
    speedup = recorded["speedup"]
    assert speedup == 2.0
    below = math.nextafter(speedup, 0.0)
    above = math.nextafter(speedup, math.inf)
    drift = {
        "one-up": above,
        "one-down": below,
        "material": speedup * (1 + 1e-6),
        "nonfinite": math.inf,
        "two-down": math.nextafter(below, 0.0),
    }
    if case in drift:
        monkeypatch.setattr(protocol.math, "exp", lambda _: drift[case])
    if case in {"sample", "rank-disagrees"}:
        path, rank = document(transcript, "results/rank-1.json")
        if case == "sample":
            value = rank["samples"][0]["local_elapsed_ms"]
            rank["samples"][0]["local_elapsed_ms"] = math.nextafter(value, math.inf)
        else:
            rank["speedup"] = above
        write(path, rank)
    elif case in {"outer-disagrees", "executor-disagrees", "executor-missing"}:
        name = "result.json" if case == "outer-disagrees" else "execution/result.json"
        path, result = document(transcript, name)
        if case == "executor-missing":
            path.unlink()
        else:
            write(path, {**result, "speedup": above})

    if case in {"unchanged", "one-up", "one-down"}:
        replayed = assess(transcript)
        assert (replayed["status"], replayed["verdict"], replayed["quality_passed"]) == (
            "completed", "PASS", True,
        )
        assert replayed["score"] == speedup
        assert replayed["case_metrics"] == recorded["cases"]
    else:
        with pytest.raises(ValueError, match="disagrees with raw two-rank evidence"):
            assess(transcript)


@pytest.mark.parametrize("recorded_win", [False, True])
def test_aggregate_replay_does_not_cross_the_baseline(tmp_path, monkeypatch, recorded_win):
    transcript = _transcript(tmp_path, 1, speedup=1.0)
    adjacent = math.nextafter(1.0, math.inf)
    if recorded_win:
        for name in ("result.json", "execution/result.json", "results/summary.json",
                     "results/rank-0.json", "results/rank-1.json"):
            path, record = document(transcript, name)
            write(path, {**record, "speedup": adjacent})
    monkeypatch.setattr(protocol.math, "exp", lambda _: 1.0 if recorded_win else adjacent)
    with pytest.raises(ValueError, match="disagrees with raw two-rank evidence"):
        assess(transcript)


@pytest.mark.parametrize("pairs", [2, 4])
def test_multiple_pairs_preserve_the_full_task_score(tmp_path, pairs):
    transcript = _transcript(tmp_path, pairs)
    result = assess(transcript)
    assert result["score"] == 2.0 and result["verdict"] == "PASS"
    assert all(len(case["samples_ms"]["baseline"]) == 8 * pairs
               for case in result["case_metrics"])
    _, rank = document(transcript, "results/rank-0.json")
    # All timed cases have tokens on both ranks. Only correctness calls see an empty rank.
    empty = [call for call in rank["calls"] if call["case_id"] == "zero-input-rank"]
    assert len(empty) == 4
    assert all(call["phase"] == "correctness"
               and call["input_sha256"] == hashlib.sha256(b"").hexdigest() for call in empty)


def test_assessment_rejects_a_different_frozen_scorer_even_with_matching_identity(transcript):
    path, identity = document(transcript, "identity.json")
    scorer = path.parent / "task/optimization.py"
    scorer.write_bytes(scorer.read_bytes() + b"\n# other revision\n")
    identity["task/optimization.py"] = hashlib.sha256(scorer.read_bytes()).hexdigest()
    write(path, identity)
    with pytest.raises(ValueError, match="Evaluated task differs from the frozen task"):
        assess(transcript)


def test_isolated_replay_rejects_a_stale_score_without_blaming_the_candidate(transcript):
    path, rank = document(transcript, "results/rank-0.json")
    rank["calls"][0]["checks"]["nrmse"] = None
    write(path, rank)
    with pytest.raises(TaskProtocolError, match="disagrees with raw two-rank evidence"):
        _isolated_assessment(transcript)
    result = assess(transcript, status="failed", returncode=1)
    assert result["verdict"] == "INCONCLUSIVE" and result["score"] is None
    assert result["status"] == "infrastructure_failure"


@pytest.mark.parametrize("change", [
    "different_input", "timed_warmup", "repeated_sample", "late_warmup", "nrmse",
    "odd_pair_forward", "odd_pair_warmup", "wrong_sample_order", "wrong_correctness_input",
])
def test_replay_refuses_a_stale_success_after_paired_evidence_changes(tmp_path, change):
    transcript = _transcript(tmp_path, 2)
    path, rank = document(transcript, "results/rank-1.json")
    calls, samples = rank["calls"], rank["samples"]
    index = next(i for i, c in enumerate(calls) if c["phase"] == "measurement" and c["pair"] == 1)
    first = next(i for i, s in enumerate(samples) if s["pair"] == 1)
    assert [c["label"] for c in calls[index:index + 2]] == ["candidate", "baseline"]
    if change == "different_input":
        calls[index]["input_sha256"] = samples[first]["input_sha256"] = "f" * 64
    elif change == "timed_warmup":
        for call in calls[index - 2:index]:
            call["input_sha256"] = calls[index]["input_sha256"]
    elif change == "repeated_sample":
        for i in range(2):
            calls[index + i]["input_sha256"] = samples[first + i]["input_sha256"] = (
                samples[0]["input_sha256"])
    elif change == "late_warmup":
        calls[index - 2:index + 2] = calls[index:index + 2] + calls[index - 2:index]
    elif change == "nrmse":
        calls[index]["checks"]["nrmse"] = 0.5
    elif change == "odd_pair_forward":
        calls[index:index + 2] = reversed(calls[index:index + 2])
        samples[first:first + 2] = reversed(samples[first:first + 2])
    elif change == "odd_pair_warmup":
        calls[index - 2:index] = reversed(calls[index - 2:index])
    elif change == "wrong_sample_order":
        samples[first:first + 2] = reversed(samples[first:first + 2])
    elif change == "wrong_correctness_input":
        calls[-1]["input_sha256"] = "a" * 64
    write(path, rank)
    with pytest.raises(ValueError, match="disagrees with raw two-rank evidence"):
        assess(transcript)


@pytest.mark.parametrize("arguments", [
    ["--pairs", "0", "--timeout-seconds", "10"],
    ["--pairs", "1", "--timeout-seconds", "nan"],
    ["--pairs", "1", "--timeout-seconds", "inf"],
])
def test_invalid_sampling_or_time_budget_is_rejected(arguments):
    with pytest.raises(ValueError):
        protocol.validate_arguments(arguments)


def test_arguments_bind_retained_candidate_and_output(tmp_path):
    settings = protocol.validate_arguments(["--pairs", "2", "--timeout-seconds", "900"])
    candidate, output = tmp_path / "candidate.py", tmp_path / "measurement"
    assert protocol.arguments(candidate, output, settings) == [
        "--candidate", str(candidate), "--output-dir", str(output),
        "--pairs", "2", "--timeout-seconds", "900.0",
    ]


def test_protocol_prepares_without_device_imports_and_reuses_frozen_arguments(tmp_path):
    frozen = tmp_path / "frozen"
    prepared = prepare_task_protocol(Path(protocol.__file__).parent, frozen,
                                     ["--pairs", "2", "--timeout-seconds", "900"])
    assert prepared["evaluation_settings"] == {"pairs": 2, "timeout_seconds": 900.0}
    assert set(protocol.TASK_FILES) <= prepared["frozen_files"].keys()
    arguments = run_task_protocol(
        frozen, prepared["frozen_files"]["optimization.py"], "arguments",
        candidate=tmp_path / "retained.py", output=tmp_path / "measurement",
        settings=prepared["evaluation_settings"],
    )
    assert arguments[:4] == ["--candidate", str(tmp_path / "retained.py"),
                              "--output-dir", str(tmp_path / "measurement")]


def test_partial_case_selection_is_not_an_iterative_protocol_option():
    with pytest.raises(SystemExit) as error:
        protocol.validate_arguments(["--pairs", "1", "--timeout-seconds", "900",
                                     "--case", "balanced-small"])
    assert error.value.code == 2


@pytest.mark.parametrize("damage", ["candidate", "task", "missing_identity", "extra_identity",
                                    "request", "launcher", "pairs", "timeout", "inner_receipt",
                                    "missing_rank", "missing_call", "duplicate_sample",
                                    "rank_max", "summary", "aggregate"])
def test_partial_drifted_or_forged_result_cannot_select_candidate(transcript, damage):
    directory, _ = transcript
    if damage == "candidate":
        (directory / "candidate.py").write_text("different candidate\n", encoding="utf-8")
    elif damage in ("task", "launcher"):
        name = "task/baseline.py" if damage == "task" else "runner/launch.py"
        (directory / "measurement" / name).write_text("modified\n", encoding="utf-8")
    elif damage in ("missing_identity", "extra_identity", "request"):
        path, value = document(transcript, "identity.json")
        if damage == "missing_identity":
            value.pop("runner/grade.py")
        elif damage == "extra_identity":
            value["../candidate.py"] = value["candidate/implementation.py"]
        else:
            request = directory / "measurement/request.json"
            write(request, {"repetitions": 2})
            value["request.json"] = hashlib.sha256(request.read_bytes()).hexdigest()
        write(path, value)
    elif damage in ("pairs", "timeout", "aggregate"):
        path, value = document(transcript, "result.json")
        value[{"pairs": "pairs", "timeout": "timeout_seconds", "aggregate": "speedup"}[damage]] = 99
        write(path, value)
    elif damage == "inner_receipt":
        path, value = document(transcript, "execution/execution.json")
        value["returncode"] = 2
        write(path, value)
    elif damage == "missing_rank":
        (directory / "measurement/results/rank-1.json").unlink()
    elif damage == "summary":
        path, value = document(transcript, "results/summary.json")
        value["speedup"] = 99
        write(path, value)
    else:
        path, value = document(transcript, "results/rank-1.json")
        if damage == "missing_call":
            value["calls"].pop()
        elif damage == "duplicate_sample":
            value["samples"].append(copy.deepcopy(value["samples"][0]))
        else:
            value["samples"][0]["slowest_rank_elapsed_ms"] = 100.0
        write(path, value)
    with pytest.raises(ValueError):
        assess(transcript)


@pytest.mark.parametrize("status,code", [("timeout", 0), ("cancelled", -9), ("error", None),
                                        ("failed", 2), ("completed", True)])
def test_outer_execution_failure_cannot_reuse_successful_result(transcript, status, code):
    result = assess(transcript, status=status, returncode=code)
    assert result["status"] == "infrastructure_failure" and result["score"] is None


def test_completed_candidate_rejection_remains_a_consumed_failed_round(transcript):
    rejection(transcript)
    result = assess(transcript, status="failed", returncode=2)
    assert result["status"] == "candidate_failure" and result["verdict"] == "FAIL"
    assert result["round_consumed"] and result["score"] is None


@pytest.mark.parametrize("cleanup,status,code", [(False, "failed", 1), (True, "timeout", None),
                                               (True, "failed", -9)])
def test_rejection_cannot_resume_after_unknown_cleanup_or_interruption(
    transcript, cleanup, status, code
):
    rejection(transcript, cleanup=cleanup, inner_status=status, inner_code=code)
    result = assess(transcript, status="failed", returncode=2)
    assert result["status"] == "infrastructure_failure" and result["score"] is None
    assert result["round_consumed"]


@pytest.mark.parametrize("damage", ["missing", "invalid_rank", "missing_phase", "null_phase",
                                    "invalid_failure_kind", "unknown_phase", "unknown_kind"])
def test_incomplete_rank_evidence_cannot_make_a_resumable_rejection(transcript, damage):
    rejection(transcript)
    directory, settings = transcript
    output = directory / "measurement"
    if damage == "missing":
        (output / "results/rank-1.json").unlink()
    else:
        path, record = document(transcript, "results/rank-1.json")
        if damage == "missing_phase":
            del record["phase"]
        else:
            field, invalid = {
                "invalid_rank": ("rank", True), "null_phase": ("phase", None),
                "invalid_failure_kind": ("failure_kind", []),
                "unknown_phase": ("phase", "candidate_unknown"),
                "unknown_kind": ("failure_kind", "candidate_unknown"),
            }[damage]
            record[field] = invalid
        write(path, record)
    _, value = document(transcript, "result.json")
    identity = json.loads((output / "identity.json").read_text(encoding="utf-8"))
    value = protocol._adjudicate(output, value["execution"], value["process_cleanup"],
                                identity, settings["pairs"])
    value.update(pairs=1, timeout_seconds=900.0)
    write(output / "result.json", value)
    returncode = 2 if damage in ("missing", "invalid_rank") else 1
    if returncode == 1:
        assert value["status"] == "infrastructure_failure"
        assert value["error"] == "Malformed rank phase or failure_kind"
    result = assess(transcript, status="failed", returncode=returncode)
    assert result["status"] == "infrastructure_failure" and result["verdict"] == "INCONCLUSIVE"
    assert result["round_consumed"] and result["score"] is None


def test_median_is_recomputed_from_both_rank_samples(transcript):
    result = assess(transcript)
    for case in result["case_metrics"]:
        assert case["candidate_median_ms"] == statistics.median(case["samples_ms"]["candidate"])
        assert case["baseline_median_ms"] == 12.0  # rank zero alone was 10 ms
