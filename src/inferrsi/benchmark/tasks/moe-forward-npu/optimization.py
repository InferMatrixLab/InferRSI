"""Frozen full-task protocol and raw-evidence rules for two-rank MoE sessions.

Only standard-library code runs here. The single-candidate driver and the
iterative assessor share these rules without importing an execution runtime.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

TASK_FILES = (
    "task.json", "TASK.md", "baseline.py", "oracle.py", "workload.py", "LICENSE",
    "benchmark.py", "grader.py", "optimization.py",
)

# Rank receipt vocabulary written by grader.py.
RUN_PHASES = ("import", "correctness", "warmup", "shape_warmup", "measurement")
CANDIDATE_PHASES = tuple(f"candidate_{phase}" for phase in RUN_PHASES)
RANK_PHASES = (
    "initializing", "hccl_initialization", "trusted_case_preparation",
    "trusted_pre_call_validation", "trusted_rank_alignment_failure", "trusted_output_validation",
    "trusted_output_reset", "trusted_summary", "completed",
    *(f"baseline_{phase}" for phase in RUN_PHASES), *CANDIDATE_PHASES,
)
RANK_FAILURE_KINDS = ("", "candidate_invalid_output", "baseline_invalid_output")
EMPTY_INPUT_SHA256 = hashlib.sha256(b"").hexdigest()

LAUNCHER_SOURCE = (
    "from pathlib import Path\nimport runpy, sys\n"
    "root = Path(sys.argv[1])\n"
    "runpy.run_path(str(root / 'task' / 'benchmark.py'))['_launch'](root, sys.argv[2])\n"
)


def validate_arguments(arguments):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=float, required=True)
    settings = vars(parser.parse_args(arguments))
    if settings["pairs"] < 1 or not _positive(settings["timeout_seconds"]):
        raise ValueError("pairs and timeout-seconds must be finite and positive")
    return settings


def arguments(candidate: Path, output: Path, settings):
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--pairs", str(settings["pairs"]),
            "--timeout-seconds", str(settings["timeout_seconds"])]


def _binding(directory, settings):
    output = directory / "measurement"
    identity = json.loads((output / "identity.json").read_text(encoding="utf-8"))
    required = {"task/" + name for name in TASK_FILES}
    required.update({"runner/grade.py", "runner/launch.py", "candidate/implementation.py",
                     "request.json"})
    if not isinstance(identity, dict) or identity.keys() != required:
        raise ValueError("Missing or unexpected evaluated source identities")
    expected = _hashes(Path(__file__).parent, TASK_FILES)
    for name in TASK_FILES:
        if identity["task/" + name] != expected[name]:
            raise ValueError("Evaluated task differs from the frozen task")
    if identity["runner/grade.py"] != expected["grader.py"]:
        raise ValueError("Evaluated grader differs from the frozen grader")
    if identity["runner/launch.py"] != hashlib.sha256(LAUNCHER_SOURCE.encode()).hexdigest():
        raise ValueError("Evaluated launcher differs from the frozen launcher")
    if identity["candidate/implementation.py"] != hashlib.sha256(
        (directory / "candidate.py").read_bytes()
    ).hexdigest():
        raise ValueError("Task result is bound to another candidate")
    for name, expected_hash in identity.items():
        path = output / name
        if (path.is_symlink() or any(parent.is_symlink() for parent in path.parents)
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash):
            raise ValueError("Evaluated source snapshot changed")
    request = json.loads((output / "request.json").read_text(encoding="utf-8"))
    if request != {"repetitions": settings["pairs"]}:
        raise ValueError("Frozen sampling protocol changed")
    return identity


def assess(directory: Path, settings, execution):
    output = directory / "measurement"
    result_path = output / "result.json"
    if not result_path.is_file():
        return {"status": "infrastructure_failure", "score": None,
                "verdict": "INCONCLUSIVE", "reason": "missing_task_result"}
    result = json.loads(result_path.read_text(encoding="utf-8"))
    evidence = {"measurement/result.json": hashlib.sha256(result_path.read_bytes()).hexdigest()}

    def incomplete(reason):
        return {"status": "infrastructure_failure", "score": None,
                "verdict": "INCONCLUSIVE", "reason": reason, "evidence_files": evidence,
                "round_consumed": result.get("round_consumed")}

    rejected = result.get("status") == "candidate_failure"
    expected_exit = ("failed", 2) if rejected else ("completed", 0)
    if (type(execution.get("returncode")) is not int
            or (execution.get("status"), execution["returncode"]) != expected_exit):
        return incomplete("incomplete_outer_execution")
    identity = _binding(directory, settings)
    for name, fingerprint in identity.items():
        evidence["measurement/" + name] = fingerprint
    evidence["measurement/identity.json"] = hashlib.sha256(
        (output / "identity.json").read_bytes()).hexdigest()
    if (result.get("pairs") != settings["pairs"]
            or result.get("timeout_seconds") != settings["timeout_seconds"]):
        raise ValueError("Evaluated sampling or timeout differs from the frozen protocol")
    inner_path = output / "execution/execution.json"
    if not inner_path.is_file():
        return incomplete("missing_inner_execution")
    inner = json.loads(inner_path.read_text(encoding="utf-8"))
    evidence["measurement/execution/execution.json"] = hashlib.sha256(
        inner_path.read_bytes()).hexdigest()
    if inner != result.get("execution"):
        raise ValueError("Task result differs from the retained execution receipt")
    if (inner.get("status") not in ("completed", "failed")
            or type(inner.get("returncode")) is not int or inner["returncode"] < 0):
        return incomplete("incomplete_inner_execution")
    guard = result.get("process_cleanup", {})
    if guard.get("verified") is not True or guard.get("remaining"):
        return incomplete("workload_cleanup_unverified")
    # A normal driver exit cannot turn a partial rank record into a resumable
    # rejection. Keep raw evidence alongside any rejected score.
    for name in ("results/rank-0.json", "results/rank-1.json", "results/summary.json",
                 "execution/result.json"):
        path = output / name
        if path.is_file():
            evidence["measurement/" + name] = hashlib.sha256(path.read_bytes()).hexdigest()
    recomputed = _adjudicate(output, inner, guard, identity, settings["pairs"])
    if ({name: result.get(name) for name in recomputed} != recomputed
            or (recomputed["status"] == "completed" and not _positive(result.get("speedup")))):
        raise ValueError("Task result disagrees with raw two-rank evidence")
    if len(recomputed.get("rank_status", [])) != 2:
        return incomplete("incomplete_rank_evidence")
    if rejected:
        if any(isinstance(value, str) and value.startswith("baseline_")
               for rank in recomputed["rank_status"]
               for value in (rank.get("phase"), rank.get("failure_kind"))):
            return incomplete("baseline_failure")
        return {"status": "candidate_failure", "score": None, "verdict": "FAIL",
                "quality_passed": False if result.get("correctness") == "FAIL" else None,
                "reason": recomputed.get("error"), "round_consumed": True,
                "evidence_files": evidence}
    if recomputed["status"] != "completed":
        return incomplete(recomputed.get("error", "incomplete_task"))
    return {"status": "completed", "verdict": "PASS", "score": recomputed["speedup"],
            "quality_passed": True, "case_metrics": recomputed["cases"],
            "round_consumed": True, "evidence_files": evidence}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _hashes(root: Path, names) -> dict:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _paired_inputs(index, case, measure, pairs):
    """Yield one entry for each pair of forwards in grader execution order."""
    base = 100000 + index * 10000
    for i in range(2):
        yield base + i, "correctness", None, None
    if not case["measured"]:
        return
    for i in range(measure["warmups"]):
        yield base + 10 + i, "warmup", None, None
    for pair in range(pairs):
        for sample in range(measure["samples_per_pair"]):
            seed = base + 100 + pair * 100 + sample
            yield seed, "shape_warmup", pair, sample
            yield seed, "measurement", pair, sample


def _matches(row, case_id, seed, label, pair, sample):
    # JSON booleans and floats can compare equal to integer positions in Python.
    return (isinstance(row, dict) and row["case_id"] == case_id and row["label"] == label
            and type(row["seed"]) is int and row["seed"] == seed
            and type(row["pair"]) is type(pair) and row["pair"] == pair
            and type(row["sample"]) is type(sample) and row["sample"] == sample)


def _check_forward(call, tolerance):
    checks = call["checks"]
    flags = ("shape_dtype_device", "input_parameters_preserved", "finite", "values", "nrmse_pass")
    if (call["all_ranks_correct"] is not True or not all(checks.get(k) is True for k in flags)
            or not _positive(call["local_elapsed_ms"])):
        raise ValueError("Invalid forward verification")
    for field in ("nrmse", "max_abs_error"):
        value = checks.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid forward {field}")
    if checks["nrmse"] > tolerance["nrmse"]:
        raise ValueError("Forward nrmse exceeds the frozen tolerance")


def _check_inputs(first, second, empty, seen):
    digest = first.get("input_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid forward input digest")
    if second.get("input_sha256") != digest:
        raise ValueError("Paired inputs differ")
    if (digest == EMPTY_INPUT_SHA256) != empty:
        raise ValueError("Empty input digest disagrees with rank token count")
    if not empty and digest in seen:
        raise ValueError("Reused input across seeds or variants")
    seen.add(digest)


def _validate_rank(task, rank, pairs):
    """Replay both arrays in lockstep. Their positions are the only order evidence."""
    calls = iter(rank["calls"])
    samples = iter(rank["samples"])
    for index, case in enumerate(task["cases"]):
        case_id = case["id"]
        empty = case["rank_tokens"][rank["rank"]] == 0
        seen = set()
        for seed, phase, pair, sample in _paired_inputs(index, case, task["measurement"], pairs):
            variant = "shape_warmup" if phase == "shape_warmup" else "standard"
            timed = phase == "measurement"
            odd = pair is not None and pair % 2 == 1
            labels = ("candidate", "baseline") if odd else ("baseline", "candidate")
            forwards = (next(calls, None), next(calls, None))
            for label, call in zip(labels, forwards):
                if (not _matches(call, case_id, seed, label, pair, sample)
                        or call["phase"] != phase or call["variant"] != variant
                        or call["included_in_score"] is not timed):
                    raise ValueError(f"Expected {case_id} {phase} call for {label} at seed {seed}")
                _check_forward(call, task["tolerance"])
                if timed:
                    row = next(samples, None)
                    if (not _matches(row, case_id, seed, label, pair, sample)
                            or row["input_sha256"] != call["input_sha256"]
                            or not _positive(row["local_elapsed_ms"])
                            or row["local_elapsed_ms"] != call["local_elapsed_ms"]
                            or not _positive(row["slowest_rank_elapsed_ms"])):
                        raise ValueError(f"Invalid timed sample in {case_id} at seed {seed}")
            _check_inputs(*forwards, empty, seen)
    end = object()
    if next(calls, end) is not end or next(samples, end) is not end:
        raise ValueError("Unexpected extra forward calls or timed samples")


def _score(task: dict, ranks: list[dict], summary: dict, pairs: int) -> dict:
    """Recompute from complete raw calls/samples; a rank-0 summary is insufficient."""
    if (len(ranks) != 2 or {r.get("rank") for r in ranks} != {0, 1}
            or any(type(r.get("rank")) is not int or r.get("completed") is not True
                   or r.get("correctness") != "PASS" or r.get("error") for r in ranks)):
        raise ValueError("Both ranks must complete correctly without errors")
    for rank in ranks:
        _validate_rank(task, rank, pairs)
    for first, second in zip(ranks[0]["samples"], ranks[1]["samples"], strict=True):
        maximum = max(first["local_elapsed_ms"], second["local_elapsed_ms"])
        if (first["slowest_rank_elapsed_ms"] != second["slowest_rank_elapsed_ms"]
                or not math.isclose(first["slowest_rank_elapsed_ms"], maximum, rel_tol=1e-6)):
            raise ValueError("Timing does not use the maximum of both ranks")
    cases = []
    for case in task["cases"]:
        if not case["measured"]:
            continue
        grouped = {label: [s["slowest_rank_elapsed_ms"] for s in ranks[0]["samples"]
                           if s["case_id"] == case["id"] and s["label"] == label]
                   for label in ("baseline", "candidate")}
        b, c = (statistics.median(grouped[label]) for label in ("baseline", "candidate"))
        cases.append({"id": case["id"], "baseline_median_ms": b, "candidate_median_ms": c,
                      "speedup": b / c, "samples_ms": grouped})
    replayed_speedup = math.exp(statistics.mean(math.log(c["speedup"]) for c in cases))
    speedup = summary.get("speedup")
    # Allow one libm rounding step against replay, not between recorded copies.
    if (not _positive(replayed_speedup) or not _positive(speedup)
            or math.nextafter(replayed_speedup, speedup) != speedup
            or (replayed_speedup > 1.0) != (speedup > 1.0)):
        raise ValueError("Summary disagrees with raw two-rank samples")
    score = {"completed": True, "correctness": "PASS", "cases": cases, "speedup": speedup,
             "aggregation": "geometric_mean_case_speedups",
             "measurement_protocol":
                 "shape-matched-different-values-warmup-both-labels-before-paired-timing",
             "metrics": {"suite_latency_ms": sum(c["candidate_median_ms"] for c in cases)}}
    if summary != score or any(
            r["cases"] != cases or not _positive(r.get("speedup")) or r["speedup"] != speedup
            for r in ranks):
        raise ValueError("Summary disagrees with raw two-rank samples")
    return score


def _adjudicate(root: Path, execution: dict, guard: dict, identity: dict, pairs: int) -> dict:
    result = {"status": "infrastructure_failure", "completed": False,
              "correctness": "INCONCLUSIVE", "speedup": None, "metrics": {},
              "round_consumed": False, "process_cleanup": guard, "execution": execution}
    ranks = []
    failed = False
    try:
        malformed_ranks = []
        for rank in range(2):
            path = root / "results" / f"rank-{rank}.json"
            if path.exists():
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if (not isinstance(record, dict) or type(record.get("rank")) is not int
                            or record["rank"] != rank):
                        raise ValueError("Rank/file identity mismatch")
                except (OSError, ValueError):
                    malformed_ranks.append(rank)
                    continue
                ranks.append(record)
                # A peer may leave a truncated record when the job is stopped.
                # Preserve observed candidate work before parsing the next rank.
                phase, kind, calls = (record.get(k) for k in ("phase", "failure_kind", "calls"))
                rejected = phase in CANDIDATE_PHASES or kind == "candidate_invalid_output"
                failed = failed or rejected
                if rejected or (isinstance(calls, list) and any(
                    isinstance(call, dict) and call.get("label") == "candidate" for call in calls
                )):
                    result["round_consumed"] = True
        result["rank_status"] = [{k: r.get(k) for k in (
            "rank", "phase", "completed", "correctness", "failure_kind", "error")} for r in ranks]
        # Invalid evidence can still record spent work, but cannot establish rejection.
        if any(r.get("phase") not in RANK_PHASES
               or r.get("failure_kind", "") not in RANK_FAILURE_KINDS for r in ranks):
            raise ValueError("Malformed rank phase or failure_kind")
        # A later cleanup/integrity failure cannot erase observed candidate work
        # and turn a consumed attempt into a free infrastructure retry.
        if failed:
            result.update(status="candidate_failure", correctness="FAIL")
        if malformed_ranks:
            raise ValueError("Incomplete or malformed rank records; no usable score")
        if not guard.get("verified"):
            raise ValueError("Workload process cleanup was not verified")
        if _hashes(root, identity) != identity:
            raise ValueError("Frozen task, grader, request or candidate changed during execution")
        if failed:
            raise ValueError("Candidate failed or did not complete; inspect retained rank logs")
        if (execution.get("status") != "completed" or execution.get("returncode") != 0
                or execution.get("metric_error") or not _positive(execution.get("metric"))):
            raise ValueError("Executor did not complete with a valid result; no usable score")
        summary_bytes = (root / "results" / "summary.json").read_bytes()
        if (root / "execution" / "result.json").read_bytes() != summary_bytes:
            raise ValueError("Executor result disagrees with the retained summary")
        summary = json.loads(summary_bytes)
        task = json.loads((root / "task" / "task.json").read_text(encoding="utf-8"))
        score = _score(task, ranks, summary, pairs)
        if execution["metric"] != score["metrics"]["suite_latency_ms"]:
            raise ValueError("Execution metric disagrees with raw samples")
        result.update(score, status="completed", round_consumed=True)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        result["error"] = str(exc)
    return result
