"""Session protocol for the MiniMax-H3 DiT v1 task. Runs in a stdlib-only child."""

import argparse
import hashlib
import json
import math
import re
import secrets
import statistics
from pathlib import Path

TASK_FILES = (
    "task.json", "TASK.md", "LICENSE", "baseline.py", "benchmark.py", "optimization.py",
    "runner.py", "worker.py", "golden.py",
)
LENGTHS = (1024, 4096, 8192, 16384)
PUBLIC_SEED = 1101


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_arguments(arguments):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--omni", required=True)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--mode", choices=("cold", "resident"), default="cold")
    parser.add_argument("--queue")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--final-seed-file")
    settings = vars(parser.parse_args(arguments))
    for key in ("model", "omni", "queue", "final_seed_file"):
        if settings[key] is not None:
            _require(Path(settings[key]).is_absolute(), f"{key} must be an absolute path")
    ids = settings["gpus"].split(",")
    _require(len(ids) == 2 and all(re.fullmatch("[0-9]+", i) for i in ids)
             and int(ids[0]) != int(ids[1]), "Select two distinct GPU indices")
    _require(bool(settings["queue"]) == (settings["mode"] == "resident"),
             "Supply --queue only and always in resident mode")
    _require(not settings["fresh"] or settings["mode"] == "resident",
             "Supply --fresh only in resident mode")
    if settings["final_seed_file"]:
        path = Path(settings["final_seed_file"])
        _require(not path.is_symlink() and not path.exists(), "Final seed already available")
    return settings


def _argv(candidate, output, settings, final, seed):
    cmd = ["--model", settings["model"], "--omni", settings["omni"], "--gpus", settings["gpus"],
           "--candidate", str(candidate), "--out", str(output)]
    if final:
        return [*cmd, "--mode", "cold", "--final", "--seed", str(seed)]
    cmd.extend(["--mode", settings["mode"]])
    if settings["queue"]:
        cmd.extend(["--queue", settings["queue"]])
    if settings["mode"] == "resident" and settings.get("fresh"):
        cmd.append("--fresh")
    return cmd


def arguments(candidate: Path, output: Path, settings):
    final = candidate.parent.parent.name == "final"
    seed = PUBLIC_SEED
    if settings["final_seed_file"]:
        path = Path(settings["final_seed_file"])
        session = candidate.parents[2 if final else 3]
        _require(not path.is_symlink() and not path.resolve().is_relative_to(session.resolve()),
                 "Final seed must be outside the session")
        if final:
            _require(path.is_file(), "Missing final seed")
            seed = int(path.read_text(encoding="ascii").strip())
            _require(100000 <= seed < 2**31 - 16390, "Invalid final seed")
        else:
            _require(not path.exists(), "Final seed exposed before search ended")
    elif final:
        seed = 100000 + secrets.randbelow(2**30)
    return _argv(candidate, output, settings, final, seed)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _unique_object(items):
    obj = dict(items)
    _require(len(obj) == len(items), "Duplicate JSON field")
    return obj


def _score(report, final, seed):
    _require(report["task"] == "minimax-h3-dit-v1" and report["layers"] == 50
             and report["tp"] == 2, "Wrong workload")
    _require(report["upstream"] == "24741961ebdbdd0e87daf54737ceedb3d74dc1d1"
             and report["gpu"].startswith("NVIDIA B300")
             and report["backend"] == "CuDNNAttentionImpl"
             and report["torch"] == "2.11.0+cu130" and report["cuda"] == "13.0",
             "Unexpected reference or runtime")
    pairs = 6 if final else 2
    rows = report["rows"]
    _require(len(rows) == len(LENGTHS) * pairs, "Incomplete measurement")
    reference, candidate = [], []
    for index, length in enumerate(LENGTHS):
        group = rows[index * pairs:(index + 1) * pairs]
        for i, row in enumerate(group):
            _require(all(type(row[k]) is int for k in ("n", "trial", "seed"))
                     and (row["n"], row["trial"], row["seed"]) == (length, i, seed + length + i)
                     and row["order"] == ("BA" if i % 2 else "AB"), "Wrong trial or seed")
            _require(all(_finite(row[k]) and row[k] > 0 for k in ("baseline_ms", "candidate_ms")),
                     "Invalid CUDA timing")
            _require(_finite(row["rel_l2"]) and 0 <= row["rel_l2"] <= 0.02
                     and _finite(row["cosine"]) and 0.9998 <= row["cosine"] <= 1.00001,
                     "Ungated output in completed sweep")
        reference.append(statistics.median(row["baseline_ms"] for row in group))
        candidate.append(statistics.median(row["candidate_ms"] for row in group))
    _require(report["baseline_ms"] == reference and report["latency_ms"] == candidate,
             "Median mismatch")
    score = math.exp(sum(math.log(a / b) for a, b in zip(reference, candidate)) / len(LENGTHS))
    _require(_finite(report["score"]) and math.isclose(report["score"], score, rel_tol=1e-10),
             "Score mismatch")
    return score


def _check_stages(events, mode, digest, reason) -> str | None:
    """Check the execution path and return the original job ID for a reuse hit."""
    stages = [e["event"] for e in events[1:-1]]
    if reason == "static_rejection":
        _require(not stages, "Unexpected execution after static rejection")
        return
    if mode == "cold":
        _require(stages == ["static_pass", "cold_start"] and reason in (None, "numerical_gate"),
                 "Missing or inconsistent cold execution")
        return

    _require(stages[:2] == ["static_pass", "queued"] and stages[-1:] == ["resident_job"],
             "Missing resident execution")
    queued = events[2]
    job_pattern = r"[0-9]+-[0-9a-f]{32}"
    _require(queued.get("sha256") == digest
             and isinstance(queued.get("job"), str) and re.fullmatch(job_pattern, queued["job"])
             and isinstance(queued.get("epoch"), str)
             and re.fullmatch("[0-9a-f]{32}", queued["epoch"]),
             "Unbound resident request")
    if stages[2:-1] == ["result_reused"]:
        origin = events[3].get("origin")
        _require(reason is None and "fresh" not in queued
                 and isinstance(origin, str) and re.fullmatch(job_pattern, origin)
                 and origin != queued["job"], "Invalid reuse receipt")
        return origin

    _require(stages[2:3] == ["block_gate"] and stages[-2] == "rollback",
             "Missing dispatch or rollback")
    gate = events[3]
    witnesses = gate.get("witnesses")
    _require(isinstance(witnesses, list) and len(witnesses) == 2, "Missing dispatch witnesses")
    for rank, witness in enumerate(witnesses):
        _require(isinstance(witness, dict) and type(witness.get("rank")) is int
                 and witness["rank"] == rank
                 and witness.get("sha256") == digest and witness.get("hit") is True
                 and witness.get("scope") == "dispatch"
                 and type(witness.get("calls")) is int and witness["calls"] == 1
                 and type(witness.get("generation")) is int and witness["generation"] == 1,
                 "Wrong dispatch witness")
    restored = events[-3].get("ranks")
    _require(isinstance(restored, list) and len(restored) == 2
             and all(v is True for v in restored), "Incomplete rollback")
    passed = (_finite(gate.get("rel_l2")) and 0 <= gate["rel_l2"] <= 0.02
              and _finite(gate.get("cosine")) and 0.9998 <= gate["cosine"] <= 1.00001)
    _require(passed == (reason != "block_gate"), "Inconsistent block gate")
    sweep = events[4:-3]
    if reason == "numerical_gate":
        _require(sweep and len(sweep) <= len(LENGTHS)
                 and sweep[-1]["event"] == "numerical_gate"
                 and sweep[-1].get("size") == LENGTHS[len(sweep) - 1]
                 and sweep[-1].get("trial") in (0, 1), "Missing full-output rejection")
        sweep = sweep[:-1]
    else:
        _require(reason in (None, "block_gate") and len(sweep) == (0 if reason else len(LENGTHS)),
                 "Incomplete sweep receipts")
    for length, step in zip(LENGTHS, sweep):
        _require(step["event"] == "sweep_size" and step.get("size") == length
                 and step.get("pairs") == 2, "Invalid sweep receipt")


def _check_origin(proof, job, events, digest, result):
    """Require the worker's original measured success before admitting a cache hit."""
    _require(isinstance(proof, dict) and set(proof) == {"request", "events", "report"},
             "Invalid reuse proof")
    queued = events[2]
    binding = queued.get("binding")
    _require(isinstance(binding, str) and re.fullmatch("[0-9a-f]{64}", binding)
             and proof["request"] == dict(job=job, sha256=digest, epoch=queued["epoch"],
                                          binding=binding), "Misbound reuse origin")
    # The cached events have no client timestamps or envelope. Replay the original
    # dispatch under its own job ID, never another reuse receipt.
    measured = proof["events"]
    _require(isinstance(measured, list) and measured
             and all(isinstance(e, dict) and "at" not in e and isinstance(e.get("event"), str)
                     for e in measured)
             and measured[0]["event"] == "block_gate", "Invalid reuse dispatch")
    original = [*events[:2], dict(queued, job=job), *measured, *events[-2:]]
    _check_stages(original, "resident", digest, None)
    metrics = measured[0].get("fp32")
    _require(isinstance(metrics, list) and len(metrics) == 2, "Missing reuse FP32 ranks")
    for rank in metrics:
        _require(isinstance(rank, dict) and rank.get("finite") is True, "Invalid reuse FP32 rank")
        errors = [rank.get(key) for key in ("abs_p50", "abs_p95", "abs_p99", "abs_max")]
        _require(all(_finite(v) and v >= 0 for v in errors) and errors == sorted(errors)
                 and _finite(rank.get("rel_l2")) and rank["rel_l2"] >= 0
                 and _finite(rank.get("cosine")) and abs(rank["cosine"]) <= 1.00001,
                 "Invalid reuse FP32 diagnostics")
    # Python equality alone treats True, 1 and 1.0 as interchangeable. The
    # identical result is then graded by the usual public sweep checks.
    _require(json.dumps(proof["report"], sort_keys=True, allow_nan=False)
             == json.dumps(result, sort_keys=True, allow_nan=False), "Changed reuse report")


def assess(directory: Path, settings, execution):
    """Recompute outcomes from the retained trial file and the actual launch argv."""
    output = directory / "measurement"
    final = directory.parent.name == "final"
    candidate = directory / "candidate.py"
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    status = execution.get("status")
    rc = execution.get("returncode")
    if type(rc) is not int or (status, rc) not in (("completed", 0), ("failed", 2)):
        return {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE", "score": None,
                "reason": "incomplete_execution"}
    argv = execution["argv"]
    seed = int(argv[-1]) if final else PUBLIC_SEED
    if final:
        _require(100000 <= seed < 2**31 - 16390, "Public or invalid final seed")
    expected = _argv(candidate, output, settings, final, seed)
    _require(argv[-len(expected):] == expected, "Launch differs from frozen protocol")
    evidence = {}

    def retained(name):
        path = output / name
        _require(not output.is_symlink() and not path.is_symlink() and path.is_file(),
                 "Missing or linked evidence")
        raw = path.read_bytes()
        evidence["measurement/" + name] = hashlib.sha256(raw).hexdigest()
        return raw

    _require(hashlib.sha256(retained("candidate.py")).hexdigest() == digest,
             "Worker snapshot differs from selected candidate")
    events = [json.loads(line, object_pairs_hook=_unique_object)
              for line in retained("trace.jsonl").splitlines()]
    _require(events and all(isinstance(e.get("event"), str) and _finite(e["at"])
                            for e in events), "Missing trace")
    end = events[-1]
    rejected = rc == 2
    mode = "cold" if final else settings["mode"]
    _require(events[0]["event"] == "snapshot" and all(
        events[0][k] == end[k] for k in ("candidate_sha256", "mode", "seed", "final")
    ), "Missing or inconsistent snapshot receipt")
    _require((bool(end.get("reason")) if rejected else end.get("reason") is None),
             "Inconsistent terminal reason")
    origin = _check_stages(events, mode, digest, end.get("reason"))
    _require(end["event"] == ("rejected" if rejected else "completed")
             and end["candidate_sha256"] == digest and end["final"] is final
             and end["mode"] == mode
             and end["seed"] == seed and _finite(end["elapsed_s"]) and end["elapsed_s"] >= 0,
             "Trace differs from launch or candidate")
    result = json.loads(retained("rejection.json" if rejected else "report.json"),
                        object_pairs_hook=_unique_object)
    _require(result["candidate_sha256"] == digest, "Candidate digest mismatch")
    if origin is not None:
        _require(not settings.get("fresh"), "Fresh assessment cannot reuse results")
        proof = json.loads(retained("reuse-origin.json"), object_pairs_hook=_unique_object)
        _check_origin(proof, origin, events, digest, result)
    else:
        path = output / "reuse-origin.json"
        _require(not path.exists() and not path.is_symlink(), "Unexpected reuse origin")
    if rejected:
        _require(not (output / "report.json").exists() and result["reason"]
                 and result["reason"] == end["reason"],
                 "Ambiguous candidate rejection")
        return {"status": "candidate_failure", "verdict": "FAIL", "score": None,
                "reason": result["reason"], "round_consumed": True, "evidence_files": evidence}
    _require(not (output / "rejection.json").exists(), "Ambiguous measurement")
    return {"status": "completed", "verdict": "PASS", "quality_passed": True,
            "score": _score(result, final, seed), "round_consumed": True,
            "evidence_files": evidence}
