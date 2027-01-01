"""Replay the retained benchmark separately under the Ascend application profiler."""

import csv
import json
import math
import os
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from inferrsi.benchmark.omni_http.omni_profile import KernelTimingError, kernel_summary
from inferrsi.harness.records.artifact_primitives import sha256


def read_operators(directory):
    durations, counts = Counter(), Counter()
    for path in sorted(directory.rglob("op_summary*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = (row.get("Op Name") or "").strip()
                try:
                    duration = float(row.get("Task Duration(us)") or "nan")
                except ValueError as exc:
                    raise KernelTimingError("Invalid msprof duration") from exc
                if not name or not math.isfinite(duration) or duration < 0:
                    raise KernelTimingError("Missing msprof operator name or invalid duration")
                durations[name] += duration
                counts[name] += 1
    if not durations or not sum(durations.values()):
        raise KernelTimingError("No operator timing in msprof output")
    return durations, counts


def _rank_tasks(path):
    # The DB records nanoseconds. Do not mix compute, transfer and synchronization rows.
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise KernelTimingError("Incomplete msprof database")
        devices = db.execute("SELECT DISTINCT deviceId FROM TASK").fetchall()
        if len(devices) != 1 or type(devices[0][0]) is not int or devices[0][0] not in range(4):
            raise KernelTimingError("Expected one logical rank per database")
        n, distinct = db.execute(
            "SELECT COUNT(*), COUNT(DISTINCT globalTaskId) FROM COMPUTE_TASK_INFO"
        ).fetchone()
        if not n or n != distinct:
            raise KernelTimingError("Missing or duplicated compute task identity")
        durations, counts = Counter(), Counter()
        rows = db.execute("""
            SELECT s.value, COUNT(*), SUM(t.endNs-t.startNs), MIN(t.endNs-t.startNs),
                   COUNT(DISTINCT t.globalTaskId), COUNT(t.endNs-t.startNs)
              FROM COMPUTE_TASK_INFO c LEFT JOIN TASK t USING(globalTaskId)
              LEFT JOIN STRING_IDS s ON s.id=c.name GROUP BY s.value
        """)
        for name, count, ns, minimum, keys, measured in rows:
            if (
                not isinstance(name, str)
                or not name.strip()
                or count != keys
                or count != measured
                or minimum < 0
                or not math.isfinite(ns)
            ):
                raise KernelTimingError("Invalid compute timing or task join")
            durations[name] += ns / 1000
            counts[name] += count
        if sum(counts.values()) != n or sum(durations.values()) <= 0:
            raise KernelTimingError("Missing compute timing or repeated task")
        return devices[0][0], durations, counts


def _h3_summary(traces):
    ranks, evidence = {}, {}
    for path in sorted(traces.glob("PROF_*/**/msprof_*.db")):
        if path.is_symlink() or not path.resolve().is_relative_to(traces.resolve()):
            raise KernelTimingError("Invalid profiler database location")
        try:
            rank, times, counts = _rank_tasks(path)
        except sqlite3.Error as error:
            raise KernelTimingError("Unsupported or incomplete msprof database") from error
        if str(rank) in evidence:
            raise KernelTimingError("Repeated rank in H3 capture")
        digest = sha256(path)
        ranks[f"logical_rank_{rank}"] = times, counts
        evidence[str(rank)] = {"sha256": digest, "tasks": sum(counts.values()), "ops": len(times)}
    if set(evidence) != set("0123"):
        raise KernelTimingError("Incomplete four-rank H3 capture")
    return {**kernel_summary(dict(sorted(ranks.items()))), "ranks": evidence}


def h3_profile(work, index, candidate, reference):
    """Use the same diagnostic binding for a fresh capture and for offline reporting."""
    output = work / "measurement"
    receipt = output / "diagnostic.json"
    expected = {"candidate_sha256": candidate, "reference_sha256": reference,
                "scenarios": ["8step", "50step"]}
    if (not receipt.is_file() or receipt.is_symlink() or output.is_symlink()
            or (output / "result.json").exists() or (work / "traces").is_symlink()
            or json.loads(receipt.read_bytes()) != expected):
        raise RuntimeError("Unbound H3 diagnostic replay")
    return dict(_h3_summary(work / "traces"), evidence_id=f"r{index}-{candidate[:12]}",
                snapshot_sha256=candidate, reference_sha256=reference, collector="msprof",
                coverage="CANN compute tasks only, four ranks, startup + one request per "
                         "scenario; summed microseconds, not scored")


def _profile_h3(command, retained, digest, index, destination, deadline):
    from inferrsi.harness.executor.trials.external import execute_trial

    limit = int(os.environ.get("H3_PROFILE_TIMEOUT_SECONDS", "2400"))
    if limit <= 0:
        raise ValueError("H3_PROFILE_TIMEOUT_SECONDS must be positive")
    start = time.monotonic()
    if start >= deadline:
        raise TimeoutError("No search budget left for profiling")
    deadline = min(deadline, start + limit)
    reference = Path(command[command.index("--reference") + 1]) / "reference.json"
    ref_hash = sha256(reference)
    # Keep raw databases. Failed or interrupted H3 runs must never trigger another replay.
    work = destination.parent.parent / "workspace" / f"profile-{index}"
    work.mkdir(parents=True, mode=0o700)
    traces = work / "traces"
    traces.mkdir()
    argv = ("msprof", f"--output={traces}", "--type=db", *command, "--diagnostic-only",
            "--output-dir", str(work / "measurement"))
    run = execute_trial(argv, Path.cwd(), work / "capture", deadline, None, include_cleanup=True)
    if (run["status"] != "completed" or not run["cleanup_verified"]
            or run.get("termination_requested")):
        raise RuntimeError(f"H3 profiling did not settle: {run['status']}")
    try:
        summary = h3_profile(work, index, digest, ref_hash)
    finally:
        if sha256(retained) != digest or sha256(reference) != ref_hash:
            raise RuntimeError("H3 diagnostic inputs changed during profiling")
        if time.monotonic() >= deadline:
            raise TimeoutError("H3 diagnostic deadline exceeded")
    destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def profile_retained(task, args, retained, index, destination, deadline):
    digest = sha256(retained)
    evidence_id = f"r{index}-{digest[:12]}"
    command = [sys.executable, "-m", "inferrsi", "benchmarks", "run", task]
    if task in ("qwen4-35b-ttft-npu", "qwen4-35b-pd-decode-npu"):
        command.append("evaluate")
    command.extend([*shlex.split(args), "--candidate", str(retained)])
    if task == "minimax-h3-t2va":
        return _profile_h3(command, retained, digest, index, destination, deadline)
    for attempt in (1, 2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("No search budget left for profiling")
        print(f"Profiling {evidence_id}, attempt {attempt}/2", flush=True)
        with tempfile.TemporaryDirectory(prefix="diagnostic-") as directory:
            work = Path(directory)
            traces = work / "traces"
            traces.mkdir()
            output = work / "measurement"
            try:
                subprocess.run(
                    ["msprof", f"--output={traces}", *command, "--output-dir", str(output)],
                    check=True, timeout=min(5400, remaining),
                )
                if not (output / "result.json").is_file():
                    raise KernelTimingError("Diagnostic replay did not finish")
                if not any(traces.rglob("op_summary*.csv")):
                    for capture in traces.glob("PROF_*"):
                        if capture.is_dir():
                            subprocess.run(
                                ["msprof", "--export=on", f"--output={capture}"],
                                check=True, timeout=max(0, deadline - time.monotonic()),
                            )
                summary = kernel_summary({task: read_operators(traces)})
            except (subprocess.CalledProcessError, KernelTimingError, csv.Error) as error:
                print(f"Diagnostic replay failed: {type(error).__name__}", flush=True)
                if attempt == 2:
                    raise
                continue
        if sha256(retained) != digest:
            raise RuntimeError("Retained source changed during profiling")
        summary.update(evidence_id=evidence_id, snapshot_sha256=digest,
                       collector="msprof", coverage="full diagnostic replay including startup")
        destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
