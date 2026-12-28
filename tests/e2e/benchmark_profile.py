"""Replay the retained benchmark separately under the Ascend application profiler."""

import csv
import hashlib
import json
import math
import shlex
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from inferrsi.benchmark.omni_http.omni_profile import KernelTimingError, kernel_summary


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


def profile_retained(task, args, retained, index, destination, deadline):
    digest = hashlib.sha256(retained.read_bytes()).hexdigest()
    evidence_id = f"r{index}-{digest[:12]}"
    command = [sys.executable, "-m", "inferrsi", "benchmarks", "run", task]
    if task == "qwen4-35b-ttft-npu":
        command.append("evaluate")
    command.extend([*shlex.split(args), "--candidate", str(retained)])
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
        if hashlib.sha256(retained.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Retained source changed during profiling")
        summary.update(evidence_id=evidence_id, snapshot_sha256=digest,
                       collector="msprof", coverage="full diagnostic replay including startup")
        destination.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
