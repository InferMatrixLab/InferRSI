"""Collect one unscored diagnostic inside the evaluation allocation."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


def backend():
    if os.getenv("CUDA_VISIBLE_DEVICES") and not (
            os.getenv("ASCEND_RT_VISIBLE_DEVICES") or os.getenv("ASCEND_VISIBLE_DEVICES")):
        return "nsys"
    return "msprof"


def resident_ttft(plan):
    policy = plan.get("round_execution", {})
    return (plan.get("task_source") == "benchmark" and policy.get("adapter") == "ascend_ttft"
            and policy.get("box") in ("on", "auto") and not policy.get("ineligible_reason")
            and plan["evaluation_settings"].get("box_profile") == "ttft-first-token-v1")


def resident_pd_decode(plan):
    policy = plan.get("round_execution", {})
    return (plan.get("task_source") == "benchmark" and policy.get("adapter") == "ascend_pd_decode"
            and policy.get("box") in ("on", "auto") and not policy.get("ineligible_reason")
            and plan["evaluation_settings"].get("decode_profile") == "pd-decode-span-v1")


def ascend_pd_decode(plan):
    return (plan.get("task_source") == "benchmark"
            and plan.get("evaluation_settings", {}).get("decode_profile") == "pd-decode-span-v1")


@contextmanager
def _lease(directory, plan):
    from inferrsi.harness.executor.serving.packaged import cold_service, retire
    from inferrsi.harness.records.artifact_primitives import sha256
    from inferrsi.harness.records.atomic_json import durable_write_json

    policy = plan.get("round_execution", {})
    if policy.get("adapter") not in ("ascend_ttft", "ascend_pd_decode") or policy["box"] == "off":
        yield
        return
    # The supervisor may time out during retirement, before the first lease receipt.
    durable_write_json(directory / "box-inflight.json", {"mode": "diagnostic"}, exclusive=True)
    if not retire(directory.parents[1], policy):
        raise RuntimeError("Cannot verify Box retirement")
    pending = {"candidate_sha256": sha256(directory / plan["candidate_name"])}
    with cold_service(directory, plan, pending, mode="diagnostic"):
        yield
    marker = directory / "box-execution.json"
    if marker.is_symlink() or json.loads(marker.read_bytes()).get("cleanup_verified") is not True:
        raise RuntimeError("Unconfirmed diagnostic cleanup")
    (directory / "box-inflight.json").unlink()


def _export(tool, vendor, traces):
    if vendor == "nsys":
        subprocess.run([tool, "export", "--type=sqlite", f"--output={traces / 'report.sqlite'}",
                        str(traces / "report.nsys-rep")], check=True)
    elif not any(traces.rglob("msprof_*.json")) and not any(traces.rglob("op_summary*.csv")):
        for path in traces.glob("PROF_*"):
            if path.is_dir() and not path.is_symlink():
                subprocess.run([tool, "--export=on", f"--output={path}"], check=True)


def main(directory, command):
    # Launch by absolute path with -I, then select the installed or frozen runtime.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from inferrsi.harness.profiler.search_evidence import summarize
    from inferrsi.harness.records.artifact_primitives import digest
    from inferrsi.harness.records.atomic_json import atomic_write_json

    output = directory / "capture.json"
    vendor = backend()
    tool = shutil.which(vendor)
    if not tool:
        atomic_write_json(output, {"available": False, "reason": vendor + "_unavailable"})
        return
    plan = json.loads((directory.parents[1] / "plan.json").read_bytes())
    binding = json.loads((directory.parent / "inflight.json").read_bytes())
    if digest(plan) != binding["plan_digest"] or digest(binding) != directory.name:
        raise ValueError("Diagnostic plan or binding changed")
    traces = directory / "traces"
    traces.mkdir(mode=0o700)
    if resident_ttft(plan):
        from inferrsi.harness.executor.serving.ascend_profile import run

        if vendor != "msprof":
            raise ValueError("Ascend diagnostics require msprof for offline export")
        atomic_write_json(output, run(directory, plan, binding, command, traces, tool))
        return
    if resident_pd_decode(plan):
        from inferrsi.harness.executor.serving.ascend_profile import run_pd_decode_box

        if vendor != "msprof":
            raise ValueError("Ascend diagnostics require msprof for offline export")
        atomic_write_json(
            output, run_pd_decode_box(directory, plan, binding, command, traces, tool)
        )
        return
    if ascend_pd_decode(plan):
        from inferrsi.harness.executor.serving.ascend_profile import run_pd_decode

        if vendor != "msprof":
            raise ValueError("Ascend diagnostics require msprof for offline export")
        with _lease(directory, plan):
            atomic_write_json(
                output, run_pd_decode(directory, plan, binding, command, traces, tool)
            )
        return
    options = ([f"--output={traces}"] if vendor == "msprof" else
               ["profile", "--trace=cuda,nvtx", f"--output={traces / 'report'}"])
    with _lease(directory, plan):
        # Inherit the outer process supervisor. The formal evaluator never uses
        # this transport or output directory.
        rc = subprocess.run([tool, *options, *command], check=False).returncode
    if rc:
        atomic_write_json(output, {"available": False, "reason": "replay_failed"})
        return
    try:
        _export(tool, vendor, traces)
        result = summarize(traces, vendor)
    except (ValueError, OSError, csv.Error, subprocess.CalledProcessError):
        result = {"available": False, "reason": "operator_timing_unavailable"}
    atomic_write_json(output, result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
