"""Build an independent replay from the same retained input and frozen workload."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from ..profiler.search_evidence import MSPROF_PD_DECODE, MSPROF_TTFT, read_capture
from ..records.artifact_primitives import digest
from ..records.optimization_log import read_regular
from . import _profile_child, candidates
from ._ordinary import benchmark_command, project_invocation, validate_frozen_files
from ._task_protocol import STDOUT_LIMIT_BYTES, TaskProtocolError, run_task_protocol
from .launch_records import inspect_launch_record
from .trials.external import execute_trial


def _workload(root, directory, plan, deadline):
    source = directory / plan["candidate_name"]
    if plan["task_source"] == "project":
        baseline = directory / "baseline"
        candidates.retain(root / plan["baseline_path"], baseline)
        command, env = project_invocation(
            root, directory / "execution", plan,
            {"argv": plan["evaluation_settings"]["measure_command"], "side": "candidate"},
            source, baseline, sequential=plan["schema_version"] == 4,
        )
        return command, source, env

    frozen = root / "frozen"
    validate_frozen_files(frozen, plan["frozen_files"])
    args = run_task_protocol(
        frozen, plan["frozen_files"]["optimization.py"], "arguments",
        candidate=source, output=directory / "measurement", settings=plan["evaluation_settings"],
        deadline=deadline, launch_directory=directory,
    )
    if _profile_child.resident_ttft(plan) or _profile_child.resident_pd_decode(plan):
        end = time.time() + deadline - time.monotonic()
        return [str(end), *args], directory, dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if _profile_child.ascend_pd_decode(plan):
        return args, directory, dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    command = benchmark_command(frozen / "benchmark.py", args, python=plan["python"],
                                launch_directory=directory / "execution")
    return command, directory, dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


def _require_cleanup(directory, execution, plan, expected):
    # The launcher, nested workloads and detached services have distinct lifetimes.
    if execution.get("cleanup_verified") is not True:
        raise ValueError("Unconfirmed diagnostic termination")
    launches = [directory / "launch-profile.json",
                *(directory / "execution").glob("launch-nested-*.json")]
    for path in launches:
        evidence = inspect_launch_record(directory, path.relative_to(directory).as_posix())
        if evidence["observation"] not in ("not_spawned", "recorded_empty", "observed_empty"):
            raise ValueError("Unconfirmed diagnostic launch cleanup")
    intent = directory / "box-inflight.json"
    if intent.exists() or intent.is_symlink():
        raise ValueError("Unconfirmed diagnostic Box retirement or release")
    pd_cleanup = directory / "pd-cleanup-inflight.json"
    if pd_cleanup.exists() or pd_cleanup.is_symlink():
        raise ValueError("Unconfirmed 1P1D diagnostic cleanup")
    marker = directory / "box-execution.json"
    if _profile_child.resident_ttft(plan) or _profile_child.resident_pd_decode(plan):
        from .serving.packaged import verify_transactions

        if not marker.exists() and not marker.is_symlink():
            return
        receipt = json.loads(read_regular(marker, STDOUT_LIMIT_BYTES))
        if (receipt.get("attempt_id") != directory.name
                or receipt.get("cleanup_verified") is not True
                or receipt.get("candidate_sha256") != expected
                or receipt.get("policy") != plan["round_execution"]):
            raise ValueError("Unconfirmed diagnostic Box handoff")
        verify_transactions(directory.parents[1], directory, receipt)
        return receipt
    if marker.exists() or marker.is_symlink():
        receipt = json.loads(read_regular(marker, 16384))
        if (receipt.get("mode") != "diagnostic" or receipt.get("cleanup_verified") is not True
                or receipt.get("candidate_sha256") != expected
                or receipt.get("policy") != plan.get("round_execution")):
            raise ValueError("Unconfirmed diagnostic Box cleanup")


def replay(root, directory, plan, source, expected, deadline):
    """Expose only a bounded aggregate. Keep trial failures separate from formal scores."""
    prefix = plan["evaluation_prefix"]
    backend = _profile_child.backend()
    if not prefix and not shutil.which(backend):
        return {"available": False, "reason": backend + "_unavailable"}
    if time.monotonic() >= deadline:
        return {"available": False, "reason": "budget_exhausted"}
    copy = directory / plan["candidate_name"]
    if candidates.retain(source, copy) != expected:
        raise ValueError("Retained input changed before diagnostic")
    try:
        workload, cwd, env = _workload(root, directory, plan, deadline)
    except TaskProtocolError as error:
        if error.cleanup_verified is not True:
            raise
        return {"available": False, "reason": "replay_setup_failed"}
    command = (*prefix, plan["python"], "-I", "-B", str(Path(_profile_child.__file__).resolve()),
               str(directory), *workload)
    execution = execute_trial(
        command, cwd, directory / "execution", deadline, None, environment=env,
        include_cleanup=True, launch_path=directory / "launch-profile.json",
    )
    proof = _require_cleanup(directory, execution, plan, expected)
    validate_frozen_files(root / "frozen", plan["frozen_files"])
    members = list(candidates.members(source)) if source.is_dir() else None
    if (digest(json.loads((root / "plan.json").read_bytes())) != digest(plan)
            or candidates.identity(source) != expected
            or candidates.identity(copy, members) != expected):
        raise ValueError("Retained input changed during diagnostic")
    if execution["status"] != "completed":
        reason = "replay_timeout" if execution["status"] == "timeout" else "replay_failed"
        return {"available": False, "reason": reason}
    capture = read_capture(directory / "capture.json")
    if not capture["available"]:
        return capture
    if _profile_child.resident_ttft(plan):
        if (capture.get("decoder") != MSPROF_TTFT or not proof or proof.get("requests") != 1
                or len(proof["routes"][-1]["workers"]) != len(capture["devices"])):
            return {"available": False, "reason": "incomplete_device_coverage"}
        return capture
    if _profile_child.ascend_pd_decode(plan):
        expected_devices = plan["evaluation_settings"].get("decode_device_count")
        if (capture.get("decoder") != MSPROF_PD_DECODE
                or type(expected_devices) is not int or expected_devices < 1
                or len(capture.get("devices") or ()) != expected_devices):
            return {"available": False, "reason": "incomplete_device_coverage"}
        if _profile_child.resident_pd_decode(plan) and proof:
            if proof.get("mode") in ("hot_patch", "reference", "cold_restart"):
                decode_workers = [
                    w for w in proof["routes"][-1]["workers"] if w.get("side") == "decode"
                ]
                if len(decode_workers) != len(capture["devices"]):
                    return {"available": False, "reason": "incomplete_device_coverage"}
        return capture
    if plan["task_source"] == "benchmark":
        # The same offline verifier checks the replay. Never import its score.
        try:
            result = run_task_protocol(
                root / "frozen", plan["frozen_files"]["optimization.py"], "assess",
                directory=directory, settings=plan["evaluation_settings"], execution=execution,
                deadline=deadline, launch_directory=directory,
            )
        except TaskProtocolError as error:
            if error.cleanup_verified is not True:
                raise
            return {"available": False, "reason": "replay_unverified"}
        if result.get("status") != "completed":
            return {"available": False, "reason": "replay_unverified"}
    return capture
