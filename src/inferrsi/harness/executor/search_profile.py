"""Build an independent replay from the same retained input and frozen workload."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from . import _profile_child, candidates
from ._ordinary import benchmark_command, project_invocation, validate_frozen_files
from ._task_protocol import TaskProtocolError, run_task_protocol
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
    command = benchmark_command(frozen / "benchmark.py", args, python=plan["python"],
                                launch_directory=directory / "execution")
    return command, directory, dict(os.environ, PYTHONDONTWRITEBYTECODE="1")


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
    output = directory / "capture.json"
    if (execution["cleanup_verified"] is not True or execution["status"] != "completed"
            or output.is_symlink() or not output.is_file() or output.stat().st_size > 16384):
        raise ValueError("Unconfirmed diagnostic termination")
    for launch in (directory / "execution").glob("launch-nested-*.json"):
        if launch.is_symlink() or json.loads(launch.read_bytes()).get("domain_empty") is not True:
            raise ValueError("Unconfirmed nested diagnostic cleanup")
    if (candidates.identity(source) != expected
            or (plan["task_source"] == "benchmark" and candidates.identity(copy) != expected)):
        raise ValueError("Retained input changed during diagnostic")
    capture = json.loads(output.read_bytes())
    if not isinstance(capture, dict) or set(capture) not in (
        {"available", "reason"}, {"available", "backend", "decoder", "raw_sha256", "operators"},
    ):
        raise ValueError("Unexpected diagnostic receipt")
    if not capture["available"]:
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
