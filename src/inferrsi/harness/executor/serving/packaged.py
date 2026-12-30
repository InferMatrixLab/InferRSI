"""Child-side routing for sealed benchmark attempts. The original task owns scoring."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ...records.artifact_primitives import digest, sha256
from ...records.atomic_json import atomic_write_json
from ..device_lease import DeviceLease, resolve_box_lease_dir


def retire(root: Path, policy: dict) -> bool:
    """A cold run cannot race a resident service or an outstanding worker transaction."""
    if policy["adapter"] != "ascend_ttft":
        from . import packaged_python

        return packaged_python.retire(root)
    from .box_resident import retire_resident_box, retire_session_zygote

    if not retire_resident_box(root, timeout=90.0):
        return False
    lease = None
    if (root / "zygote/campaign-owner.json").exists():
        lease = DeviceLease(resolve_box_lease_dir())
    return retire_session_zygote(root, lease=lease)


def record(directory, plan, pending, **fields):
    receipt = {
        "version": 1, "adapter": plan["round_execution"]["adapter"],
        "candidate_sha256": pending["candidate_sha256"],
        "attempt_id": pending.get("attempt_id") or directory.name.removeprefix("attempt-"),
        "policy": plan["round_execution"], **fields,
    }
    atomic_write_json(directory / "box-execution.json", receipt)
    return receipt


def prepare_entry(entry, arguments, launch_directory, context):
    """Resolve the attempt in the target environment, including under an evaluation prefix."""
    from .._ordinary import validate_frozen_files

    root = entry.parent.parent
    directory = launch_directory.parent
    plan = json.loads((root / "plan.json").read_bytes())
    state = json.loads((root / "state.json").read_bytes())
    pending = state["pending"]
    if (plan.get("task_source") != "benchmark" or entry != root / "frozen/benchmark.py"
            or state.get("plan_digest") != digest(plan) or not pending
            or pending["path"] != directory.relative_to(root).as_posix()
            or sha256(directory / "candidate.py") != pending["candidate_sha256"]):
        raise ValueError("Packaged Box submission differs from the frozen attempt")
    validate_frozen_files(root / "frozen", plan["frozen_files"])
    policy = plan["round_execution"]
    if pending["kind"] == "final":
        if not retire(root, policy):
            raise ValueError("Independent final requires verified resident and Zygote retirement")
        record(directory, plan, pending, mode="independent_final", cleanup_verified=True)
        return False
    if pending["kind"] != "round" or time.time() >= pending["evaluation_deadline"]:
        raise ValueError("No eligible benchmark search attempt")
    if policy["adapter"] != "ascend_ttft":
        from . import packaged_python

        packaged_python.run_entry(
            entry, arguments, launch_directory, context["execute_trial"], plan, pending,
        )
        return True
    reason = policy.get("ineligible_reason")
    if os.name != "posix" or not os.getenv("INFERRSI_BOX_LEASE_DIR"):
        reason = reason or "no_managed_resident_device_lease"
    if reason:
        if policy["box"] == "on" or policy.get("box_zygote") == "on":
            raise ValueError(f"Required Box unavailable: {reason}")
        if not retire(root, policy):
            raise ValueError("Unverified resident cannot be replaced with a cold service")
        record(directory, plan, pending, mode="cold", reason=reason, cleanup_verified=True)
        return False
    from .packaged_ascend import NativeRound

    context["task_box"] = NativeRound(root, directory, plan, pending)
    return False
