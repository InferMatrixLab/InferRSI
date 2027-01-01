"""Child-side routing for sealed benchmark attempts. The original task owns scoring."""
from __future__ import annotations

import json
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ...records.artifact_primitives import digest, sha256
from ...records.atomic_json import atomic_write_json
from ..device_lease import DeviceLease, resolve_box_lease_dir

_ASCEND_ADAPTERS = ("ascend_ttft", "ascend_pd_decode")


def retire(root: Path, policy: dict) -> bool:
    """A cold run cannot race a resident service or an outstanding worker transaction."""
    if policy["adapter"] not in _ASCEND_ADAPTERS:
        from . import packaged_python

        return packaged_python.retire(root)
    from .box_resident import retire_resident_box, retire_session_zygote

    if not retire_resident_box(root, timeout=90.0):
        return False
    if policy["adapter"] == "ascend_pd_decode":
        return True
    lease = None
    if (root / "zygote/campaign-owner.json").exists():
        lease = DeviceLease(resolve_box_lease_dir())
    return retire_session_zygote(root, lease=lease, tensor_parallel_group=True)


def record(directory, plan, pending, **fields):
    receipt = {
        "version": 1, "adapter": plan["round_execution"]["adapter"],
        "candidate_sha256": pending["candidate_sha256"],
        "attempt_id": pending.get("attempt_id") or directory.name.removeprefix("attempt-"),
        "policy": plan["round_execution"], **fields,
    }
    atomic_write_json(directory / "box-execution.json", receipt)
    return receipt


def recover_attempt(root, attempt, policy):
    """An absent launcher does not establish cleanup of a detached service."""
    if policy["adapter"] in _ASCEND_ADAPTERS:
        from ...records.box_transactions import AttemptTransactions

        attempt_id = Path(attempt).name.removeprefix("attempt-")
        _, unresolved = AttemptTransactions(root, attempt, attempt_id).snapshot()
        if unresolved:
            raise ValueError("Unresolved packaged Box transaction blocks recovery")
    if not retire(root, policy):
        raise ValueError("Packaged service retirement is unconfirmed")


def verify_transactions(root, directory, receipt):
    """Bind every retained dispatch and settlement, including a rejected hot route."""
    from ...records.box_transactions import AttemptTransactions, response_digest

    attempt = directory.relative_to(root).as_posix()
    ledger = AttemptTransactions(root, attempt, receipt["attempt_id"])
    refs, unresolved = ledger.snapshot()
    routes = receipt.get("routes", [])
    if unresolved or refs != (routes[-1]["transactions"] if routes else []):
        raise ValueError("Box transactions are unresolved or differ from the last handoff")
    for route in routes:
        if route["cleanup_verified"] is not True:
            raise ValueError("Unverified Box route")
        ledger.verify(route["transactions"])
    files = {Path(ref["path"]).relative_to(attempt).as_posix(): ref["sha256"] for ref in refs}
    if receipt["mode"] in ("hot_patch", "reference", "warm_restart", "cold_restart"):
        if not routes:
            raise ValueError("Missing Box serving route")
        last = routes[-1]
        restart = None
        if receipt["mode"] in ("warm_restart", "cold_restart"):
            warm = last["launch_route"].get("mode") == "zygote"
            if (receipt["mode"] != last["mode"] or last["pid"] != receipt["pid"]
                    or warm != (receipt["mode"] == "warm_restart")
                    or (warm and not last["zygote"].get("generation"))):
                raise ValueError("Box restart mode differs from the service launch")
            restart = {
                "pid": last["pid"], "tree": receipt["tree"],
                "launch_route": last["launch_route"], "zygote": last["zygote"],
            }
        files.update(ledger.verify_witness(last["workers"], last["evidence"], restart=restart))
    if receipt["mode"] in ("hot_patch", "reference"):
        evidence = routes[-1]["evidence"]
        settlements = {
            (ref["transaction_id"], ref["operation_id"]): ref["path"]
            for ref in refs if ref["event"] == "settled"
        }
        seen = set()
        for stage, operation in (
            ("install", "install"), ("evaluation_reset", "reset_state"),
            ("check", "check"), ("uninstall", "uninstall"), ("idle_reset", "reset_state"),
        ):
            if receipt["mode"] == "reference" and stage in ("install", "check", "uninstall"):
                continue
            event = evidence[stage]
            key = event["transaction_id"], event["operation_id"]
            if key in seen or key not in settlements:
                raise ValueError("Missing or reused Box transaction")
            seen.add(key)
            result = json.loads((root / settlements[key]).read_bytes())
            phase = "observed" if operation == "check" else "committed"
            if (result["operation"] != operation or result["phase"] != phase
                    or result["code"] != "ok" or result["phase"] != event["phase"]):
                raise ValueError("Uncommitted Box operation")
            view = dict(event)
            full_hash = view.pop("response_sha256", None)
            if (not full_hash or full_hash != result.get("response_sha256")
                    or response_digest(view) != result.get("evidence_sha256")):
                raise ValueError("Box evidence differs from the settled worker response")
        if seen != settlements.keys():
            raise ValueError("Unexpected Box transaction on a hot route")
    return files


@contextmanager
def cold_service(directory, plan, pending, **fields):
    """Use the same frozen device admission for cold rounds, Finals and diagnostics."""
    from .packaged_ascend import cold_launch

    policy = plan["round_execution"]
    if policy.get("ineligible_reason") and "INFERRSI_BOX_LEASE_DIR" not in os.environ:
        # Only a plan frozen for unmanaged execution can run without a lease.
        record(directory, plan, pending, cleanup_verified=True, **fields)
        yield
        return
    with cold_launch(directory, plan, pending, **fields):
        yield


@contextmanager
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
    final = pending["kind"] == "final"
    if not final and (pending["kind"] != "round" or time.time() >= pending["evaluation_deadline"]):
        raise ValueError("No eligible benchmark search attempt")
    if final and not retire(root, policy):
        raise ValueError("Independent final requires verified resident and Zygote retirement")
    if policy["adapter"] not in _ASCEND_ADAPTERS:
        if final:
            record(directory, plan, pending, mode="independent_final", cleanup_verified=True)
            yield False
            return
        from . import packaged_python

        packaged_python.run_entry(
            entry, arguments, launch_directory, context["execute_trial"], plan, pending,
        )
        yield True
        return

    from .packaged_ascend import NativePDRound, NativeRound

    reason = policy.get("ineligible_reason")
    if reason and (policy["box"] == "on" or policy.get("box_zygote") == "on"):
        raise ValueError(f"Required Box unavailable: {reason}")
    if final or reason:
        if not final and not retire(root, policy):
            raise ValueError("Unverified resident cannot be replaced with a cold service")
        fields = {"mode": "independent_final"} if final else {"mode": "cold", "reason": reason}
        with cold_service(directory, plan, pending, **fields):
            yield False
        return
    round_cls = NativePDRound if policy["adapter"] == "ascend_pd_decode" else NativeRound
    with ExitStack() as stack:
        context["task_box"] = round_cls(root, directory, plan, pending, trial_stack=stack)
        yield False
