"""Managed benchmark execution policy and receipt replay, separate from the CPU executor."""

import hashlib
import json
import os

from ...records.artifact_primitives import sha256
from .._task_protocol import STDOUT_LIMIT_BYTES, run_task_protocol


def execute_ordinary(root, directory, plan, deadline, execute=None):
    """Bind the installed Box launcher only to a session that explicitly requested it."""
    if execute is None:
        from .. import execute_ordinary as execute

    if plan.get("round_execution", {}).get("box", "off") == "off":
        return execute(root, directory, plan, deadline)
    from .. import _packaged_child

    return execute(root, directory, plan, deadline, boxed_child=_packaged_child)


_ASCEND_ADAPTERS = ("ascend_ttft", "ascend_pd_decode")


def resolve_round_execution(manifest, *, box=None, async_overlap=None, box_zygote=None,
                            settings=None, local_target=False):
    """Resolve one task at a time. Undeclared legacy tasks keep their old plan."""
    policy = manifest.get("round_execution")
    if box not in (None, "auto", "on", "off") or async_overlap not in (None, "on", "off"):
        raise ValueError("Invalid benchmark execution override")
    if box_zygote not in (None, "auto", "on", "off"):
        raise ValueError("Invalid benchmark Zygote override")
    if policy is None:
        if box not in (None, "off") or async_overlap == "on" or box_zygote == "on":
            raise ValueError("Task has not declared a round execution adapter")
        return {}
    if (not isinstance(policy, dict) or set(policy) != {"adapter", "box", "async_overlap"}
            or policy["adapter"] not in (*_ASCEND_ADAPTERS, "python_worker", "python_sources")
            or policy["box"] not in ("auto", "on", "off")
            or type(policy["async_overlap"]) is not bool):
        raise ValueError("Invalid task round_execution declaration")
    overlap = policy["async_overlap"] if async_overlap is None else async_overlap == "on"
    resolved = {"adapter": policy["adapter"], "box": box or policy["box"],
                "async_overlap": overlap}
    if box_zygote == "on" and (resolved["box"] == "off" or policy["adapter"] != "ascend_ttft"):
        raise ValueError("Required Box Zygote needs an enabled Ascend serving adapter")
    if box_zygote is not None:
        resolved["box_zygote"] = box_zygote
    if policy["adapter"] in _ASCEND_ADAPTERS and resolved["box"] != "off":
        reason = (settings or {}).get("box_ineligible_reason")
        if local_target and not reason:
            from ..device_lease import resolve_box_lease_dir

            if os.name != "posix" or not os.getenv("INFERRSI_BOX_LEASE_DIR"):
                reason = "no_managed_resident_device_lease"
            else:
                resolve_box_lease_dir()
        if reason:
            if resolved["box"] == "on" or box_zygote == "on":
                raise ValueError(f"Required Box profile unavailable: {reason}")
            resolved["ineligible_reason"] = reason
    elif (local_target and policy["adapter"] not in _ASCEND_ADAPTERS
          and resolved["box"] != "off" and os.name != "posix"):
        if resolved["box"] == "on":
            raise ValueError("Required Box source worker needs a private Unix socket")
        resolved["ineligible_reason"] = "unsupported_source_worker_platform"
    return {"round_execution": resolved}


def assess_packaged_task(root, directory, plan, execution):
    """Invoke the assessor from the task resources originally supplied by Apps."""
    policy = plan.get("round_execution", {})
    boxed = policy.get("box", "off") != "off"
    proof = directory / "box-execution.json"
    verified_digest = None
    transaction_files = {}
    if boxed and proof.is_file():
        if proof.is_symlink() or proof.stat().st_size > STDOUT_LIMIT_BYTES:
            raise ValueError("Unsafe packaged Box receipt")
        raw = proof.read_bytes()
        verified_digest = hashlib.sha256(raw).hexdigest()
        receipt = json.loads(raw)
        if (receipt.get("version") != 1
                or receipt.get("adapter") != policy["adapter"]
                or receipt.get("policy") != policy
                or receipt.get("attempt_id") != directory.name.removeprefix("attempt-")
                or receipt.get("candidate_sha256") != sha256(directory / "candidate.py")
                or receipt.get("cleanup_verified") is not True
                or (directory.parent == root / "final")
                != (receipt["mode"] == "independent_final")):
            raise ValueError("Box receipt does not prove the submitted attempt and cleanup")
        if policy["adapter"] in _ASCEND_ADAPTERS:
            from .packaged import verify_transactions

            transaction_files = verify_transactions(root, directory, receipt)
        elif receipt["mode"] != "independent_final":
            from .packaged_python import verify_preparation

            transaction_files = verify_preparation(root, directory, receipt, plan)
        execution = {**execution, "box_execution": receipt}
    elif boxed and execution.get("returncode") == 0:
        raise ValueError("Missing packaged Box execution receipt")
    result = run_task_protocol(
        root / "frozen", plan["frozen_files"]["optimization.py"], "assess",
        launch_directory=directory, directory=directory,
        settings=plan["evaluation_settings"], execution=execution,
    )
    if verified_digest is not None:
        if proof.is_symlink() or not proof.is_file() or sha256(proof) != verified_digest:
            raise ValueError("Packaged Box receipt changed during assessment")
        result.setdefault("evidence_files", {}).update({proof.name: verified_digest,
                                                        **transaction_files})
        result["box_mode"] = receipt["mode"]
        result["box_execution"] = _execution_summary(receipt)
    return result


def _execution_summary(proof):
    """Keep launch scope and fallbacks visible without exposing the worker's private files."""
    info = {"mode": proof["mode"], "scope": proof.get("scope", "inference_service"),
            "cleanup_verified": proof["cleanup_verified"]}
    if proof["mode"] == "independent_final":
        info["scope"] = "cold_final"
    if reason := proof.get("reason"):
        info["reason"] = reason
    if "worker_reused" in proof:
        info["worker_reused"] = proof["worker_reused"]
    if proof.get("routes"):
        info["routes"] = []
        for route in proof["routes"]:
            launch = route.get("launch_route") or {}
            zygote = route.get("zygote") or {}
            row = {
                "requested": route["requested"], "mode": route.get("mode"),
                "resident_reused": route["resident_reused"],
                "zygote_route": launch.get("mode"), "zygote_reason": launch.get("reason"),
                "zygote_reused": zygote.get("reused"), "generation": zygote.get("generation"),
                "reason": route.get("reason"), "disposition": route["disposition"],
                "window": {name: route[name] for name in (
                    "started_at", "ready_at", "measured_at", "ended_at",
                ) if name in route},
            }
            info["routes"].append(row)
    return info
