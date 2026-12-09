"""Use Box to prepare the service for an otherwise ordinary formal round."""

import json
from dataclasses import asdict
from pathlib import Path

from .. import evaluator
from ..executor import execute_service_attempt
from ..executor.device_lease import DeviceLease, resolve_box_lease_dir
from ..executor.serving._plan import is_private_service_snapshot
from ..executor.serving.box_resident import (
    finish_resident_batch,
    read_owner_record,
    read_round_profile,
    retire_resident_box,
    verify_and_acquire_resident,
)
from ..executor.serving.box_search import BoxSearchError, _classify_candidate_delta
from ..records.atomic_json import atomic_write_json


def execute(root, directory, plan, state, pending, deadline):
    from ._state import _service_round_choice

    parent = pending["parent"]
    config = plan["box_round"]
    profile = read_round_profile(root, config["registration"])

    def cold(reason, retirement):
        result = execute_service_attempt(root, directory, plan, pending, deadline)
        result["box_fallback"] = {"reason": reason, "retirement": retirement}
        return result

    if profile.supports(root, plan, parent, (pending,), formal=True):
        delta, reason = _classify_candidate_delta(
            parent, pending, profile, deadline, includes=plan["candidate_includes"],
            sealed=is_private_service_snapshot(root, Path(pending["source_repo"])),
        )
    else:
        reason = "box_profile_incompatible_with_current_conditions"
    if reason:
        owner = read_owner_record(root)
        if not retire_resident_box(root):
            return {
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", "resident_box_retirement_unverified",
                ),
                "cleanup_verified": False,
            }
        return cold(reason, {
            "domain_empty": True, "lease_released": True, "instance_id": owner.get("instance_id"),
        } if owner else None)
    if profile.is_compound:
        pending = {**pending, "box_delta": json.loads(json.dumps(asdict(delta)))}
    lease = DeviceLease(resolve_box_lease_dir(Path(config["lease_dir"]), require_env=True))
    idle_seconds = plan["evaluation_settings"].get("box_resident", {}).get(
        "idle_timeout_seconds", 300,
    )
    proxy, owner = verify_and_acquire_resident(
        root, plan, parent, profile, lease, idle_timeout_seconds=idle_seconds, formal=True,
    )
    keep_alive = require_recovery = False
    try:
        result = execute_service_attempt(
            root, directory, plan, pending, deadline, managed_search=proxy,
        )
        box = result["box"]
        require_recovery = result.get("client_cleanup_verified") is False
        if (
            box.get("activation") and not require_recovery
            and result["assessment"]["verdict"] in ("PASS", "FAIL")
            and result.get("profile_cleanup_verified") is not False
        ):
            record = {**pending, "execution": result, "assessment": result["assessment"]}
            reason = evaluator.service_settlement_reason(root, plan, state, record)
            selected = not reason and _service_round_choice(plan, state, record)[1]
            try:
                proxy.settle_round(box, keep=selected)
                keep_alive = True
            except (OSError, ValueError, BoxSearchError) as error:
                require_recovery = True
                result["box_handoff_error"] = str(error)
    finally:
        summary = finish_resident_batch(
            root, proxy, owner, keep_alive=keep_alive, require_recovery=require_recovery,
        )
    result["cleanup_verified"] = summary["cleanup_verified"] is True
    result["resident"] = {
        "state": summary["state"], "reused": proxy.reused, "service_id": proxy.service_id,
        **{key: summary.get(key) for key in ("instance_id", "lease_id", "service_pid")},
    }
    if summary.get("cleanup_error"):
        result["cleanup_error"] = summary["cleanup_error"]
    if result["box"].get("restart_required") and result["cleanup_verified"]:
        # A settled rejection occurred before benchmarking. Retain its receipt beside the cold run.
        admission = directory / "box-admission"
        admission.mkdir()
        atomic_write_json(directory / "execution/execution.json", result)
        for name in ("execution", "workspace", "request.json", "effective-config.json"):
            (directory / name).rename(admission / name)
        result = cold("restart_required", {
            "domain_empty": summary["domain_empty"], "lease_released": True,
            "instance_id": summary.get("instance_id"),
        })
        result["box_fallback"]["admission_receipt"] = (
            admission / "execution/execution.json"
        ).relative_to(root).as_posix()
    return result
