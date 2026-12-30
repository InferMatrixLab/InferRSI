"""Use Box to prepare the service for an otherwise ordinary formal round."""

from contextlib import nullcontext
from pathlib import Path
from subprocess import CalledProcessError

from inferrsi.box.protocol import BoxError

from .. import evaluator
from ..evaluator.service_evidence import service_round_choice
from ..executor.device_lease import DeviceLease, resolve_box_lease_dir
from ..executor.serving._plan import (
    is_private_service_snapshot,
    resolve_resident_idle_timeout_seconds,
)
from ..executor.serving.box_resident import (
    finish_resident_batch,
    read_owner_record,
    read_round_profile,
    retire_resident_box,
    retire_session_zygote,
    verify_and_acquire_resident,
)
from ..executor.serving.box_search import (
    BoxSearchError,
    _classify_candidate_delta,
    qualified_runtime_box_adapter,
)
from ..records import service_io
from ..records.atomic_json import atomic_write_json
from . import _service_stages


def execute(
    root, directory, plan, state, pending, deadline, *,
    caller_lock_path=None, session_lock_factory=None, progress=None,
):
    def _session_lock():
        return session_lock_factory() if session_lock_factory is not None else nullcontext()

    parent = pending["parent"]
    config = plan["box_round"]
    dynamic = "adapter" in config
    local = config.get("enrollment_mode") == service_io.LOCAL_BOX_ROUND
    try:
        if config.get("reason"):
            profile = None
        elif dynamic:
            raw = config["adapter"]
            profile = (
                qualified_runtime_box_adapter(root, plan, parent, raw) if raw is not None else None
            )
        else:
            profile = read_round_profile(root, config["registration"])
    except (OSError, ValueError):
        profile = None
    supported = profile is not None and profile.supports(
        root, plan, parent, (pending,), formal=True,
    )
    lease = None
    reason = config.get("reason")
    if supported and not config.get("lease_dir"):
        supported = False
        reason = "box_lease_unavailable"
    if supported:
        try:
            lease = DeviceLease(resolve_box_lease_dir(Path(config["lease_dir"]), require_env=True))
        except (OSError, ValueError):
            if not local:
                raise
            supported = False
            reason = "box_lease_unavailable"
    idle_seconds = resolve_resident_idle_timeout_seconds(plan["evaluation_settings"])

    def acquire(loaded, *, replace_drifted=True):
        with _session_lock():
            return verify_and_acquire_resident(
                root, plan, loaded, profile, lease, idle_timeout_seconds=idle_seconds,
                formal=True, replace_drifted=replace_drifted,
                caller_lock_path=caller_lock_path,
            )

    def run(proxy, owner, *, resident_cold=False):
        keep_alive = require_recovery = False
        try:
            result = _service_stages.execute_attempt(
                root, directory, plan, pending, deadline, managed_search=proxy,
                resident_cold=resident_cold, progress=progress,
            )
            box = result["box"]
            require_recovery = result.get("client_cleanup_verified") is False
            profile_clean = result.get("profile_cleanup_verified") is not False
            keep_alive = (
                proxy.reused
                and profile_clean
                and not any(step["id"] == "service" for step in result["steps"])
            )
            if (
                (box.get("activation") or box.get("cold_loaded"))
                and not require_recovery
                and result["assessment"]["verdict"] in ("PASS", "FAIL")
                and profile_clean
            ):
                record = {**pending, "execution": result, "assessment": result["assessment"]}
                selected = (
                    record["assessment"]["verdict"] == "PASS"
                    and not evaluator.service_settlement_reason(
                        root, plan, state, record, operator=_service_stages.operator_verifier(plan),
                        task_checks=(pending.get("pre_check") or {}).get("task_checks", ()),
                    )
                    and service_round_choice(plan, record, state["best"])[1]
                )
                if selected or not resident_cold:
                    try:
                        proxy.settle_round(box, keep=selected)
                        keep_alive = True
                    except (OSError, ValueError, BoxSearchError) as error:
                        require_recovery = not resident_cold
                        result["box_handoff_error"] = str(error)
        finally:
            with _session_lock():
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
        return result, summary

    def archive(result, name):
        receipt_dir = directory / name
        receipt_dir.mkdir()
        atomic_write_json(directory / "execution/execution.json", result)
        for filename in ("execution", "workspace", "request.json", "effective-config.json"):
            path = directory / filename
            if path.exists():
                path.rename(receipt_dir / filename)
        return (receipt_dir / "execution/execution.json").relative_to(root).as_posix()

    def cold(reason, retirement, *, enroll=True):
        fallback = {"reason": reason, "retirement": retirement}
        if supported and enroll:
            try:
                proxy, owner = acquire(pending)
            except CalledProcessError:
                # A cold revision can remove an enrolled module.
                fallback["enrollment_error"] = "cannot_read_enrolled_sources"
            else:
                result, _ = run(proxy, owner, resident_cold=True)
                if (
                    not result["cleanup_verified"] or result["box"].get("cold_loaded")
                    or not any(step["id"] == "service" for step in result["steps"])
                ):
                    if (
                        progress is not None
                        and not result.get("measurements")
                        and (result.get("assessment") or {}).get("verdict") != "PASS"
                    ):
                        progress.fail_early()
                    return {**result, "box_fallback": fallback}
                fallback["enrollment_receipt"] = archive(result, "box-cold-enrollment")
        if not retire_session_zygote(root, lease=lease):
            if progress is not None:
                progress.fail_early()
            return {
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", "session_zygote_retirement_unverified",
                ),
                "cleanup_verified": False,
                "box_fallback": fallback,
            }
        result = _service_stages.execute_attempt(
            root, directory, plan, pending, deadline, progress=progress,
        )
        return {**result, "box_fallback": fallback}

    def retired(owner):
        return {
            "domain_empty": True, "lease_released": True, "instance_id": owner.get("instance_id"),
        } if owner else None

    source_rejection = None
    if supported:
        try:
            cand_sealed = is_private_service_snapshot(root, Path(pending["source_repo"]))
            parent_sealed = is_private_service_snapshot(root, Path(parent["source_repo"]))
            delta, reason = _classify_candidate_delta(
                parent, pending, profile, deadline, includes=plan["candidate_includes"],
                sealed=cand_sealed or parent_sealed,
                private_candidate=cand_sealed,
                before_launch=read_owner_record(root) is None,
            )
        except BoxError as error:
            reason, source_rejection = error.code, str(error)
    elif not reason:
        if local:
            reason = "incompatible_local_box_deployment"
        elif profile is not None:
            reason = "box_profile_incompatible_with_current_conditions"
        else:
            reason = "missing_box_adapter" if dynamic else "invalid_frozen_box_round_profile"
    if reason:
        with _session_lock():
            owner = read_owner_record(root)
            retired_ok = retire_resident_box(root)
        if not retired_ok:
            if progress is not None:
                progress.fail_early()
            return {
                "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", "resident_box_retirement_unverified",
                ),
                "cleanup_verified": False,
            }
        result = cold(reason, retired(owner))
        if source_rejection:
            result["box_fallback"]["source_rejection"] = source_rejection
        return result
    if profile.is_compound:
        pending = {**pending, "box_delta": delta.payload()}
    proxy, owner = acquire(parent, replace_drifted=False)
    if proxy is None:
        return cold("resident_binding_changed", retired(owner))
    result, summary = run(proxy, owner)
    startup_unsupported = result["box"].get("startup_unsupported")
    needs_cold_fallback = bool(startup_unsupported or result["box"].get("restart_required"))
    if result["cleanup_verified"] and needs_cold_fallback:
        admission = archive(result, "box-admission")
        reason = result["box"].get("fallback_reason", "restart_required")
        result = cold(reason, retired(summary), enroll=not startup_unsupported and not dynamic)
        result["box_fallback"]["admission_receipt"] = admission
    elif needs_cold_fallback and progress is not None:
        progress.fail_early()
    return result
