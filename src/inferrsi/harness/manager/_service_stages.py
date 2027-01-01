"""Stage boundaries inside the existing service campaign lock and round ledger."""

import time
from functools import partial
from pathlib import Path

from .. import evaluator, executor
from ..evaluator import _paired_baseline, _s4_isolated, _s4_matrix, _screening_evidence, s4
from ..evaluator.reference_guard import REFERENCE_CHECK_UNAVAILABLE
from ..executor.device_lease import DeviceLease, LeaseError, resolve_box_lease_dir
from ..executor.serving._box_devices import service_launch
from ..executor.serving.hardware import supports_gpu_screening
from ..records import service_io
from ..records.atomic_json import atomic_write_json


def operator_verifier(plan):
    """Bind offline replay only for campaigns that require cold operator evidence."""
    if plan["evaluation_settings"].get("verify_cold_operator") is True:
        from ..evaluator import _cold_operator

        return _cold_operator
    return None


def validate_screening(settings):
    """Keep optional GPU model validation outside the generic executor's import graph."""
    if "gpu_screening" in settings:
        from ..executor.serving.gpu_s1.policy import validate_gpu_screening

        validate_gpu_screening(settings)


def gpu_s1_enabled(plan):
    """Apply the frozen screening mode before loading the estimator or recording feedback."""
    return (plan.get("candidate_pre_check") == _screening_evidence.LEVEL
            and supports_gpu_screening(plan["evaluation_settings"]))


def execute_attempt(root, directory, plan, pending, deadline, *, cold_control=None, **options):
    """Bind device ownership and optional screening outside the generic CPU executor."""
    if "cold_device_lease" in plan["evaluation_settings"]:
        if cold_control is not None:
            if (pending["kind"] != "baseline_launch" or not options.get("before_runtime")
                    or cold_control.directory != resolve_box_lease_dir()):
                raise ValueError("Invalid cold calibration reservation")
            options["device_lease"] = cold_control
        else:
            options["device_lease"] = DeviceLease(resolve_box_lease_dir())
    elif (box := plan.get("box_round")) and (
        pending["kind"] in ("round", "final") and not options.get("managed_search")
    ):
        try:
            if not box.get("lease_dir"):
                raise LeaseError("Missing Box lease directory")
            path = resolve_box_lease_dir(Path(box["lease_dir"]), require_env=False)
            keys, environment = service_launch(
                root, plan, pending.get("service_devices"), pending["conditions"],
            )
            if not keys:
                raise LeaseError("Missing Box devices")
            options.update(device_lease=DeviceLease(path), lease_devices=keys,
                           environment=environment)
        except (LeaseError, OSError, ValueError):
            if progress := options.get("progress"):
                progress.fail_early()
            return {
                "assessment": evaluator.service_assessment("INCONCLUSIVE", "box_lease_unavailable"),
                "cleanup_verified": True, "steps": [], "elapsed_seconds": 0,
            }
    if (plan.get("candidate_pre_check") == "multistage"
            and "mindie_screening" in plan["evaluation_settings"]):
        from ..executor.serving import _mindie

        if pending["kind"] == "round" or _mindie.is_baseline(plan, pending):
            options["advisory"] = _mindie.Attempt(
                root, plan, pending, options.get("managed_search"),
            )
    elif gpu_s1_enabled(plan) and pending["kind"] == "round":
        from ..executor.serving import _gpu_s1

        managed = options.get("managed_search")
        _gpu_s1.predict(
            root, plan, pending, deadline=deadline, box=managed is not None,
            hot=managed is not None and managed.reused,
        )
    return executor.execute_service_attempt(root, directory, plan, pending, deadline, **options)


def paired_baseline(
    root, directory, plan, pending, deadline, before_launch=None, cold_control=None,
):
    """Re-use the normal attempt lifecycle, releasing the first owner before launching A2."""
    deadline = min(deadline, pending["started_at"] + plan["evaluation_timeout_seconds"])
    job = {**pending, "kind": "baseline_launch"}
    advisory = None
    if "mindie_screening" in plan["evaluation_settings"]:
        from ..executor.serving import _mindie

        advisory = _mindie.Attempt(root, plan, pending, None)
    for launch in ("a1", "a2"):
        child = service_io.safe_path(root, job["path"])
        if launch == "a2":
            atomic_write_json(directory / "execution/execution.json", {
                "status": "running", "cleanup_verified": False,
            })
            child.mkdir()
        run = execute_attempt(
            root, child, plan, job, deadline, advisory=advisory if launch == "a1" else None,
            before_runtime=partial(before_launch, launch, child) if before_launch else None,
            cold_control=cold_control,
        )
        if launch == "a1":
            first = run
            atomic_write_json(directory / "execution/a1.json", first)
        cleaned, valid = evaluator.service_reference_result(
            root, child, plan, job, run, operator=operator_verifier(plan),
        )
        if not valid or run["assessment"]["verdict"] != "PASS":
            return _paired_baseline.failed(first, run, launch, cleaned)
        if launch == "a1":
            if time.time() >= deadline:
                return {**first, "measurements": None, "assessment": evaluator.service_assessment(
                    "INCONCLUSIVE", "baseline_budget_exhausted",
                )}
            job = _paired_baseline.confirmation(job, evaluator.service_choice(job, first))
    result = _paired_baseline.result(plan, first, run)
    atomic_write_json(directory / "baseline.json", result["baseline"])
    if advisory and result["assessment"]["verdict"] == "PASS":
        advisory.finish(first, deadline)
    return result


def preparation_pending(root, attempt):
    from ..executor.serving._attempt import COMMAND_DOMAIN_CLEAR, command_domain

    if attempt.get("kind") not in ("baseline", "refresh"):
        return False
    suffix = "-baseline" if attempt["kind"] == "refresh" else ""
    domain = command_domain(root, f".private/mindie/{attempt['attempt_id']}{suffix}", "simulation")
    return domain is not None and domain not in COMMAND_DOMAIN_CLEAR


def _check_reference_guard(plan, settings):
    if ("reference_guard" in settings
            and settings["reference_guard"] != plan.get("comparison", {}).get("reference_guard")):
        raise ValueError("A stage cannot change the frozen reference guard")


def initialize(plan):
    settings = plan["evaluation_settings"]
    return {
        "stage_id": settings["staged_evaluation"]["initial_stage_id"],
        "stage_index": 0,
        "stage_protocol": "frozen/evaluation.json",
        "stage_transitions": plan["stage_transitions"],
    }


def settings_for(root, plan, row):
    settings = service_io.read(service_io.safe_path(root, row["stage_protocol"]))
    if row.get("settings") is not None and row["settings"] != settings:
        raise ValueError("Retained stage protocol differs from the frozen descriptor")
    _check_reference_guard(plan, settings)
    return {**plan, "evaluation_settings": settings, "selection": {"ranking": settings["ranking"]}}


def active_service_stage(plan, state):
    """Resolve the committed descriptor from a snapshot without reading protocol files."""
    if "stage_id" not in state:
        if plan.get("stage_transitions"):
            raise ValueError("Missing staged campaign control")
        return None
    rows = state["stage_transitions"]
    count = len(plan["stage_transitions"])
    if rows[:count] != plan["stage_transitions"]:
        raise ValueError("Mandatory stages differ from the frozen plan")
    index = state["stage_index"]
    if type(index) is not int or not 0 <= index <= len(rows):
        raise ValueError("Invalid active stage index")
    committed = [
        a
        for a in state["attempts"]
        if a.get("switch_target") and a["assessment"]["verdict"] == "PASS"
    ]
    expected_path = committed[-1]["stage_protocol"] if committed else "frozen/evaluation.json"
    if [a["switch_target"] for a in committed] != [
        row["stage_id"] for row in rows[:index]
    ] or state["stage_protocol"] != expected_path:
        raise ValueError("Active stage differs from committed switch evidence")
    row = (
        rows[index - 1]
        if index
        else {
            "stage_id": plan["evaluation_settings"]["staged_evaluation"]["initial_stage_id"],
            "settings": plan["evaluation_settings"],
        }
    )
    if (
        state["stage_id"] != row["stage_id"]
        or state["protocol_id"] != row["settings"]["protocol_id"]
    ):
        raise ValueError("Active stage does not match the frozen plan")
    return {**row, "stage_protocol": state["stage_protocol"]}


def active_plan(root, plan, state):
    row = active_service_stage(plan, state)
    return settings_for(root, plan, row) if row is not None else plan


def next_stage(state):
    rows = state.get("stage_transitions", [])
    index = state.get("stage_index", 0)
    return rows[index] if index < len(rows) else None


def due(state):
    row = next_stage(state)
    return (
        row
        if row and sum(r["terminal"] for r in state["rounds"]) >= row["after_completed_rounds"]
        else None
    )


def append(root, plan, state, path):
    if next_stage(state) or not state["accepted_attempt_ids"] or not state.get("best"):
        raise ValueError("Append requires a selected candidate under the formal protocol")
    protocol = service_io.safe_path(root, "frozen/protocol")
    row = executor.service_stage_descriptor(
        service_io.read(path), plan["evaluation_settings"], protocol, appended=True,
        parent_only=plan.get("stage_parent_only", False),
    )
    _check_reference_guard(plan, row["settings"])
    if plan.get("candidate_pre_check") == _screening_evidence.LEVEL:
        _screening_evidence.validate_stage(plan["evaluation_settings"], row["settings"])
        validate_screening(row["settings"])
    if plan.get("baseline_rule"):
        s4.mode(row["settings"], plan["candidate_pre_check"], new_campaign=True)
        _s4_isolated.validate_inputs(row["settings"], protocol)
        _s4_matrix.sampling_policy(
            row["settings"], legacy=plan["baseline_rule"] == "paired-service/v1",
        )
    ids = {r["stage_id"] for r in state["stage_transitions"]}
    ids.update(a["stage_id"] for a in state["attempts"])
    if row["stage_id"] in ids:
        raise ValueError("Duplicate appended stage ID")
    row["after_completed_rounds"] = sum(r["terminal"] for r in state["rounds"])
    return row


def stage_scope(plan, index):
    formal = len(plan["stage_transitions"])
    if index < formal:
        return "iteration"
    return "formal" if index == formal else "additional_constraints"


def binding(state, plan):
    if "stage_id" not in state:
        return {}
    return {
        "stage_id": state["stage_id"],
        "stage_protocol": state["stage_protocol"],
        "protocol_id": plan["evaluation_settings"]["protocol_id"],
        "stage_scope": stage_scope(plan, state["stage_index"]),
    }


def report(plan, state, remaining):
    if "stage_id" not in state:
        return {}
    row = due(state)
    last = state["final"]
    current = (
        last
        if last
        and not next_stage(state)
        and last["stage_id"] == state["stage_id"]
        and last["reference_epoch"] == state["reference_epoch"]
        and last["assessment"]["verdict"] in ("PASS", "FAIL")
        and state["state"] == "completed"
        and not state.get("terminal_inconclusive")
        and not last.get("admission_failure")
        else None
    )
    return {
        **binding(state, plan),
        "pending_stage": row["stage_id"] if row else None,
        "stage_outcome": (
            "INCONCLUSIVE"
            if state.get("terminal_inconclusive")
            else current["assessment"]["verdict"]
            if current
            else None
        ),
        "stage_switch_reason": (row.get("reason", "planned_round_boundary") if row else None),
        "stage_completed_rounds": sum(
            r["terminal"] for r in state["rounds"] if r.get("stage_id") == state["stage_id"]
        ),
        "stage_trigger_round": row["after_completed_rounds"] if row else None,
        "remaining_rounds": plan["round_limit"] - len(state["rounds"]),
        "remaining_search_seconds": max(0, remaining - plan["final_reserve_seconds"]),
        "stage_final": current["assessment"] if current else None,
        "stage_final_attempt_id": current["attempt_id"] if current else None,
        "initial_reference": state["initial_reference"],
        "comparison_parent": state["comparison_parent"],
    }


def references(root, plan, state, pending, *, deadline=None):
    """With no deadline, reconcile retained child runs only. Never launch on recovery."""
    if pending.get("switch_target"):
        row = next_stage(state)
        plan = settings_for(root, plan, {**pending, "settings": row["settings"]})
    sources = [("parent", pending["refresh_parent"])]
    if "refresh_initial" in pending:
        sources.insert(0, ("baseline", pending["refresh_initial"]))
    references, runs = [], []
    complete_cleanup = True
    previous = [
        a for a in reversed(state["attempts"])
        if pending.get("switch_id") and a.get("switch_id") == pending["switch_id"]
    ]
    for index, (label, source) in enumerate(sources):
        if index and all(
            source.get(k) == sources[0][1].get(k) for k in ("revision", "source_repo", "conditions")
        ):
            references.append(references[0])
            break
        child = service_io.safe_path(root, pending["path"] + "/" + label)
        # An admitted child owns this slot until its cleanup and receipts are reconciled.
        for attempt in [pending] if child.exists() else [*previous, pending]:
            relative = attempt["path"] + "/" + label
            directory = service_io.safe_path(root, relative)
            job = {
                **pending,
                "path": relative,
                "revision": source["revision"],
                "source_repo": source["source_repo"],
                "candidate_id": source["candidate_id"],
                "candidate_kind": (
                    "baseline" if source["candidate_id"] == "baseline" else "candidate"
                ),
                "attempt_id": attempt["attempt_id"] + "-" + label,
                "role": "baseline",
                "reference_kind": "stage_" + label,
                "parent": None,
                "initial": references[0] if index else None,
            }
            if directory.exists():
                try:
                    result = service_io.read(
                        service_io.safe_path(directory, "execution/execution.json")
                    )
                except (ValueError, OSError):
                    result = {}
            elif attempt is pending and deadline is not None and time.time() < deadline:
                directory.mkdir()
                result = execute_attempt(root, directory, plan, job, deadline)
            else:
                continue
            verified, valid = evaluator.service_reference_result(
                root, directory, plan, job, result, operator=operator_verifier(plan),
            )
            if (label == "baseline" and plan.get("candidate_pre_check") == "multistage"
                    and preparation_pending(root, attempt)):
                verified = valid = False
            if valid:
                references.append(evaluator.service_choice(job, result))
                runs.append(result)
                break
            if attempt is pending:
                complete_cleanup = verified
                runs.append(result)
        else:
            break

    if (len(sources) == 2 and not references
            and service_io.safe_path(root, pending["path"] + "/parent").exists()):
        complete_cleanup = False
    complete = len(references) == len(sources)
    assessment = runs[-1].get("assessment") if runs else None
    if isinstance(assessment, dict) and assessment.get("reason") == REFERENCE_CHECK_UNAVAILABLE:
        reason = REFERENCE_CHECK_UNAVAILABLE
    else:
        reason = "stage_references_incomplete"
    return {
        "assessment": evaluator.service_assessment(
            "PASS" if complete else "INCONCLUSIVE",
            "references_refreshed_not_candidate_acceptance"
            if complete
            else reason,
            eligible=False,
        ),
        "references": references,
        "runs": runs,
        "cleanup_verified": complete_cleanup,
        "elapsed_seconds": max(0, time.time() - pending["started_at"]),
    }
