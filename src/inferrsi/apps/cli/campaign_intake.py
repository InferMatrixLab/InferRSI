"""Bind the user's final brief to the same frozen inputs used for project session startup."""

import copy
import errno
import shlex
import shutil
import stat
import tempfile
from pathlib import Path

from ...harness.executor import service_revision
from ...harness.executor.candidates import identity
from ...harness.manager import MissingManagedReferenceGuard, resolve_project_start
from ..storage.artifacts import file_lock
from . import intake_contract as intake
from . import task_intake


def _blocked(reason, **details):
    return {"status": "blocked", "execution": "not started", "reason": reason, **details}


def _execution(plan, args, staged, conditions, *, legacy_service):
    launch = {
        key: value
        for key, value in plan.items()
        if key not in ("runtime_identity", "runtime_version")
    }
    launch.update(
        protocol=str(args.protocol.resolve()), instructions=str(args.instructions.resolve())
    )
    settings = plan["evaluation_settings"]
    comparison = plan["comparison"]["protocol"]
    lifetime = plan["service_lifetime"]["scope"]
    fields = {
        "optimization.repository": plan["working_candidate"],
        intake.COMPARISON: "service_reuse" if legacy_service else comparison,
        "environment.max_minutes": plan["max_seconds"] / 60,
        "environment.rounds": plan["round_limit"],
        "protocol.quality_failure_policy": "revert_candidate",
    }
    if comparison == "reference_then_candidate":
        guard = plan["comparison"].get("reference_guard")
        if not legacy_service or guard is not None:
            fields[intake.REFERENCE_GUARD] = guard
        if not legacy_service:
            fields[intake.EXECUTION_PROTOCOL] = lifetime
    gates = {"performance_target": {
        name: conditions["protocol." + name] for name in ("target_kind", "target_value")
    }}
    if lifetime == "attempt":
        primary = next(obj for obj in settings["objectives"] if obj["id"] == settings["ranking"][0])
        stages = [settings, *(row["settings"] for row in plan.get("stage_transitions", []))]
        profiles = any("profile" in stage["commands"] for stage in stages)
        quality = settings["quality"]
        comparator = "at_least" if quality["direction"] == "maximize" else "at_most"
        relative = quality["mode"] == "baseline_comparison"
        fields.update(
            {
                "acceptance.baseline_revision": plan["baseline_revision"],
                "acceptance.metric_key": primary["key"],
                "acceptance.metric_unit": primary["unit"],
                "acceptance.direction": primary["direction"],
                "protocol.quality_metric": quality["key"],
                "protocol.quality_unit": quality["unit"],
                "protocol.quality_benchmark": quality["dataset"],
                "protocol.profiling": "yes" if profiles else "no",
                "protocol.quality_comparator": comparator,
                "protocol.quality_limit": quality["tolerance" if relative else "threshold"],
                "protocol.timing_boundary": settings["conditions"]["timing_scope"],
                "optimization.workload": settings["conditions"]["workload"],
                "optimization.model": settings["conditions"]["model"],
                "environment.repetitions": settings["sampling"]["baseline"]["repetitions"],
            }
        )
        if primary["threshold_type"] == "relative_percent":
            fields["acceptance.min_improvement_pct"] = primary["gain_threshold"]
        else:
            gates["candidate_min_improvement_pct"] = conditions["acceptance.min_improvement_pct"]
        launch.update(gates)
        measure, quality_command = settings["commands"]["measure"], settings["commands"]["quality"]
    else:
        baseline = identity(staged / plan["baseline_path"])
        launch["baseline_identity"] = baseline
        fields.update(
            {
                "acceptance.baseline_revision": baseline,
                "acceptance.metric_key": settings["metric_key"],
                "acceptance.metric_unit": settings["metric_unit"],
                "acceptance.direction": settings["direction"],
                "acceptance.min_improvement_pct": settings["min_improvement_pct"],
                "protocol.quality_benchmark": settings["quality_benchmark"],
                "protocol.timing_boundary": settings["scope"],
                "environment.repetitions": settings["repetitions"],
            }
        )
        measure, quality_command = settings["measure_command"], settings["quality_command"]
    fields.update(
        {
            "environment.baseline_command": measure,
            "environment.candidate_command": measure,
            "environment.quality_command": quality_command,
        }
    )
    plan.update(gates)
    return launch, fields


def _conflicts(conditions, expected, args, *, lifetime):
    conflicts = []
    for key, actual in expected.items():
        if key == "protocol.quality_limit" and "protocol.quality_baseline_tolerance" in conditions:
            approved = conditions["protocol.quality_baseline_tolerance"]
        elif key in conditions:
            approved = conditions[key]
        else:
            conflicts.append({"field": key, "approved": None, "actual": actual})
            continue
        if key == "optimization.repository":
            approved = str(Path(approved).expanduser().resolve())
        elif key.endswith("_command"):
            approved = shlex.split(approved)
        elif (
            key == "acceptance.baseline_revision"
            and lifetime == "task_protocol"
            and approved != actual
            and (args.repo / ".git").exists()
        ):
            if actual == identity(args.repo, args.include):
                actual = service_revision(args.repo, args.include)
        if approved != actual:
            conflicts.append({"field": key, "approved": approved, "actual": actual})
    return conflicts


def _legacy_launch_conflict():
    return _blocked(
        "launch_conflict",
        message=("This brief approved the legacy service-reuse protocol without a reference "
                 "guard. Update protocol.comparison to reference_then_candidate, record "
                 "protocol.reference_guard, and approve the sequential brief, "
                 "or use --evaluation-mode service_reuse for compatibility."),
    )


def start(args, request, run_session):
    missing_guard = None
    try:
        resolve_project_start(request)
    except MissingManagedReferenceGuard as error:
        missing_guard = error
    path = args.intake.resolve() if args.intake is not None else None
    lock = path.with_name(path.name + ".lock") if path is not None else None
    # An intake created by the CLI already has a lock. Do not create one
    # for an invalid launch just to check for the legacy migration message.
    if missing_guard is not None and (lock is None or not lock.is_file()):
        raise missing_guard
    new_sequential = args.evaluation_mode is None and args.comparison != "abba"
    if path is None:
        return _blocked(
            "missing_intake", message="Supply --intake with an approved performance brief."
        )
    if not path.is_file():
        return _blocked(
            "missing_intake", message="Collect task intake before running session start project.",
        )
    destination = args.session.resolve()
    if destination.exists() or any(
        destination.is_relative_to(p.resolve()) for p in (args.repo, args.protocol)
    ):
        raise ValueError("Use a new campaign directory outside project/protocol")
    try:
        with file_lock(lock):
            record = task_intake.read_record(path)
            if new_sequential and intake.legacy_service_record(record):
                return _legacy_launch_conflict()
            if missing_guard is not None:
                raise missing_guard
            gate, record = task_intake.campaign_gate(path, record=record)
            if not gate["task_brief"] or (not args.prepare_intake and not gate["complete"]):
                return gate
            if not args.prepare_intake and "campaign_launch" not in record:
                return _blocked(
                    "unbound_brief", message="Use --prepare-intake and review the executable brief."
                )
            with tempfile.TemporaryDirectory(prefix="inferrsi-intake-") as tmp:
                staged_args = copy.copy(args)
                staged_args.session = Path(tmp) / "campaign"
                result = run_session(
                    staged_args,
                    complete_project=_approval_handler(args, path, record, gate, destination),
                )
                if result.get("execution") == "not started":
                    result.pop("instructions", None)
                return result
    except BlockingIOError:
        return _blocked("record_busy", message="Retry when the intake update finishes.")


def _approval_handler(args, path, record, gate, destination):
    brief = gate["task_brief"]
    conditions = brief["conditions"]
    legacy_service = args.evaluation_mode == "service_reuse" and intake.legacy_service_record(
        record
    )

    def complete(staged, plan, *, initialize):
        lifetime = plan["service_lifetime"]["scope"]
        launch, expected = _execution(plan, args, staged, conditions, legacy_service=legacy_service)
        conflicts = _conflicts(conditions, expected, args, lifetime=lifetime)
        if conflicts:
            if lifetime == "attempt" and any(
                item["field"] == "acceptance.min_improvement_pct" for item in conflicts
            ):
                return _blocked(
                    "launch_conflict", conflicts=conflicts,
                    message=("For a relative-percent primary objective, gain_threshold must "
                             "match acceptance.min_improvement_pct for each candidate against "
                             "comparison_parent. Set protocol.target_kind and protocol.target_value"
                             " for the independent final retest against the baseline."),
                )
            return _blocked("launch_conflict", conflicts=conflicts)
        if lifetime == "task_protocol":
            plan["evaluation_settings"]["quality_bound"] = {
                key: conditions["protocol.quality_" + key]
                for key in ("metric", "comparator", "limit", "unit")
            }
        if args.prepare_intake:
            return task_intake.prepare_launch(path, record, launch)
        # Earlier executable briefs approved the same targets in their conditions only.
        if lifetime == "attempt" and "performance_target" not in brief["campaign_launch"]:
            launch.pop("performance_target")
            launch.pop("candidate_min_improvement_pct", None)
        if launch != brief["campaign_launch"]:
            return _blocked("launch_changed", message="Prepare and review the changed launch.")
        return _publish(staged, destination, plan, record, gate, initialize)

    return complete


def _publish_entry(path, target):
    try:
        path.rename(target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        # The temporary directory cleans up the source, including read-only inputs.
        if path.is_dir() and not path.is_symlink():
            shutil.copytree(path, target, symlinks=True)
        else:
            shutil.copy2(path, target, follow_symlinks=False)


def _remove_readonly(remove, name, error):
    path = Path(name)
    if not isinstance(error[1], PermissionError) or path.is_symlink():
        raise error[1]
    path.chmod(path.stat().st_mode | stat.S_IWUSR)
    remove(name)


def _publish(staged, destination, plan, record, gate, initialize):
    receipt = task_intake.attach_record(staged, record, gate)["intake"]
    relative = "plan/intake-" + receipt["sha256"] + ".json"
    task_intake.write_record(staged / relative, receipt)
    plan["intake_receipt"] = relative
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for path in staged.iterdir():
            _publish_entry(path, destination / path.name)
        result = initialize(destination, plan)
    except BaseException:
        shutil.rmtree(destination, onerror=_remove_readonly)
        raise
    return {**result, "intake": receipt}
