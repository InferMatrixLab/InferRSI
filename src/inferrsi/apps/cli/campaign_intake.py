"""Bind the user's final brief to the same frozen inputs used for project session startup."""

import copy
import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ...harness.executor import service_revision
from ...harness.executor.candidates import identity
from ...harness.manager import MissingManagedReferenceGuard, resolve_project_start
from ...harness.records.artifact_primitives import sha256
from ..storage.artifacts import file_lock
from . import intake_contract as intake
from . import task_intake


def _blocked(reason, **details):
    return {"status": "blocked", "execution": "not started", "reason": reason, **details}


def _launch_digest(conditions, launch):
    payload = json.dumps({"conditions": conditions, "launch": launch},
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _rolling_launch_digest(conditions, launch):
    review = launch.get("target_review", {})
    if review.get("status") != "exploratory":
        return None
    # Baseline and upstream runner code are retained per run. The selected
    # case configuration, other protocol files and acceptance fields stay bound.
    stable = copy.deepcopy(launch)
    stable.pop("baseline_identity", None)
    stable["target_review"].pop("baseline_snapshot", None)
    stable["frozen_files"] = {
        name: digest for name, digest in stable["frozen_files"].items()
        if not name.startswith("baseline/") and (
            not name.startswith("protocol/upstream-omni/")
            or name == "protocol/upstream-omni/cases.json"
        )
    }
    return _launch_digest({
        key: value for key, value in conditions.items() if key != "acceptance.baseline_revision"
    }, stable)


def _tracked_revision(repo, expected_repository, upstream_ref):
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True, encoding="utf-8", stderr=subprocess.DEVNULL,
        ).strip()

    if git("config", "--local", "--get", "remote.origin.url") != expected_repository:
        return None
    revision = git("rev-parse", "--verify", "HEAD^{commit}")
    if not isinstance(upstream_ref, str) or not upstream_ref.startswith("refs/heads/"):
        return None
    git("check-ref-format", upstream_ref)
    remote_ref = "refs/remotes/origin/" + upstream_ref.removeprefix("refs/heads/")
    tracked = git("rev-parse", "--verify", remote_ref + "^{commit}")
    if git("status", "--porcelain", "--untracked-files=all"):
        return None
    git("merge-base", "--is-ancestor", revision, tracked)
    return revision


def _matches_upstream_snapshot(repo, launch):
    prefix = "protocol/upstream-omni/"
    if identity(repo, launch["candidate_includes"]) != launch["baseline_identity"]:
        return False
    for name, digest in launch["frozen_files"].items():
        if not name.startswith(prefix) or name == prefix + "cases.json":
            continue
        file = repo / name.removeprefix(prefix)
        if file.is_symlink() or not file.is_file() or sha256(file) != digest:
            return False
    return True


def _ci_authorization(path, rule_id, launch_digest, *, conditions, launch, repo):
    try:
        data = path.read_bytes()
        policy = json.loads(data)
        if policy["schema_version"] != 1:
            return None
        rule = policy["rules"][rule_id]
        expires_at = rule["expires_at"]
        if rule["enabled"] is not True:
            return None
        if expires_at is not None:
            expires = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if expires <= datetime.now(timezone.utc):
                return None
        details = {}
        if "launch_scope_sha256" in rule:
            scope_digest = _rolling_launch_digest(conditions, launch)
            if (not scope_digest or "launch_sha256" in rule
                    or rule["launch_scope_sha256"] != scope_digest):
                return None
            repository = rule["upstream_repository"]
            upstream_ref = rule.get("upstream_ref", "refs/heads/main")
            revision = _tracked_revision(repo, repository, upstream_ref)
            if (revision is None or revision != conditions.get("acceptance.baseline_revision")
                    or not _matches_upstream_snapshot(repo, launch)):
                return None
            details = {"launch_scope_sha256": scope_digest, "upstream_repository": repository,
                       "upstream_ref": upstream_ref, "upstream_revision": revision}
        elif rule["launch_sha256"] != launch_digest:
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
        return None
    commit = os.environ.get("BUILDKITE_COMMIT", "")
    if re.fullmatch(r"[0-9a-f]{40}", commit):
        details["inferrsi_revision"] = commit
    return {"rule": rule_id, "policy_sha256": hashlib.sha256(data).hexdigest(),
            "launch_sha256": launch_digest, "expires_at": expires_at, **details}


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
        profiles = any("profile" in stage["commands"] or "profiler" in stage for stage in stages)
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
        if plan.get("search_profiling", {}).get("mode", "off") != "off":
            fields["protocol.profiling"] = "yes"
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


def _plan_stages(plan):
    settings = plan["evaluation_settings"]
    transitions = plan.get("stage_transitions", [])
    initial_id = (
        settings.get("staged_evaluation", {}).get("initial_stage_id")
        if transitions else None
    ) or "initial"
    return [(initial_id, settings), *((row["stage_id"], row["settings"]) for row in transitions)]


def _stage_box_state(stage):
    box = {key for key in stage if key.startswith("box_")}
    if not box or (stage.get("cold_device_lease") and box == {"box_zygote", "box_resident"}
                   and all(isinstance(stage[name], dict) and set(stage[name]) == {"enabled"}
                           and stage[name]["enabled"] is False for name in box)):
        return None
    raw_mode = stage.get("box_enrollment_mode")
    if "box_adapter" in stage:
        if any(key in stage for key in ("box_search_profile", "box_local_spec",
                                        "box_enrollment_mode")):
            return "conflicting_box_enrollment_policy"
        return "runtime_adapter"
    has_profile = "box_search_profile" in stage
    profile = stage.get("box_search_profile")
    valid_profile = isinstance(profile, str) and bool(profile.strip())
    has_local_spec = "box_local_spec" in stage
    local_spec = stage.get("box_local_spec")
    valid_local_spec = isinstance(local_spec, dict) and bool(local_spec)

    if "box_enrollment_mode" not in stage:
        if has_local_spec:
            return "conflicting_box_enrollment_policy"
        if valid_profile:
            return "registered_profile"
        return "incomplete_box_configuration"
    if raw_mode == "registered_profile":
        if has_local_spec:
            return "conflicting_box_enrollment_policy"
        if valid_profile:
            return "registered_profile"
        return "missing_box_search_profile"
    if raw_mode == "ad_hoc_local_search_only":
        if has_profile:
            return "conflicting_box_enrollment_policy"
        if valid_local_spec:
            return "ad_hoc_local_search_only"
        return "missing_box_local_spec"
    return (
        raw_mode
        if isinstance(raw_mode, str) and raw_mode.strip()
        else "invalid_box_enrollment_mode"
    )


def _box_conflicts(plan, conditions, *, lifetime):
    approved_box = conditions.get(intake.HOT_RELOAD_BOX, "off")
    stages = _plan_stages(plan)
    if approved_box == "on":
        if lifetime != "attempt":
            return [{"field": intake.HOT_RELOAD_BOX, "approved": "on", "actual": "off"}]
        return [
            {"field": intake.HOT_RELOAD_BOX, "approved": approved_box,
             "actual": mode, "stage": stage_id}
            for stage_id, settings in stages
            if (mode := _stage_box_state(settings)) not in (
                None, "registered_profile", "incomplete_box_configuration", "runtime_adapter"
            )
        ]
    if approved_box != "screen_only":
        conflicts = []
        for stage_id, stage in stages:
            state = _stage_box_state(stage)
            if state is not None:
                conflicts.append({
                    "field": intake.HOT_RELOAD_BOX,
                    "approved": approved_box,
                    "actual": state,
                    "stage": stage_id,
                })
        return conflicts

    if (
        lifetime != "attempt"
        or plan.get("comparison", {}).get("protocol") != "reference_then_candidate"
    ):
        return [{
            "field": intake.HOT_RELOAD_BOX,
            "approved": "screen_only",
            "actual": "off",
        }]

    approved_mode = conditions.get(intake.BOX_ENROLLMENT_MODE)
    conflicts = []
    initial_id, initial_stage = stages[0]
    initial_state = _stage_box_state(initial_stage)
    if initial_state is None:
        conflicts.append({
            "field": intake.HOT_RELOAD_BOX,
            "approved": "screen_only",
            "actual": "off",
            "stage": initial_id,
        })
    elif initial_state != approved_mode:
        conflicts.append({
            "field": intake.BOX_ENROLLMENT_MODE,
            "approved": approved_mode,
            "actual": initial_state,
            "stage": initial_id,
        })
    for stage_id, stage in stages[1:]:
        state = _stage_box_state(stage)
        if state is not None and state != approved_mode:
            conflicts.append({
                "field": intake.BOX_ENROLLMENT_MODE,
                "approved": approved_mode,
                "actual": state,
                "stage": stage_id,
            })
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
    ci_policy = getattr(args, "ci_policy", None)
    ci_rule = getattr(args, "ci_rule", None)
    if bool(ci_policy) != bool(ci_rule) or (ci_policy and args.prepare_intake):
        return _blocked(
            "invalid_ci_options",
            message="Supply --ci-policy and --ci-rule together without --prepare-intake.",
        )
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
            if (
                args.ask_box and args.prepare_intake and request.evaluation_config is not None
                and intake.HOT_RELOAD_BOX not in record["fields"]
                and not record.get("ask_managed_box")
                and not intake.legacy_service_record(record)
            ):
                record["ask_managed_box"] = True
                intake._bump(record, record["revision"] + 1)
            gate, record = task_intake.campaign_gate(path, record=record)
            review_only = args.prepare_intake or ci_policy is not None
            if not gate["task_brief"] or (not review_only and not gate["complete"]):
                if record.get("ask_managed_box") and args.prepare_intake:
                    task_intake._evaluate_and_save(
                        path, record, task_intake.load_spec(record["task"]), None,
                        selecting_reference=False,
                    )
                return gate
            if not review_only and "campaign_launch" not in record:
                return _blocked(
                    "unbound_brief", message="Use --prepare-intake and review the executable brief."
                )
            with tempfile.TemporaryDirectory(prefix="inferrsi-intake-") as tmp:
                staged_args = copy.copy(args)
                staged_args.session = Path(tmp) / "campaign"
                result = run_session(
                    staged_args,
                    complete_project=_approval_handler(
                        args, path, record, gate, destination, ci_policy=ci_policy, ci_rule=ci_rule,
                    ),
                )
                if result.get("execution") == "not started":
                    result.pop("instructions", None)
                return result
    except BlockingIOError:
        return _blocked("record_busy", message="Retry when the intake update finishes.")


def _freeze_box_round(args, staged, plan):
    from ...harness.executor.device_lease import resolve_box_lease_dir
    from ...harness.executor.serving.box_resident import ROUND_PROFILE_PATH, _spec_lease_devices
    from ...harness.executor.serving.box_search import qualified_runtime_box_adapter
    from ...harness.records import service_io
    from ...harness.records.atomic_json import atomic_write_json
    from . import box_search_profile

    settings = plan["evaluation_settings"]
    anchor = {"protocol_path": "frozen/protocol", "conditions": settings["conditions"]}
    if plan.get("stage_transitions"):
        anchor["stage_protocol"] = "frozen/evaluation.json"
    dynamic = args.box_profile is None
    local = dynamic and "box_adapter" not in settings
    if dynamic:
        fallback = {"adapter": None}
        if local:
            fallback["enrollment_mode"] = service_io.LOCAL_BOX_ROUND
        plan["box_round"] = fallback
        try:
            fallback["lease_dir"] = str(resolve_box_lease_dir(None, require_env=True))
        except (OSError, ValueError):
            fallback["reason"] = "box_lease_unavailable"
        try:
            if local:
                from ...harness.executor.serving._local_box import derive_round_adapter

                raw = derive_round_adapter(staged, plan)
            else:
                raw = settings["box_adapter"]
            profile = qualified_runtime_box_adapter(staged, plan, anchor, raw)
        except (ImportError, KeyError, OSError, ValueError):
            fallback["reason"] = (
                "unsupported_local_box_deployment" if local else "invalid_box_adapter"
            )
            return None
        if "lease_dir" not in fallback:
            return None
        config = {**fallback, "adapter": raw}
        if not local:
            config["registration"] = raw.get("qualified_registration")
    else:
        if "box_adapter" in settings:
            return _blocked("conflicting_box_enrollment_policy")
        profile = box_search_profile._box_search_profile(args.box_profile)
        config = {"registration": profile.registration}

    if profile.native_serve is not None:
        if "pd" in profile.native_serve:
            from ...harness.executor.serving.pd_search import normalize_pd_plan

            config["pd_ranks"] = {
                name: {"role": role, "ranks": len(row["devices"])}
                for name, role, row in normalize_pd_plan(profile.native_serve["pd"])
            }
        else:
            config["native_tensor_parallel_size"] = profile.native_serve["engine_args"].get(
                "tensor_parallel_size", 1,
            )
    plan["box_round"] = config
    if not profile.supports(staged, plan, anchor, (), formal=True):
        if not dynamic:
            return _blocked(
                "unqualified_box_profile",
                message="The registered profile must qualify the frozen managed protocol.",
            )
        if not local:
            plan["box_round"] = {**fallback, "reason": "unqualified_box_adapter"}
            return None
        config["reason"] = "incompatible_local_box_protocol"
    if not dynamic:
        config["lease_dir"] = str(resolve_box_lease_dir(None, require_env=True))
        config["lease_devices"] = list(_spec_lease_devices(profile))
        profile_path = staged / ROUND_PROFILE_PATH
        atomic_write_json(profile_path, asdict(profile))
        profile_path.chmod(0o444)
    return None


def _approval_handler(args, path, record, gate, destination, *, ci_policy=None, ci_rule=None):
    brief = gate["task_brief"]
    conditions = brief["conditions"]
    legacy_service = args.evaluation_mode == "service_reuse" and intake.legacy_service_record(
        record
    )

    def complete(staged, plan, *, initialize):
        lifetime = plan["service_lifetime"]["scope"]
        launch, expected = _execution(plan, args, staged, conditions, legacy_service=legacy_service)
        conflicts = _conflicts(conditions, expected, args, lifetime=lifetime)
        conflicts.extend(_box_conflicts(plan, conditions, lifetime=lifetime))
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
        if conditions.get(intake.HOT_RELOAD_BOX) == "on":
            unqualified = _freeze_box_round(args, staged, plan)
            if unqualified:
                return unqualified
            launch["box_round"] = plan["box_round"]
        if lifetime == "task_protocol":
            plan["evaluation_settings"]["quality_bound"] = {
                key: conditions["protocol.quality_" + key]
                for key in ("metric", "comparator", "limit", "unit")
            }
        if args.prepare_intake:
            prepared = task_intake.prepare_launch(path, record, launch)
            return {**prepared, "ci_launch_sha256": _launch_digest(conditions, launch),
                    "ci_launch_scope_sha256": _rolling_launch_digest(conditions, launch)}
        if ci_policy is not None:
            digest = _launch_digest(conditions, launch)
            authorization = _ci_authorization(
                ci_policy, ci_rule, digest, conditions=conditions, launch=launch, repo=args.repo,
            )
            if authorization is None:
                return _blocked(
                    "ci_policy_denied", rule=ci_rule, launch_sha256=digest,
                    launch_scope_sha256=_rolling_launch_digest(conditions, launch),
                )
            prepared = task_intake.prepare_launch(path, record, launch)
            current = task_intake.read_record(path)
            spec = task_intake.load_spec(current["task"])
            if not prepared["complete"]:
                current = intake.answer(
                    current, spec, question_id=prepared["task_brief"]["id"], value="approve",
                )
            approved, current = task_intake.campaign_gate(path, record=current)
            if not approved["complete"]:
                return approved
            current["ci_authorization"] = authorization
            return _publish(staged, destination, plan, current, approved, initialize)
        # Earlier executable briefs approved the same targets in their conditions only.
        if lifetime == "attempt" and "performance_target" not in brief["campaign_launch"]:
            launch.pop("performance_target")
            launch.pop("candidate_min_improvement_pct", None)
        if launch != brief["campaign_launch"]:
            return _blocked("launch_changed", message="Prepare and review the changed launch.")
        if record.get("selected_gate") is not None:
            current_gate, _ = task_intake.campaign_gate(path, record=record)
            if not current_gate["complete"]:
                return current_gate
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
