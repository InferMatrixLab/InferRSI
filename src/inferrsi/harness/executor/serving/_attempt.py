"""Execute the service stages and persist the candidate checkpoint before cleanup."""

import json
import os
import shutil
import subprocess
import time
import uuid
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from subprocess import SubprocessError

from ... import evaluator
from ...evaluator import (
    _s4_diagnostic,
    _s4_matrix,
    _s4_review,
    median_ci,
    mixed,
    mixed_task,
    s4,
    service_evidence,
)
from ...records import service_io
from ...records.atomic_json import atomic_write_json, durable_write_json
from ..candidates import members, private_git_environment, retain
from ..launch_records import LaunchRecord, observe
from . import s4 as s4_driver
from ._plan import cold_device, is_private_service_snapshot, retain_service_revision
from .hardware import service_device_environment, service_lease_devices
from .profile_receipt import (
    freeze_profile_capture,
    retain_service_profile,
    service_capture_diagnostic,
    validated_profile,
)


def command_domain(root, folder, name):
    try:
        launch = service_io.safe_path(root, f"{folder}/launch-{name}.json")
        if launch.exists():
            record = service_io.read(launch)
            if record.get("schema_version") == 1 and record.get("stage") == launch.stem:
                return observe(record)
            return "invalid_record"
        if service_io.safe_path(root, f"{folder}/{name}").exists():
            return "missing_launch_record"
    except (OSError, ValueError):
        return "unreadable_launch_record"
    return None


def discard_short_check_workspace(directory):
    workspace = service_io.safe_path(directory, "short-check-workspace")
    if workspace.is_dir():
        workspace.chmod(workspace.stat().st_mode | 0o700)
        for location, dirs, files in os.walk(workspace):
            for name in dirs + (files if os.name == "nt" else []):
                entry = Path(location) / name
                if not entry.is_symlink():
                    entry.chmod(entry.stat().st_mode | 0o200)
        shutil.rmtree(workspace)


COMMAND_DOMAIN_CLEAR = frozenset({"not_spawned", "recorded_empty", "observed_empty"})


def execute_service_attempt(
    root, directory, plan, pending, deadline, *, final_baseline=None,
    managed_search=None, cancellation=None, before_runtime=None, resident_cold=False,
    progress=None, device_lease=None, lease_devices=(), advisory=None,
):
    """Run the frozen stages against an independently started or owned search service."""
    device = cold_device(plan["evaluation_settings"])
    if device and (managed_search is not None or resident_cold or plan.get("box_round")):
        raise ValueError("Cold device precheck requires an independent service")
    if device and device_lease is None:
        raise ValueError("Cold device precheck requires a manager-provided lease")
    with ExitStack() as stack:
        proof = None

        def acquire():
            nonlocal proof
            proof = stack.enter_context(device_lease.guard(device))

        defer = device and plan.get("candidate_pre_check") == "multistage"
        if device and not defer:
            acquire()
        elif not device and device_lease:
            keys = lease_devices or service_lease_devices(plan, pending.get("service_devices"))
            if keys:
                proof = stack.enter_context(device_lease.guard_many(keys))
        result = _execute_stages(
            root, directory, plan, pending, deadline, final_baseline=final_baseline,
            managed_search=managed_search, cancellation=cancellation, before_runtime=before_runtime,
            resident_cold=resident_cold, progress=progress, device=device,
            acquire=acquire if defer else None, advisory=advisory,
        )
        if proof is not None and result["cleanup_verified"] is True:
            proof.confirm_cleanup()
    if advisory and pending["kind"] != "baseline_launch":
        advisory.finish(result, deadline)
    return result


def _execute_stages(
    root, directory, plan, pending, deadline, *, final_baseline, managed_search, cancellation,
    before_runtime, resident_cold, progress, device, acquire=None, advisory=None,
):
    searching = pending.get("kind") == "search"
    formal = bool(plan.get("box_round")) and pending["kind"] == "round"
    uds_profile_box = bool(
        managed_search is not None
        and (
            getattr(managed_search, "supports_uds_profile", False)
            or (formal and plan["box_round"].get("native_tensor_parallel_size") is not None)
        )
    )
    if managed_search is not None and not (searching or formal):
        raise ValueError("Box requires an enrolled search or managed round")
    if resident_cold and (not formal or managed_search is None or managed_search.reused):
        raise ValueError("A resident cold round requires a new formal Box service")
    from .. import runtime_environment
    from ..local_process import execute_command, supervised_service
    from ..trials.external import execute_trial

    settings = plan["evaluation_settings"]
    s4_mode = s4.mode(settings, plan.get("candidate_pre_check"))
    coverage = service_evidence.coverage_enabled(settings)
    conditions = pending["conditions"]
    config = conditions["effective_config"]
    source = directory / "candidate"
    workspace = (
        managed_search.directory / "launch/workspace" if resident_cold else directory / "workspace"
    )
    expected = {
        **({k: pending[k] for k in ("stage_id", "stage_protocol", "protocol_id", "reference_epoch")}
           if "stage_id" in pending else {}),
        "attempt_id": pending["attempt_id"],
        "service_id": managed_search.service_id if managed_search else uuid.uuid4().hex,
        "run_id": uuid.uuid4().hex,
        "revision": pending["revision"],
        "conditions": conditions,
        "effective_config": config,
    }
    atomic_write_json(directory / "request.json", expected)
    atomic_write_json(directory / "effective-config.json", config)
    receipt = managed_search.service_receipt if managed_search else directory / "service.json"
    values = service_evidence.command_values(root, directory, plan, workspace, receipt)
    environment = runtime_environment()
    if group := pending.get("service_devices"):
        environment.update(service_device_environment(settings, group))
    environment.pop("INFERRSI_COLD_DEVICE", None)
    if device:
        environment["INFERRSI_COLD_DEVICE"] = device
    environment.pop("INFERRSI_BOX_SERVICE", None)
    environment.pop("INFERRSI_BOX_STAGE", None)
    environment.pop("INFERRSI_S4_CONTEXT", None)
    environment.pop("INFERRSI_S4_LOAD", None)
    environment.pop("INFERRSI_S4_DIAGNOSTIC", None)
    environment.pop("INFERRSI_S4_PRIVATE", None)
    private_s4 = s4.request_level(settings["sampling"])
    if private_s4:
        from .._private import require_isolation

        private = service_io.safe_path(root, ".private/s4")
        private.mkdir(mode=0o700, parents=True, exist_ok=True)
        environment["INFERRSI_S4_PRIVATE"] = str(private)
    environment.update(
        INFERRSI_ATTEMPT_REQUEST=str(directory / "request.json"), PYTHONDONTWRITEBYTECODE="1"
    )
    if "stage_protocol" in pending:
        environment["INFERRSI_EVALUATION_CONFIG"] = str(
            service_io.safe_path(root, pending["stage_protocol"])
        )
    pythonpath = environment["PYTHONPATH"]
    environment["PYTHONPATH"] = str(workspace) + os.pathsep + pythonpath
    timeout = pending.get("stage_timeout_seconds", plan["evaluation_timeout_seconds"])
    end = time.monotonic() + min(timeout, max(0, deadline - time.time()))
    record = {
        "status": "running",
        "steps": [],
        "cleanup_verified": None,
        "binding": expected,
        "assessment": None,
        "cleanup_timeout_seconds": settings["sampling"]["stage_timeout_seconds"],
        "cleanup_budget_scope": "separate_from_evaluation",
    }
    if searching:
        record.update(
            source="box_hot_search" if managed_search else "independent_search",
            qualification="search_only",
        )
    if managed_search:
        record["box"] = {}
    if formal or plan.get("box_round") and pending["kind"] == "final":
        record["evaluation_path"] = "box" if managed_search and not resident_cold else "cold"
    if final_baseline is not None:
        record["final_baseline"] = final_baseline
    output = directory / "execution"
    output.mkdir()
    started, process, owner = time.monotonic(), None, None
    launch_rejected = False
    standalone = pending.get("kind") == "profile"
    sampling = settings["sampling"]
    profile_timeout = sampling.get("profile_timeout_seconds", sampling["stage_timeout_seconds"])
    profiler = wrapped = None
    if "profiler" in settings:
        from ...profiler.plan import ProfilerPlan

        profiler = ProfilerPlan.parse(settings["profiler"], settings)
        profile_timeout = profiler.timeout
        environment["INFERRSI_PROFILE_PLAN"] = json.dumps(settings["profiler"], sort_keys=True)
    capture_started = None

    def save():
        persisted = record
        if searching:
            persisted = {**record, "cleanup_verified": None}
            if record["assessment"] is not None:
                pending_cleanup = evaluator.service_assessment(
                    "INCONCLUSIVE", "search_batch_cleanup_pending", eligible=False,
                )
                persisted["assessment"] = pending_cleanup
                if "checkpoint" in record:
                    persisted["checkpoint"] = {
                        **record["checkpoint"], "assessment": pending_cleanup,
                    }
        atomic_write_json(output / "execution.json", persisted)

    def begin_capture():
        nonlocal capture_started
        capture_started = time.monotonic()
        record["capture"] = {
            "id": pending["attempt_id"], "started_at": time.time(), "elapsed_seconds": 0.0,
        }
        save()

    def finish_capture():
        nonlocal capture_started
        record["capture"].update(
            elapsed_seconds=time.monotonic() - capture_started, ended_at=time.time()
        )
        capture_started = None
        save()

    def command(argv, replacements=None):
        return service_evidence.expand_command(
            argv, values if replacements is None else replacements,
        )

    def binding(document):
        if not service_io.same_json(document.get("binding"), expected):
            raise ValueError("Service/revision/configuration binding mismatch")

    def unverified_client_cleanup():
        record["client_cleanup_verified"] = False
        if managed_search:
            managed_search.client_cleanup_verified = False

    def check_coverage_budget():
        if time.monotonic() >= end or time.time() >= deadline:
            raise TimeoutError("Coverage continuation exceeded the attempt deadline")
        if cancellation is not None and cancellation.is_set():
            raise ValueError("Coverage continuation cancelled")

    screening_unsettled = False

    class OperatorRejected(Exception):
        pass

    def stage(name, *, bound=True, argv=None, s4_context=None, task_load=None,
              extra=None, requests=None):
        nonlocal screening_unsettled
        screening = name.startswith("screening-")
        definition = {
            "id": name,
            "status": "running",
            "started_at": time.time(),
            "execution_status": "not_started",
        }
        if capture_started is not None:
            offset = time.monotonic() - capture_started
            definition["capture_offset_seconds"] = offset
            record["capture"]["elapsed_seconds"] = offset
        record["steps"].append(definition)
        save()
        if bound and (process is None or process.poll() is not None):
            if screening and managed_search:
                screening_unsettled = True
            raise ValueError(f"Service unavailable before {name}")
        stage_end = time.monotonic() + sampling["stage_timeout_seconds"]
        if name != "stop":
            if capture_started is None:
                stage_end = min(end, stage_end)
            else:
                capture_end = capture_started + profile_timeout
                stage_end = capture_end if name == "profile" else min(stage_end, capture_end)
        if s4_context is not None:
            require_isolation(environment, private)
        read_only = name == "quality" and s4_context is not None
        if managed_search and bound and not read_only:
            try:
                if requests is None:
                    scope = managed_search.begin_stage(name, stage_end)
                else:
                    scope = managed_search.begin_stage(name, stage_end, requests=requests)
            except BaseException:
                if screening:
                    screening_unsettled = True
                raise
        else:
            scope = None
        stage_environment = environment
        if scope is not None:
            stage_environment = {**environment, "INFERRSI_BOX_STAGE": scope[0]}
        if extra:
            stage_environment = {**stage_environment, **extra}
        if task_load is not None:
            stage_environment = {**stage_environment, "INFERRSI_S4_LOAD": json.dumps(task_load)}
        if s4_context is not None:
            context_path = s4.private_directory(root, directory) / f"{name}-context.json"
            atomic_write_json(context_path, s4_context)
            stage_environment = {
                **stage_environment, "INFERRSI_S4_CONTEXT": str(context_path),
                "PYTHONPATH": pythonpath,
            }
            stage_environment.pop("INFERRSI_S4_PRIVATE")
        trial_started = False
        stage_finished = scope is None

        def close_screening_stage(status):
            nonlocal stage_finished, screening_unsettled
            if stage_finished or not (screening and managed_search and bound):
                return
            if process is None or process.poll() is not None:
                screening_unsettled = True
                raise ValueError(f"Service exited during {name}")
            cleanup_end = min(end, time.monotonic() + sampling["stage_timeout_seconds"])
            try:
                managed_search.finish_stage(scope, {"status": status}, cleanup_end, definition)
                stage_finished = True
                save()
            except Exception as cleanup_error:
                screening_unsettled = True
                raise ValueError(service_io.error_excerpt(
                    f"{name}: stage cleanup failed: {cleanup_error}"
                )) from cleanup_error

        def before_spawn():
            nonlocal trial_started
            if before_runtime is not None:
                before_runtime()
            trial_started = True

        verify_client = (s4_context is not None or searching or managed_search or device
                         or pending["kind"] == "baseline_launch"
                         or (plan.get("baseline_rule") and name.startswith("measure-"))
                         or (coverage and name == "precheck"))
        options = {
            "include_cleanup": True,
            "cancellation": cancellation if name != "stop" else None,
            "before_spawn": before_spawn,
        } if verify_client else {}
        try:
            executed = execute_trial(
                tuple(command(argv or settings["commands"][name.split("-")[0]])),
                Path(values["protocol"]) if s4_context is not None else workspace,
                output / name,
                stage_end,
                None,
                environment=stage_environment,
                **options,
            )
        except BaseException as error:
            if trial_started:
                unverified_client_cleanup()
                if screening:
                    screening_unsettled = True
            elif isinstance(error, Exception):
                close_screening_stage("failed")
            raise
        finally:
            if s4_context is not None:
                context_path.unlink(missing_ok=True)
        if verify_client and executed["cleanup_verified"] is not True:
            unverified_client_cleanup()
            if screening:
                screening_unsettled = True
            raise ValueError(f"Client process cleanup is unverified for {name}")
        if s4_context is not None:
            record.setdefault("client_cleanup_verified", True)
        definition.update(executed, execution_status=executed["status"], ended_at=time.time())
        if isinstance(definition.get("error"), str):
            definition["error"] = service_io.error_excerpt(definition["error"])
        if capture_started is not None:
            record["capture"]["elapsed_seconds"] = time.monotonic() - capture_started
        save()
        if executed["status"] != "completed":
            detail = definition.get("error") or f"exit {executed.get('returncode')}"
            if executed["status"] == "cancelled":
                raise KeyboardInterrupt(service_io.error_excerpt(f"{name}: {detail}"))
            close_screening_stage(executed["status"])
            raise ValueError(service_io.error_excerpt(f"{name}: {executed['status']}: {detail}"))
        if coverage and name == "precheck":
            if managed_search:
                definition["service_receipt"] = str(receipt)
            service_evidence.verify_coverage_process(root, directory, plan, pending, record)
        try:
            document = service_io.read(output / name / "result.json")
            if bound:
                binding(document)
        except Exception:
            close_screening_stage("failed")
            raise
        if bound:
            if process.poll() is not None:
                if screening and managed_search:
                    screening_unsettled = True
                raise ValueError(f"Service exited during {name}")
            if managed_search and not read_only:
                finish_end = (
                    min(end, time.monotonic() + sampling["stage_timeout_seconds"])
                    if screening and document.get("status") != "completed"
                    else stage_end
                )
                try:
                    managed_search.finish_stage(scope, document, finish_end, definition)
                    stage_finished = True
                except BaseException:
                    if screening:
                        screening_unsettled = True
                    raise
        operator_probe = (settings.get("verify_cold_operator") is True
                          and name.startswith(("warmup-", "measure-")))
        candidate_failure = document.get("status") == "candidate_failure" and (
            operator_probe or name.startswith(("precheck", "quality"))
        )
        if not candidate_failure and document.get("status") != "completed":
            detail = document.get("error") or document.get("message")
            if not detail:
                detail = f"expected completed stage evidence, got {document.get('status')!r}"
            raise ValueError(service_io.error_excerpt(f"{name}: {detail}"))
        if name != "profile" and not standalone:
            definition["result"] = document
            save()
        if operator_probe and candidate_failure:
            raise OperatorRejected
        return document

    def skipped(names, reason):
        record["steps"].extend(
            {"id": name, "status": "skipped", "reason": reason} for name in names
        )
        save()

    def short_check(check):
        name = "short-check"
        step = {"id": name, "status": "running", "started_at": time.time()}
        record["steps"].append(step)
        save()
        baseline = directory / "short-check-workspace"
        stage_end = min(end, time.monotonic() + check.get(
            "timeout_seconds", sampling["stage_timeout_seconds"],
        ))
        launch = output / "launch-short-check.json"
        try:
            retain_service_revision(
                plan["working_candidate"], baseline, plan["candidate_includes"],
                plan["baseline_revision"], deadline=stage_end,
            )
            argv = command(check["command"], {
                **values, "protocol": str(service_io.safe_path(root, "frozen/protocol")),
                "baseline": str(baseline), "candidate": str(baseline),
            })
            executed = execute_command(
                tuple([*plan["evaluation_prefix"], *argv]), baseline, output / name, stage_end,
                environment={**environment, "PYTHONPATH": str(baseline) + os.pathsep + pythonpath},
                include_cleanup=True,
                record_launch=partial(LaunchRecord, launch, fingerprint=False),
            )
            atomic_write_json(output / name / "execution.json", executed)
        except (OSError, ValueError, SubprocessError) as error:
            executed = {"status": "failed",
                        "error": service_io.error_excerpt(str(error))}
        finally:
            domain = command_domain(directory, "execution", name)
            cleaned = domain is None or domain in COMMAND_DOMAIN_CLEAR
            step["cleanup_verified"] = cleaned
            if cleaned:
                discard_short_check_workspace(directory)
        step.update(executed, ended_at=time.time())
        step["cleanup_verified"] = cleaned and step["cleanup_verified"] is True
        if isinstance(step.get("error"), str):
            step["error"] = service_io.error_excerpt(step["error"])
        reason, record["short_check"] = service_evidence.service_short_check_receipt(
            root, directory, check, pending, record,
        )
        save()
        return reason

    measured, gate, score, profile, quality_ok = None, None, None, None, None
    prepared_profile = None
    profile_ready_deadline = None

    def task_measurements():
        if mixed_task.adaptive(sampling):
            return mixed.collect(sampling["mixed_review"], lambda i: stage(f"measure-{i:03d}"))
        docs = []
        first_failure = None
        for i in range(sampling[pending["role"]]["repetitions"]):
            name = f"measure-{i + 1:03d}"
            try:
                docs.append(stage(name))
            except (ValueError, TypeError, KeyError, OSError) as error:
                if settings.get("verify_cold_operator") is True or (searching and managed_search):
                    raise
                if first_failure is None:
                    first_failure = (name, error)
                step = record["steps"][-1]
                if step["status"] in ("running", "completed"):
                    step["status"] = "failed"
                step["reason"] = str(error)
                save()
                if process.poll() is not None or time.monotonic() >= end:
                    break
        if first_failure is not None:
            record["failed_stage"], error = first_failure
            raise error
        return docs

    def builtin_quality(repetitions, expected_result):
        quality = stage("quality", s4_context={
            "binding": expected, "quality": settings["quality"], "repetitions": repetitions,
            "sampling": sampling, "review": record.get("s4_review"),
        })
        if not service_io.same_json(quality, expected_result):
            raise ValueError("Incompatible S4 quality evidence")
        return quality

    def evaluate(role):
        nonlocal measured, gate, score, quality_ok, screening_unsettled
        parent, initial = pending.get("parent"), pending.get("initial")
        screen = settings.get("screening")
        if role == "candidate" and screen:
            screening_unsettled = False
            try:
                docs = [
                    stage(f"screening-{i + 1:03d}", argv=screen["command"])
                    for i in range(sampling[role]["repetitions"])
                ]
                preview = evaluator.aggregate_service_measurements(
                    settings, docs, role, screening=True,
                )
                record["screening"] = evaluator.assess_service_performance(
                    settings,
                    preview,
                    parent["measurements"],
                    initial["measurements"] if initial else None,
                    screening=True,
                )
                record["screening"].update(
                    measurements=preview, estimated_gain=screen["estimated_gain"]
                )
            except Exception as error:
                if (searching and managed_search) or screening_unsettled:
                    raise
                record["screening"] = {"error": str(error)}
                record["steps"][-1].update(status="failed", reason=str(error))
                save()
        measure_started = time.time()
        policy = s4.sampling_policy(plan, role, pending.get("stage_id"))
        if progress is not None:
            progress.enter("measuring", window_started_at=measure_started)
        if s4_mode:
            record["s4_mode"] = s4_mode
        task = None
        if s4_mode == "matrix" or plan.get("baseline_rule"):
            if plan.get("baseline_rule") and role == "baseline" and not initial:
                record["s4_calibration"] = True
            docs, stop, task = s4_driver.evaluate(
                root, directory, settings, pending, record, stage, policy=policy,
            )
            if stop is not None:
                if progress is not None:
                    progress.fail_early(quality_state="skipped")
                record["s4_stop"] = stop
                record["assessment"] = s4.stop_assessment(stop)
                skipped(("quality", "profile"), "s4_early_stop")
                return
        else:
            docs = task_measurements()
        try:
            measured = evaluator.aggregate_service_measurements(
                settings, docs, role, matrix_policy=policy,
                baseline_launch=pending["kind"] == "baseline_launch",
            )
        except median_ci.Unconverged as error:
            if not policy:
                raise
            review = _s4_review.probability_review(task, settings)
            if review:
                record["s4_review"] = review
            assessment, quality = s4.exhausted(settings, expected, docs, policy, review=review)
            if quality:
                if progress is not None:
                    progress.enter_quality()
                quality = builtin_quality(len(docs), quality)
                score = evaluator.service_quality_score(settings, quality)
                quality_ok = False
            record.update(assessment=assessment, failed_stage="median_ci", median_ci=error.result)
            skipped(("profile",) if quality else ("quality", "profile"), assessment["reason"])
            if progress is not None:
                progress.fail_early(quality_state="completed" if quality else "skipped")
            return
        measure_ended = time.time()
        if private_s4 and plan.get("baseline_rule"):
            record["s4_review"] = _s4_review.evaluate(
                root, directory, settings, pending, docs, measured, final_baseline, task,
                baseline_rule=plan["baseline_rule"], replay=False,
            )
        if "mixed_review" in sampling:
            record["mixed_review"] = mixed_task.evaluate(
                settings, Path(values["protocol"]), directory, docs,
            )
        gate = evaluator.service_trial_gate(plan, pending, measured, final_baseline=final_baseline)
        decision = evaluator.service_measurement_decision(
            role, pending.get("reference_kind"), gate, settings["quality"],
            require_quality=(
                "stage_id" in pending or (searching and managed_search is not None)
                or (private_s4 and _s4_matrix.builtin(settings))
            ),
        )
        if progress is not None:
            progress.record_measured(
                measured=measured,
                measure_status="passed" if gate.get("passed") is True else "failed",
                quality_state="not_performed" if decision.assessment is None else "skipped",
                repeats=len(docs),
                warmups=sampling[role]["warmups"],
                conditions=conditions,
                settings=settings,
                window_started_at=measure_started,
                window_ended_at=measure_ended,
            )
        if decision.assessment is None:
            if progress is not None:
                progress.enter_quality()
            if decision.quality_reference:
                reference_step = {
                    "id": "quality",
                    "status": "running",
                    "source": "retained_baseline_reference",
                    "path": decision.quality_reference,
                    "started_at": time.time(),
                }
                record["steps"].append(reference_step)
                save()
                quality = service_io.read(
                    service_io.safe_path(
                        service_io.safe_path(
                            root, pending.get("protocol_path", "frozen/protocol")
                        ),
                        decision.quality_reference,
                    )
                )
                evaluator.check_service_quality_reference(
                    settings, quality, pending["revision"], conditions
                )
                reference_step.update(
                    status="completed", ended_at=time.time(), result=quality
                )
                save()
            elif private_s4 and _s4_matrix.builtin(settings):
                quality = builtin_quality(len(docs), s4.quality_result(
                    settings, expected, docs, review=record.get("s4_review"),
                ))
                if (not quality["violations"]
                        and (pending.get("pre_check") or {}).get("task_checks")
                        and "screening_checks" in settings["commands"]):
                    # Offline task checks must bind to this attempt without adding Box traffic.
                    binding(stage("screening_checks", bound=False))
            else:
                quality = stage("quality")
            if quality.get("status") == "candidate_failure":
                quality_ok = False
            else:
                score = evaluator.service_quality_score(settings, quality)
                quality_ok = evaluator.service_quality_passed(
                    settings,
                    score,
                    ((initial or parent)["quality_score"] if initial or parent else score),
                    mixed_review=record.get("mixed_review"),
                )
            decision = evaluator.service_quality_decision(
                role, gate, quality_ok,
                kl=record.get("s4_review", {}).get("kl") if _s4_matrix.builtin(settings) else None,
            )
            if progress is not None:
                progress.finish_quality()
        for stages, reason in decision.skipped:
            skipped(stages, reason)
        record["assessment"] = decision.assessment

    def cleanup_service():
        try:
            cleanup = stage("stop", bound=False)
            binding(cleanup)
            record["external_cleanup_verified"] = cleanup.get("cleanup_complete") is True
        except (OSError, ValueError, KeyError) as error:
            record["external_cleanup_verified"] = False
            record["cleanup_error"] = service_io.error_excerpt(str(error))
        return record["external_cleanup_verified"]

    def checkpoint_candidate():
        if ("isolated_mixed" in sampling and pending["kind"] == "round"
                and evaluator.service_profile_eligible(record["assessment"]["reason"])):
            record["profile_decision"] = _s4_diagnostic.diagnostic_plan(
                root, settings, pending, record["assessment"], measured,
            )
        quality_step = next(step for step in record["steps"] if step["id"] == "quality")
        record["checkpoint"] = {
            "assessment": record["assessment"],
            "binding": expected,
            "measurements": measured,
            "measurement_results": [
                (output / step["id"] / "result.json").relative_to(root).as_posix()
                for step in record["steps"] if step["id"].startswith("measure-")
            ],
            "quality": quality_step,
            "quality_score": score,
        }
        save()

    def profile_error(name, error):
        step = next((s for s in reversed(record["steps"]) if s["id"] == name), {})
        execution_status = step.get("execution_status")
        if isinstance(error, KeyboardInterrupt) or execution_status == "cancelled":
            status = "interrupted"
        elif isinstance(error, TimeoutError) or execution_status == "timeout":
            status = "timed_out"
        else:
            status = "failed"
        diagnostic = service_capture_diagnostic(
            root, directory, name, status, str(error) or status,
            process_failed=execution_status not in (None, "not_started", "completed"),
        )
        record["profiling_error"] = diagnostic
        step.pop("result", None)
        if step.get("status") in ("running", "completed"):
            step.update(status="failed", reason=diagnostic["message"])
        save()

    def planned_capture(diagnostic):
        from ...profiler.capture import (
            HttpCapture,
            ScriptCapture,
            UdsProfileCapture,
            capture_session,
        )

        limit = capture_started + profile_timeout
        stop_budget = min(30.0, max(5.0, float(sampling["stage_timeout_seconds"])))
        step = {"id": "profile", "started_at": time.time(), "status": "running"}
        record["steps"].append(step)
        save()
        use_uds_http = bool(wrapped is None and profiler.driver == "http" and uds_profile_box)
        uds_driver = (
            UdsProfileCapture(
                profiler,
                ready,
                managed_search,
                limit,
                stop_budget=stop_budget,
            )
            if use_uds_http
            else None
        )
        driver = (
            wrapped
            or uds_driver
            or (
                HttpCapture(profiler, ready, directory, limit)
                if profiler.driver == "http"
                else ScriptCapture(profiler, directory)
            )
        )
        http_scope = None
        stage_cleanup_verified = False

        def finish_phase(name, scope, document, *, finish_deadline=None):
            phase = {"id": f"profile-{name}"}
            managed_search.finish_stage(
                scope, document, limit if finish_deadline is None else finish_deadline, phase,
            )
            step.setdefault("phases", []).append(phase)

        @contextmanager
        def native_http_capture():
            nonlocal http_scope, stage_cleanup_verified
            http_scope = managed_search.begin_stage(
                "profile-active", limit, requests=profiler.window["active"],
            )
            if http_scope is None:
                raise ValueError("native HTTP Box did not admit profile-active stage")
            uds_driver.bind_stage(http_scope[0])
            failed = True
            try:
                yield
                failed = False
            finally:
                cleanup_deadline = time.monotonic() + stop_budget
                try:
                    document = (
                        {"status": "failed"}
                        if failed
                        else service_io.read(output / "profile/active/result.json")
                    )
                    finish_phase(
                        "active",
                        http_scope,
                        document,
                        finish_deadline=cleanup_deadline,
                    )
                    stage_cleanup_verified = True
                except Exception:
                    stage_cleanup_verified = False
                    record["profile_cleanup_verified"] = False
                    if not failed:
                        raise
                finally:
                    http_scope = None

        def run_phase(name, extra):
            if process.poll() is not None:
                raise ValueError("Service exited during diagnostic workload")
            phase_dir = output / "profile" / name
            if diagnostic:
                extra["INFERRSI_S4_DIAGNOSTIC"] = json.dumps(diagnostic)
            scope = http_scope if name == "active" else None
            if managed_search:
                if scope is None:
                    window = json.loads(extra["INFERRSI_PROFILE_WINDOW"])
                    scope = managed_search.begin_stage(
                        f"profile-{name}", limit, requests=window["count"],
                    )
                if scope is not None:
                    extra["INFERRSI_BOX_STAGE"] = scope[0]
            trial_started = False

            def before_spawn():
                nonlocal trial_started
                trial_started = True

            try:
                executed = execute_trial(
                    tuple(command(settings["commands"]["profile_workload"])),
                    workspace, phase_dir, limit, None,
                    environment={**environment, **extra}, include_cleanup=True,
                    before_spawn=before_spawn,
                )
            except BaseException:
                if trial_started:
                    unverified_client_cleanup()
                raise
            if executed["cleanup_verified"] is not True:
                unverified_client_cleanup()
            if executed["status"] == "timeout":
                raise TimeoutError("Diagnostic workload timed out")
            if executed["cleanup_verified"] is not True:
                raise ValueError(f"Diagnostic client cleanup is unverified during {name}")
            if executed["status"] != "completed":
                raise ValueError(f"Diagnostic workload failed during {name}")
            document = service_io.read(phase_dir / "result.json")
            if managed_search and scope is not http_scope:
                finish_phase(name, scope, document)
                if profiler.driver == "script" and name == "active":
                    record["profile_cleanup_verified"] = document.get("profiler_stopped") is True
            if diagnostic:
                _s4_diagnostic.check(document, diagnostic["load"], diagnostic["kinds"],
                                     json.loads(extra["INFERRSI_PROFILE_WINDOW"]))
            return document

        active_scope = native_http_capture() if use_uds_http else None
        try:
            trace = capture_session(
                profiler, driver, directory, expected, run_phase, active_scope=active_scope,
            )
        finally:
            if use_uds_http:
                record["profile_cleanup_verified"] = (
                    uds_driver.cleanup_verified is True
                    and stage_cleanup_verified is True
                    and process.poll() is None
                )
        if managed_search and profiler.driver == "http" and not use_uds_http:
            record["profile_cleanup_verified"] = True
        if process.poll() is not None:
            if managed_search:
                record["profile_cleanup_verified"] = False
            raise ValueError("Service exited during diagnostic capture")
        step.update(status="completed", execution_status="completed", ended_at=time.time())
        save()
        return trace

    def capture_profile():
        nonlocal profile, prepared_profile, profile_ready_deadline
        diagnostic = None
        if not standalone and "isolated_mixed" in sampling:
            if pending["kind"] != "round":
                skipped(("profile",), "diagnostic_search")
                return
            kinds = record["profile_decision"]["kinds"]
            if not kinds:
                skipped(("profile",), "not_due")
                return
            diagnostic = _s4_diagnostic.context(settings, values["protocol"], kinds)
        if profiler is None and "profile" not in settings["commands"]:
            skipped(("profile",), "not_configured")
            return
        if profiler and profiler.driver == "wrap" and not standalone:
            skipped(("profile",), "restart_requires_backfill")
            return
        try:
            if not standalone:
                begin_capture()
            if managed_search:
                record["profile_cleanup_verified"] = False
            if profiler:
                trace = planned_capture(diagnostic)
            else:
                trace = stage("profile", **_s4_diagnostic.inline_options(diagnostic))
                if diagnostic:
                    _s4_diagnostic.check(trace, diagnostic["load"], kinds, {})
            if managed_search and profiler is None and trace.get("profiler_stopped") is True:
                record["profile_cleanup_verified"] = True
            args = root, directory, pending["attempt_id"], conditions, expected, record["steps"][-1]
            if "profile_evidence" in trace:
                prepared_profile = freeze_profile_capture(*args, captured=trace)
                profile_ready_deadline = capture_started + profile_timeout
            else:
                validated = validated_profile(*args, captured=trace)
                if managed_search and trace.get("profiler_stopped") is not False:
                    record["profile_cleanup_verified"] = True
            if time.monotonic() >= capture_started + profile_timeout:
                raise TimeoutError("Profiling timeout during capture validation")
            if prepared_profile is None:
                profile = validated
                record["profile"] = profile
        except (Exception, KeyboardInterrupt) as error:
            prepared_profile = None
            profile_error("profile", error)
        finally:
            if not standalone and capture_started is not None:
                finish_capture()

    def materialize(job, target, *, deadline):
        repository = job.get("source_repo")
        if not repository:
            raise ValueError("Authoritative source repository is unavailable")
        source_path = Path(repository)
        private_snapshot = is_private_service_snapshot(root, source_path)
        if private_snapshot:
            source_path = service_io.safe_path(root, source_path.relative_to(root).as_posix())
        retain_service_revision(
            source_path, target, None if private_snapshot else plan["candidate_includes"],
            job["revision"], private_snapshot=private_snapshot, deadline=deadline,
        )

    def _diff_changed_files(parent_job, candidate_job):
        source_repo = candidate_job.get("source_repo")
        parent_repo = parent_job.get("source_repo")
        parent_rev = parent_job.get("revision")
        cand_rev = candidate_job.get("revision")
        if not (source_repo and parent_rev and cand_rev):
            return None
        if parent_rev == cand_rev:
            return []
        remaining = max(1.0, end - time.monotonic())
        cmd = [
            "git", "--no-replace-objects", "--literal-pathspecs",
            "-C", str(source_repo), "diff", "--name-only", "-z",
            "--no-renames", "--no-ext-diff", "--ignore-submodules=none",
            str(parent_rev), str(cand_rev),
        ]
        options = {}
        try:
            cand_sealed = is_private_service_snapshot(root, Path(source_repo))
            either_sealed = bool(parent_repo) and (
                cand_sealed or is_private_service_snapshot(root, Path(parent_repo))
            )
            if either_sealed:
                cmd.extend(["--", *plan["candidate_includes"]])
                objects = subprocess.check_output(
                    [
                        "git", "-C", str(parent_repo), "rev-parse",
                        "--path-format=absolute", "--git-path", "objects",
                    ],
                    stderr=subprocess.DEVNULL, timeout=remaining, text=True,
                ).rstrip("\n")
                base_env = private_git_environment() if cand_sealed else dict(os.environ)
                options["env"] = {
                    **base_env,
                    "GIT_ALTERNATE_OBJECT_DIRECTORIES": json.dumps(objects, ensure_ascii=False),
                }
            raw = subprocess.check_output(
                cmd, stderr=subprocess.DEVNULL, timeout=remaining, **options,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return [os.fsdecode(part) for part in raw.split(b"\0") if part]

    def resident_launch():
        launch_dir = managed_search.directory / "launch"
        launch_workspace = launch_dir / "workspace"
        binding = expected
        changed_files = None
        if not resident_cold:
            launch_dir.mkdir()
            parent = pending["parent"]
            materialize(parent, launch_workspace, deadline=end)
            binding = {**expected, "revision": parent["revision"]}
        elif pending.get("parent"):
            changed_files = _diff_changed_files(pending["parent"], pending)
        request = launch_dir / "request.json"
        atomic_write_json(request, binding)
        config_path = launch_dir / "effective-config.json"
        atomic_write_json(config_path, config)
        env = {
            **environment, "INFERRSI_ATTEMPT_REQUEST": str(request),
            "PYTHONPATH": str(launch_workspace) + os.pathsep + pythonpath,
        }
        replacements = {
            **values, "candidate": str(launch_workspace), "attempt_dir": str(launch_dir),
            "effective_config": str(config_path),
        }
        stop_result = launch_dir / "stop.json"
        return {
            "workspace": str(launch_workspace), "expected": binding, "environment": env,
            "cold": resident_cold,
            **({"changed_files": changed_files} if resident_cold else {}),
            "paths": replacements,
            "prefix": plan["evaluation_prefix"],
            "argv": [*plan["evaluation_prefix"], *command(
                settings["commands"]["service"], {**replacements, "result": str(receipt)},
            )],
            "stop_meta": {
                "argv": command(
                    settings["commands"]["stop"], {**replacements, "result": str(stop_result)},
                ),
                "cwd": str(launch_workspace), "result_path": str(stop_result), "env": env,
            },
        }

    try:
        if private_s4:
            try:
                require_isolation(environment, private)
            except (OSError, ValueError):
                record.update(failed_stage="s4_isolation", cleanup_verified=True)
                raise
        if standalone:
            begin_capture()
        protocol = service_io.safe_path(root, pending.get("protocol_path", "frozen/protocol"))
        values["protocol"] = str(protocol)
        if standalone:
            members(protocol)
            if profiler is None and "profile" not in settings["commands"]:
                raise ValueError("No profiler configured in the retained protocol")
        # Rebuild from Git objects; retained directories can be replaced after acceptance.
        if resident_cold:
            workspace.parent.mkdir()
        materialize(
            pending, workspace,
            deadline=(
                capture_started + profile_timeout if standalone
                else end if searching or formal else None
            ),
        )
        if not standalone and not source.exists():
            retain(workspace, source, fingerprint=False)
        if progress is not None:
            progress.enter("precheck")
        dispatch = directory / "coverage-dispatch.json"
        if coverage and dispatch.exists():
            raise ValueError("Coverage continuation already dispatched for this attempt")
        if acquire is not None:
            if time.monotonic() >= end or (cancellation and cancellation.is_set()):
                raise TimeoutError("No budget for device precheck")
            acquire()
        precheck = stage("precheck", bound=False)
        continuation = service_evidence.coverage_dispatch(settings, precheck, expected)
        if advisory:
            advisory.prechecked(not continuation and precheck.get("passed") is True,
                                bool(device and acquire), end, environment, cancellation, record)
        if continuation:
            check_coverage_budget()
            durable_write_json(dispatch, continuation, exclusive=True)
        probe = service_evidence.service_short_check(plan, pending) if not standalone else None
        if not continuation and not evaluator.service_precheck_passed(precheck):
            if progress is not None:
                progress.fail_early(quality_state="skipped")
            skipped(("service", "measurement", "quality", "profile"), "precheck_rejected")
            record["assessment"] = evaluator.service_assessment("FAIL", "functional_check_rejected")
            if standalone:
                detail = precheck.get("error") or precheck.get("message")
                profile_error("precheck", ValueError(service_io.error_excerpt(
                    str(detail or "Functional check rejected")
                )))
            record["cleanup_verified"] = True
        elif probe and (probe_failure := short_check(probe)):
            if progress is not None:
                progress.fail_early(quality_state="skipped")
            record["cleanup_verified"] = record["steps"][-1]["cleanup_verified"]
            skipped(("service", "measurement", "quality", "profile"), probe_failure)
            record["assessment"] = evaluator.service_assessment("INCONCLUSIVE", probe_failure)
        else:
            if standalone and time.monotonic() >= capture_started + profile_timeout:
                record["failed_stage"] = "service"
                raise TimeoutError("Profiling timeout before service startup")
            if progress is not None:
                progress.enter("installing")
            service_step = {"id": "service", "status": "running", "started_at": time.time()}
            if advisory:
                advisory.service = time.monotonic()
            record["steps"].append(service_step)
            save()
            service_argv = [*plan["evaluation_prefix"], *command(settings["commands"]["service"])]
            if standalone and profiler and profiler.driver == "wrap":
                from ...profiler.wrap import WrapCapture

                wrapped = WrapCapture(
                    profiler, directory, expected, capture_started + profile_timeout
                )
                service_argv = wrapped.host.launch(service_argv)
            owner_path = (
                (managed_search.directory / "service/owner.json").relative_to(root)
                if managed_search else Path("service/owner.json")
            )

            def note_launch_rejection():
                nonlocal launch_rejected
                launch_rejected = True
                service_step.update(launch_status="not_spawned", owner_path=owner_path.as_posix())

            if continuation:
                check_coverage_budget()
            if managed_search:
                provider = nullcontext(managed_search.open(
                    workspace, service_argv, environment, expected, pending, end,
                    cleanup_service, record["box"], on_launch_rejected=note_launch_rejection,
                    attempt=(root, directory.relative_to(root).as_posix()),
                    **({"launch": resident_launch()} if formal and not managed_search.reused
                       else {}),
                ))
            else:
                provider = supervised_service(
                    service_argv, workspace, environment, directory / "service", expected,
                    **({"on_launch_rejected": note_launch_rejection} if searching else {}),
                )
            with provider as (process, owner):
                service_step.update(pid=process.pid, owner_path=owner_path.as_posix())
                save()
                try:
                    ready = stage("ready")
                    if advisory:
                        advisory.ready = time.monotonic()
                    loaded_revision = (
                        managed_search.loaded_revision if managed_search else expected["revision"]
                    )
                    loaded_root = (
                        managed_search.loaded_root if managed_search else workspace.resolve()
                    )
                    matches = service_evidence.cold_operator_matches(settings, ready)
                    if (
                        not evaluator.service_ready(
                            ready, revision=loaded_revision, pid=process.pid, expected=matches
                        )
                        or ready.get("loaded_root") != str(loaded_root)
                    ):
                        raise ValueError("Service readiness/ownership unverified")
                    role = pending["role"]
                    warmups = sampling[role]["warmups"] if matches else 0
                    if progress is not None and warmups:
                        progress.enter("warming")
                    for index in range(warmups):
                        stage(f"warmup-{index + 1:03d}")
                    if not matches:
                        if progress is not None:
                            progress.fail_early(quality_state="skipped")
                        skipped(("measurement", "quality", "profile"), "cold_operator_mismatch")
                        record["assessment"] = evaluator.service_assessment(
                            "FAIL", "cold_operator_mismatch"
                        )
                    elif standalone:
                        capture_profile()
                        record["assessment"] = evaluator.service_assessment(
                            "PASS" if profile else "INCONCLUSIVE", "profile_only", eligible=False
                        )
                    else:
                        evaluate(role)
                        if searching:
                            record["assessment"]["eligible"] = False
                        if role == "candidate" and measured is not None:
                            checkpoint_candidate()
                            search_profile = (
                                searching
                                and uds_profile_box
                                and profiler is not None
                                and profiler.allow_box_search
                            )
                            if searching and not search_profile:
                                skipped(("profile",), "diagnostic_search")
                            elif evaluator.service_profile_eligible(record["assessment"]["reason"]):
                                capture_profile()
                    if (
                        managed_search
                        and searching
                        and record.get("profile_cleanup_verified") is not False
                    ):
                        restore_step = {
                            "id": "box-restore", "status": "running", "started_at": time.time()
                        }
                        record["steps"].append(restore_step)
                        save()
                        managed_search.restored(record["box"])
                        restore_step.update(status="completed", ended_at=time.time())
                except OperatorRejected:
                    if progress is not None:
                        progress.fail_early(quality_state="skipped")
                    skipped(("quality", "profile"), "cold_operator_incorrect")
                    record["assessment"] = evaluator.service_assessment(
                        "FAIL", "cold_operator_incorrect"
                    )
                except BaseException:
                    record.setdefault("failed_stage", record["steps"][-1]["id"])
                    raise
                finally:
                    if not managed_search:
                        clean = cleanup_service()
                        if clean and wrapped and prepared_profile:
                            try:
                                remaining = max(0, profile_ready_deadline - time.monotonic())
                                process.wait(timeout=remaining)
                            except SubprocessError as error:
                                profile_error("profile", TimeoutError(str(error)))
                                prepared_profile = None
            if not managed_search:
                record["cleanup_verified"] = (
                    owner["domain_empty"] is True
                    and record.get("external_cleanup_verified") is True
                    and record.get("client_cleanup_verified") is not False
                )
                if not record["cleanup_verified"]:
                    raise ValueError(record.get("cleanup_error") or "Service cleanup is unverified")
            if advisory and quality_ok:
                advisory.cleaned = time.monotonic()
            if prepared_profile is not None:
                try:
                    if wrapped:
                        from ...profiler.capture import publish_ready

                        publish_ready(directory, expected, prepared_profile[1], wrapped.export())
                    profile = retain_service_profile(
                        root,
                        directory,
                        expected,
                        prepared_profile,
                        deadline=profile_ready_deadline,
                        ready_by=record["capture"]["started_at"] + profile_timeout,
                        max_raw_bytes=profiler.limit if profiler else None,
                    )
                    record["profile"] = profile
                    if standalone:
                        record["assessment"] = evaluator.service_assessment(
                            "PASS", "profile_only", eligible=False
                        )
                except (Exception, KeyboardInterrupt) as error:
                    profile_error("profile", error)
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, median_ci.Unconverged):
            record.update(failed_stage="median_ci", median_ci=error.result)
            save()
        box_state = record.get("box") if isinstance(record.get("box"), dict) else {}
        recoverable_box_fallback = bool(
            managed_search
            and (
                box_state.get("restart_required")
                or box_state.get("startup_unsupported")
                or (resident_cold and not box_state.get("cold_loaded"))
            )
        )
        if progress is not None and not recoverable_box_fallback:
            progress.fail_early()
        failed = record.get(
            "failed_stage", record["steps"][-1]["id"] if record["steps"] else "startup"
        )
        record["assessment"] = evaluator.service_assessment(
            "INCONCLUSIVE",
            service_io.error_excerpt(f"{failed}: {type(error).__name__}: {error}"),
            performance=gate,
            quality_passed=quality_ok,
        )
        if standalone and ("profiling_error" not in record or isinstance(error, KeyboardInterrupt)):
            profile_error(failed, error)
        for definition in record["steps"]:
            if definition["id"] == failed:
                definition.setdefault("execution_status", definition["status"])
                if definition["status"] in ("running", "completed"):
                    definition["status"] = "failed"
                definition["reason"] = service_io.error_excerpt(str(error))
        if owner is not None and not managed_search:
            record["cleanup_verified"] = (
                owner["domain_empty"] is True and record.get("external_cleanup_verified") is True
                and record.get("client_cleanup_verified") is not False
            )
        elif failed == "short-check" or (device and failed == "precheck"):
            step = record["steps"][-1]
            record["cleanup_verified"] = step.get("cleanup_verified")
            if (failed == "precheck" and settings.get("verify_cold_operator") is True
                    and step.get("execution_status") != "completed"):
                record["cleanup_verified"] = False
        elif (
            (standalone or searching) and record.get("client_cleanup_verified") is not False
            and (launch_rejected or not any(step["id"] == "service" for step in record["steps"]))
        ):
            record["cleanup_verified"] = True
        for name in ("quality", "profile"):
            if not any(step["id"] == name for step in record["steps"]):
                skipped((name,), "prerequisite_incomplete")
    if capture_started is not None:
        finish_capture()
    if owner is not None and managed_search:
        if "failed_stage" not in record or (
            (s4_mode == "matrix" or plan.get("baseline_rule"))
            and record["failed_stage"] == "median_ci"
        ):
            service_step.update(status="completed", ended_at=time.time())
    elif owner is not None:
        service_step.update(
            status="completed" if owner["domain_empty"] is True else "failed",
            ended_at=time.time(),
            returncode=owner["returncode"],
        )
    if searching:
        record["assessment"]["eligible"] = False
    if progress is not None:
        record["cpu_observation"] = progress.cpu_observation()
    record.update(
        status="completed",
        measurements=measured,
        quality_score=score,
        profile=profile,
        elapsed_seconds=time.monotonic() - started,
    )
    save()
    return record
