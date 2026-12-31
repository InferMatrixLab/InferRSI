"""Execute ordinary projects and packaged benchmarks within the frozen attempt budget."""

import hashlib
import json
import os
import stat
import sys
import time
from pathlib import Path

from ..records.artifact_primitives import digest, sha256
from . import _benchmark_child

RECEIPT_VERSION = 1
_SHORT_CHECK_RESULT = "execution/short-check/result.json"
_LIVE_OBSERVATIONS = ("observed_empty", "live", "unobservable")
_PROCESS_FIELDS = (
    ("pid", "pid"), ("process_group_id", "process_group_id"), ("status", "status"),
    ("started_at", "process_started_at"), ("ended_at", "process_ended_at"),
)


def validate_frozen_files(frozen, expected):
    paths = list(frozen.rglob("*"))
    if frozen.is_symlink() or any(path.is_symlink() for path in paths):
        raise ValueError("Frozen task resources cannot contain symbolic links")
    actual = {path.relative_to(frozen).as_posix(): sha256(path) for path in paths if path.is_file()}
    if actual != expected:
        raise ValueError("Frozen task resources changed (content or file set)")


def benchmark_command(entry, arguments, *, python=None, prefix=(), launch_directory=None,
                      boxed_child=None):
    """Build argv for the installed child, including its optional launch-receipt directory."""
    runner = boxed_child or _benchmark_child
    command = [*prefix, sys.executable if python is None else python,
               str(Path(runner.__file__).resolve())]
    if launch_directory is not None:
        command.extend(("--session-launch-directory", str(launch_directory)))
    return [*command, str(entry), *arguments]


def execute_ordinary(root, directory, plan, deadline, *, boxed_child=None):
    from inferrsi.harness.executor import run_task_protocol
    from inferrsi.harness.executor.trials.external import execute_trial

    boxed = plan.get("round_execution", {}).get("box", "off") != "off"
    if (boxed != (boxed_child is not None)
            or (boxed and Path(boxed_child.__file__).resolve()
                != Path(_benchmark_child.__file__).resolve().with_name("_packaged_child.py"))):
        raise ValueError("Packaged Box policy does not match the selected benchmark launcher")
    if plan["task_source"] == "project":
        return _project_execute(root, directory, plan, deadline)
    task = root / "frozen"
    arguments = run_task_protocol(
        task, plan["frozen_files"]["optimization.py"], "arguments",
        launch_directory=directory, candidate=directory / "candidate.py",
        output=directory / "measurement", settings=plan["evaluation_settings"],
    )
    execution = directory / "execution"
    command = benchmark_command(task / "benchmark.py", arguments, python=plan["python"],
                                prefix=plan["evaluation_prefix"], launch_directory=execution,
                                boxed_child=boxed_child)
    timeout = min(plan["evaluation_timeout_seconds"], max(0, deadline - time.time()))
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return execute_trial(command, root, execution, time.monotonic() + timeout,
                         None, environment=environment, launch_path=execution / "launch-task.json")


def _project_execute(root, directory, plan, deadline):
    from inferrsi.harness.evaluator import assess_project, inspect_project_step, project_steps
    from inferrsi.harness.evaluator.project import POST_MEASUREMENT_ORDERS
    from inferrsi.harness.executor.candidates import identity, members, retain
    from inferrsi.harness.records.atomic_json import atomic_write_json

    output = directory / "execution"
    output.mkdir()
    # Programs commonly write logs/caches into cwd. Execute disposable copies,
    # keeping the frozen baseline and submitted candidate immutable.
    workspace = output / "workspace"
    workspace.mkdir()
    baseline, candidate = workspace / "baseline", workspace / "candidate"
    retain(root / plan["baseline_path"], baseline)
    retain(directory / plan["candidate_name"], candidate)
    declared = {"baseline": list(members(baseline)), "candidate": list(members(candidate))}
    expected = {"baseline": identity(baseline), "candidate": identity(candidate)}
    record = {"status": "completed", "returncode": 0, "steps": [], "source_checks": []}
    started = time.monotonic()
    end = started + min(plan["evaluation_timeout_seconds"], max(0, deadline - time.time()))
    for step in project_steps(plan["evaluation_settings"]):
        if (step["phase"] == "quality" and step["side"] == "baseline"
                and plan["evaluation_settings"].get("quality_order") in POST_MEASUREMENT_ORDERS):
            performance = assess_project(
                directory, plan["evaluation_settings"], record, performance_only=True,
                final_target=(plan.get("performance_target")
                              if directory.parent == root / "final" else None),
            )
            if performance["verdict"] != "PASS":
                record["quality_skipped"] = "performance_not_passed"
                break
        source = baseline if step["side"] == "baseline" else candidate
        execution = _project_step(root, output, plan, end, step, source, baseline)
        record["steps"].append({"id": step["id"], **execution})
        actual = {"baseline": identity(baseline, declared["baseline"]),
                  "candidate": identity(candidate, declared["candidate"])}
        record["source_checks"].append({"step": step["id"], "expected": expected,
                                        "actual": actual, "verified": actual == expected})
        if actual != expected or execution["status"] != "completed":
            record["status"] = "failed" if actual != expected else execution["status"]
            record["returncode"] = execution["returncode"]
            break
        decision = inspect_project_step(directory, plan["evaluation_settings"], step, execution)
        if decision["status"] != "completed":
            break  # A frozen check explicitly rejected the candidate or the protocol failed.
    record["elapsed_seconds"] = time.monotonic() - started
    atomic_write_json(output / "execution.json", record)
    return record


def project_invocation(root, output, plan, step, source, baseline, *, deadline, sequential=False):
    values = {"candidate": str(source), "baseline": str(baseline),
              "protocol": str(root / "frozen/protocol"), "python": plan["python"],
              "session": str(root), "attempt_dir": str(output.parent),
              "side": step.get("side", "baseline"),
              "evaluation_phase": ("final" if output.parent.parent == root / "final"
                                   else "search")}
    if sequential:
        values["attempt_dir"] = str(output.parent)
    remaining = max(0, deadline - time.monotonic())
    values["remaining_seconds"] = str(remaining)
    values["deadline_utc"] = str(time.time() + remaining)
    command = []
    for arg in step["argv"]:
        for key, value in values.items():
            arg = arg.replace("{" + key + "}", value)
        command.append(arg)
    environment = dict(os.environ)
    inherited = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        os.pathsep.join((str(source), inherited)) if inherited else str(source)
    )
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return command, environment


def _project_step(root, output, plan, end, step, source, baseline, *, sequential=False):
    from inferrsi.harness.executor.trials.external import execute_trial

    from ..evaluator.project_runtime import step_limit

    limit = step_limit(plan["evaluation_settings"], step.get("phase"))
    if limit is not None:
        end = min(end, time.monotonic() + limit)
    command, environment = project_invocation(
        root, output, plan, step, source, baseline, deadline=end, sequential=sequential,
    )
    return execute_trial((*plan["evaluation_prefix"], *command), source,
                         output / step["id"], end, None, environment=environment,
                         include_cleanup=sequential,
                         launch_path=output / f"launch-{step['id']}.json")


def _read_short_check_result(directory):
    from ..records.evidence import bounded_record_bytes

    raw, state = bounded_record_bytes(directory, _SHORT_CHECK_RESULT, 1024 * 1024)
    return raw, {
        "path": _SHORT_CHECK_RESULT,
        "sha256": hashlib.sha256(raw).hexdigest() if raw is not None else None,
        "state": state,
    }


def inspect_short_reference_check(root, directory, check, short_check, *, anchor=None):
    from inferrsi.harness.evaluator.reference_guard import evaluate_short_check_result

    raw, reference = _read_short_check_result(directory)
    try:
        result = json.loads(raw) if raw is not None else None
    except (ValueError, RecursionError):
        result = None
    process = short_check["process"]
    status = process["status"] if (
        short_check["source_check"]["verified"] and process["cleanup_verified"] is True
    ) else "failed"
    reason, value, drift = evaluate_short_check_result(check, status, result, anchor=anchor)
    return {**short_check, "reason": reason, "value": value, "current": value,
            "unit": check["unit"], "metric_key": check["metric_key"], "anchor": anchor,
            "drift_pct": drift, "max_drift_pct": check["max_drift_pct"],
            "receipt_path": (directory / reference["path"]).relative_to(root).as_posix(),
            "receipt_sha256": reference["sha256"]}


def execute_short_reference_check(root, directory, plan, end, *, check, anchor=None):
    from inferrsi.harness.executor.candidates import identity, members, retain

    output = directory / "execution"
    source = output / "workspace/short-check-baseline"
    retain(root / plan["baseline_path"], source)
    declared = list(members(source))
    for path in (source, *source.rglob("*")):
        path.chmod(path.stat().st_mode & ~0o222)
    before = identity(source, declared)
    if "timeout_seconds" in check:
        end = min(end, time.monotonic() + check["timeout_seconds"])
    step = {"id": "short-check", "argv": check["command"]}
    try:
        process = _project_step(root, output, plan, end, step, source, source, sequential=True)
    finally:
        # Restore write permission for cleanup of this disposable copy.
        for path in (source, *source.rglob("*")):
            if path.is_dir() and not path.is_symlink():
                path.chmod(path.stat().st_mode | 0o200)
    try:
        actual = identity(source, declared)
    except (OSError, ValueError):
        actual = None
    return inspect_short_reference_check(root, directory, check, {
        "process": process, "measured_at": time.time(),
        "source_check": {"expected": before, "actual": actual, "verified": actual == before},
    }, anchor=anchor)


def _project_execution_steps(settings, pending):
    from ..evaluator.project import project_side_steps

    kind = pending["kind"]
    side = "baseline" if kind in ("baseline", "refresh") else "candidate"
    steps = project_side_steps(settings, side)
    if kind == "refresh" and pending.get("parent_sha256") is not None:
        steps.extend(project_side_steps(settings, "candidate", prefix="parent-"))
    return side, steps


def _binding(plan, pending):
    context = plan.get("target_review", {}).get("context", {})
    return {
        "schema_version": RECEIPT_VERSION,
        "attempt_id": pending["attempt_id"],
        "scope": {
            "plan_sha256": digest(plan),
            "device_scope": context.get("device_scope"),
            "measurement_scope": plan["evaluation_settings"].get("scope"),
            "kind": pending["kind"],
            "reference_epoch": pending.get("reference_epoch"),
        },
    }


def _execution_receipt(plan, pending, steps):
    return {**_binding(plan, pending), "steps": steps}


def _result_reference(directory, step_id):
    from ..records.service_io import safe_path

    if step_id == "short-check":
        _, reference = _read_short_check_result(directory)
        return reference
    relative = f"execution/{step_id}/result.json"
    try:
        path = safe_path(directory, relative)
        if not stat.S_ISREG(path.lstat().st_mode):
            return None
        checksum = sha256(path)
    except FileNotFoundError:
        checksum = None
    except (OSError, ValueError, RuntimeError):
        return None
    return {"path": relative, "sha256": checksum}


def _matches_process(launch, process):
    record = launch.get("record", {})
    return record.get("state") == "ended" and all(
        record.get(key) == process.get(field) for key, field in _PROCESS_FIELDS
    )


def _step_receipt(directory, step_id, phase, process, launch):
    record = launch.get("record", {})
    observation = launch["observation"]
    if record and not _matches_process(launch, process):
        observation = "invalid_record"
    return {
        "id": step_id,
        "phase": phase,
        "launch": {"path": f"execution/launch-{step_id}.json", "sha256": launch["sha256"]},
        "result": _result_reference(directory, step_id),
        "process": {key: record.get(key) for key in ("pid", "process_group_id")},
        "cleanup_observation": observation,
    }


def _capture_step(directory, step_id, phase, process):
    from .launch_records import inspect_launch_record

    launch = inspect_launch_record(directory, f"execution/launch-{step_id}.json")
    return _step_receipt(directory, step_id, phase, process, launch)


def _matches_step(directory, row, step_id, phase, process, launch):
    if (not isinstance(row, dict) or not isinstance(process, dict)
            or launch is None or not _matches_process(launch, process)):
        return False
    current = _step_receipt(directory, step_id, phase, process, launch)
    result = current["result"]
    if result is None or result.get("state") not in (None, "present", "file_absent"):
        return False
    recorded = row.get("cleanup_observation")
    if current["cleanup_observation"] in _LIVE_OBSERVATIONS and recorded in _LIVE_OBSERVATIONS:
        current["cleanup_observation"] = recorded
    return row == current


def receipt_mismatches(directory, plan, pending, execution, launches):
    """Return unbound launch paths, or None when the receipt envelope is invalid."""
    receipt = execution.get("execution_receipt")
    binding = _binding(plan, pending)
    if (pending.get("execution_receipt_version", RECEIPT_VERSION) != RECEIPT_VERSION
            or not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
            or any(receipt.get(key) != value for key, value in binding.items())):
        return None

    _, definitions = _project_execution_steps(plan["evaluation_settings"], pending)
    steps = execution["steps"]
    definitions = definitions[:len(steps)]
    if [step["id"] for step in steps] != [step["id"] for step in definitions]:
        return None
    executed = [(step["id"], definition["phase"], step)
                for definition, step in zip(definitions, steps)]
    if "short_check" in execution:
        executed.insert(0, ("short-check", "short-check", execution["short_check"].get("process")))
    rows = receipt.get("steps")
    if not isinstance(rows, list) or len(rows) != len(executed):
        return None

    prefix = f"{pending['path']}/execution/launch-"
    by_path = {entry["path"]: entry for entry in launches
               if entry["path"] and entry["path"].startswith(prefix)}
    mismatches = set(by_path)
    for row, (step_id, phase, process) in zip(rows, executed):
        path = f"{prefix}{step_id}.json"
        if _matches_step(directory, row, step_id, phase, process, by_path.get(path)):
            mismatches.remove(path)
        else:
            mismatches.add(path)
    return mismatches


def execute_project_single_side(root, directory, plan, deadline, pending):
    from inferrsi.harness.evaluator.project import assess_project_sequential, inspect_project_step
    from inferrsi.harness.executor.candidates import identity, members, retain
    from inferrsi.harness.records.atomic_json import atomic_write_json

    kind = pending["kind"]
    output = directory / "execution"
    workspace = output / "workspace"
    workspace.mkdir(parents=True)
    record = {"status": "completed", "returncode": 0, "steps": [], "source_checks": []}
    receipt_steps = []
    started = time.monotonic()
    end = started + min(plan["evaluation_timeout_seconds"], max(0, deadline - time.time()))
    guard_reason = pending.get("reference_block_reason")
    check = plan["comparison"]["reference_guard"].get("short_check")
    if not guard_reason and check is not None:
        observation = execute_short_reference_check(
            root, directory, plan, end, check=check, anchor=pending.get("short_check_anchor"),
        )
        record["short_check"] = observation
        receipt_steps.append(
            _capture_step(directory, "short-check", "short-check", observation["process"]),
        )
        guard_reason = observation["reason"]
    if guard_reason:
        record.update(status="skipped", reference_block_reason=guard_reason)
    else:
        settings = plan["evaluation_settings"]
        baseline, candidate = workspace / "baseline", workspace / "candidate"
        source = directory / plan["candidate_name"]
        side, steps = _project_execution_steps(settings, pending)
        retain(source if side == "baseline" else root / plan["baseline_path"], baseline)
        sources = {"baseline": baseline}
        if side == "candidate" or pending.get("parent_sha256") is not None:
            retain(directory / "parent" if kind == "refresh" else source, candidate)
            sources["candidate"] = candidate
        declared = {key: list(members(source)) for key, source in sources.items()}
        expected = {key: identity(source) for key, source in sources.items()}
        for step in steps:
            if (step["phase"] == "quality" and kind in ("round", "final")
                    and settings.get("quality_order") == "after_performance_pass"):
                performance = assess_project_sequential(
                    directory, settings, record,
                    parent_value=pending["parent"]["score"] if pending["parent"] else None,
                    initial_value=pending["initial"]["score"],
                    cumulative_regression_limit=settings["cumulative_regression_limit"],
                    performance_only=True,
                    final_target=plan.get("performance_target") if kind == "final" else None,
                )
                if performance["verdict"] != "PASS":
                    record["quality_skipped"] = "performance_not_passed"
                    break
            step_start = time.time()
            result = _project_step(root, output, plan, end, step, sources[step["side"]],
                                   baseline, sequential=True)
            record["steps"].append({"id": step["id"], "started_at": step_start,
                                    "ended_at": time.time(), **result})
            receipt_steps.append(_capture_step(directory, step["id"], step["phase"], result))
            try:
                actual = {key: identity(source, declared[key]) for key, source in sources.items()}
            except (OSError, ValueError):
                actual = {}
            record["source_checks"].append({"step": step["id"], "expected": expected,
                                            "actual": actual, "verified": actual == expected})
            if (actual != expected or result["status"] != "completed"
                    or result["cleanup_verified"] is not True):
                record.update(status="failed", returncode=result["returncode"])
                break
            if inspect_project_step(directory, settings, step, result)["status"] != "completed":
                break
    record["elapsed_seconds"] = time.monotonic() - started
    record["execution_receipt"] = _execution_receipt(plan, pending, receipt_steps)
    atomic_write_json(output / "execution.json", record)
    return record
