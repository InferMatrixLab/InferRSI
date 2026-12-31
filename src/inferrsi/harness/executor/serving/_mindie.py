"""Task-private, advisory CPU predictions and dispatch of bounded Ascend measurements."""

import json
import time
from bisect import insort
from contextlib import suppress
from statistics import median

from ...records import service_io as io
from ...records.atomic_json import atomic_write_json, durable_write_json
from . import _mindie_effects, _mindie_ops, _mindie_sim, _mindie_sources
from .s1_common import replay, sources


def _path(root, attempt, name):
    return io.safe_path(root, f".private/mindie/{attempt['attempt_id']}/{name}.json")


def _write(root, attempt, name, data, *, started=None):
    path = _path(root, attempt, name)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    record = {"attempt_id": attempt["attempt_id"], **data}
    result = record.get("s1", {})
    if result.get("operator_steps") and sources.receipt_bytes(record) > io.JSON_SIZE_LIMIT:
        del result["operator_steps"], result["metric_coverage"]
        result["gaps"].append("operator_receipt_limit")
    if result.get("source_diff") and sources.receipt_bytes(record) > io.JSON_SIZE_LIMIT:
        if "partial_source" not in result["gaps"]:
            result["gaps"].append("partial_source")
        if result["status"] == "completed":
            result.update(advice="unknown", reason="incomplete_coverage")
        sources.trim_symbols(record, result["source_diff"])
    durable_write_json(path, record, exclusive=True)
    if started is not None:
        # Measure through the durable publication, including the file and directory syncs.
        atomic_write_json(path.with_suffix(".time.json"), {"seconds": time.monotonic() - started})


def startup(root, box):
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if (session_zygote_cleanup_pending(root)
                and not session_zygote_cleanup_pending(root, allow_active=True)):
            return "warm"
    return "cold"


def _epoch(plan, pending):
    return pending["reference_epoch"] if plan.get("mindie_history_by_epoch") else None


def _series(root, plan, pending):
    """The session serializes formal service runs. Keep one index per frozen deployment."""
    path = io.safe_path(root, ".private/mindie/history.json")
    groups = io.read(path)["groups"] if path.exists() else []
    scope = {k: pending.get(k) for k in ("stage_id", "protocol_id", "conditions")}
    if (epoch := _epoch(plan, pending)) is not None:
        scope["reference_epoch"] = epoch
    for group in groups:
        if group["scope"] == scope:
            return path, groups, group
    group = dict(scope=scope, cold=[], warm=[], steady=[], attempts=[])
    groups.append(group)
    return path, groups, group


def _prepare_missing(root, pending, policy, seconds, deadline):
    import os

    from ..launch_records import LaunchRecord
    from ..local_process import execute_command

    spec = policy["deferred"]
    started = time.monotonic()
    allowance = seconds * policy["reuse"] / 10 - policy["preparation_seconds"]
    # Leave time for worker cleanup and the baseline's final durable records.
    limit = started + min(allowance, deadline - time.time()) - 0.05
    if limit - started <= spec["estimate_seconds"]:
        return {"unavailable": "insufficient_preparation_budget"}
    directory = _path(root, pending, "reference").parent
    job = directory / "simulation.json"
    trial = directory / "simulation"
    steps = spec["steps"]
    if spec["estimate_seconds"]:
        steps = steps[:int((limit - started) / spec["estimate_seconds"])]
    inputs = {"identity": policy["identity"], "steps": steps, "deadline": limit}
    if "operator_table" in policy:
        inputs["operator_table"] = []
    atomic_write_json(job, inputs)
    command = (spec["python"], "-I", "-B", _mindie_sim.__file__, str(job), "{result}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="")
    launch = LaunchRecord(directory / "launch-simulation.json", command, fingerprint=False)
    run = execute_command(command, directory, trial, limit, environment=env,
                          include_cleanup=True, record_launch=lambda _: launch)
    if run.get("cleanup_verified") is not True:
        return {"unavailable": "preparation_cleanup_unverified"}
    return _mindie_sim.worker_result(run)


def is_baseline(plan, pending):
    return pending["kind"] == "baseline" or (
        pending["kind"] == "refresh" and plan.get("mindie_history_by_epoch", False)
        and pending.get("reference_kind") in ("initial", "stage_baseline")
    )


def _compatible(root, conditions, identity, box_round):
    frozen = box_round or {}
    adapter = frozen.get("adapter")
    if "pd_ranks" in frozen:
        return False
    if "native_tensor_parallel_size" in frozen:
        if not io.same_json(frozen["native_tensor_parallel_size"], identity["tp"]):
            return False
        if "adapter" not in frozen:
            try:
                adapter = io.read_verified_round_profile_data(root, frozen.get("registration"))
            except (OSError, TypeError, ValueError):
                return False
        if not isinstance(adapter, dict) or not isinstance(adapter.get("native_serve"), dict):
            return False
    return _mindie_sim.compatible(conditions, identity, adapter=adapter)


def record_full_run(root, plan, pending, mode, seconds, steady, *, deadline=None,
                    compute_s=None):
    if not (io.positive_number(steady) and steady <= seconds and mode in ("cold", "warm")):
        return
    path, groups, group = _series(root, plan, pending)
    if pending["attempt_id"] in group["attempts"]:
        return
    reference = {"startup": mode, "seconds": seconds, "steady": steady}
    if io.positive_number(compute_s):
        reference["compute_s"] = compute_s
    _write(root, pending, "reference", reference)
    if "preparation_seconds" not in group:
        policy = plan["evaluation_settings"]["mindie_screening"]
        group["protocol_id"] = policy["identity"]["protocol_id"]
        group["preparation_seconds"] = policy["preparation_seconds"]
        group["cpu_seconds"] = policy.get("cpu_seconds", 0)
        if (policy.get("deferred") and is_baseline(plan, pending)
                and _compatible(root, pending["conditions"], policy["identity"],
                                plan.get("box_round"))):
            start = time.monotonic()
            try:
                prepared = _prepare_missing(root, pending, policy, seconds, deadline)
                _mindie_ops.validate_rows(prepared, policy["deferred"]["steps"])
                if "operator_table" in prepared:
                    try:
                        _mindie_ops.validate(dict(prepared, identity=policy["identity"]))
                    except (KeyError, TypeError, AttributeError, ValueError):
                        del prepared["operator_table"]
                        prepared["operator_gap"] = "invalid_operator_summary"
            except (OSError, ValueError, KeyError, TypeError):
                prepared = {"unavailable": "preparation_error"}
            _mindie_sim.merge_step_gaps(
                prepared, policy.get("gaps"), _mindie_ops.completed(policy),
                requested=policy["deferred"]["steps"],
            )
            group["preparation_seconds"] += time.monotonic() - start
            group["cpu_seconds"] += prepared.get("cpu_seconds", 0)
            group["prepared"] = prepared
    group["attempts"].append(pending["attempt_id"])
    insort(group[mode], seconds)
    insort(group["steady"], steady)
    history = {"groups": groups}
    # Retire old graphs first. Keep every epoch's accounting and timing rows.
    if not _mindie_ops.trim_receipt(history, *(g.get("prepared", {}) for g in groups)):
        raise ValueError("MindIE history exceeds the receipt size limit")
    durable_write_json(path, history)


def _budget(group, policy, mode):
    samples = group[mode] + policy["history"].get(mode, [])
    costs = samples or group["steady"]
    if not costs or not all(map(io.positive_number, costs)):
        return 0.0
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _frozen_window(root, parent, candidate, window, table, deadline):
    current, _, _ = replay.measure(window, table, candidate, side="candidate", deadline=deadline)
    if parent["kind"] == "baseline":
        return replay.window_ms(window, table, window["parent_batches"]), current
    previous = _path(root, parent, "s1")
    cached = io.read(previous)["s1"].get("window_ms") if previous.is_file() else None
    return cached, current


def _prediction(root, plan, pending, policy, buckets, deadline, admission=None):
    table = policy["table"]
    current_schema = policy["identity"].get("schema") == _mindie_sim.SCHEMA
    result = {"status": "completed", "advice": "unknown", "buckets": buckets}
    if current_schema:
        missing = {
            "R1_kernel": "kernel_implementation_unmodeled",
            "R3_model_graph": "model_graph_unmodeled",
            "R4_loader_infra": "loader_unmodeled",
        }
        if not policy.get("window"):
            missing["R2_scheduler"] = "missing_scheduler_window"
        result["gaps"] = [missing[b] for b in buckets if b in missing]
    scheduler = "R2_scheduler" in buckets
    compare_sources = current_schema and plan.get("mindie_source_comparison")
    comparison = None
    if compare_sources and admission is not None:
        try:
            comparison = sources.compare(root, plan, pending, admission)
            touched = _mindie_sources.describe(comparison, policy, result, deadline)
        except sources.Mismatch as exc:
            return dict(result, status="inconclusive", reason=str(exc))
        except TimeoutError:
            return dict(result, status="inconclusive", reason="deadline")
        except (KeyError, ValueError, TypeError, OSError, RecursionError):
            return dict(result, status="inconclusive", reason="unavailable_input")
        if "operator_table" in policy and result["source_diff"]:
            try:
                _mindie_effects.describe(policy, result, pending["parent"], deadline)
            except TimeoutError:
                return dict(result, status="inconclusive", reason="deadline")
            except (KeyError, ValueError, TypeError, AttributeError, IndexError, ArithmeticError):
                result["gaps"].append("invalid_operator_summary")
        if policy.get("window"):
            if scheduler and not touched:
                result["gaps"].append("scheduler_entry_unchanged")
            scheduler = touched
        if result["source_diff"] and "model_graph_unmodeled" not in result["gaps"]:
            result["gaps"].append("unmodeled_source")
    if not table:
        return dict(result, status="inconclusive", reason="no_schedulable_step")
    if "R1_kernel" in buckets and policy.get("hotspot"):
        result.update(hotspot=policy["hotspot"], reason="kernel_implementation_unmodeled")
        if not current_schema:
            result["step"] = table[0]
        if comparison is None or not scheduler or not policy.get("window"):
            return result
    if scheduler and (window := policy.get("window")):
        fields = ("phase", "lengths", "prefix", "ms", "bottleneck", "calibration")
        table = [{k: row[k] for k in fields if k in row} for row in table]
        parent = pending["parent"]
        candidate = (comparison.candidate if comparison else
                     io.safe_path(io.safe_path(root, pending["path"]), plan["candidate_name"]))
        try:
            if not compare_sources:
                baseline, current = _frozen_window(root, parent, candidate, window, table, deadline)
                if not io.positive_number(baseline):
                    return dict(result, reason="uncovered_window", window_ms=current)
            else:
                parent_dir = None
                if parent["kind"] != "baseline":
                    if not parent.get("path"):
                        return dict(result, status="inconclusive", reason="missing_parent")
                    parent_dir = (comparison.parent if comparison else
                                  io.safe_path(root, parent["path"]))
                pair = replay.window(window, table, candidate, parent=parent_dir, deadline=deadline)
                baseline, current = pair.parent_ms, pair.candidate_ms
        except replay.WindowError as exc:
            reason = "unavailable_input" if exc.reason == "invalid_decisions" else exc.reason
            return dict(result, status="inconclusive", reason=reason,
                        failure_side=exc.side, replay_error=exc.reason)
        delta = current / baseline - 1
        result.update(window_ms=current, parent_ms=baseline, relative_change=delta,
                      advice=_advice(delta, policy["noise"]))
        if result.get("gaps"):
            result.update(window_advice=result["advice"], advice="unknown",
                          reason="incomplete_coverage")
    elif current_schema:
        result["reason"] = (result["gaps"][0] if len(result["gaps"]) == 1
                            else "incomplete_coverage")
    else:
        result.update(step=table[0], reason="no_comparable_change")
    return result


def _advice(change, noise):
    if abs(change) <= noise:
        return "unknown"
    return "regression" if change > 0 else "improvement"


def predict(root, plan, pending, *, box=False):
    """Read only the committed admission for this attempt."""
    from ...evaluator import _l1_timing

    admission = _l1_timing.read_evidence(root, pending["attempt_id"], "admission", optional=True)
    if admission is not None:
        begin(root, plan, pending, admission["l1_plan"]["matched_buckets"], box=box,
              task_checks=admission["l1_plan"].get("task_checks"), admission=admission)


def begin(root, plan, pending, buckets, *, box=False, hot=False, task_checks=None, admission=None):
    """Reuse an existing observation when recovering the same attempt."""
    start = time.monotonic()
    path = _path(root, pending, "s1")
    if path.exists():
        return
    if hot:
        _write(root, pending, "s1", {"startup": "hot", "s1": _skip("hot_switch")})
        _write(root, pending, "s3", _skip("hot_switch"))
        return
    settings = plan["evaluation_settings"]
    policy = settings["mindie_screening"]
    mode = startup(root, box)
    parent = pending.get("parent")
    if not parent or not parent.get("attempt_id"):
        return
    budget = 0.0
    try:
        conditions = pending["conditions"]
        if (conditions != settings["conditions"] or conditions != parent["conditions"]
                or policy["identity"]["conditions"] != conditions
                or not _compatible(root, conditions, policy["identity"],
                                   plan.get("box_round") if box else None)):
            result = _skip("deployment_changed")
        else:
            _, _, group = _series(root, plan, pending)
            prepared = group.get("prepared", {})
            if "operator_table" in policy:
                operators = policy["operator_table"]
                if extra := prepared.get("operator_table"):
                    combined = _mindie_ops.representatives([*operators, *extra])
                    operators = _mindie_ops.retain_steps(combined.values())
                policy = dict(policy, operator_table=operators,
                              verification=policy.get("verification", [])
                              + prepared.get("verification", []),
                              operator_gap=prepared.get("operator_gap", policy.get("operator_gap")))
            policy = dict(policy, table=policy["table"] + prepared.get("table", []),
                          gaps=prepared.get("gaps", policy.get("gaps", [])),
                          preparation_seconds=group.get("preparation_seconds",
                                                        policy["preparation_seconds"]))
            if prepared:
                _mindie_ops.validate_rows({k: policy.get(k, []) for k in (
                    "table", "verification", "gaps")})
            budget = _budget(group, policy, mode)
            available = min(budget, pending["evaluation_deadline"] - time.time())
            deadline = start + available - min(0.05, available * 0.1)
            if not (_mindie_ops.completed(policy) or policy.get("operator_table")):
                result = _skip(prepared.get("unavailable", policy.get("unavailable", "no_table")))
            elif time.monotonic() >= deadline:
                result = _skip("insufficient_budget")
            else:
                result = _prediction(root, plan, pending, policy, buckets, deadline, admission)
                if time.monotonic() >= deadline:
                    keep = ("comparison", "source_diff", "step_guard_basis", "gaps",
                            "buckets", "failure_side")
                    result = {k: result[k] for k in keep if k in result}
                    result.update(status="inconclusive", reason="deadline", advice="unknown")
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError, IndexError, AttributeError):
        result = {"status": "inconclusive", "reason": "unavailable_input", "advice": "unknown"}
    with suppress(OSError):
        epoch = _epoch(plan, pending)
        if policy["identity"].get("schema") == _mindie_sim.SCHEMA:
            if result["status"] == "completed":
                result["comparable"] = "relative_change" in result
            if result.get("comparable"):
                result["scope"] = "scheduler_window"
            if policy.get("gaps"):
                result["unmodeled_steps"] = policy["gaps"]
            if task_checks:
                result["required_task_checks"] = task_checks
        _write(root, pending, "s1", {
            "startup": mode, "snapshot_id": pending["pre_check"]["snapshot_id"],
            "stage_id": pending.get("stage_id"), "protocol_id": settings["protocol_id"],
            **({"reference_epoch": epoch} if epoch is not None else {}),
            "parent_id": parent["attempt_id"], "budget_seconds": budget,
            "preparation_seconds": policy["preparation_seconds"],
            "charge_seconds": policy["preparation_seconds"] / policy["reuse"],
            "elapsed_seconds": time.monotonic() - start, "s1": result,
        }, started=start)


def _skip(reason):
    return {"status": "skipped", "reason": reason}


def short_measurement(root, plan, pending, *, leased, deadline):
    """Only the verified cold precheck can consume the approved additional device time."""
    settings = plan["evaluation_settings"]
    policy = settings["mindie_screening"]
    parent = pending["parent"]
    destination = _path(root, pending, "s3")
    if (destination.parent / "worker/device-active").exists():
        raise UnverifiedDevice("Unreleased S3 device")
    if destination.exists():
        if io.read(destination).get("reason") == "unverified_device":
            raise UnverifiedDevice("Unverified S3 identity or cleanup")
        return None
    path = _path(root, pending, "s1")
    if not path.exists():
        _write(root, pending, "s3", _skip("no_screening_scope"))
        return None
    info = io.read(path)
    s1 = info["s1"]
    reason = "no_eligible_hotspot"
    if s1["status"] != "completed":
        reason = s1["reason"]
    elif not policy.get("short_measurement"):
        reason = "short_measurement_not_authorized"
    elif not leased and policy.get("hotspot"):
        reason = "no_device_lease"
    elif (leased and settings["protocol_id"] == "ascend-hotspot-cold-v2"
          and settings.get("verify_cold_operator") is True and s1.get("hotspot")
          and s1["hotspot"] == policy["hotspot"]
          and info["attempt_id"] == pending["attempt_id"]
          and info.get("reference_epoch") == _epoch(plan, pending)
          and info["snapshot_id"] == pending["pre_check"]["snapshot_id"]
          and info["parent_id"] == parent["attempt_id"]):
        remaining = info["budget_seconds"] - io.read(path.with_suffix(".time.json"))["seconds"]
        baseline = (parent.get("measurements") or {}).get("values", {}).get("compute")
        if not io.positive_number(baseline):
            reason = "missing_parent_time"
        elif min(remaining, deadline - time.monotonic()) <= 4 * baseline:
            reason = "insufficient_budget"
        else:
            return {"attempt_id": pending["attempt_id"], "parent_s": baseline,
                    "parent_id": info["parent_id"], "snapshot_id": info["snapshot_id"],
                    "budget_s": remaining, "noise": policy["noise"], "hotspot": policy["hotspot"]}
    _write(root, pending, "s3", _skip(reason))
    return None


class UnverifiedDevice(RuntimeError):
    """A device identity or resource release failure prevents further dispatch."""


class Attempt:
    """Keep the optional stages outside the mandatory service assessment."""

    def __init__(self, root, plan, pending, managed):
        self.root, self.plan, self.pending = root, plan, pending
        self.mode = ("hot" if managed is not None and managed.reused
                     else startup(root, managed is not None))
        self.service = self.ready = self.cleaned = None
        if (self.mode != "hot" and pending["kind"] == "round"
                and (plan.get("box_round") or pending["pre_check"].get("s2") == "device")):
            predict(root, plan, pending, box=managed is not None)

    def prechecked(self, passed, leased, deadline, environment, cancellation, record):
        if self.mode == "hot" or self.pending["kind"] != "round":
            return
        try:
            after_precheck(self.root, self.plan, self.pending, passed, leased=leased,
                           deadline=deadline, environment=environment, cancellation=cancellation)
        except UnverifiedDevice:
            record.update(failed_stage="s3", cleanup_verified=False)
            raise

    def finish(self, record, deadline):
        if record["cleanup_verified"] is not True:
            return
        with suppress(OSError, ValueError):
            if self.mode == "hot":
                box = record["box"]
                if not (box.get("restart_required") or box.get("startup_unsupported")):
                    begin(self.root, self.plan, self.pending, [], hot=True)
            elif self.cleaned and self.ready and record["measurements"]:
                finished = self.cleaned - record.get("capture", {}).get("elapsed_seconds", 0)
                settings = self.plan["evaluation_settings"]
                compute = None
                if (settings["protocol_id"] == "ascend-hotspot-cold-v2"
                        and "failed_stage" not in record):
                    compute = record["measurements"]["values"].get("compute")
                record_full_run(self.root, self.plan, self.pending, self.mode,
                                finished - self.service, finished - self.ready,
                                deadline=deadline, compute_s=compute)


def _dispatch(root, plan, pending, job, deadline, environment, cancellation):
    from ..local_process import execute_command

    worker = io.safe_path(root, pending.get("protocol_path", "frozen/protocol")) / "kernel.py"
    directory = io.safe_path(root, pending["path"])
    trial = _path(root, pending, "s3").parent / "worker"
    remaining = deadline - time.monotonic()
    # Leave time for process reaping and publication. Do not start a partial window.
    reserve = max(0.01, remaining * 0.05)
    if trial.exists():
        raise UnverifiedDevice("Previous S3 worker has no final receipt")
    if remaining <= 3 * job["parent_s"] + reserve:
        return _skip("insufficient_budget")
    job["deadline"] = deadline - reserve
    command = (plan["python"], "-I", "-B", str(worker), str(directory), json.dumps(job))
    try:
        run = execute_command(command, worker.parent, trial, job["deadline"],
                              environment=environment, include_cleanup=True,
                              cancellation=cancellation)
    except (OSError, ValueError) as error:
        if trial.exists():
            raise UnverifiedDevice("Missing S3 cleanup receipt") from error
        raise
    if (run.get("cleanup_verified") is not True or (trial / "device-active").exists()
            or run["returncode"] == 78):
        raise UnverifiedDevice("S3 device identity or cleanup unverified")
    if run["status"] != "completed":
        return {"status": "inconclusive", "reason": run["status"], "advice": "unknown"}
    return io.read(trial / "result.json")


def after_precheck(root, plan, pending, passed, *, leased, deadline, environment, cancellation):
    """Dispatch only after the mandatory stage has returned a durable, independent result."""
    started = time.monotonic()
    with suppress(OSError, ValueError, KeyError, TypeError):
        job = short_measurement(root, plan, pending, leased=leased, deadline=deadline)
        if not job:
            return
        cutoff = min(deadline, started + job["budget_s"])
        result = _skip("device_precheck_incomplete")
        if passed:
            try:
                result = _dispatch(root, plan, pending, job, cutoff, environment, cancellation)
            except UnverifiedDevice:
                with suppress(OSError, ValueError):
                    _write(root, pending, "s3", {"status": "inconclusive",
                                                 "reason": "unverified_device"}, started=started)
                raise
            except (OSError, ValueError):
                result = {"status": "inconclusive", "reason": "tool_error", "advice": "unknown"}
        result.update(parent_id=job["parent_id"], snapshot_id=job["snapshot_id"],
                      elapsed_seconds=time.monotonic() - started)
        _write(root, pending, "s3", result, started=started)
