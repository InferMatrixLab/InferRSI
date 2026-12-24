"""Task-private, advisory CPU predictions and dispatch of bounded Ascend measurements."""

import json
import time
from bisect import insort
from contextlib import suppress
from pathlib import Path
from statistics import median

from ...records import service_io as io
from ...records.atomic_json import atomic_write_json, durable_write_json
from . import _mindie_sim
from ._mindie_sim import compatible as _compatible


def validate(settings):
    """Check prepared evidence against the service deployment before any device use."""
    policy = settings["mindie_screening"]
    conditions = settings["conditions"]
    config = conditions["effective_config"]
    try:
        identity = policy["identity"]
        if (identity["conditions"] != conditions or not identity["version"]
                or identity["protocol_id"] != settings["protocol_id"]
                or not isinstance(identity["model"], str)
                or not identity["sku"].startswith("Ascend")
                or type(identity["tp"]) is not int or identity["tp"] < 1
                or type(policy["reuse"]) is not int or policy["reuse"] < 1
                or not io.finite_number(policy["noise"]) or policy["noise"] < 0
                or not io.finite_number(policy["preparation_seconds"])
                or policy["preparation_seconds"] < 0
                or not isinstance(policy["history"], dict)
                or any(mode not in ("cold", "warm") or not isinstance(samples, list)
                       or not all(map(io.positive_number, samples))
                       for mode, samples in policy["history"].items())
                or type(policy.get("short_measurement", False)) is not bool
                or not isinstance(policy["table"], list)
                or not (policy["table"] or policy.get("deferred") or policy.get("unavailable"))
                or not all(io.positive_number(row["ms"])
                           and row["phase"] in ("decode", "prefill") and row["lengths"]
                           and all(type(n) is int and n > 0 for n in row["lengths"])
                           and type(row["prefix"]) is int and row["prefix"] >= 0
                           for row in policy["table"])):
            raise ValueError("Invalid MindIE deployment or cost table")
        if deferred := policy.get("deferred"):
            if (not Path(deferred["python"]).is_absolute() or not deferred["steps"]
                    or not io.finite_number(deferred["estimate_seconds"])
                    or deferred["estimate_seconds"] < 0):
                raise ValueError("Invalid deferred MindIE preparation")
        if policy.get("short_measurement"):
            hotspot = policy["hotspot"]
            if (settings["protocol_id"] != "ascend-hotspot-cold-v2"
                    or not settings.get("verify_cold_operator") or identity["tp"] != 1
                    or settings["cold_device_lease"] != config["lease"]
                    or hotspot["sku"] != identity["sku"] or not hotspot["occurrence"]
                    or hotspot["driver"] != config["driver"] or hotspot["cann"] != config["cann"]
                    or hotspot["trace"] != config["trace"]
                    or hotspot["operator"] != config["operator"]
                    or not io.positive_number(hotspot["observed_us"])
                    or not io.positive_number(hotspot["predicted_us"])):
                raise ValueError("Incompatible MindIE short measurement")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete MindIE screening settings") from exc


def _path(root, attempt, name):
    return io.safe_path(root, f".private/mindie/{attempt['attempt_id']}/{name}.json")


def _write(root, attempt, name, data, *, started=None):
    path = _path(root, attempt, name)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    durable_write_json(path, {"attempt_id": attempt["attempt_id"], **data}, exclusive=True)
    if started is not None:
        # Measure through the durable publication, including the file and directory syncs.
        atomic_write_json(path.with_suffix(".time.json"), {"seconds": time.monotonic() - started})


def defer_to_box(root, plan):
    """Wait for the existing Box admission to resolve reuse or a cold fallback."""
    if not plan.get("box_round"):
        return False
    from .box_resident import read_owner_record

    return read_owner_record(root) is not None


def startup(root, box):
    if box:
        from .box_resident import session_zygote_cleanup_pending

        if (session_zygote_cleanup_pending(root)
                and not session_zygote_cleanup_pending(root, allow_active=True)):
            return "warm"
    return "cold"


def _series(root, pending):
    """The session serializes formal service runs. Keep one index per frozen deployment."""
    path = io.safe_path(root, ".private/mindie/history.json")
    groups = io.read(path)["groups"] if path.exists() else []
    scope = {k: pending.get(k) for k in ("stage_id", "protocol_id", "conditions")}
    for group in groups:
        if group["scope"] == scope:
            return path, groups, group
    group = dict(scope=scope, cold=[], warm=[], steady=[], attempts=[])
    groups.append(group)
    return path, groups, group


def _prepare_missing(root, pending, policy, seconds, deadline):
    """One bounded CPU worker after the original baseline, outside the device lease."""
    import os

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
    atomic_write_json(job, {"identity": policy["identity"], "steps": steps})
    command = (spec["python"], "-I", "-B", _mindie_sim.__file__, str(job), "{result}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ASCEND_RT_VISIBLE_DEVICES="")
    run = execute_command(command, directory, trial, limit, environment=env, include_cleanup=True)
    if not run["cleanup_verified"]:
        raise RuntimeError("MindIE simulator cleanup unverified")
    if run["status"] != "completed":
        return {"unavailable": "simulation_" + run["status"]}
    return io.read(trial / "result.json")


def record_full_run(root, pending, mode, seconds, steady, *, policy=None, deadline=None):
    if not (io.positive_number(steady) and steady <= seconds and mode in ("cold", "warm")):
        return
    path, groups, group = _series(root, pending)
    if pending["attempt_id"] in group["attempts"]:
        return
    _write(root, pending, "reference", {"startup": mode, "seconds": seconds, "steady": steady})
    if policy and "preparation_seconds" not in group:
        group["protocol_id"] = policy["identity"]["protocol_id"]
        group["preparation_seconds"] = policy["preparation_seconds"]
        group["cpu_seconds"] = policy.get("cpu_seconds", 0)
        if (pending["kind"] == "baseline" and policy.get("deferred")
                and _compatible(pending["conditions"], policy["identity"])):
            start = time.monotonic()
            try:
                prepared = _prepare_missing(root, pending, policy, seconds, deadline)
            except (OSError, ValueError):
                prepared = {"unavailable": "preparation_error"}
            group["preparation_seconds"] += time.monotonic() - start
            group["cpu_seconds"] += prepared.get("cpu_seconds", 0)
            group["prepared"] = prepared
    group["attempts"].append(pending["attempt_id"])
    insort(group[mode], seconds)
    insort(group["steady"], steady)
    durable_write_json(path, {"groups": groups})


def _budget(root, pending, policy, mode, group=None):
    if group is None:
        _, _, group = _series(root, pending)
    samples = group[mode] + policy["history"].get(mode, [])
    costs = samples or group["steady"]
    if not costs or not all(map(io.positive_number, costs)):
        return 0.0
    share = policy["preparation_seconds"] / policy["reuse"]
    return max(0.0, median(costs) / 10 - share)


def _window_ms(window, table, batches):
    """Advance a single virtual device through one equal-work request window."""
    remaining = dict(enumerate(window["requests"]))
    if any(type(r["length"]) is not int or r["length"] < 1
           or not io.finite_number(r.get("arrival_ms", 0)) or r.get("arrival_ms", 0) < 0
           for r in remaining.values()):
        raise ValueError("Invalid request window")
    now = 0.0
    for batch in batches:
        if not isinstance(batch, list) or not batch or not all(
                type(i) is int and i in remaining for i in batch):
            raise ValueError("Invalid batch")
        rows = [remaining.pop(i) for i in batch]
        lengths = [r["length"] for r in rows]
        start = max(now, max(r.get("arrival_ms", 0) for r in rows))
        cost = next((row["ms"] for row in table if row["phase"] == window["phase"]
                     and row["prefix"] == window.get("prefix", 0)
                     and row["lengths"] == lengths), None)
        if cost is None:
            return None
        now = start + cost
    if remaining or not io.positive_number(now):
        raise ValueError("Incomplete window")
    return now


def _prediction(root, plan, pending, policy, buckets, deadline):
    table = policy["table"]
    result = {"status": "completed", "advice": "unknown", "buckets": buckets}
    if "R1_kernel" in buckets and policy.get("hotspot"):
        result.update(step=table[0], hotspot=policy["hotspot"],
                      reason="kernel_implementation_unmodeled")
    elif "R2_scheduler" in buckets and (window := policy.get("window")):
        from .. import artifact_sandbox

        directory = io.safe_path(root, pending["path"])
        candidate = io.safe_path(directory, plan["candidate_name"])
        source = artifact_sandbox.read_regular(io.safe_path(candidate, window["entry"]), 65536)
        try:
            batches, = artifact_sandbox.replay(
                source, [[window["requests"], table]], deadline=deadline,
            )
        except artifact_sandbox.SandboxUnavailable:
            return dict(result, status="inconclusive", reason="cpu_isolation_unavailable")
        if not isinstance(batches, list):
            return dict(result, status="inconclusive", reason="missing_decisions")
        current = _window_ms(window, table, batches)
        parent = pending["parent"]
        if parent["kind"] == "baseline":
            baseline = _window_ms(window, table, window["parent_batches"])
        else:
            previous = _path(root, parent, "s1")
            baseline = io.read(previous)["s1"].get("window_ms") if previous.is_file() else None
        if current is None or not io.positive_number(baseline):
            return dict(result, reason="uncovered_window", window_ms=current)
        delta = current / baseline - 1
        result.update(window_ms=current, parent_ms=baseline, relative_change=delta,
                      advice=_advice(delta, policy["noise"]))
    else:
        result.update(step=table[0], reason="no_comparable_change")
    return result


def _advice(change, noise):
    if abs(change) <= noise:
        return "unknown"
    return "regression" if change > 0 else "improvement"


def begin(root, plan, pending, buckets, *, box=False, hot=False, before=None):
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
    parent = pending["parent"]
    budget = 0.0
    try:
        conditions = pending["conditions"]
        if (conditions != settings["conditions"] or conditions != parent["conditions"]
                or policy["identity"]["conditions"] != conditions
                or not _compatible(conditions, policy["identity"])):
            result = _skip("deployment_changed")
        else:
            _, _, group = _series(root, pending)
            prepared = group.get("prepared", {})
            policy = dict(policy, table=policy["table"] + prepared.get("table", []),
                          preparation_seconds=group.get("preparation_seconds",
                                                        policy["preparation_seconds"]))
            budget = _budget(root, pending, policy, mode, group)
            outer = pending["evaluation_deadline"]
            if before is not None:
                outer = min(outer, before)
            available = min(budget, outer - time.time())
            deadline = start + available - min(0.05, available * 0.1)
            if not policy["table"]:
                result = _skip(prepared.get("unavailable", policy.get("unavailable", "no_table")))
            elif time.monotonic() >= deadline:
                result = _skip("insufficient_budget")
            else:
                result = _prediction(root, plan, pending, policy, buckets, deadline)
                if time.monotonic() >= deadline:
                    result = {"status": "inconclusive", "reason": "timeout", "advice": "unknown"}
    except (KeyError, ValueError, TypeError, OSError, ArithmeticError, IndexError, AttributeError):
        result = {"status": "inconclusive", "reason": "unavailable_input", "advice": "unknown"}
    with suppress(OSError):
        _write(root, pending, "s1", {
            "startup": mode, "snapshot_id": pending["pre_check"]["snapshot_id"],
            "stage_id": pending.get("stage_id"), "protocol_id": settings["protocol_id"],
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
        if self.mode != "hot" and plan.get("box_round") and pending["kind"] == "round":
            from ...evaluator import _l1_timing

            admission = _l1_timing.read_evidence(root, pending["attempt_id"], "admission",
                                                 optional=True)
            if admission is not None:
                begin(root, plan, pending, admission["l1_plan"]["matched_buckets"],
                      box=managed is not None)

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
                record_full_run(self.root, self.pending, self.mode, finished - self.service,
                                finished - self.ready, deadline=deadline,
                                policy=self.plan["evaluation_settings"]["mindie_screening"])


def _dispatch(root, plan, pending, job, deadline, environment, cancellation):
    from ..local_process import execute_command

    worker = io.safe_path(root, pending.get("protocol_path", "frozen/protocol")) / "kernel.py"
    directory = io.safe_path(root, pending["path"])
    trial = _path(root, pending, "s3").parent / "worker"
    remaining = deadline - time.monotonic()
    # Leave time for process reaping and publication. Do not start a partial window.
    reserve = max(0.01, remaining * 0.05)
    if remaining <= 3 * job["parent_s"] + reserve or trial.exists():
        return _skip("insufficient_budget")
    job["deadline"] = deadline - reserve
    command = (plan["python"], "-I", "-B", str(worker), str(directory), json.dumps(job))
    run = execute_command(command, worker.parent, trial, job["deadline"], environment=environment,
                          include_cleanup=True, cancellation=cancellation)
    if (not run["cleanup_verified"] or (trial / "device-active").exists()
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
                with suppress(OSError):
                    _write(root, pending, "s3", {"status": "inconclusive",
                                                 "reason": "unverified_device"}, started=started)
                raise
            except (OSError, ValueError):
                result = {"status": "inconclusive", "reason": "tool_error", "advice": "unknown"}
        result.update(parent_id=job["parent_id"], snapshot_id=job["snapshot_id"],
                      elapsed_seconds=time.monotonic() - started)
        _write(root, pending, "s3", result, started=started)
