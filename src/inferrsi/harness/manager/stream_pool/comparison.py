"""Freeze one paired calibration before comparing multi-stage service rounds."""

import stat
import time
from fractions import Fraction
from pathlib import Path

from ...evaluator import (
    _cold_operator,
    _paired_baseline,
    prefer_service_measurements,
    service_metric_change,
    service_settlement_reason,
)
from ...records import service_io
from ...records.evidence import bounded_record_bytes
from ...records.stream_pool.observation import root_id
from ...records.stream_pool.projection import fields
from ...records.stream_pool.receipts import content, identifier
from .. import observe_service_records
from .final_evidence import Conflict, require


def conditions(value):
    return {k: v for k, v in value.items() if k != "id"}


def domain(plan):
    settings = plan["evaluation_settings"]
    return {
        **fields(plan, "task", "baseline_revision", "candidate_includes", "baseline_rule",
                 "candidate_pre_check", "python", "evaluation_prefix"),
        **fields(settings, "protocol_id", "scenarios", "objectives", "ranking", "quality",
                 "verify_cold_operator"),
        "conditions": conditions(settings["conditions"]),
        "commands": fields(settings["commands"], "precheck", "service", "ready", "warmup",
                           "measure", "quality", "screening_checks"),
        "sampling": {k: v for k, v in settings["sampling"].items() if k != "stage_timeout_seconds"},
    }


def _protocol_inputs(session, relative):
    """Compare the actual {protocol} tree without adding file identities to the journal."""
    root = service_io.safe_path(session, relative)
    pending = [root]
    files = {}
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
            continue
        require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "unverified_protocol")
        data, _ = bounded_record_bytes(session, path.relative_to(session).as_posix(), info.st_size)
        require(data is not None and len(data) == info.st_size, "unverified_protocol")
        files[path.relative_to(root).as_posix()] = data
    require(files, "unverified_protocol")
    return files


def live_protocol(session):
    try:
        state = service_io.read(service_io.safe_path(session, "state.json"))
        path = state["protocol_path"]
        files = _protocol_inputs(session, path)
        # Both sessions could retry with the same repair after calibration.
        initial = state.get("initial_reference")
        if initial and initial["protocol_path"] != path:
            require(files == _protocol_inputs(session, initial["protocol_path"]),
                    "protocol_changed")
        return files
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return None


def common_protocol(sessions):
    first, second = map(live_protocol, sessions.values())
    return first if first == second else None


def _baseline(session, expected, protocol):
    plan, state, _, _ = observe_service_records(session)
    require(content(domain(plan)) == content(expected), "incompatible_baseline")
    row = next(r for r in state["attempts"]
               if r["kind"] == "baseline" and r["assessment"]["verdict"] == "PASS")
    require(_protocol_inputs(session, row["protocol_path"]) == protocol, "incompatible_baseline")
    operator = _cold_operator if expected.get("verify_cold_operator") else None
    require("baseline" in row["execution"]
            and not service_settlement_reason(session, plan, state, row, operator=operator),
            "unverified_serial_baseline")
    # The second service runs after A1 closes, outside A1's recorded steps.
    path = service_io.safe_path(session, row["path"] + "/a2/execution/execution.json")
    a2 = service_io.read(path)

    def service(run):
        return next(step for step in run["steps"] if step["id"] == "service")

    return {
        "session_id": root_id(session), "attempt_id": row["attempt_id"],
        "started_at": service(row["execution"])["started_at"],
        "ended_at": service(a2)["ended_at"], "measurements": row["execution"]["measurements"],
    }


def _overlap(first, second):
    for row in (first, second):
        require(all(service_io.finite_number(row[key]) for key in ("started_at", "ended_at"))
                and row["started_at"] < row["ended_at"], "invalid_calibration_window")
    return (max(first["started_at"], second["started_at"])
            < min(first["ended_at"], second["ended_at"]))


def _number(value):
    require(service_io.finite_number(value), "invalid_calibration_value")
    return value


def _change(obj, value, reference):
    if reference:
        obj = {**obj, "threshold_type": "relative_percent"}
    return service_metric_change(obj, _number(value), _number(reference))


def _exact(value):
    return Fraction(str(_number(value)))


def _span(left, right):
    return abs(_exact(left) - _exact(right))


def _scale(obj, span, reference):
    if reference:
        return span * 100 / abs(_exact(reference))
    require(not span or obj["threshold_type"] != "relative_percent", "undefined_relative_gain")
    return span


def _group(devices):
    members = devices if isinstance(devices, (list, tuple)) else [devices]
    require(members and all(member is not None and member != "" for member in members),
            "device_group_changed")
    return {content(member) for member in members}


def _calibrate(plan, sessions, devices, calibration):
    order = plan["order"]
    require(calibration and calibration.get("baselines"), "missing_serial_baseline")
    require(content(calibration.get("devices")) == content(devices)
            and _group(devices[order[0]]).isdisjoint(_group(devices[order[1]])),
            "device_group_changed")
    scope = plan["domain"]
    protocol = common_protocol(sessions)
    require(protocol, "incompatible_sessions")
    pair = {s: _baseline(Path(calibration["baselines"][s]).resolve(), scope, protocol)
            for s in order}
    left, right = pair.values()
    require(left["session_id"] != right["session_id"] and not _overlap(left, right),
            "missing_serial_baseline")
    expiry = calibration.get("valid_until")
    if expiry is not None or any(pair[s]["session_id"] != root_id(sessions[s]) for s in order):
        require(service_io.finite_number(expiry) and time.time() <= expiry, "expired_calibration")

    controls = calibration.get("controls")
    require(controls and controls.get("serial") and controls.get("parallel"),
            "missing_interference_control")
    serial, parallel = ([controls[mode][s] for s in order] for mode in ("serial", "parallel"))
    run_ids = [row["run_id"] for row in serial + parallel if "run_id" in row]
    require(len({identifier(row, "revision") for row in serial + parallel}) == 1
            and len(set(run_ids)) == len(run_ids)
            and content(parallel[0]) != content(parallel[1])
            and not _overlap(*serial) and _overlap(*parallel)
            and not _overlap(left, serial[1]) and not _overlap(right, serial[0])
            and not any(_overlap(a, b) for a in [left, right, *serial] for b in parallel),
            "invalid_interference_control")

    first, second = left["measurements"], right["measurements"]
    reference = _paired_baseline.merge(scope, first, second)["values"]
    plan.update(baselines=pair, controls=controls, reference=reference,
                valid_until=expiry, limits=calibration["limits"], metrics={})
    service_io.no_fingerprints(plan)
    for obj in scope["objectives"]:
        key = obj["id"]
        if key not in scope["ranking"]:
            continue
        base = _number(reference[key])
        require(base or obj["threshold_type"] != "relative_percent", "undefined_relative_gain")
        spans = {s: _span(*pair[s]["measurements"]["samples"][key]) for s in order}
        noise = {s: float(_scale(obj, span, base)) for s, span in spans.items()}
        bias = _scale(obj, _span(first["values"][key], second["values"][key]), base)
        interference = {}
        for s, alone, concurrent in zip(order, serial, parallel, strict=True):
            control = alone["values"][key]
            interference[s] = _scale(obj, _span(concurrent["values"][key], control), control)
        limits = plan["limits"][key]
        plan["metrics"][key] = {
            "noise": noise, "bias": float(bias),
            "interference": {s: float(value) for s, value in interference.items()},
            "tie": max(noise.values()), "tie_native": str(max(spans.values())),
        }
        require(bias <= _exact(limits["bias"]), "slot_bias")
        require(max(interference.values()) <= _exact(limits["interference"]), "interference")


def freeze(sessions, domains, devices, calibration):
    """The declared slot order resolves ties without an incumbent and single-slot fallback."""
    first, second = sessions
    plan = {"order": list(sessions), "devices": devices, "domain": domains[first]}
    try:
        require(domains[first] and content(domains[first]) == content(domains[second]),
                "incompatible_sessions")
        _calibrate(plan, sessions, devices, calibration)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, StopIteration,
            ArithmeticError, OSError, RuntimeError) as exc:
        reason = str(exc) if isinstance(exc, Conflict) else "incomplete_calibration"
        details = plan if reason in ("slot_bias", "interference") else {
            "order": list(sessions),
            "local": {s: fields(domains[s], "objectives", "ranking") for s in sessions},
        }
        return {**details, "status": "INCONCLUSIVE", "fallback": first, "reason": reason}
    return {**plan, "status": "comparable"}


def choose(plan, candidates, incumbent):
    """Apply frozen metric priorities to a complete batch, independent of arrival order."""
    if plan["status"] == "INCONCLUSIVE":
        slot = plan["fallback"]
        scope = plan["local"][slot] if "local" in plan else plan["domain"]
        best = None
        for row in candidates.get(slot, ()):
            if best is None or prefer_service_measurements(scope, row["values"], best["values"]):
                best = row
        return best
    ranked = [row for s in plan["order"] for row in candidates.get(s, ())]
    if not ranked:
        return None
    scope = plan["domain"]
    objectives = {obj["id"]: obj for obj in scope["objectives"]}
    for row in ranked:
        row["gains"] = {
            key: _change(objectives[key], row["values"][key], plan["reference"][key])
            for key in scope["ranking"]
        }
    for key in scope["ranking"]:
        leading = max if objectives[key]["direction"] == "maximize" else min
        top = leading(row["values"][key] for row in ranked)
        band = Fraction(plan["metrics"][key]["tie_native"])
        ranked = [row for row in ranked if _span(top, row["values"][key]) <= band]
    if incumbent:
        for row in ranked:
            if (row["slot_id"], row["attempt_id"]) == (
                incumbent["slot_id"], incumbent["attempt_id"]
            ):
                return row
    return ranked[0]
