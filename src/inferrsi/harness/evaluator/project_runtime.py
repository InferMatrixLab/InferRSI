"""Frozen preflight and complete-chain time budgets for one-shot projects."""

import json
import math
import time

MANIFEST = "project-runtime.json"


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def load(protocol, settings):
    path = protocol / MANIFEST
    if not path.exists():
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(value, dict) or set(value) != {
        "schema_version", "preflight_command", "quality_command", "budget"}
            or value["schema_version"] != 1
            or value["quality_command"] != settings["quality_command"]):
        raise ValueError("Project runtime contract must match the quality command")
    command = value["preflight_command"]
    if (not isinstance(command, list) or not command
            or not all(isinstance(arg, str) and arg for arg in command)
            or not any("{protocol}" in arg for arg in command)
            or "{result}" not in command):
        raise ValueError("Invalid retained project preflight command")
    budget = value["budget"]
    if (not isinstance(budget, dict) or set(budget) != {
        "measurement_seconds", "preflight_seconds", "quality_seconds"}
            or not all(positive(v) for v in budget.values())):
        raise ValueError("Declare positive measurement, preflight and complete quality budgets")
    settings["runtime_contract"] = value


def preflight(settings, side="baseline", prefix=""):
    contract = settings.get("runtime_contract")
    return ([{"id": prefix + "preflight-" + side, "phase": "preflight", "side": side,
              "argv": contract["preflight_command"]}] if contract else [])


def required(plan, *, sides=None):
    settings = plan["evaluation_settings"]
    contract = settings.get("runtime_contract")
    if contract is None:
        return 0
    count = sides or (2 if plan["comparison"]["protocol"] == "abba" else 1)
    budget = contract["budget"]
    measured = count * (settings["warmups"] + settings["repetitions"])
    # AB/BA has one qualification before its first performance request. Sequential
    # refresh may validate both reference and parent, with one preflight per side.
    probes = 1 if plan["comparison"]["protocol"] == "abba" else count
    guard = plan["comparison"].get("reference_guard", {}).get("short_check")
    extra = 0
    if guard is not None:
        extra = guard.get("timeout_seconds")
        if not positive(extra):
            raise ValueError("Complete validation budgeting requires a short-check timeout")
    static = plan.get("candidate_static_check")
    if static:
        extra += static["timeout_seconds"] + static.get("l1_timeout_seconds", 0)
    return (measured * budget["measurement_seconds"] + count * budget["quality_seconds"]
            + probes * budget["preflight_seconds"] + extra)


def validate(plan):
    cost = required(plan)
    if not cost:
        return
    baseline = 0 if plan["comparison"]["protocol"] == "abba" else cost
    rounds = plan["round_limit"] if plan["round_mode"] == "exact" else 1
    reserve = plan["final_reserve_seconds"]
    minimum = baseline + rounds * cost + reserve
    if plan["evaluation_timeout_seconds"] < cost or reserve < cost or plan["max_seconds"] < minimum:
        raise ValueError(
            "Insufficient complete validation budget: "
            f"evaluation/final need at least {cost:g}s each; total needs {minimum:g}s "
            "including baseline, search and independent final. Update the budget before freezing.")
    plan["validation_budget"] = {"evaluation_seconds": cost, "baseline_seconds": baseline,
                                 "final_seconds": cost, "minimum_total_seconds": minimum,
                                 "final_reserve_seconds": reserve}


def fits(plan, remaining, *, sides=None):
    cost = required(plan, sides=sides)
    return not cost or (remaining >= cost and plan["evaluation_timeout_seconds"] >= cost)


def admit(plan, remaining, *, sides=None):
    cost = required(plan, sides=sides)
    if not fits(plan, remaining, sides=sides):
        raise ValueError("Insufficient remaining budget for complete validation "
                         f"({cost:g}s required)")


def step_limit(settings, phase):
    contract = settings.get("runtime_contract")
    if contract is None:
        return None
    key = {"preflight": "preflight_seconds", "quality": "quality_seconds",
           "measurement": "measurement_seconds", "warmup": "measurement_seconds"}.get(phase)
    return contract["budget"][key] if key else None


def quality_budget(profile, *, required):
    value = profile.get("validation_budget")
    if value is None and not required:
        return None
    phases = ("generation_seconds", "screening_seconds", "vbench_seconds",
              "context_seconds", "cleanup_seconds")
    names = {"measurement_seconds", "preflight_seconds", *phases}
    if (not isinstance(value, dict) or set(value) != names
            or not all(positive(v) for v in value.values())):
        raise ValueError("Declare validation_budget bounds for measurement, preflight, "
                         "generation, screening, VBench, context and cleanup before freezing")
    # Both admission and the frozen target digest depend on this sum. Preserve
    # exact integer totals and their JSON type for existing whole-second profiles.
    bounds = [value[name] for name in phases]
    try:
        quality = sum(bounds) if all(type(v) is int for v in bounds) else math.fsum(bounds)
    except OverflowError as exc:
        raise ValueError("The complete quality chain exceeds the finite time range") from exc
    if profile["worker_timeout_seconds"] < quality:
        raise ValueError("worker_timeout_seconds does not cover the complete quality chain")
    if work_deadline({"validation_budget": value}, value["preflight_seconds"]) <= 0:
        raise ValueError("validation_budget requires preflight_seconds to exceed "
                         "two cleanup windows (2/3 of cleanup_seconds)")
    return {**value, "quality_seconds": profile["worker_timeout_seconds"],
            "estimated_quality_seconds": quality}


def cleanup_window(plan):
    budget = plan.get("validation_budget")
    return budget["cleanup_seconds"] / 3 if budget is not None else None


def work_deadline(plan, hard_deadline):
    window = cleanup_window(plan)
    return hard_deadline if window is None else hard_deadline - 2 * window


def qualification_deadline(plan, started):
    budget = plan.get("validation_budget")
    if budget is None:
        return time.monotonic() + plan["worker_timeout_seconds"]
    return work_deadline(plan, started + budget["preflight_seconds"])


def operation_deadline(bound, started, *, timeout=None, deadline_utc=None):
    """Include startup time and cap local execution at the parent deadline."""
    end = started + bound
    if timeout is not None:
        if not positive(timeout):
            raise ValueError("A positive remaining timeout is required")
        end = min(end, started + timeout)
    if deadline_utc is not None:
        if type(deadline_utc) not in (int, float) or not math.isfinite(deadline_utc):
            raise ValueError("A finite parent deadline is required")
        end = min(end, time.monotonic() + deadline_utc - time.time())
    if end <= time.monotonic():
        raise ValueError("Parent validation deadline exhausted before dispatch")
    return end
