"""Frozen preflight and complete-chain time budgets for one-shot projects."""

import json
import math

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
