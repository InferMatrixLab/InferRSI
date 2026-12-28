"""Select and verify separate S4 diagnostic traffic for a settled round."""

import json

from ..records import service_io
from . import _s4_isolated as isolated


def _performance_failure(assessment):
    return assessment["verdict"] == "FAIL" and assessment["reason"] == "performance_gate_not_met"


def profile_decision(config, attempts, attempt, assessment, measured):
    """Count settled performance failures once per round in this reference epoch."""
    if not _performance_failure(assessment):
        return {"failures": 0, "kinds": []}
    after = config["profile_after_failures"]
    streak = 0
    settled = {}
    for prior in attempts:
        if (prior["kind"] != "round" or prior["round_number"] >= attempt["round_number"]
                or prior["reference_epoch"] != attempt["reference_epoch"]
                or prior.get("stage_id") != attempt.get("stage_id")):
            continue
        verdict = prior["assessment"]
        if verdict["verdict"] != "INCONCLUSIVE":
            settled[prior["round_number"]] = verdict
    for number in sorted(settled):
        streak = (streak + 1) % after if _performance_failure(settled[number]) else 0
    streak += 1
    kinds = []
    if streak == after:
        parent = attempt["parent"]["measurements"]["s4_e2e_ms"]
        change = {k: measured["s4_e2e_ms"][k] / parent[k] - 1 for k in isolated.KINDS}
        worst, best = max(change, key=change.get), min(change, key=change.get)
        if change[worst] > 0:
            kinds.append(worst)
        if change[best] < 0:
            kinds.append(best)
    return {"failures": streak, "kinds": kinds}


def diagnostic_plan(root, settings, attempt, assessment, measured):
    history = []
    if _performance_failure(assessment):
        state = service_io.safe_path(root, "state.json")
        history = json.loads(state.read_text(encoding="utf-8"))["attempts"]
    return profile_decision(isolated.options(settings), history, attempt, assessment, measured)


def context(settings, protocol, kinds):
    config = isolated.options(settings)
    return {
        "protocol": str(protocol), "kinds": kinds,
        "load": {k: config[k] for k in ("concurrency", "window_requests")},
    }


def inline_options(diagnostic):
    if not diagnostic:
        return {}
    kinds = diagnostic["kinds"]
    n = len(kinds) * diagnostic["load"]["window_requests"] + int("P" in kinds)
    return {"requests": n, "extra": {"INFERRSI_S4_DIAGNOSTIC": json.dumps(diagnostic)}}


def counts(config, kinds, window):
    if window.get("kind") != "requests":
        return dict.fromkeys(kinds, config["window_requests"])
    count = window["count"] - int("P" in kinds)
    size, extra = divmod(count, len(kinds))
    sizes = {k: size + int(i < extra) for i, k in enumerate(kinds)}
    if sizes.get("D") == 1 and extra:
        sizes[kinds[0]], sizes["D"] = 1, 2
    if any(n < (2 if k == "D" else 1) or n > isolated.capacity(config)
           for k, n in sizes.items()):
        raise ValueError("Diagnostic window cannot cover the selected classes with unique inputs")
    return sizes


def check(document, config, kinds, window):
    expected = counts(config, kinds, window)
    evidence = document["s4_diagnostic"]
    rows = evidence["classes"]
    if (evidence["corpus"] != isolated.DIAGNOSTIC
            or [r["kind"] for r in rows] != kinds):
        raise ValueError("Mismatched S4 diagnostic classes")
    for row in rows:
        n, size = row["requests"], expected[row["kind"]]
        if (type(n) is not int or n < size or n % size
                or (window.get("kind") != "seconds" and n != size)):
            raise ValueError("Mismatched S4 diagnostic request count")


def verify(directory, settings, execution):
    """Check successful inline captures. Optional capture failures do not affect ranking."""
    if not execution.get("profile") and not any(
        step["id"] == "profile" and step["status"] == "completed"
        for step in execution.get("steps", ())
    ):
        return
    config = isolated.options(settings)
    kinds = execution["profile_decision"]["kinds"]
    root = service_io.safe_path(directory, "execution/profile")

    def receipt(path):
        doc = service_io.read(service_io.safe_path(root, path))
        if (doc["status"] != "completed"
                or not service_io.same_json(doc["binding"], execution["binding"])):
            raise ValueError("Unbound S4 diagnostic receipt")
        return doc

    trace = receipt("result.json")
    if trace["validated"] is not True or not kinds:
        raise ValueError("Unexpected S4 diagnostic receipt")
    if "profiler" not in settings:
        check(trace, config, kinds, {})
        return
    plan = settings["profiler"]
    for phase in ("wait", "warmup", "active"):
        n = plan["window"].get(phase, 0)
        if n:
            doc = receipt(f"{phase}/result.json")
            window = {"kind": plan["window"]["kind"], "phase": phase, "count": n}
            if (doc["workload"] != plan["workload"]
                    or not service_io.same_json(doc["window"], window)):
                raise ValueError("Changed S4 diagnostic window")
            check(doc, config, kinds, window)
