"""Read private MindIE costs after a campaign without launching any evaluation."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def _compute_change(first, measurement, full):
    if (measurement.get("status") != "completed"
            or full.get("attempt_id") != first["attempt_id"]
            or any(not first.get(key) or measurement.get(key) != first[key]
                   for key in ("attempt_id", "parent_id", "snapshot_id"))):
        return None
    compute, parent = full.get("compute_s"), measurement.get("parent_s")
    if not all(type(t) in (float, int) and 0 < t < math.inf for t in (compute, parent)):
        return None
    change = compute / parent - 1
    return change if math.isfinite(change) else None


def costs(root):
    """Amortize the prepared table over actual consumers, excluding hot and skipped attempts."""
    rows = []
    uses = Counter()
    directory = root / ".private/mindie"
    history = directory / "history.json"
    totals = {}
    if history.is_file():
        for group in json.loads(history.read_bytes())["groups"]:
            if "preparation_seconds" in group:
                scope = group["scope"]
                totals[scope["stage_id"], group["protocol_id"], scope.get("reference_epoch")] = (
                    group["preparation_seconds"]
                )
    for path in sorted(directory.glob("*/s1.json")):
        first = json.loads(path.read_bytes())
        scope = first.get("stage_id"), first.get("protocol_id"), first.get("reference_epoch")
        if "preparation_seconds" in first:
            totals.setdefault(scope, first["preparation_seconds"])
        if first["s1"]["status"] == "skipped":
            continue
        third = path.with_name("s3.json")
        measurement = json.loads(third.read_bytes()) if third.is_file() else {}
        reference = path.with_name("reference.json")
        full = json.loads(reference.read_bytes()) if reference.is_file() else {}
        uses[scope] += 1
        rows.append({
            "stage_id": first["stage_id"], "protocol_id": first["protocol_id"],
            "reference_epoch": first.get("reference_epoch"),
            "attempt_id": first["attempt_id"], "startup": first["startup"],
            "s1": first["s1"]["status"], "s3": measurement.get("status", "not_reached"),
            "s1_comparable": "relative_change" in first["s1"],
            "s1_local_comparable": any(s.get("local_changes")
                                       for s in first["s1"].get("operator_steps", [])),
            "s1_scope": first["s1"].get("scope"),
            "s1_changed_files": len(first["s1"].get("source_diff", [])),
            "s1_metric_coverage": first["s1"].get("metric_coverage", {}),
            "s1_operator_steps": first["s1"].get("operator_steps", []),
            "s1_failure_side": first["s1"].get("failure_side"),
            "s1_replay_error": first["s1"].get("replay_error"),
            "s1_window_advice": first["s1"].get("window_advice"),
            "s1_gaps": first["s1"].get("gaps", []),
            "s1_unmodeled_steps": first["s1"].get("unmodeled_steps", []),
            "s1_advice": first["s1"].get("advice"), "s3_advice": measurement.get("advice"),
            "s1_reason": first["s1"].get("reason"), "s3_reason": measurement.get("reason"),
            "s1_relative_change": first["s1"].get("relative_change"),
            "s3_relative_change": measurement.get("relative_change"),
            "s4_compute_relative_change": _compute_change(first, measurement, full),
            "s1_seconds": _elapsed(path, first),
            "s3_seconds": _elapsed(third, measurement),
            "preparation_seconds": first["preparation_seconds"],
            "limit_seconds": first["budget_seconds"] + first["charge_seconds"],
        })
    for row in rows:
        count = uses[row["stage_id"], row["protocol_id"], row["reference_epoch"]]
        share = row["preparation_seconds"] / count
        total = share + row["s1_seconds"] + row["s3_seconds"]
        row.update(consumers=count, actual_share_seconds=share, total_seconds=total,
                   over_budget=total > row["limit_seconds"])
    for (stage, protocol, epoch), seconds in totals.items():
        if not uses[stage, protocol, epoch] and seconds:
            rows.append(dict(stage_id=stage, protocol_id=protocol, reference_epoch=epoch,
                             consumers=0, unamortized_seconds=seconds, total_seconds=seconds,
                             over_budget=True))
    return rows


def _elapsed(path, observation):
    timing = path.with_suffix(".time.json")
    if timing.is_file():
        return json.loads(timing.read_bytes())["seconds"]
    return observation.get("elapsed_seconds", 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(json.dumps(costs(parser.parse_args().session), indent=2))
