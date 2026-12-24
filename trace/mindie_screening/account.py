"""Read private MindIE costs after a campaign without launching any evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path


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
                totals[group["scope"]["stage_id"], group["protocol_id"]] = (
                    group["preparation_seconds"]
                )
    for path in sorted(directory.glob("*/s1.json")):
        first = json.loads(path.read_bytes())
        if "preparation_seconds" in first:
            totals.setdefault((first["stage_id"], first["protocol_id"]),
                              first["preparation_seconds"])
        if first["s1"]["status"] == "skipped":
            continue
        third = path.with_name("s3.json")
        measurement = json.loads(third.read_bytes()) if third.is_file() else {}
        uses[first["stage_id"], first["protocol_id"]] += 1
        rows.append({
            "stage_id": first["stage_id"], "protocol_id": first["protocol_id"],
            "attempt_id": first["attempt_id"], "startup": first["startup"],
            "s1": first["s1"]["status"], "s3": measurement.get("status", "not_reached"),
            "s1_seconds": _elapsed(path, first),
            "s3_seconds": _elapsed(third, measurement),
            "preparation_seconds": first["preparation_seconds"],
            "limit_seconds": first["budget_seconds"] + first["charge_seconds"],
        })
    for row in rows:
        count = uses[row["stage_id"], row["protocol_id"]]
        share = row["preparation_seconds"] / count
        total = share + row["s1_seconds"] + row["s3_seconds"]
        row.update(consumers=count, actual_share_seconds=share, total_seconds=total,
                   over_budget=total > row["limit_seconds"])
    for (stage, protocol), seconds in totals.items():
        if not uses[stage, protocol] and seconds:
            rows.append(dict(stage_id=stage, protocol_id=protocol, consumers=0,
                             unamortized_seconds=seconds, total_seconds=seconds, over_budget=True))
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
