"""Read private MindIE costs after a campaign without launching any evaluation."""

import argparse
import json
from collections import Counter
from pathlib import Path


def costs(root):
    """Amortize the prepared table over actual consumers, excluding hot and skipped attempts."""
    rows = []
    uses = Counter()
    for path in sorted((root / ".private/mindie").glob("*/s1.json")):
        first = json.loads(path.read_bytes())
        if first["s1"]["status"] == "skipped":
            continue
        third = path.with_name("s3.json")
        measurement = json.loads(third.read_bytes()) if third.is_file() else {}
        uses[first["stage_id"], first["protocol_id"]] += 1
        rows.append({
            "stage_id": first["stage_id"], "protocol_id": first["protocol_id"],
            "attempt_id": first["attempt_id"], "startup": first["startup"],
            "s1": first["s1"]["status"], "s3": measurement.get("status", "not_reached"),
            "s1_seconds": first["elapsed_seconds"],
            "s3_seconds": measurement.get("elapsed_seconds", 0),
            "preparation_seconds": first["preparation_seconds"],
            "limit_seconds": first["budget_seconds"] + first["charge_seconds"],
        })
    for row in rows:
        share = row["preparation_seconds"] / uses[row["stage_id"], row["protocol_id"]]
        total = share + row["s1_seconds"] + row["s3_seconds"]
        row.update(actual_share_seconds=share, total_seconds=total,
                   over_budget=total > row["limit_seconds"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    print(json.dumps(costs(parser.parse_args().session), indent=2))
