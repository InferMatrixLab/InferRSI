"""Recompute the three offline policy comparisons using the public H3 archive."""

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import geometric_mean

from replay import require, score

ARCHIVE = "7169a99929856091a3bb358c93c3bb7ce6891313e471e780d36f43484b258b42"
EXCLUDE = (
    r"round\s*#?\d|[0-9]\s*(?:ms|µs|%|×|x\b)|incumbent|winner|"
    r"measured|prior |best |already|score"
)


def pool(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == ARCHIVE, "wrong archive")
    records = {}
    for item in json.loads(data)["attempts"]:
        if item.get("devices") != "0,1" or item.get("score") is None:
            continue
        sentences = re.split(r"(?<=[.?!])\s+", item["hypothesis"])
        if any(len(s) > 52 and not re.search(EXCLUDE, s, re.I) for s in sentences):
            records[item["sha256"]] = item
    require(len(records) >= 64, "insufficient unique files")
    return [records[key] for key in sorted(records)[:64]]


def audit(path, rows):
    choices = pool(path)
    require(len(rows) == 60, "missing trial")
    result = {}
    for arm in ("astra", "cold", "resident"):
        trials = [r for r in rows if r["arm"] == arm]
        require([int(r["step"]) for r in trials] == list(range(1, 21)), "missing step")
        require(len({int(r["menu_id"]) for r in trials}) == 20, "repeated choice")
        cost = 0
        elapsed = 0
        for i, row in enumerate(trials):
            index = int(row["menu_id"])
            require(0 <= index < 64, "invalid ID")
            require(
                int(row["visible_results"]) == i - int(arm == "resident" and i % 2 == 1),
                "inconsistent feedback",
            )
            entry = choices[index]
            digest = row["candidate_sha256"]
            require(
                entry["round"] == int(row["archive_round"]) and entry["sha256"] == digest,
                "wrong source",
            )
            report = entry["screen"]
            score(
                dict(
                    report=report, reason=None, score=float(row["score"]), candidate_sha256=digest
                ),
                1101,
                False,
            )
            latencies = [float(row[f"candidate_ms_{n}"]) for n in (1024, 4096, 8192, 16384)]
            require(
                report["latency_ms"] == latencies
                and math.isclose(geometric_mean(latencies), float(row["latency_ms"])),
                "wrong latency",
            )
            now = float(row["elapsed_s"])
            require(math.isfinite(now) and now > elapsed and float(row["model_s"]) > 0, "clock")
            elapsed = now
            inp, out = int(row["input_tokens"]), int(row["output_tokens"])
            require(
                inp > 0
                and out >= int(row["reasoning_output_tokens"]) >= 0
                and int(row["cached_input_tokens"]) == int(row["cache_write_input_tokens"]) == 0,
                "usage mismatch",
            )
            value = (8 * inp + 40 * out) / 1e6
            require(math.isclose(value, float(row["api_equivalent_usd"])), "cost mismatch")
            cost += value
        winner = max(trials, key=lambda row: float(row["score"]))
        result[arm] = dict(
            step=int(winner["step"]),
            latency_ms=float(winner["latency_ms"]),
            speedup=float(winner["score"]),
            model_usd=cost,
            steps=len(trials),
            output_tokens=sum(int(row["output_tokens"]) for row in trials),
        )
    return result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "results/selection-20"
    with (folder / "steps.csv").open(encoding="utf-8") as source:
        print(json.dumps(audit(Path(sys.argv[1]), list(csv.DictReader(source))), indent=2))
