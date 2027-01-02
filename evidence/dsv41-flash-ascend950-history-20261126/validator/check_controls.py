"""Optional local verification with authorized, normalized historical inputs.

The public repository contains none of the per-request inputs. This script
reads JSON data only, prints aggregate counts and never runs an engine.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from recompute import POOLS, ROOT, require, verify


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def check_evaluations(root, index):
    attempts = rows(root / "evaluation/attempts.jsonl")
    names = {"eval-" + a["id"] for a in attempts}
    require(len(names) == len(attempts) == 57, "EvalScope coverage")
    for attempt in attempts:
        label = "eval-" + attempt["id"]
        run = index[label]
        # Each row holds ID, finish, nonempty, credit, input tokens, output tokens and error.
        samples = attempt["rows"]
        require(len({s[0] for s in samples}) == len(samples) == run["count"], label)
        require(Counter(s[1] for s in samples) == run["stops"], label)
        require(Counter(s[6] for s in samples if s[6]) == run["explicit_errors"], label)
        credited = [s[3] for s in samples if s[3] is not None]
        require(all(type(v) is int and v in (0, 1) for v in credited), label)
        require(len(credited) in (0, len(samples)), label)
        require((sum(credited) if credited else None) == run["reported_correct"], label)
        errors = sum(s[6] == "explicit_failure_text" and s[3] == 1 for s in samples)
        require(errors == run["failure_text_credited"], label)
        if run["configuration"].get("candidate") != "v21":
            continue
        require(all(s[1] == "stop" and s[2] and not s[6] for s in samples), label)
        saved = rows(root / "v21/gpqa.jsonl")
        lookup = {s["id"]: s for s in saved}
        require(len(lookup) == len(saved) == len(samples) == 198, "GPQA coverage")
        for key, finish, _, credit, inputs, outputs, _ in samples:
            item = lookup[key]
            require(
                [finish, credit, inputs, outputs]
                == [item[k] for k in ("finish", "correct", "input_tokens", "output_tokens")],
                "GPQA pairing",
            )
        covered = []
        for group in run["output_length_groups"]:
            batch = [s for s in samples if group["output_min"] <= s[5] <= group["output_max"]]
            covered.extend(s[0] for s in batch)
            require(
                len(batch) == group["stopped"]
                and sum(s[3] for s in batch) == group["correct"]
                and sum(s[5] for s in batch) == group["output_tokens"],
                "GPQA group",
            )
        require(len(covered) == 198 and set(covered) == set(lookup), "GPQA group coverage")


def check_timing(root, index):
    samples = rows(root / "perf/load.jsonl")
    runs = defaultdict(dict)
    for item in samples:
        run, i = item["run"], item["i"]
        require(i not in runs[run] and item["finish_reason"] == "length", "timing sample")
        elapsed, first = item["elapsed_s"], item["ttft_s"]
        require(item["output_tokens"] == 64 and 0 < first <= elapsed < math.inf, "timing inputs")
        runs[run][i] = (first, (elapsed - first) / (item["output_tokens"] - 1))
    require(
        len(runs) == 10 and all(set(xs) == set(range(128)) for xs in runs.values()), "load runs"
    )
    expected = {
        key.removeprefix("perf-")
        for key, row in index.items()
        if key.startswith("perf-") and "timing" in row
    } - POOLS.keys()
    require(set(runs) == expected, "timing run IDs")
    sets = {k: list(v.values()) for k, v in runs.items()}
    for pool, (left, right) in POOLS.items():
        sets[pool] = sets[left] + sets[right]
    for name, values in sets.items():
        first, rest = zip(*values)
        recorded = index["perf-" + name]["timing"]
        timings = {
            "ttft_p50_s": median(first),
            "tpot_p50_ms": 1000 * median(rest),
            "tpot_p95_ms": 1000 * sorted(rest)[int(0.95 * len(rest))],
        }
        require(len(values) == recorded["observations"], name)
        for key, value in timings.items():
            require(math.isclose(value, recorded[key], rel_tol=0, abs_tol=1e-9), name + " " + key)


def check_load(root, index):
    expected = index["load-v21"]
    samples = rows(root / "v21/load_samples.jsonl")
    requests = rows(root / "v21/load_requests.jsonl")
    require(len({r["id"] for r in requests}) == len(requests) == expected["requests"], "requests")
    require(all(r["status"] == 200 and r["nonempty"] for r in requests), "load responses")
    require(Counter(r["finish"] for r in requests) == expected["finishes"], "load stops")
    require(
        len({r["sample"] for r in samples}) == len(samples) == expected["samples"], "load samples"
    )
    require(
        all(len(r["per_dp"]) == 8 and sum(r["per_dp"]) == r["running"] for r in samples),
        "per-replica counts",
    )
    running = [r["running"] for r in samples]
    require(
        max(running) == expected["peak"] and running.count(max(running)) == expected["at_peak"],
        "peak samples",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Controlled directory containing normalized data")
    root = parser.parse_args().inputs
    verify()
    retained = rows(ROOT / "results/trials.jsonl")
    index = {r["id"]: r for r in retained}
    require(len(index) == len(retained) == 361, "index coverage")
    check_evaluations(root, index)
    check_timing(root, index)
    check_load(root, index)
    print("Matched 57 evaluation directories, 198 GPQA rows, 1,280 timings and 1,577 load samples.")
