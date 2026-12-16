"""Post-hoc timing sensitivity of the two frozen finalists. No candidate imports."""

import json
import math
import random
from pathlib import Path
from statistics import median, quantiles

SIZES = (1024, 4096, 8192, 16384)
MODES = ("cold", "resident")
DRAWS = 20_000
SEED = 20261216


def paired_groups(reports):
    """Require two validated finals using the exact same length, seed and order."""
    a, b = (reports[mode]["rows"] for mode in MODES)
    expected = [(n, i, "AB" if i % 2 == 0 else "BA") for n in SIZES for i in range(6)]
    if len(a) != len(expected) or len(b) != len(expected):
        raise ValueError("incomplete finals")
    for x, y, key in zip(a, b, expected):
        if x["seed"] != y["seed"] or any((r["n"], r["trial"], r["order"]) != key for r in (x, y)):
            raise ValueError("unpaired final measurements")
    return [(a[j : j + 6], b[j : j + 6]) for j in range(0, len(a), 6)]


def relative_delta(groups, draws):
    """Compute the original ratio of medians for each arm and length."""
    ratios = []
    for pair, indices in zip(groups, draws):
        control, treatment = (
            median(rows[i]["baseline_ms"] for i in indices)
            / median(rows[i]["candidate_ms"] for i in indices)
            for rows in pair
        )
        ratios.append(treatment / control)
    return 100 * (math.prod(ratios) ** (1 / len(ratios)) - 1)


def sensitivity(reports, draws=DRAWS, seed=SEED):
    groups = paired_groups(reports)
    rng = random.Random(seed)
    deltas = []
    for _ in range(draws):
        # Draw independently per length, preserving 3 AB and 3 BA pairs.
        # Both candidates and both baselines use the same indices.
        indices = [[2 * rng.randrange(3) + i % 2 for i in range(6)] for _ in groups]
        deltas.append(relative_delta(groups, indices))
    bounds = quantiles(deltas, n=40, method="inclusive")
    return {
        "observed_pct": relative_delta(groups, [range(6)] * len(groups)),
        "p2_5_pct": bounds[0],
        "p97_5_pct": bounds[-1],
    }


def main():
    import replay

    root = Path(__file__).resolve().parents[1]
    replay.check(root)
    results = root / "results"
    rows = (results / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    finalists = {
        row["mode"]: row
        for row in map(json.loads, rows)
        if row["study"] == "search" and row["label"] == "final"
    }
    swap = json.loads((results / "crossover.json").read_text(encoding="utf-8"))
    reports = {}
    for mode, row in finalists.items():
        reports[mode] = row["report"]
        other = swap[mode]["report"]
        replay.score(
            {**row, "report": other, "score": other["score"]}, row["events"][0]["seed"], True
        )
    print(
        json.dumps(
            {
                "seed": SEED,
                "draws": DRAWS,
                "primary": sensitivity(reports),
                "crossover": sensitivity({m: swap[m]["report"] for m in MODES}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
