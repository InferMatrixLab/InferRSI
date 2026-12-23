# Top-K accuracy check for generative recommendation on fully run test splits. Each row holds
# a user's true next items and one ranked list per side. Every split has one gating metric and
# a relative loss bound, both from the campaign's frozen plan; a candidate passes when no split
# loses more than its bound. The verdict uses the measured scores only. Standard library only.

import json
import math
from decimal import Decimal
from pathlib import Path

from ..artifacts import sha256

METRICS_VERSION = "inferrsi-ranking-quality-v1"
DEFINITIONS = {
    "hr": "share of rows with a target in the first K items",
    "recall": "share of the row's targets in the first K items, averaged over rows",
    "ndcg": "sum of 1/log2(rank+1) over targets in the first K items, divided by the best "
            "possible sum for that number of targets, averaged over rows",
    "relative_loss_pct": "(reference - candidate) / reference * 100, on the split's score",
    "identity": "targets, returned items and the catalog are compared as strings after strip(). "
                "They are semantic IDs here, and catalog items that share one can't be told "
                "apart, so a hit is a semantic ID hit and not proof of the exact item",
    "items": "an item outside the catalog keeps its rank and cannot match; a repeated item "
             "counts at its first rank only, and later items do not move up",
    "evidence": "a missing row, or a row without exactly the planned number of items, is invalid "
                "evidence: the verdict is INCONCLUSIVE and quality_passed null, not a FAIL",
}
SCOPE = ("top-K accuracy on the frozen rows against a frozen reference; not speed, diversity, "
         "online metrics or other splits")


def evaluator_identity():
    return {"validators/ranking.py": sha256(__file__)}


def _metric(name):
    kind, _, k = str(name).partition("@")
    if kind not in ("hr", "recall", "ndcg") or not k.isdecimal() or int(k) < 1:
        raise ValueError(f"{name!r} is not hr@K, recall@K or ndcg@K")
    return kind, int(k)


def score(items, targets, name):
    kind, k = _metric(name)
    wanted = set(targets)
    top = items[:k]
    ranks = [r for r, item in enumerate(top, 1) if item in wanted and item not in top[:r - 1]]
    if kind == "hr":
        return float(bool(ranks))
    if kind == "recall":
        return len(ranks) / len(wanted)
    best = sum(1 / math.log2(r + 1) for r in range(1, min(len(wanted), k) + 1))
    return sum(1 / math.log2(r + 1) for r in ranks) / best


def _check_split(split):
    if any(type(split[key]) is not int or split[key] < 1 for key in ("rows", "items_per_row")):
        raise ValueError("rows and items_per_row must be positive integers")
    for name in (split["gate"], *split["reported"]):
        if _metric(name)[1] > split["items_per_row"]:
            raise ValueError(f"{name} needs more items than a row holds")
    bound = split["max_loss_pct"]
    if type(bound) not in (int, float) or not 0 <= bound < 100:
        raise ValueError("max_loss_pct must be a number in [0, 100)")
    if not split["conditions"]:
        raise ValueError("Freeze the split's inputs and decoding in conditions")


def _load(path, split, catalog):
    """Read ``{"conditions": {...}, "rows": [{"id": ..., "targets": [...], "items": [...]}]}``."""
    result = json.loads(Path(path).read_bytes())
    if result["conditions"] != split["conditions"]:
        raise ValueError("inputs or decoding differ from the plan")
    rows, invalid, repeated = {}, 0, 0
    for row in result["rows"]:
        for values in (row["targets"], row["items"]):
            if not isinstance(values, list) or not values or not all(
                    isinstance(v, str) for v in values):
                raise ValueError("malformed row")
        if row["id"] in rows:
            raise ValueError("duplicate row")
        if len(row["items"]) != split["items_per_row"]:
            raise ValueError("a row does not hold the planned number of items")
        items, targets = ([v.strip() for v in row[key]] for key in ("items", "targets"))
        rows[row["id"]] = {"items": items, "targets": targets}
        invalid += sum(item not in catalog for item in items)
        repeated += len(items) - len(set(items))
    if len(rows) != split["rows"]:
        raise ValueError("not the full split")
    total = split["rows"] * split["items_per_row"]
    return rows, {"sha256": sha256(path), "invalid_item_rate": invalid / total,
                  "repeated_item_rate": repeated / total}


def _assess_split(split, catalog, reference, candidate):
    _check_split(split)
    for path, digest in ((catalog, "catalog_sha256"), (reference, "reference_sha256")):
        if sha256(path) != split[digest]:
            raise ValueError(f"{digest} differs from the plan")
    # One catalog item per line. Only the first tab-separated column, its semantic ID, is read.
    with Path(catalog).open(encoding="utf-8") as lines:
        known = {line.split("\t")[0].strip() for line in lines} - {""}
    (ref, ref_facts), (cand, cand_facts) = (
        _load(path, split, known) for path in (reference, candidate))
    if ref.keys() != cand.keys() or any(ref[i]["targets"] != cand[i]["targets"] for i in ref):
        raise ValueError("the two sides hold different rows or targets")
    # A target outside the catalog could be matched by an invalid item.
    if any(t not in known for row in ref.values() for t in row["targets"]):
        raise ValueError("a target is not in the catalog")
    metrics, losses = {}, {}
    for name in dict.fromkeys((split["gate"], *split["reported"])):
        before, after = (math.fsum(score(row["items"], row["targets"], name)
                                   for row in rows.values()) / len(rows) for rows in (ref, cand))
        # Decimal keeps a loss that equals its bound from failing on binary rounding.
        b, c = Decimal(str(before)), Decimal(str(after))
        losses[name] = (b - c) / b * 100 if b else None
        metrics[name] = {"reference": before, "candidate": after,
                         "relative_loss_pct": None if losses[name] is None
                         else float(losses[name])}
    loss = losses[split["gate"]]
    if loss is None:
        raise ValueError(f"{split['gate']} of the reference is zero")
    passed = loss <= Decimal(str(split["max_loss_pct"]))
    return {"verdict": "PASS" if passed else "FAIL",
            "reason": "relative_loss_within_gate" if passed else "relative_loss_exceeds_gate",
            "relative_loss_pct": float(loss), "metrics": metrics,
            "reference": ref_facts, "candidate": cand_facts}


def assess(plan, catalogs, reference, candidate):
    """Compare ``{split: path}`` maps. FAIL on any split wins, then INCONCLUSIVE, then PASS.

    The plan is the caller's frozen document; nothing here has a default. It holds ``dataset``,
    ``evaluator_identity`` and ``splits``. Each split holds ``gate``, ``reported``,
    ``max_loss_pct``, ``rows``, ``items_per_row``, ``conditions``, ``catalog_sha256`` and
    ``reference_sha256``. A missing or unusable value there makes the split INCONCLUSIVE.
    """
    if not isinstance(plan["dataset"], str) or not plan["dataset"]:
        raise ValueError("dataset must name the frozen sample set")
    if not plan["splits"]:
        raise ValueError("The plan must name at least one split")
    splits = {}
    for name, split in plan["splits"].items():
        try:
            if plan["evaluator_identity"] != evaluator_identity():
                raise ValueError("the evaluator differs from the frozen implementation")
            splits[name] = _assess_split(split, catalogs[name], reference[name], candidate[name])
        except (OSError, ValueError, KeyError, TypeError) as error:
            splits[name] = {"verdict": "INCONCLUSIVE", "relative_loss_pct": None,
                            "reason": "incomplete_or_invalid_quality_evidence",
                            "detail": f"{type(error).__name__}: {error}"}
    verdicts = {split["verdict"] for split in splits.values()}
    verdict = next(v for v in ("FAIL", "INCONCLUSIVE", "PASS") if v in verdicts)
    return {"metrics_version": METRICS_VERSION, "definitions": DEFINITIONS, "scope": SCOPE,
            "assessment_basis": "full_target_measurement", "dataset": plan["dataset"],
            "plan": plan, "splits": splits, "verdict": verdict,
            "relative_loss_pct": {name: s["relative_loss_pct"] for name, s in splits.items()},
            "quality_passed": {"PASS": True, "FAIL": False}.get(verdict)}
