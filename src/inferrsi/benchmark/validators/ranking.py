import hashlib
import json
import math
from pathlib import Path

from ..artifacts import sha256

METRICS_VERSION = "inferrsi-ranking-quality-v1"
DEFINITIONS = {
    "hr": "share of rows with a target in the first K items",
    "recall": "share of the row's targets in the first K items, averaged over rows",
    "ndcg": "sum of 1/log2(rank+1) over targets in the first K items, divided by the best "
            "possible sum for that number of targets, averaged over rows",
    "relative_loss_pct": "(reference - candidate) / reference * 100, from the sums over "
                         "all rows; rounded to 9 decimals, reported, and compared with the bound",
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
    if type(split["conditions"]) is not dict or not split["conditions"]:
        raise ValueError("conditions must be an object that names the inputs and decoding")


def _load(data, split, catalog):
    result = json.loads(data)
    used, frozen = (json.dumps(side["conditions"], sort_keys=True, allow_nan=False)
                    for side in (result, split))
    if used != frozen:
        raise ValueError("inputs or decoding differ from the plan")
    rows, invalid, repeated = {}, 0, 0
    for row in result["rows"]:
        for values in (row["targets"], row["items"]):
            if not isinstance(values, list) or not values or not all(
                    isinstance(v, str) for v in values):
                raise ValueError("malformed row")
        if type(row["id"]) not in (int, str):
            raise ValueError("a row id must be an integer or a string")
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
    return rows, {"sha256": hashlib.sha256(data).hexdigest(),
                  "invalid_item_rate": invalid / total, "repeated_item_rate": repeated / total}


def _assess_split(split, catalog, reference, candidate):
    _check_split(split)
    catalog, reference, candidate = (
        Path(path).read_bytes() for path in (catalog, reference, candidate))
    for data, digest in ((catalog, "catalog_sha256"), (reference, "reference_sha256")):
        if hashlib.sha256(data).hexdigest() != split[digest]:
            raise ValueError(f"{digest} differs from the plan")
    lines = catalog.decode("utf-8").split("\n")
    known = {line.split("\t")[0].strip() for line in lines} - {""}
    (ref, ref_facts), (cand, cand_facts) = (
        _load(data, split, known) for data in (reference, candidate))
    if ref.keys() != cand.keys() or any(ref[i]["targets"] != cand[i]["targets"] for i in ref):
        raise ValueError("the two sides hold different rows or targets")
    if any(t not in known for row in ref.values() for t in row["targets"]):
        raise ValueError("a target is not in the catalog")
    metrics = {}
    for name in dict.fromkeys((split["gate"], *split["reported"])):
        before, after = (math.fsum(score(row["items"], row["targets"], name)
                                   for row in rows.values()) for rows in (ref, cand))
        loss = round((before - after) / before * 100, 9) if before else None
        metrics[name] = {"reference": before / len(ref), "candidate": after / len(ref),
                         "relative_loss_pct": loss}
    loss = metrics[split["gate"]]["relative_loss_pct"]
    if loss is None:
        raise ValueError(f"{split['gate']} of the reference is zero")
    passed = loss <= split["max_loss_pct"]
    return {"verdict": "PASS" if passed else "FAIL",
            "reason": "relative_loss_within_gate" if passed else "relative_loss_exceeds_gate",
            "relative_loss_pct": loss, "metrics": metrics,
            "reference": ref_facts, "candidate": cand_facts}


def assess(plan, catalogs, reference, candidate):
    """Compare ``{split: path}`` maps. FAIL on any split wins, then INCONCLUSIVE, then PASS.

    A catalog file holds one item per line, with its semantic ID in the first tab-separated
    column. A reference or candidate file holds
    ``{"conditions": {...}, "rows": [{"id": ..., "targets": [...], "items": [...]}]}``. Both
    list a row's ``targets`` in the same order.

    The plan is the caller's frozen document; nothing here has a default. It holds ``dataset``,
    ``evaluator_identity`` and ``splits``. Without a dataset name or a split it raises a
    ValueError. Each split holds ``gate``, ``reported``, ``max_loss_pct``, ``rows``,
    ``items_per_row``, ``conditions``, ``catalog_sha256`` and ``reference_sha256``. A missing or
    unusable value there makes the split INCONCLUSIVE.
    ``conditions`` must match in JSON type and value: ``true``, ``1`` and ``1.0`` all differ.
    ``max_loss_pct`` is the bound for the loss as reported, rounded to 9 decimals.
    """
    if not isinstance(plan.get("dataset"), str) or not plan["dataset"]:
        raise ValueError("dataset must name the frozen sample set")
    if type(plan.get("splits")) is not dict or not plan["splits"]:
        raise ValueError("splits must be an object with at least one split")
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
