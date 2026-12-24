"""Pure CPU Indexer ranking comparison rules over normalized retrieval facts.

No Knowledge, Harness or Apps imports and no I/O. Apps runs Find and context
packing on the pinned corpus and supplies normalized per-case observations;
this module validates the query suite, scores both arms, tracks per-case
changes and emits a descriptive comparison envelope.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

SCHEMA_VERSION = 1
DEFAULT_LIMIT = 5
DEFAULT_CONTEXT_BYTES = 262144
FILTER_KEYS = frozenset({"backend", "repo", "tier", "scenario", "kind", "kinds"})
INDEXER_METRICS = (
    "delivery_rate",
    "hit_at_1",
    "hit_at_k",
    "mrr_at_k",
    "complete_delivery_rate",
)
DEFAULT_COMPARISON_POLICY = {
    "metrics": ["delivery_rate", "hit_at_1", "hit_at_k", "mrr_at_k"],
    "tolerance": 0.0,
}
CONCLUSIONS = (
    "improved",
    "no_change",
    "regressed",
    "tradeoff",
    "insufficient_evidence",
)
DEVELOPMENT_SPLIT = "development"
HELDOUT_SPLIT = "heldout"
CANONICAL_SPLITS = (DEVELOPMENT_SPLIT, HELDOUT_SPLIT)
_OBSERVATION_LIST_FIELDS = (
    "returned_ids",
    "delivered_ids",
    "omitted_ids",
    "complete_relevant_ids",
)


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


_AUTHORITY_PREFIXES = ("package:", "checkout:", "store:")


def _has_authority(reference: str) -> bool:
    return reference.startswith(_AUTHORITY_PREFIXES)


def _strip_authority(reference: str) -> str:
    """Strip an authority prefix (e.g. ``package:``) while preserving plain IDs."""
    for prefix in _AUTHORITY_PREFIXES:
        if reference.startswith(prefix):
            return reference[len(prefix):]
    return reference


def matches_label(observed: str, label: str) -> bool:
    """Match an observed ref against a label, enforcing explicit source prefixes."""
    if _has_authority(label):
        return observed == label
    return observed == label or _strip_authority(observed) == label


def matches_any_label(observed: str, labels: Iterable[str]) -> bool:
    """Return whether ``observed`` matches any label in ``labels``."""
    return any(matches_label(observed, label) for label in labels)


def _labels_conflict(first: str, second: str) -> bool:
    if first == second:
        return True
    if not _has_authority(first) or not _has_authority(second):
        return _strip_authority(first) == _strip_authority(second)
    return False


def _string_list(value: object, *, label: str, allow_empty: bool = True) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list of nonempty strings")
    if not allow_empty and not value:
        raise ValueError(f"{label} must not be empty")
    items: list[str] = []
    for entry in value:
        if not _nonempty_str(entry):
            raise ValueError(f"{label} must contain only nonempty strings")
        items.append(entry.strip())
    return items


def _unique_id_list(value: object, *, label: str, allow_empty: bool = True) -> list[str]:
    raw = _string_list(value, label=label, allow_empty=allow_empty)
    if len(set(raw)) != len(raw):
        raise ValueError(f"{label} must not contain duplicate IDs")
    return raw


def _normalize_filters(case: Mapping, case_id: str) -> dict:
    raw_filters = case.get("filters", {})
    if raw_filters is None:
        raw_filters = {}
    if not isinstance(raw_filters, dict):
        raise ValueError(f"{case_id}: filters must be a mapping")
    unknown = set(raw_filters) - FILTER_KEYS
    if unknown:
        raise ValueError(f"{case_id}: unsupported filter keys: {', '.join(sorted(unknown))}")
    scope: dict = {}
    for key in ("backend", "repo", "tier", "scenario"):
        if key in raw_filters and raw_filters[key] is not None:
            if not _nonempty_str(raw_filters[key]):
                raise ValueError(f"{case_id}: filter {key} must be a nonempty string")
            scope[key] = raw_filters[key].strip()
    top_backend = case.get("backend")
    if top_backend is not None:
        if not _nonempty_str(top_backend):
            raise ValueError(f"{case_id}: backend must be a nonempty string")
        top_backend = top_backend.strip()
        if "backend" in scope and scope["backend"] != top_backend:
            raise ValueError(f"{case_id}: conflicting backend and filters.backend")
        scope["backend"] = top_backend
    if "kind" in raw_filters and "kinds" in raw_filters:
        raise ValueError(f"{case_id}: specify at most one of filters.kind and filters.kinds")
    if "kind" in raw_filters and raw_filters["kind"] is not None:
        kind = raw_filters["kind"]
        if not _nonempty_str(kind):
            raise ValueError(f"{case_id}: filters.kind must be a nonempty string")
        kind = kind.strip()
        scope["kinds"] = ["record", "skill"] if kind == "knowledge" else [kind]
    elif "kinds" in raw_filters and raw_filters["kinds"] is not None:
        kinds = _string_list(raw_filters["kinds"], label=f"{case_id}: filters.kinds",
                             allow_empty=False)
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"{case_id}: filters.kinds must not contain duplicates")
        scope["kinds"] = kinds
    return scope


def validate_query_suite(
    document: Mapping, *, allowed_splits: Iterable[str] | None = None,
) -> dict:
    """Validate a frozen Indexer query suite and enforce split isolation."""
    if not isinstance(document, Mapping):
        raise ValueError("Query suite must be a JSON object")
    version = document.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Query suite requires schema_version == {SCHEMA_VERSION}")
    raw_cases = document.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Query suite must contain a nonempty list of cases")
    allowed = None
    if allowed_splits is not None:
        raw_allowed = list(allowed_splits)
        if not raw_allowed:
            raise ValueError("allowed_splits must contain at least one canonical split name")
        allowed = set()
        for split_name in raw_allowed:
            if not isinstance(split_name, str) or split_name not in CANONICAL_SPLITS:
                raise ValueError(
                    f"Unsupported split {split_name!r} in allowed_splits; "
                    f"expected one of {', '.join(CANONICAL_SPLITS)}"
                )
            allowed.add(split_name)

    cases: list[dict] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Case at index {index} must be an object")
        case_id = raw.get("id")
        if not _nonempty_str(case_id):
            raise ValueError(f"Case at index {index} requires a nonempty string id")
        case_id = case_id.strip()
        if case_id in seen_ids:
            raise ValueError(f"Duplicate query case id: {case_id}")
        seen_ids.add(case_id)

        split = raw.get("split")
        if not isinstance(split, str) or split not in CANONICAL_SPLITS:
            raise ValueError(
                f"{case_id}: unsupported split {split!r}; "
                f"expected one of {', '.join(CANONICAL_SPLITS)}"
            )

        raw_query = raw.get("query", "")
        raw_relevance = raw.get("relevance")
        if raw_query is not None and not isinstance(raw_query, str):
            raise ValueError(f"{case_id}: query must be a string")
        if raw_relevance is not None and not isinstance(raw_relevance, str):
            raise ValueError(f"{case_id}: relevance must be a string")
        q_text = (raw_query or "").strip()
        r_text = (raw_relevance or "").strip()
        if q_text and r_text:
            raise ValueError(f"{case_id}: supply one Find question (either query or relevance)")
        question = r_text or q_text
        if not question:
            raise ValueError(f"{case_id}: query or relevance must be nonempty")

        limit = raw.get("limit", DEFAULT_LIMIT)
        if type(limit) is not int or limit < 1:
            raise ValueError(f"{case_id}: limit must be a positive integer")
        context_bytes = raw.get("context_bytes", DEFAULT_CONTEXT_BYTES)
        if type(context_bytes) is not int or context_bytes < 0:
            raise ValueError(f"{case_id}: context_bytes must be a nonnegative integer")

        relevant_ids = _unique_id_list(
            raw.get("relevant_ids"), label=f"{case_id}: relevant_ids", allow_empty=False,
        )
        forbidden_ids = _unique_id_list(
            raw.get("forbidden_ids", []), label=f"{case_id}: forbidden_ids", allow_empty=True,
        )
        overlap = sorted({
            rel for rel in relevant_ids
            if any(_labels_conflict(rel, forb) for forb in forbidden_ids)
        })
        if overlap:
            raise ValueError(
                f"{case_id}: relevant_ids and forbidden_ids overlap: {', '.join(overlap)}"
            )
        required_suffixes = _string_list(
            raw.get("required_resource_suffixes", []),
            label=f"{case_id}: required_resource_suffixes", allow_empty=True,
        )
        scope = _normalize_filters(raw, case_id)
        cases.append({
            "id": case_id,
            "split": split,
            "question": question,
            "limit": limit,
            "context_bytes": context_bytes,
            "scope": scope,
            "relevant_ids": relevant_ids,
            "forbidden_ids": forbidden_ids,
            "required_resource_suffixes": required_suffixes,
        })

    splits = sorted({case["split"] for case in cases})
    if HELDOUT_SPLIT in splits and len(splits) > 1:
        raise ValueError(
            "Cannot mix heldout and non-heldout splits in one comparison run: "
            + ", ".join(splits)
        )
    if allowed is not None:
        disallowed = sorted(set(splits) - allowed)
        if disallowed:
            raise ValueError(f"Query suite contains disallowed split(s): {', '.join(disallowed)}")

    return {
        "schema_version": SCHEMA_VERSION,
        "label_scope": document.get("label_scope", ""),
        "splits": splits,
        "cases": cases,
    }


def validate_comparison_policy(policy: Mapping | None) -> dict:
    """Return a validated, independent comparison policy without hardcoded gates."""
    if policy is None:
        return {
            "metrics": list(DEFAULT_COMPARISON_POLICY["metrics"]),
            "tolerance": float(DEFAULT_COMPARISON_POLICY["tolerance"]),
        }
    if not isinstance(policy, Mapping) or set(policy) != set(DEFAULT_COMPARISON_POLICY):
        raise ValueError("Indexer comparison policy requires metrics and tolerance")
    metrics = policy["metrics"]
    if (not isinstance(metrics, list) or not metrics
            or any(not isinstance(m, str) or m not in INDEXER_METRICS for m in metrics)
            or len(set(metrics)) != len(metrics)):
        raise ValueError(
            "Select unique comparison metrics from: " + ", ".join(INDEXER_METRICS)
        )
    tolerance = policy["tolerance"]
    if not _finite_number(tolerance) or tolerance < 0:
        raise ValueError("Comparison tolerance must be a finite nonnegative number")
    return {"metrics": list(metrics), "tolerance": float(tolerance)}


def _validate_observation(case_id: str, arm: str, observation: Mapping) -> dict:
    if not isinstance(observation, Mapping):
        raise ValueError(f"{case_id} ({arm}): observation must be a mapping")
    normalized: dict = {}
    for field in _OBSERVATION_LIST_FIELDS:
        if field not in observation:
            raise ValueError(f"{case_id} ({arm}): missing observation field {field}")
        normalized[field] = _string_list(observation[field], label=f"{case_id} ({arm}): {field}")
    used = observation.get("context_bytes_used")
    if type(used) is not int or used < 0:
        raise ValueError(f"{case_id} ({arm}): context_bytes_used must be a nonnegative integer")
    delivered_set = set(normalized["delivered_ids"])
    extra_complete = sorted(set(normalized["complete_relevant_ids"]) - delivered_set)
    if extra_complete:
        raise ValueError(
            f"{case_id} ({arm}): complete_relevant_ids must be a subset of delivered_ids"
        )
    normalized["context_bytes_used"] = used
    for optional in ("replay_binding", "ranked_items", "delivered_refs", "omitted_refs"):
        if optional in observation:
            normalized[optional] = observation[optional]
    return normalized


def score_case(case: Mapping, observation: Mapping, *, arm: str = "arm") -> dict:
    """Score one normalized arm observation against one validated query case."""
    obs = _validate_observation(case["id"], arm, observation)
    limit = case["limit"]
    relevant_ids = case["relevant_ids"]
    forbidden_ids = case["forbidden_ids"]
    returned = obs["returned_ids"][:limit]
    delivered = obs["delivered_ids"]
    complete_relevant = [
        item for item in obs["complete_relevant_ids"] if matches_any_label(item, relevant_ids)
    ]

    rank = next(
        (idx + 1 for idx, item in enumerate(returned) if matches_any_label(item, relevant_ids)),
        None,
    )
    hit_at_1 = rank == 1
    hit_at_k = rank is not None
    rr_at_k = (1.0 / rank) if rank is not None else 0.0
    delivered_relevant = any(matches_any_label(item, relevant_ids) for item in delivered)
    retrieved_relevant = sorted({
        item for item in returned if matches_any_label(item, relevant_ids)
    })
    forbidden_hits = sorted({
        item for item in returned if matches_any_label(item, forbidden_ids)
    })
    forbidden_delivered = sorted({
        item for item in delivered if matches_any_label(item, forbidden_ids)
    })
    complete_delivery = bool(complete_relevant)

    scored = {
        "rank_of_first_relevant": rank,
        "hit_at_1": hit_at_1,
        "hit_at_k": hit_at_k,
        "rr_at_k": rr_at_k,
        "delivered_relevant": delivered_relevant,
        "complete_delivery": complete_delivery,
        "retrieved_relevant_count": len(retrieved_relevant),
        "complete_relevant_count": len(set(complete_relevant)),
        "forbidden_hits": forbidden_hits,
        "forbidden_delivered": forbidden_delivered,
        "context_bytes_used": obs["context_bytes_used"],
        "returned_ids": returned,
        "delivered_ids": delivered,
        "omitted_ids": obs["omitted_ids"],
    }
    for optional in ("replay_binding", "ranked_items", "delivered_refs", "omitted_refs"):
        if optional in obs:
            scored[optional] = obs[optional]
    return scored


def summarize_arm(scored_cases: list[dict]) -> dict:
    """Aggregate per-case Indexer retrieval and delivery scores for one arm."""
    count = len(scored_cases)
    if count == 0:
        return {
            "case_count": 0,
            "delivery_rate": None,
            "hit_at_1": None,
            "hit_at_k": None,
            "mrr_at_k": None,
            "complete_delivery_rate": None,
            "forbidden_hit_cases": 0,
            "forbidden_delivered_cases": 0,
            "mean_context_bytes_used": None,
        }
    return {
        "case_count": count,
        "delivery_rate": sum(1 for row in scored_cases if row["delivered_relevant"]) / count,
        "hit_at_1": sum(1 for row in scored_cases if row["hit_at_1"]) / count,
        "hit_at_k": sum(1 for row in scored_cases if row["hit_at_k"]) / count,
        "mrr_at_k": sum(row["rr_at_k"] for row in scored_cases) / count,
        "complete_delivery_rate": (
            sum(1 for row in scored_cases if row["complete_delivery"]) / count
        ),
        "forbidden_hit_cases": sum(1 for row in scored_cases if row["forbidden_hits"]),
        "forbidden_delivered_cases": sum(
            1 for row in scored_cases if row["forbidden_delivered"]
        ),
        "mean_context_bytes_used": (
            sum(row["context_bytes_used"] for row in scored_cases) / count
        ),
    }


def _sign(delta: float, tolerance: float) -> int:
    if delta > tolerance:
        return 1
    if delta < -tolerance:
        return -1
    return 0


def _case_status(baseline: dict, candidate: dict) -> str:
    base_hits = set(baseline["forbidden_hits"])
    cand_hits = set(candidate["forbidden_hits"])
    base_deliv = set(baseline["forbidden_delivered"])
    cand_deliv = set(candidate["forbidden_delivered"])
    signals = [
        int(candidate["delivered_relevant"]) - int(baseline["delivered_relevant"]),
        int(candidate["complete_delivery"]) - int(baseline["complete_delivery"]),
        1 if candidate["rr_at_k"] > baseline["rr_at_k"]
        else (-1 if candidate["rr_at_k"] < baseline["rr_at_k"] else 0),
        1 if (base_hits - cand_hits) else 0,
        -1 if (cand_hits - base_hits) else 0,
        1 if (base_deliv - cand_deliv) else 0,
        -1 if (cand_deliv - base_deliv) else 0,
    ]
    positive = any(value > 0 for value in signals)
    negative = any(value < 0 for value in signals)
    if positive and negative:
        return "tradeoff"
    if positive:
        return "improved"
    if negative:
        return "regressed"
    return "unchanged"


def _conclusion(
    kind: str, *, splits: list[str], case_count: int, policy: dict,
) -> dict:
    descriptions = {
        "improved": (
            "Candidate improved one or more selected CPU retrieval/delivery metrics "
            "without a measured regression beyond the neutral tolerance."
        ),
        "no_change": (
            "Candidate showed no change beyond the neutral tolerance on the selected "
            "CPU retrieval/delivery metrics."
        ),
        "regressed": (
            "Candidate worsened one or more selected CPU retrieval/delivery metrics "
            "without an offsetting improvement beyond the neutral tolerance."
        ),
        "tradeoff": (
            "Candidate improved some selected CPU retrieval/delivery metrics while "
            "regressing others or introducing additional forbidden hits/deliveries."
        ),
        "insufficient_evidence": (
            "The comparison lacks comparable scored cases; no retrieval comparison "
            "can be formed."
        ),
    }
    return {
        "kind": kind,
        "text": descriptions[kind],
        "inference": "descriptive_only",
        "scope": "cpu_retrieval_only",
        "splits": list(splits),
        "case_count": case_count,
        "policy": policy,
        "limitation": (
            "CPU retrieval and byte-budgeted delivery comparison on the pinned corpus "
            "and query set only; establishes no optimization task gain, statistical "
            "significance or service-level PASS."
        ),
    }


def compare_arms(
    suite: Mapping,
    baseline_observations: Mapping[str, Mapping],
    candidate_observations: Mapping[str, Mapping],
    *,
    policy: Mapping | None = None,
    delivery_differences: Mapping[str, Mapping] | None = None,
    metadata: Mapping | None = None,
) -> dict:
    """Compare baseline and candidate Indexer arms over one validated query suite."""
    if not isinstance(suite, Mapping) or "cases" not in suite or "splits" not in suite:
        raise ValueError("Supply a validated query suite from validate_query_suite")
    comparison_policy = validate_comparison_policy(policy)
    cases = suite["cases"]
    expected_ids = {case["id"] for case in cases}
    for arm_name, obs_map in (
        ("baseline", baseline_observations),
        ("candidate", candidate_observations),
    ):
        if not isinstance(obs_map, Mapping):
            raise ValueError(f"{arm_name}_observations must be a mapping keyed by case id")
        missing = sorted(expected_ids - set(obs_map))
        extra = sorted(set(obs_map) - expected_ids)
        if missing:
            raise ValueError(f"{arm_name} is missing case observation(s): {', '.join(missing)}")
        if extra:
            raise ValueError(f"{arm_name} has unexpected case observation(s): {', '.join(extra)}")

    baseline_scored: list[dict] = []
    candidate_scored: list[dict] = []
    per_case: list[dict] = []
    improved_ids: list[str] = []
    regressed_ids: list[str] = []
    tradeoff_ids: list[str] = []
    unchanged_ids: list[str] = []
    forbidden_hits_added = 0
    forbidden_hits_removed = 0
    forbidden_delivered_added = 0
    forbidden_delivered_removed = 0

    for case in cases:
        cid = case["id"]
        base_row = score_case(case, baseline_observations[cid], arm="baseline")
        cand_row = score_case(case, candidate_observations[cid], arm="candidate")
        baseline_scored.append(base_row)
        candidate_scored.append(cand_row)
        status = _case_status(base_row, cand_row)
        if status == "improved":
            improved_ids.append(cid)
        elif status == "regressed":
            regressed_ids.append(cid)
        elif status == "tradeoff":
            tradeoff_ids.append(cid)
        else:
            unchanged_ids.append(cid)

        base_hits = set(base_row["forbidden_hits"])
        cand_hits = set(cand_row["forbidden_hits"])
        base_deliv = set(base_row["forbidden_delivered"])
        cand_deliv = set(cand_row["forbidden_delivered"])
        added_hits = sorted(cand_hits - base_hits)
        removed_hits = sorted(base_hits - cand_hits)
        added_deliv = sorted(cand_deliv - base_deliv)
        removed_deliv = sorted(base_deliv - cand_deliv)
        forbidden_hits_added += len(added_hits)
        forbidden_hits_removed += len(removed_hits)
        forbidden_delivered_added += len(added_deliv)
        forbidden_delivered_removed += len(removed_deliv)

        entry = {
            "id": cid,
            "split": case["split"],
            "question": case["question"],
            "limit": case["limit"],
            "context_bytes": case["context_bytes"],
            "status": status,
            "baseline": base_row,
            "candidate": cand_row,
            "delta": {
                "delivered_relevant": (
                    int(cand_row["delivered_relevant"]) - int(base_row["delivered_relevant"])
                ),
                "complete_delivery": (
                    int(cand_row["complete_delivery"]) - int(base_row["complete_delivery"])
                ),
                "rr_at_k": cand_row["rr_at_k"] - base_row["rr_at_k"],
                "forbidden_hits": len(cand_row["forbidden_hits"]) - len(base_row["forbidden_hits"]),
                "forbidden_delivered": (
                    len(cand_row["forbidden_delivered"]) - len(base_row["forbidden_delivered"])
                ),
                "forbidden_hits_added": added_hits,
                "forbidden_hits_removed": removed_hits,
                "forbidden_delivered_added": added_deliv,
                "forbidden_delivered_removed": removed_deliv,
                "context_bytes_used": (
                    cand_row["context_bytes_used"] - base_row["context_bytes_used"]
                ),
            },
        }
        if delivery_differences is not None and cid in delivery_differences:
            entry["delivery_difference"] = delivery_differences[cid]
        per_case.append(entry)

    baseline_summary = summarize_arm(baseline_scored)
    candidate_summary = summarize_arm(candidate_scored)
    if baseline_summary["case_count"] == 0:
        delta = {metric: None for metric in INDEXER_METRICS}
        delta["forbidden_hit_cases"] = 0
        delta["forbidden_delivered_cases"] = 0
        delta["forbidden_hits_added"] = 0
        delta["forbidden_hits_removed"] = 0
        delta["forbidden_delivered_added"] = 0
        delta["forbidden_delivered_removed"] = 0
        kind = "insufficient_evidence"
    else:
        delta = {
            metric: candidate_summary[metric] - baseline_summary[metric]
            for metric in INDEXER_METRICS
        }
        delta["forbidden_hit_cases"] = (
            candidate_summary["forbidden_hit_cases"] - baseline_summary["forbidden_hit_cases"]
        )
        delta["forbidden_delivered_cases"] = (
            candidate_summary["forbidden_delivered_cases"]
            - baseline_summary["forbidden_delivered_cases"]
        )
        delta["forbidden_hits_added"] = forbidden_hits_added
        delta["forbidden_hits_removed"] = forbidden_hits_removed
        delta["forbidden_delivered_added"] = forbidden_delivered_added
        delta["forbidden_delivered_removed"] = forbidden_delivered_removed
        tol = comparison_policy["tolerance"]
        signs = {_sign(delta[metric], tol) for metric in comparison_policy["metrics"]}
        for forbidden_key in ("forbidden_hit_cases", "forbidden_delivered_cases"):
            if delta[forbidden_key] > 0:
                signs.add(-1)
            elif delta[forbidden_key] < 0:
                signs.add(1)
        if forbidden_hits_added > 0 or forbidden_delivered_added > 0:
            signs.add(-1)
        if forbidden_hits_removed > 0 or forbidden_delivered_removed > 0:
            signs.add(1)
        if 1 in signs and -1 in signs:
            kind = "tradeoff"
        elif 1 in signs:
            kind = "improved"
        elif -1 in signs:
            kind = "regressed"
        else:
            kind = "no_change"

    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": "indexer_comparison",
        "splits": list(suite["splits"]),
        "policy": comparison_policy,
        "summary": {
            "baseline": baseline_summary,
            "candidate": candidate_summary,
        },
        "delta": delta,
        "case_changes": {
            "improved": improved_ids,
            "regressed": regressed_ids,
            "tradeoff": tradeoff_ids,
            "unchanged": unchanged_ids,
        },
        "conclusion": _conclusion(
            kind, splits=suite["splits"], case_count=baseline_summary["case_count"],
            policy=comparison_policy,
        ),
        "cases": per_case,
    }
    if metadata:
        result["metadata"] = dict(metadata)
    return result
