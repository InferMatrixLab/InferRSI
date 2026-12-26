"""Pure Benchmark rules for P1 Indexer evolution proposals, selection and control.

No Knowledge, Harness or Apps imports and no I/O. Harness owns the bounded
loop, evidence capture verification, delivery-boundary serialization, agent
session dispatch/recovery and single-use held-out claim; Apps assembles all
three cores.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from decimal import Decimal

from .indexer_comparison import (
    DEFAULT_COMPARISON_POLICY,
    HELDOUT_SPLIT,
    validate_comparison_policy,
)

SCHEMA_VERSION = 1
WEIGHT_FIELDS = ("title", "summary", "tags", "findings", "applicability", "body")
_MISMATCH_FIELDS = ("repo_mismatch_weight", "scenario_mismatch_weight", "backend_mismatch_weight")
_SCOPE_FIELDS = ("architecture_mismatch_weight", "neutral_normalization_weight")
_V2_FIELDS = frozenset(WEIGHT_FIELDS + _MISMATCH_FIELDS)
_VERSION_FIELDS = {
    1: (frozenset(WEIGHT_FIELDS),),
    2: (_V2_FIELDS, _V2_FIELDS.union(_SCOPE_FIELDS)),
}
DEFAULT_REGISTERED_IDS = ("default", "applicability")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PROPOSAL_KEYS = frozenset({
    "parent_rule_id",
    "parent_config_sha256",
    "candidate_id",
    "weight_overrides",
    "hypothesis",
    "cited_evidence",
    "applicability",
})


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _nonempty_str(value: object, *, limit: int = 4096) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def canonical_weight_key(weights: Mapping[str, float]) -> tuple[tuple[str, float], ...]:
    """Include every coordinate so a structural edit is not treated as a duplicate."""
    if not any(weights.keys() in variants for variants in _VERSION_FIELDS.values()):
        raise ValueError("Expected a complete ranking weight vector")
    return tuple((field, float(weights[field]) + 0.0) for field in sorted(weights))


DEFAULT_CORPUS_KINDS = ("case", "record", "skill")


def _effective_scope(
    raw_scope: Mapping | None,
    *,
    scenario_aliases: Mapping[str, str] | None = None,
) -> tuple[tuple[str, object], ...]:
    normalized: dict[str, object] = {}
    for key, val in (raw_scope or {}).items():
        if val is None:
            continue
        if key == "kinds":
            if isinstance(val, (list, tuple)):
                normalized["kinds"] = tuple(sorted(str(item) for item in val))
            else:
                normalized["kinds"] = (str(val),)
        elif key == "scenario" and scenario_aliases and isinstance(val, str):
            normalized["scenario"] = scenario_aliases.get(val, val)
        elif isinstance(val, (list, tuple)):
            normalized[key] = tuple(sorted(val))
        else:
            normalized[key] = val
    normalized.setdefault("kinds", DEFAULT_CORPUS_KINDS)
    return tuple(sorted(normalized.items()))


def _normalized_case_key(
    case: Mapping,
    *,
    scenario_aliases: Mapping[str, str] | None = None,
) -> tuple[str, tuple[tuple[str, object], ...]]:
    question = " ".join(str(case["question"]).casefold().split())
    scope = _effective_scope(case.get("scope"), scenario_aliases=scenario_aliases)
    return question, scope


def _normalized_case_fingerprint(
    case: Mapping,
    *,
    scenario_aliases: Mapping[str, str] | None = None,
) -> tuple:
    question, scope = _normalized_case_key(case, scenario_aliases=scenario_aliases)
    relevant = tuple(sorted(case.get("relevant_ids", ())))
    forbidden = tuple(sorted(case.get("forbidden_ids", ())))
    return (question, scope, relevant, forbidden)


def validate_disjoint_query_suites(
    dev_suite: Mapping,
    heldout_suite: Mapping,
    *,
    scenario_aliases: Mapping[str, str] | None = None,
) -> None:
    """Reject development/held-out case overlap before plan creation or search."""
    dev_ids = {case["id"] for case in dev_suite["cases"]}
    dev_fps = {
        _normalized_case_fingerprint(case, scenario_aliases=scenario_aliases): case["id"]
        for case in dev_suite["cases"]
    }
    dev_keys = {
        _normalized_case_key(case, scenario_aliases=scenario_aliases): case["id"]
        for case in dev_suite["cases"]
    }
    for case in heldout_suite["cases"]:
        cid = case["id"]
        if cid in dev_ids:
            raise ValueError(
                f"Held-out case {cid!r} overlaps development case ID {cid!r}"
            )
        fp = _normalized_case_fingerprint(case, scenario_aliases=scenario_aliases)
        if fp in dev_fps:
            raise ValueError(
                f"Held-out case {cid!r} duplicates development case {dev_fps[fp]!r} "
                "(identical normalized query, scope, and judging labels)"
            )
        key = _normalized_case_key(case, scenario_aliases=scenario_aliases)
        if key in dev_keys:
            raise ValueError(
                f"Held-out case {cid!r} overlaps development case {dev_keys[key]!r} "
                "(identical normalized query and scope)"
            )


def validate_evolution_config(config: Mapping) -> dict:
    """Validate frozen P1 evolution bounds without embedding numeric acceptance gates."""
    if not isinstance(config, Mapping):
        raise ValueError("Evolution configuration must be a JSON object")
    allowed = {
        "schema_version",
        "max_rounds",
        "total_budget_units",
        "call_reservation_units",
        "context_bytes",
        "development_split",
        "heldout_split",
        "require_zero_regressions",
        "comparison_policy",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown evolution configuration fields: {', '.join(sorted(unknown))}")

    version = config.get("schema_version", SCHEMA_VERSION)
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Evolution configuration requires schema_version == {SCHEMA_VERSION}")

    max_rounds = config.get("max_rounds")
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("max_rounds must be a positive integer")

    total_budget = config.get("total_budget_units")
    if not _finite_number(total_budget) or total_budget <= 0:
        raise ValueError("total_budget_units must be finite and positive")

    reservation = config.get("call_reservation_units")
    if not _finite_number(reservation) or reservation <= 0:
        raise ValueError(
            "call_reservation_units must be a finite positive upper bound per Evolver call"
        )
    if float(reservation) > float(total_budget):
        raise ValueError("call_reservation_units cannot exceed total_budget_units")

    context_bytes = config.get("context_bytes")
    if type(context_bytes) is not int or context_bytes < 1:
        raise ValueError("context_bytes must be a positive integer")

    dev_split = config.get("development_split", "development")
    heldout_split = config.get("heldout_split", HELDOUT_SPLIT)
    if not _nonempty_str(dev_split, limit=128) or not _nonempty_str(heldout_split, limit=128):
        raise ValueError("development_split and heldout_split must be nonempty strings")
    dev_split, heldout_split = dev_split.strip(), heldout_split.strip()
    if dev_split == HELDOUT_SPLIT:
        raise ValueError("development_split cannot be heldout")
    if dev_split == heldout_split:
        raise ValueError("development_split and heldout_split must be disjoint")

    require_zero = config.get("require_zero_regressions", True)
    if type(require_zero) is not bool:
        raise ValueError("require_zero_regressions must be a boolean")

    comparison_policy = validate_comparison_policy(config.get("comparison_policy"))
    return {
        "schema_version": SCHEMA_VERSION,
        "max_rounds": max_rounds,
        "total_budget_units": float(total_budget),
        "call_reservation_units": float(reservation),
        "context_bytes": context_bytes,
        "development_split": dev_split,
        "heldout_split": heldout_split,
        "require_zero_regressions": require_zero,
        "comparison_policy": comparison_policy,
    }


def validate_proposal_envelope(
    proposal: Mapping,
    *,
    parent_receipt: Mapping,
    delivery_receipt: Mapping,
    registered_ids: Iterable[str] = DEFAULT_REGISTERED_IDS,
) -> dict:
    """Validate one Evolver proposal strictly against its parent and delivered context.

    Every cited evidence reference must appear in ``delivery_receipt['delivered_evidence']``
    with ``state == 'verified'`` and matching ``sha256``. Evidence omitted at the delivery
    boundary (even if its source hash verifies on disk) is unconditionally refused.
    """
    if not isinstance(proposal, Mapping):
        raise ValueError("Proposal must be a JSON object")
    missing = sorted(_PROPOSAL_KEYS - set(proposal))
    extra = sorted(set(proposal) - _PROPOSAL_KEYS)
    if missing:
        raise ValueError(f"Proposal is missing required field(s): {', '.join(missing)}")
    if extra:
        raise ValueError(f"Proposal contains unsupported field(s): {', '.join(extra)}")

    expected_parent_id = parent_receipt.get("id")
    expected_parent_sha = parent_receipt.get("config_sha256")
    if proposal["parent_rule_id"] != expected_parent_id:
        raise ValueError(
            f"Proposal parent_rule_id {proposal['parent_rule_id']!r} does not match "
            f"expected {expected_parent_id!r}"
        )
    if proposal["parent_config_sha256"] != expected_parent_sha:
        raise ValueError("Proposal parent_config_sha256 does not match the frozen parent rule")

    candidate_id = proposal["candidate_id"]
    if not isinstance(candidate_id, str) or not _IDENTIFIER.fullmatch(candidate_id):
        raise ValueError("Proposal candidate_id must be a safe nonempty identifier")
    if candidate_id in set(registered_ids):
        raise ValueError(f"Proposal candidate_id cannot reuse registered name {candidate_id!r}")

    overrides = proposal["weight_overrides"]
    if not isinstance(overrides, Mapping) or not overrides:
        raise ValueError("Proposal weight_overrides must be a nonempty weight mapping")
    version = parent_receipt.get("version")
    if type(version) is not int or version not in _VERSION_FIELDS:
        raise ValueError("Unsupported parent ranking version")
    weights = parent_receipt.get("weights")
    if not isinstance(weights, Mapping) or weights.keys() not in _VERSION_FIELDS[version]:
        raise ValueError("Weight fields do not match parent ranking version")
    unknown_weights = sorted(set(overrides) - weights.keys())
    if unknown_weights:
        raise ValueError(
            f"Proposal edits unsupported weight field(s): {', '.join(unknown_weights)}"
        )
    normalized_overrides: dict[str, float] = {}
    for field, value in overrides.items():
        if not _finite_number(value) or value < 0:
            raise ValueError(f"Proposal weight for {field} must be a finite nonnegative number")
        if field in _MISMATCH_FIELDS + _SCOPE_FIELDS and value > 1:
            raise ValueError(f"Proposal weight for {field} must be within [0, 1]")
        normalized_overrides[field] = float(value) + 0.0

    hypothesis = proposal["hypothesis"]
    if not _nonempty_str(hypothesis, limit=4096):
        raise ValueError("Proposal hypothesis must be a nonempty bounded string")

    applicability = proposal["applicability"]
    if isinstance(applicability, str):
        if not _nonempty_str(applicability, limit=2048):
            raise ValueError("Proposal applicability must be nonempty and bounded")
    elif isinstance(applicability, Mapping):
        if not applicability:
            raise ValueError("Proposal applicability mapping must not be empty")
    else:
        raise ValueError("Proposal applicability must be a nonempty string or mapping")

    delivered_list = delivery_receipt.get("delivered_evidence")
    omitted_list = delivery_receipt.get("omitted_evidence", [])
    if not isinstance(delivered_list, list) or not isinstance(omitted_list, list):
        raise ValueError("Malformed delivery_receipt evidence lists")

    delivered_by_id: dict[str, Mapping] = {}
    for item in delivered_list:
        if (isinstance(item, Mapping) and isinstance(item.get("evidence_id"), str)
                and isinstance(item.get("sha256"), str)):
            delivered_by_id[item["evidence_id"]] = item
    omitted_ids = {
        item["evidence_id"]
        for item in omitted_list
        if isinstance(item, Mapping) and isinstance(item.get("evidence_id"), str)
    }

    cited = proposal["cited_evidence"]
    if not isinstance(cited, list) or not cited:
        raise ValueError("Proposal must cite at least one delivered verified evidence item")
    seen_cited: set[str] = set()
    normalized_cited: list[dict[str, str]] = []
    for entry in cited:
        if not isinstance(entry, Mapping) or set(entry) != {"evidence_id", "sha256"}:
            raise ValueError("Each cited_evidence item must have exact keys evidence_id and sha256")
        eid, sha = entry["evidence_id"], entry["sha256"]
        if (not _nonempty_str(eid, limit=256) or not isinstance(sha, str)
                or not _HEX64.fullmatch(sha)):
            raise ValueError("cited_evidence requires valid evidence_id and 64-hex sha256")
        if eid in seen_cited:
            raise ValueError(f"Duplicate cited_evidence id: {eid}")
        seen_cited.add(eid)
        if eid in omitted_ids:
            raise ValueError(
                f"Cited evidence {eid!r} was omitted at the delivery boundary and cannot be cited"
            )
        if eid not in delivered_by_id:
            raise ValueError(
                f"Cited evidence {eid!r} was not delivered in this Evolver call's context"
            )
        delivered = delivered_by_id[eid]
        if delivered.get("state") != "verified":
            raise ValueError(
                f"Cited evidence {eid!r} is not verified (state={delivered.get('state')!r})"
            )
        if delivered.get("sha256") != sha:
            raise ValueError(
                f"Cited evidence {eid!r} sha256 disagrees with the delivered context receipt"
            )
        normalized_cited.append({"evidence_id": eid, "sha256": sha})

    return {
        "parent_rule_id": expected_parent_id,
        "parent_config_sha256": expected_parent_sha,
        "candidate_id": candidate_id,
        "weight_overrides": normalized_overrides,
        "hypothesis": hypothesis.strip(),
        "cited_evidence": normalized_cited,
        "applicability": applicability.strip() if isinstance(applicability, str)
        else dict(applicability),
    }


def _has_regression(report: Mapping) -> bool:
    changes = report.get("case_changes", {})
    delta = report.get("delta", {})
    return bool(
        changes.get("regressed")
        or changes.get("tradeoff")
        or (delta.get("forbidden_hit_cases") or 0) > 0
        or (delta.get("forbidden_delivered_cases") or 0) > 0
        or (delta.get("forbidden_hits_added") or 0) > 0
        or (delta.get("forbidden_delivered_added") or 0) > 0
    )


def select_development_candidate(
    dev_report: Mapping,
    *,
    development_split: str = "development",
    require_zero_regressions: bool = True,
) -> dict:
    """Decide whether one P1a development comparison advances to mandatory rerun."""
    if not isinstance(dev_report, Mapping) or dev_report.get("kind") != "indexer_comparison":
        raise ValueError("Expected an indexer_comparison development report")
    splits = dev_report.get("splits", [])
    if HELDOUT_SPLIT in splits or splits != [development_split]:
        raise ValueError(
            f"Development selection requires split [{development_split!r}], got {splits!r}"
        )
    conclusion_kind = dev_report.get("conclusion", {}).get("kind")
    if conclusion_kind != "improved":
        return {
            "decision": "retain_h0",
            "reason": f"development_{conclusion_kind or 'unknown'}",
            "scope": "cpu_retrieval_only",
        }
    if require_zero_regressions and _has_regression(dev_report):
        return {
            "decision": "retain_h0",
            "reason": "development_case_regression",
            "scope": "cpu_retrieval_only",
        }
    return {
        "decision": "advance_to_rerun",
        "reason": "development_improved",
        "scope": "cpu_retrieval_only",
    }


def _corpora_digests(report: Mapping) -> dict[str, str] | None:
    metadata = report.get("metadata")
    if not isinstance(metadata, Mapping) or "corpora" not in metadata:
        return None
    corpora = metadata.get("corpora")
    if not isinstance(corpora, Mapping) or not corpora:
        return {}
    digests: dict[str, str] = {}
    for scope, info in corpora.items():
        if not isinstance(info, Mapping) or not isinstance(info.get("corpus_sha256"), str):
            return {}
        digests[str(scope)] = info["corpus_sha256"]
    return digests


def check_rerun_agreement(
    dev_report: Mapping,
    rerun_report: Mapping,
    *,
    development_split: str = "development",
    require_zero_regressions: bool = True,
    require_corpora_metadata: bool = False,
) -> dict:
    """Require the mandatory rerun to confirm the development improvement on the same corpus."""
    dev_corpora = _corpora_digests(dev_report)
    rerun_corpora = _corpora_digests(rerun_report)
    if require_corpora_metadata or dev_corpora is not None or rerun_corpora is not None:
        if not dev_corpora or not rerun_corpora or dev_corpora != rerun_corpora:
            return {
                "decision": "retain_h0",
                "reason": "rerun_corpus_mismatch",
                "scope": "cpu_retrieval_only",
            }
    rerun_selection = select_development_candidate(
        rerun_report,
        development_split=development_split,
        require_zero_regressions=require_zero_regressions,
    )
    if rerun_selection["decision"] != "advance_to_rerun":
        return {
            "decision": "retain_h0",
            "reason": f"rerun_{rerun_selection['reason']}",
            "scope": "cpu_retrieval_only",
        }
    dev_policy = dev_report.get("policy")
    rerun_policy = rerun_report.get("policy")
    if dev_policy != rerun_policy:
        return {
            "decision": "retain_h0",
            "reason": "rerun_policy_mismatch",
            "scope": "cpu_retrieval_only",
        }
    if (
        isinstance(dev_policy, Mapping)
        and isinstance(dev_policy.get("metrics"), list)
        and dev_policy["metrics"]
    ):
        metrics_to_check = list(dev_policy["metrics"])
    else:
        metrics_to_check = list(DEFAULT_COMPARISON_POLICY["metrics"])
    dev_cand = dev_report.get("summary", {}).get("candidate", {})
    rerun_cand = rerun_report.get("summary", {}).get("candidate", {})
    for metric in metrics_to_check:
        before, after = dev_cand.get(metric), rerun_cand.get(metric)
        if before is None or after is None or abs(float(after) - float(before)) > 1e-12:
            return {
                "decision": "retain_h0",
                "reason": f"rerun_metric_mismatch:{metric}",
                "scope": "cpu_retrieval_only",
            }
    for count_key in ("forbidden_hit_cases", "forbidden_delivered_cases"):
        if dev_cand.get(count_key) != rerun_cand.get(count_key):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_metric_mismatch:{count_key}",
                "scope": "cpu_retrieval_only",
            }
    dev_delta = dev_report.get("delta", {})
    rerun_delta = rerun_report.get("delta", {})
    for delta_key in (
        "forbidden_hits_added",
        "forbidden_hits_removed",
        "forbidden_delivered_added",
        "forbidden_delivered_removed",
    ):
        if (delta_key in dev_delta or delta_key in rerun_delta) and (
            dev_delta.get(delta_key) != rerun_delta.get(delta_key)
        ):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_metric_mismatch:{delta_key}",
                "scope": "cpu_retrieval_only",
            }
    return {
        "decision": "freeze_for_holdout",
        "reason": "rerun_confirmed",
        "scope": "cpu_retrieval_only",
    }


def evaluate_holdout_gate(
    holdout_report: Mapping,
    *,
    heldout_split: str = HELDOUT_SPLIT,
    require_zero_regressions: bool = True,
) -> dict:
    """Single-use held-out acceptance rule: accept frozen H1 or retain H0."""
    if (not isinstance(holdout_report, Mapping)
            or holdout_report.get("kind") != "indexer_comparison"):
        raise ValueError("Expected an indexer_comparison held-out report")
    splits = holdout_report.get("splits", [])
    if splits != [heldout_split]:
        raise ValueError(
            f"Held-out gate requires sole split [{heldout_split!r}], got {splits!r}"
        )
    conclusion = holdout_report.get("conclusion", {})
    kind = conclusion.get("kind")
    limitation = conclusion.get(
        "limitation",
        "Offline CPU retrieval held-out check only; establishes no optimization task gain "
        "or service-level PASS.",
    )
    if kind != "improved":
        return {
            "decision": "retain_h0",
            "reason": f"holdout_{kind or 'unknown'}",
            "scope": "cpu_retrieval_only",
            "inference": "descriptive_only",
            "limitation": limitation,
        }
    if require_zero_regressions and _has_regression(holdout_report):
        return {
            "decision": "retain_h0",
            "reason": "holdout_case_regression",
            "scope": "cpu_retrieval_only",
            "inference": "descriptive_only",
            "limitation": limitation,
        }
    return {
        "decision": "accept_h1",
        "reason": "holdout_improved",
        "scope": "cpu_retrieval_only",
        "inference": "descriptive_only",
        "limitation": limitation,
    }


def _decimal(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def propose_deterministic_weights(
    space_doc: Mapping,
    current_weights: Mapping[str, float],
    tried_weight_vectors: Iterable[tuple[tuple[str, float], ...]],
    *,
    delivery_receipt: Mapping,
    parent_receipt: Mapping,
    round_index: int,
) -> dict | None:
    """Deterministic coordinate-step search control over a frozen RankingSpace document."""
    delivered = [
        {"evidence_id": item["evidence_id"], "sha256": item["sha256"]}
        for item in delivery_receipt.get("delivered_evidence", [])
        if isinstance(item, Mapping) and item.get("state") == "verified"
    ]
    if not delivered:
        return None
    bounds = space_doc.get("bounds", {})
    if not isinstance(bounds, Mapping) or not bounds:
        return None

    tried = set(tried_weight_vectors)
    tried.add(canonical_weight_key(current_weights))

    # Breadth-first over coordinate step distance (k = 1, 2, ...) so nearby edits come first.
    max_steps = 0
    field_specs: list[tuple[str, Decimal, Decimal, Decimal, Decimal]] = []
    for name in sorted(bounds):
        low_f, high_f, step_f = bounds[name]
        low, high, step = _decimal(low_f), _decimal(high_f), _decimal(step_f)
        cur = _decimal(current_weights[name])
        span = int((high - low) // step) if step > 0 else 0
        max_steps = max(max_steps, span)
        field_specs.append((name, low, high, step, cur))

    for distance in range(1, max_steps + 1):
        for name, low, high, step, cur in field_specs:
            for sign in (1, -1):
                candidate_dec = cur + (sign * distance * step)
                if candidate_dec < low or candidate_dec > high:
                    continue
                if (candidate_dec - low) % step != 0:
                    continue
                cand_val = float(candidate_dec) + 0.0
                cand_weights = {**current_weights, name: cand_val}
                key = canonical_weight_key(cand_weights)
                if key in tried:
                    continue
                direction = "increase" if sign > 0 else "decrease"
                return {
                    "parent_rule_id": parent_receipt["id"],
                    "parent_config_sha256": parent_receipt["config_sha256"],
                    "candidate_id": f"det-r{round_index}-{name}-{cand_val:g}",
                    "weight_overrides": {name: cand_val},
                    "hypothesis": (
                        f"Deterministic coordinate control: {direction} {name} weight "
                        f"from {current_weights[name]:g} to {cand_val:g} within frozen bounds."
                    ),
                    "cited_evidence": delivered,
                    "applicability": (
                        "CPU retrieval coordinate-control candidate scoped to the frozen "
                        "development corpus and query split."
                    ),
                }
    return None
