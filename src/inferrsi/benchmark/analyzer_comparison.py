"""Pure CPU Analyzer paired stage-hotspot comparison rules.

No Harness, Knowledge or Apps imports and no I/O. Apps runs offline replay via
``harness.analyzer.profile_diagnostics.compare_manifest`` on a frozen paired-
Profile fixture suite and supplies normalized per-case observations; this module
validates the suite, scores both arms on the single primary metric
``top_k_hit_rate`` plus hard safety invariants, and emits a descriptive
comparison envelope.

This module reports descriptive offline CPU ranking behavior only. It never
establishes a formal optimization ``PASS``, service-level gain, or a P0-complete
Analyzer rule slot.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

SCHEMA_VERSION = 1
DEFAULT_TOP_K = 1
DEVELOPMENT_SPLIT = "development"
HELDOUT_SPLIT = "heldout"
CANONICAL_SPLITS = (DEVELOPMENT_SPLIT, HELDOUT_SPLIT)
EXPECTED_STATUSES = ("available", "unavailable")
LABEL_SOURCES = ("synthetic_injected_cause", "independent_controlled_ab")
RETEST_ACTION_REPLAY = "replay_with_matching_retained_profiles"
CONCLUSIONS = (
    "improved",
    "no_change",
    "regressed",
    "tradeoff",
    "insufficient_evidence",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _is_safe_relpath(value: object) -> bool:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        return False
    if value.startswith("/"):
        return False
    parts = value.split("/")
    return not any(part in ("", ".", "..") for part in parts)


def _finite_nonneg(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_analyzer_suite(
    suite: Mapping, *, allowed_splits: Iterable[str] | None = None
) -> dict:
    """Validate a frozen schema v1 paired-Profile Analyzer comparison suite."""
    if not isinstance(suite, Mapping):
        raise ValueError("Analyzer suite must be a JSON object")
    version = suite.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported analyzer suite schema_version {version!r}")
    label_scope = suite.get("label_scope")
    if not _nonempty_str(label_scope):
        raise ValueError("Analyzer suite requires a nonempty label_scope")
    top_k = suite.get("top_k", DEFAULT_TOP_K)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Analyzer suite top_k must be a positive integer")
    raw_cases = suite.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Analyzer suite requires a nonempty cases list")

    allowed = None
    if allowed_splits is not None:
        raw_allowed = list(allowed_splits)
        if not raw_allowed or any(
            not isinstance(split_name, str) or split_name not in CANONICAL_SPLITS
            for split_name in raw_allowed
        ):
            raise ValueError(f"Unsupported allowed_splits {raw_allowed!r}")
        allowed = set(raw_allowed)

    seen_ids: set[str] = set()
    splits_seen: list[str] = []
    cases: list[dict] = []
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, Mapping):
            raise ValueError(f"Analyzer suite case {index} must be a mapping")
        cid = raw.get("id")
        if not _nonempty_str(cid):
            raise ValueError(f"Analyzer suite case {index} requires a nonempty id")
        if cid in seen_ids:
            raise ValueError(f"Duplicate analyzer suite case id {cid!r}")
        seen_ids.add(cid)

        split = raw.get("split")
        if split not in CANONICAL_SPLITS:
            raise ValueError(f"Case {cid!r} has unsupported split {split!r}")
        if split not in splits_seen:
            splits_seen.append(split)

        expected_status = raw.get("expected_status")
        if expected_status not in EXPECTED_STATUSES:
            raise ValueError(
                f"Case {cid!r} expected_status must be one of {EXPECTED_STATUSES}"
            )

        expected_hotspots = raw.get("expected_hotspots")
        if (
            not isinstance(expected_hotspots, list)
            or any(not _nonempty_str(s) for s in expected_hotspots)
            or len(set(expected_hotspots)) != len(expected_hotspots)
        ):
            raise ValueError(
                f"Case {cid!r} expected_hotspots must be a list of unique nonempty scope names"
            )
        if expected_status == "available" and not expected_hotspots:
            raise ValueError(
                f"Available case {cid!r} must declare at least one expected hotspot"
            )
        if expected_status == "unavailable" and expected_hotspots:
            raise ValueError(
                f"Unavailable case {cid!r} must declare empty expected_hotspots (no imputation)"
            )

        label_source = raw.get("label_source")
        if label_source not in LABEL_SOURCES:
            raise ValueError(f"Case {cid!r} has unsupported label_source {label_source!r}")
        label_author = raw.get("label_author")
        if not _nonempty_str(label_author):
            raise ValueError(f"Case {cid!r} requires a nonempty label_author")
        rationale = raw.get("rationale")
        if not _nonempty_str(rationale):
            raise ValueError(f"Case {cid!r} requires a nonempty rationale")

        directory = raw.get("directory")
        manifest = raw.get("manifest")
        if not _is_safe_relpath(directory) or not _is_safe_relpath(manifest):
            raise ValueError(f"Case {cid!r} directory and manifest must be safe relative paths")

        manifest_sha256 = raw.get("manifest_sha256")
        if not _is_sha256(manifest_sha256):
            raise ValueError(f"Case {cid!r} requires a 64-hex manifest_sha256")

        bindings_sha256 = raw.get("bindings_sha256")
        if bindings_sha256 is None:
            if expected_status != "unavailable":
                raise ValueError(
                    f"Available case {cid!r} requires a 64-hex bindings_sha256"
                )
        elif not _is_sha256(bindings_sha256):
            raise ValueError(f"Case {cid!r} bindings_sha256 must be a 64-hex SHA-256 or null")

        raw_sha256 = raw.get("raw_sha256")
        if (
            not isinstance(raw_sha256, Mapping)
            or not raw_sha256
            or any(
                not _nonempty_str(k) or not _is_sha256(v) for k, v in raw_sha256.items()
            )
        ):
            raise ValueError(
                f"Case {cid!r} raw_sha256 must map capture IDs to 64-hex SHA-256 digests"
            )

        cases.append({
            "id": cid,
            "split": split,
            "expected_status": expected_status,
            "expected_hotspots": list(expected_hotspots),
            "label_source": label_source,
            "label_author": label_author,
            "rationale": rationale,
            "directory": directory,
            "manifest": manifest,
            "manifest_sha256": manifest_sha256,
            "bindings_sha256": bindings_sha256,
            "raw_sha256": dict(sorted(raw_sha256.items())),
        })

    splits = sorted(splits_seen)
    if HELDOUT_SPLIT in splits and len(splits) > 1:
        raise ValueError(
            "Cannot mix heldout and non-heldout splits in one comparison run: "
            + ", ".join(splits)
        )
    if allowed is not None:
        disallowed = sorted(set(splits) - allowed)
        if disallowed:
            raise ValueError(
                f"Suite splits {disallowed!r} are outside allowed_splits {sorted(allowed)!r}"
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "label_scope": label_scope,
        "top_k": top_k,
        "splits": splits,
        "cases": cases,
    }


def score_case(
    case: Mapping,
    observation: Mapping,
    *,
    top_k: int,
    arm: str,
) -> dict:
    """Score one normalized replay observation against an independently labeled case."""
    if not isinstance(observation, Mapping):
        raise ValueError(f"{arm} observation for {case['id']!r} must be a mapping")
    status = observation.get("status")
    if status not in EXPECTED_STATUSES:
        raise ValueError(f"{arm} observation for {case['id']!r} has invalid status {status!r}")
    method = observation.get("method")
    if not _nonempty_str(method):
        raise ValueError(f"{arm} observation for {case['id']!r} requires a nonempty method")
    hotspots = observation.get("hotspots")
    if not isinstance(hotspots, list) or any(not _nonempty_str(s) for s in hotspots):
        raise ValueError(
            f"{arm} observation for {case['id']!r} hotspots must be a list of scope names"
        )
    retest_request = observation.get("retest_request")
    if retest_request is not None and not isinstance(retest_request, Mapping):
        raise ValueError(
            f"{arm} observation for {case['id']!r} retest_request must be a mapping or null"
        )
    filtered_scope_count = observation.get("filtered_scope_count", 0)
    if type(filtered_scope_count) is not int or filtered_scope_count < 0:
        raise ValueError(
            f"{arm} observation for {case['id']!r} filtered_scope_count must be a nonnegative int"
        )
    exact_replay = observation.get("exact_replay_consistent")
    if type(exact_replay) is not bool:
        raise ValueError(
            f"{arm} observation for {case['id']!r} exact_replay_consistent must be a boolean"
        )
    evidence_refs = observation.get("evidence_references")
    if not isinstance(evidence_refs, list) or any(
        not isinstance(item, Mapping) for item in evidence_refs
    ):
        raise ValueError(
            f"{arm} observation for {case['id']!r} evidence_references must be a list of mappings"
        )

    expected_status = case["expected_status"]
    expected_set = set(case["expected_hotspots"])
    top_scopes = list(hotspots[:top_k])

    if expected_status == "available":
        status_ok = status == "available"
        hit_at_k: bool | None = status_ok and any(scope in expected_set for scope in top_scopes)
        empty_available = status_ok and len(hotspots) == 0
        unexpected_unavailable = not status_ok
        unavailable_preserved: bool | None = None
    else:
        unavailable_preserved = (
            status == "unavailable"
            and len(hotspots) == 0
            and isinstance(retest_request, Mapping)
            and retest_request.get("action") == RETEST_ACTION_REPLAY
        )
        hit_at_k = None
        empty_available = False
        unexpected_unavailable = False

    return {
        "id": case["id"],
        "expected_status": expected_status,
        "status": status,
        "method": method,
        "hotspots": list(hotspots),
        "top_k_scopes": top_scopes,
        "hit_at_k": hit_at_k,
        "empty_available": empty_available,
        "unexpected_unavailable": unexpected_unavailable,
        "unavailable_preserved": unavailable_preserved,
        "filtered_scope_count": filtered_scope_count,
        "retest_action": (
            retest_request.get("action") if isinstance(retest_request, Mapping) else None
        ),
        "exact_replay_consistent": exact_replay,
        "evidence_reference_count": len(evidence_refs),
    }


def summarize_arm(scored_cases: list[dict], *, top_k: int) -> dict:
    """Aggregate the single primary metric and hard safety invariants for one arm."""
    available = [row for row in scored_cases if row["expected_status"] == "available"]
    unavailable = [row for row in scored_cases if row["expected_status"] == "unavailable"]

    top_k_hits = sum(1 for row in available if row["hit_at_k"] is True)
    top_k_hit_rate = (top_k_hits / len(available)) if available else None

    empty_available_ids = [row["id"] for row in available if row["empty_available"]]
    unexpected_unavail_ids = [row["id"] for row in available if row["unexpected_unavailable"]]

    unavail_preserved = sum(1 for row in unavailable if row["unavailable_preserved"] is True)
    unavail_violation_ids = [
        row["id"] for row in unavailable if row["unavailable_preserved"] is not True
    ]
    unavail_rate = (unavail_preserved / len(unavailable)) if unavailable else 1.0

    replay_mismatch_ids = [
        row["id"] for row in scored_cases if row["exact_replay_consistent"] is not True
    ]
    exact_replay_ok = len(replay_mismatch_ids) == 0

    safety_gates_passed = (
        unavail_rate == 1.0
        and exact_replay_ok
        and len(unexpected_unavail_ids) == 0
    )

    return {
        "case_count": len(scored_cases),
        "available_cases": len(available),
        "unavailable_cases": len(unavailable),
        "top_k": top_k,
        "top_k_hits": top_k_hits,
        "top_k_hit_rate": top_k_hit_rate,
        "empty_available_count": len(empty_available_ids),
        "empty_available_cases": empty_available_ids,
        "unexpected_unavailable_count": len(unexpected_unavail_ids),
        "unexpected_unavailable_cases": unexpected_unavail_ids,
        "unavailable_preserved_count": unavail_preserved,
        "unavailable_preservation_rate": unavail_rate,
        "unavailable_violation_cases": unavail_violation_ids,
        "exact_replay_consistent": exact_replay_ok,
        "replay_mismatch_cases": replay_mismatch_ids,
        "safety_gates_passed": safety_gates_passed,
    }


def _case_change(base_row: dict, cand_row: dict) -> str:
    if base_row["exact_replay_consistent"] and not cand_row["exact_replay_consistent"]:
        return "regressed"
    if not base_row["exact_replay_consistent"] and cand_row["exact_replay_consistent"]:
        return "improved"

    if base_row["expected_status"] == "unavailable":
        if base_row["unavailable_preserved"] == cand_row["unavailable_preserved"]:
            return "unchanged"
        return "improved" if cand_row["unavailable_preserved"] else "regressed"

    if not base_row["unexpected_unavailable"] and cand_row["unexpected_unavailable"]:
        return "regressed"
    if base_row["unexpected_unavailable"] and not cand_row["unexpected_unavailable"]:
        return "improved"
    if base_row["hit_at_k"] == cand_row["hit_at_k"]:
        return "unchanged"
    return "improved" if cand_row["hit_at_k"] else "regressed"


def compare_arms(
    suite: Mapping,
    baseline_observations: Mapping[str, Mapping],
    candidate_observations: Mapping[str, Mapping],
    *,
    tolerance: float = 0.0,
    allowed_splits: Iterable[str] | None = None,
    metadata: Mapping | None = None,
) -> dict:
    """Compare baseline and candidate Analyzer policies on a frozen paired-Profile suite."""
    if not _finite_nonneg(tolerance):
        raise ValueError("Comparison tolerance must be finite and nonnegative")
    tol = float(tolerance) if tolerance else 0.0

    validated = validate_analyzer_suite(suite, allowed_splits=allowed_splits)
    cases = validated["cases"]
    top_k = validated["top_k"]
    expected_ids = {case["id"] for case in cases}

    for arm_name, obs_map in (
        ("baseline", baseline_observations),
        ("candidate", candidate_observations),
    ):
        if not isinstance(obs_map, Mapping) or set(obs_map) != expected_ids:
            raise ValueError(
                f"{arm_name} observations must match suite case IDs exactly"
            )

    baseline_scored: list[dict] = []
    candidate_scored: list[dict] = []
    improved_ids: list[str] = []
    regressed_ids: list[str] = []
    unchanged_ids: list[str] = []
    per_case: list[dict] = []

    for case in cases:
        cid = case["id"]
        base_row = score_case(case, baseline_observations[cid], top_k=top_k, arm="baseline")
        cand_row = score_case(case, candidate_observations[cid], top_k=top_k, arm="candidate")
        baseline_scored.append(base_row)
        candidate_scored.append(cand_row)

        change = _case_change(base_row, cand_row)
        if change == "improved":
            improved_ids.append(cid)
        elif change == "regressed":
            regressed_ids.append(cid)
        else:
            unchanged_ids.append(cid)

        per_case.append({
            "id": cid,
            "split": case["split"],
            "expected_status": case["expected_status"],
            "expected_hotspots": list(case["expected_hotspots"]),
            "label_source": case["label_source"],
            "status": change,
            "baseline": base_row,
            "candidate": cand_row,
        })

    base_summary = summarize_arm(baseline_scored, top_k=top_k)
    cand_summary = summarize_arm(candidate_scored, top_k=top_k)

    delta_hit_rate = (
        cand_summary["top_k_hit_rate"] - base_summary["top_k_hit_rate"]
        if (
            cand_summary["top_k_hit_rate"] is not None
            and base_summary["top_k_hit_rate"] is not None
        )
        else None
    )
    delta = {
        "top_k_hit_rate": delta_hit_rate,
        "top_k_hits": cand_summary["top_k_hits"] - base_summary["top_k_hits"],
        "empty_available_count": (
            cand_summary["empty_available_count"] - base_summary["empty_available_count"]
        ),
        "unexpected_unavailable_count": (
            cand_summary["unexpected_unavailable_count"]
            - base_summary["unexpected_unavailable_count"]
        ),
        "unavailable_preservation_rate": (
            cand_summary["unavailable_preservation_rate"]
            - base_summary["unavailable_preservation_rate"]
        ),
    }

    if not cand_summary["safety_gates_passed"]:
        kind = "regressed"
        reason = "candidate_failed_hard_safety_gate"
    elif not base_summary["safety_gates_passed"] or delta_hit_rate is None:
        kind = "insufficient_evidence"
        reason = (
            "baseline_failed_hard_safety_gate"
            if not base_summary["safety_gates_passed"]
            else "no_available_cases_for_top_k_hit_rate"
        )
    elif delta_hit_rate > tol:
        kind = "tradeoff" if regressed_ids else "improved"
        reason = (
            "top_k_hit_rate_improved_with_case_regression"
            if regressed_ids
            else "top_k_hit_rate_improved_with_safety_gates_intact"
        )
    elif delta_hit_rate < -tol:
        kind = "regressed"
        reason = "top_k_hit_rate_regressed"
    elif improved_ids and regressed_ids:
        kind = "tradeoff"
        reason = "net_neutral_top_k_hit_rate_with_mixed_case_changes"
    else:
        kind = "no_change"
        reason = "within_tolerance_and_safety_gates_intact"

    result = {
        "schema_version": SCHEMA_VERSION,
        "kind": "analyzer_comparison",
        "primary_metric": "top_k_hit_rate",
        "top_k": top_k,
        "tolerance": tol,
        "splits": list(validated["splits"]),
        "summary": {
            "baseline": base_summary,
            "candidate": cand_summary,
        },
        "delta": delta,
        "case_changes": {
            "improved": improved_ids,
            "regressed": regressed_ids,
            "unchanged": unchanged_ids,
        },
        "conclusion": {
            "status": kind,
            "reason": reason,
            "is_formal_pass": False,
            "claim_scope": "offline_cpu_paired_profile_comparison_only",
            "note": (
                "Descriptive offline CPU hotspot-ranking comparison only; "
                "does not establish optimization task gains, service PASS, "
                "or a P0-complete Analyzer rule slot."
            ),
        },
        "cases": per_case,
    }
    if metadata:
        result["metadata"] = dict(metadata)
    return result


__all__ = [
    "CANONICAL_SPLITS",
    "CONCLUSIONS",
    "DEFAULT_TOP_K",
    "DEVELOPMENT_SPLIT",
    "EXPECTED_STATUSES",
    "HELDOUT_SPLIT",
    "LABEL_SOURCES",
    "RETEST_ACTION_REPLAY",
    "SCHEMA_VERSION",
    "compare_arms",
    "score_case",
    "summarize_arm",
    "validate_analyzer_suite",
]
