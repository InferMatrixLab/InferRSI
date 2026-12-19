"""Pure Benchmark rules for P2 Analyzer evolution proposals, selection and control.

No Harness, Knowledge or Apps imports and no I/O. Harness owns the bounded
loop, evidence verification, delivery-boundary serialization, agent-session
dispatch/recovery, equal-budget H0 control recording, and the single-use
held-out lock; Apps assembles all cores.

Offline CPU paired-Profile evolution rules only. Never establishes optimization
task gains, service-level PASS, or a P0-complete Analyzer rule slot.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from decimal import Decimal

from .analyzer_comparison import (
    CANONICAL_SPLITS,
    DEVELOPMENT_SPLIT,
    HELDOUT_SPLIT,
    validate_analyzer_suite,
)

SCHEMA_VERSION = 1
WEIGHT_FIELDS = (
    "paired_candidate_share",
    "paired_confirmed_regression",
    "paired_uncertain_share",
    "min_share",
)
_UNIT_INTERVAL_FIELDS = frozenset({"min_share"})
DEFAULT_REGISTERED_IDS = ("default",)
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_VALID_CONCLUSIONS = frozenset({
    "improved",
    "no_change",
    "regressed",
    "tradeoff",
    "insufficient_evidence",
})
_REQUIRED_SUMMARY_KEYS = (
    "top_k_hit_rate",
    "top_k_hits",
    "empty_available_count",
    "unexpected_unavailable_count",
    "unavailable_preserved_count",
    "unavailable_preservation_rate",
    "exact_replay_consistent",
    "safety_gates_passed",
)
_REQUIRED_DELTA_KEYS = (
    "top_k_hit_rate",
    "top_k_hits",
    "empty_available_count",
    "unexpected_unavailable_count",
    "unavailable_preservation_rate",
)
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
    """Stable hashable representation of a four-parameter AnalysisPolicy weight vector."""
    return tuple((field, float(weights[field]) + 0.0) for field in sorted(WEIGHT_FIELDS))


def validate_disjoint_analyzer_suites(
    dev_suite: Mapping,
    heldout_suite: Mapping,
    *,
    development_split: str = DEVELOPMENT_SPLIT,
    heldout_split: str = HELDOUT_SPLIT,
) -> None:
    """Reject development/held-out overlap before plan creation or search.

    Enforces disjoint case IDs, (directory, manifest) pairs, manifest SHA-256
    digests, and retained capture raw SHA-256 digests across splits.
    """
    dev = validate_analyzer_suite(dev_suite, allowed_splits=(development_split,))
    hold = validate_analyzer_suite(heldout_suite, allowed_splits=(heldout_split,))

    dev_ids = {case["id"] for case in dev["cases"]}
    dev_paths = {(case["directory"], case["manifest"]): case["id"] for case in dev["cases"]}
    dev_manifests = {case["manifest_sha256"]: case["id"] for case in dev["cases"]}
    dev_raw_digests: dict[str, str] = {}
    for case in dev["cases"]:
        for digest in case["raw_sha256"].values():
            dev_raw_digests.setdefault(digest, case["id"])

    for case in hold["cases"]:
        cid = case["id"]
        if cid in dev_ids:
            raise ValueError(f"Held-out case {cid!r} overlaps development case ID {cid!r}")
        path_key = (case["directory"], case["manifest"])
        if path_key in dev_paths:
            raise ValueError(
                f"Held-out case {cid!r} shares manifest path with development case "
                f"{dev_paths[path_key]!r}"
            )
        msha = case["manifest_sha256"]
        if msha in dev_manifests:
            raise ValueError(
                f"Held-out case {cid!r} shares manifest_sha256 with development case "
                f"{dev_manifests[msha]!r}"
            )
        for cap_id, digest in case["raw_sha256"].items():
            if digest in dev_raw_digests:
                raise ValueError(
                    f"Held-out case {cid!r} capture {cap_id!r} shares raw_sha256 with "
                    f"development case {dev_raw_digests[digest]!r}"
                )


def validate_evolution_config(config: Mapping) -> dict:
    """Validate frozen P2 Analyzer evolution bounds without embedding numeric gates."""
    if not isinstance(config, Mapping):
        raise ValueError("Analyzer evolution configuration must be a JSON object")
    allowed = {
        "schema_version",
        "max_rounds",
        "total_budget_units",
        "call_reservation_units",
        "context_bytes",
        "development_split",
        "heldout_split",
        "require_zero_regressions",
        "tolerance",
        "h0_control_repeats",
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

    dev_split = config.get("development_split", DEVELOPMENT_SPLIT)
    heldout_split = config.get("heldout_split", HELDOUT_SPLIT)
    if not isinstance(dev_split, str) or dev_split not in CANONICAL_SPLITS:
        raise ValueError(f"Unsupported development_split {dev_split!r}")
    if not isinstance(heldout_split, str) or heldout_split not in CANONICAL_SPLITS:
        raise ValueError(f"Unsupported heldout_split {heldout_split!r}")
    if dev_split == HELDOUT_SPLIT:
        raise ValueError("development_split cannot be heldout")
    if dev_split == heldout_split:
        raise ValueError("development_split and heldout_split must be disjoint")

    require_zero = config.get("require_zero_regressions", True)
    if type(require_zero) is not bool:
        raise ValueError("require_zero_regressions must be a boolean")

    tolerance = config.get("tolerance", 0.0)
    if not _finite_number(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")

    h0_repeats = config.get("h0_control_repeats", 1)
    if type(h0_repeats) is not int or h0_repeats < 1:
        raise ValueError(
            "h0_control_repeats must be a positive integer (equal-budget H0 control is required)"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "max_rounds": max_rounds,
        "total_budget_units": float(total_budget),
        "call_reservation_units": float(reservation),
        "context_bytes": context_bytes,
        "development_split": dev_split,
        "heldout_split": heldout_split,
        "require_zero_regressions": require_zero,
        "tolerance": float(tolerance) if tolerance else 0.0,
        "h0_control_repeats": h0_repeats,
    }


def validate_proposal_envelope(
    proposal: Mapping,
    *,
    parent_receipt: Mapping,
    delivery_receipt: Mapping,
    registered_ids: Iterable[str] = DEFAULT_REGISTERED_IDS,
) -> dict:
    """Validate one Analyzer Evolver proposal strictly against parent and delivered context.

    Every cited evidence reference must appear in ``delivery_receipt['delivered_evidence']``
    with ``state == 'verified'`` and matching ``sha256``. Evidence omitted at the delivery
    boundary is unconditionally refused.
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
    unknown_weights = sorted(set(overrides) - set(WEIGHT_FIELDS))
    if unknown_weights:
        raise ValueError(
            f"Proposal edits unsupported weight field(s): {', '.join(unknown_weights)}"
        )
    normalized_overrides: dict[str, float] = {}
    for field, value in overrides.items():
        if not _finite_number(value) or value < 0:
            raise ValueError(f"Proposal weight for {field} must be a finite nonnegative number")
        canonical = float(value) + 0.0
        if field in _UNIT_INTERVAL_FIELDS and canonical > 1.0:
            raise ValueError(f"Proposal weight for {field} must lie in [0.0, 1.0]")
        normalized_overrides[field] = canonical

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
        if (
            isinstance(item, Mapping)
            and isinstance(item.get("evidence_id"), str)
            and isinstance(item.get("sha256"), str)
        ):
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
        if (
            not _nonempty_str(eid, limit=256)
            or not isinstance(sha, str)
            or not _HEX64.fullmatch(sha)
        ):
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
        "applicability": (
            applicability.strip() if isinstance(applicability, str) else dict(applicability)
        ),
    }


def _validate_analyzer_comparison_report(
    report: object,
    *,
    label: str,
) -> tuple[str, Mapping, Mapping, Mapping, Mapping]:
    """Strictly validate an analyzer_comparison envelope (rejecting P1-S2 mirrors)."""
    if not isinstance(report, Mapping) or report.get("kind") != "analyzer_comparison":
        raise ValueError(f"Expected an analyzer_comparison {label} report")

    conclusion = report.get("conclusion")
    if not isinstance(conclusion, Mapping):
        raise ValueError(f"{label} report requires a conclusion mapping")
    status = conclusion.get("status")
    if not isinstance(status, str) or status not in _VALID_CONCLUSIONS:
        raise ValueError(
            f"{label} report requires a valid analyzer conclusion.status "
            f"(got {status!r}; indexer conclusion.kind envelopes are rejected)"
        )

    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError(f"{label} report requires a summary mapping")
    baseline = summary.get("baseline")
    candidate = summary.get("candidate")
    for arm_name, arm in (("baseline", baseline), ("candidate", candidate)):
        if not isinstance(arm, Mapping):
            raise ValueError(f"{label} report requires summary.{arm_name} mapping")
        missing_keys = [key for key in _REQUIRED_SUMMARY_KEYS if key not in arm]
        if missing_keys:
            raise ValueError(
                f"{label} report summary.{arm_name} is missing required analyzer keys: "
                f"{', '.join(missing_keys)}"
            )

    delta = report.get("delta")
    if not isinstance(delta, Mapping):
        raise ValueError(f"{label} report requires a delta mapping")
    missing_delta = [key for key in _REQUIRED_DELTA_KEYS if key not in delta]
    if missing_delta:
        raise ValueError(
            f"{label} report delta is missing required analyzer keys: {', '.join(missing_delta)}"
        )

    case_changes = report.get("case_changes")
    if not isinstance(case_changes, Mapping) or not isinstance(
        case_changes.get("regressed"), (list, tuple)
    ):
        raise ValueError(f"{label} report requires case_changes.regressed list")

    return status, conclusion, candidate, delta, case_changes


def _safety_gates_intact(summary_arm: Mapping) -> bool:
    return (
        summary_arm.get("safety_gates_passed") is True
        and summary_arm.get("unavailable_preservation_rate") == 1.0
        and summary_arm.get("exact_replay_consistent") is True
        and summary_arm.get("unexpected_unavailable_count") == 0
    )


def _has_regression(report: Mapping) -> bool:
    changes = report.get("case_changes", {})
    return bool(changes.get("regressed"))


def _net_hit_rate_improved(report: Mapping, delta: Mapping) -> bool:
    delta_rate = delta.get("top_k_hit_rate")
    tol = report.get("tolerance", 0.0)
    if not _finite_number(delta_rate) or not _finite_number(tol) or float(tol) < 0:
        return False
    return float(delta_rate) > float(tol)


def select_development_candidate(
    dev_report: Mapping,
    *,
    development_split: str = DEVELOPMENT_SPLIT,
    require_zero_regressions: bool = True,
) -> dict:
    """Decide whether one P2 development comparison advances to mandatory rerun."""
    status, _conclusion, cand_summary, delta, _changes = _validate_analyzer_comparison_report(
        dev_report, label="development",
    )
    splits = dev_report.get("splits", [])
    if HELDOUT_SPLIT in splits or splits != [development_split]:
        raise ValueError(
            f"Development selection requires split [{development_split!r}], got {splits!r}"
        )
    if not _safety_gates_intact(cand_summary):
        return {
            "decision": "retain_h0",
            "reason": "development_safety_gate_failed",
            "scope": "offline_cpu_paired_profile_only",
        }
    if status == "improved":
        if require_zero_regressions and _has_regression(dev_report):
            return {
                "decision": "retain_h0",
                "reason": "development_case_regression",
                "scope": "offline_cpu_paired_profile_only",
            }
        return {
            "decision": "advance_to_rerun",
            "reason": "development_improved",
            "scope": "offline_cpu_paired_profile_only",
        }
    if status == "tradeoff":
        if require_zero_regressions:
            return {
                "decision": "retain_h0",
                "reason": "development_case_regression",
                "scope": "offline_cpu_paired_profile_only",
            }
        if not _net_hit_rate_improved(dev_report, delta):
            return {
                "decision": "retain_h0",
                "reason": "development_tradeoff_no_net_gain",
                "scope": "offline_cpu_paired_profile_only",
            }
        return {
            "decision": "advance_to_rerun",
            "reason": "development_improved_with_allowed_regressions",
            "scope": "offline_cpu_paired_profile_only",
        }
    return {
        "decision": "retain_h0",
        "reason": f"development_{status}",
        "scope": "offline_cpu_paired_profile_only",
    }


def _policy_sha(report: Mapping, key: str) -> str | None:
    meta = report.get("metadata")
    if not isinstance(meta, Mapping):
        return None
    pol = meta.get(key)
    if not isinstance(pol, Mapping):
        return None
    sha = pol.get("config_sha256")
    return sha if isinstance(sha, str) else None


def _float_equal(a: object, b: object) -> bool:
    if a is None and b is None:
        return True
    if not _finite_number(a) or not _finite_number(b):
        return False
    return abs(float(a) - float(b)) <= 1e-12


def check_rerun_agreement(
    dev_report: Mapping,
    rerun_report: Mapping,
    *,
    development_split: str = DEVELOPMENT_SPLIT,
    require_zero_regressions: bool = True,
    require_suite_sha256: bool = False,
) -> dict:
    """Require mandatory rerun to reproduce development improvement identically."""
    dev_status, _dev_conc, dev_cand, dev_delta, _dev_ch = _validate_analyzer_comparison_report(
        dev_report, label="development",
    )
    rerun_status, _r_conc, rerun_cand, rerun_delta, _r_ch = _validate_analyzer_comparison_report(
        rerun_report, label="rerun",
    )
    dev_sel = select_development_candidate(
        dev_report,
        development_split=development_split,
        require_zero_regressions=require_zero_regressions,
    )
    rerun_sel = select_development_candidate(
        rerun_report,
        development_split=development_split,
        require_zero_regressions=require_zero_regressions,
    )

    dev_suite_sha = (dev_report.get("metadata") or {}).get("suite_sha256")
    rerun_suite_sha = (rerun_report.get("metadata") or {}).get("suite_sha256")
    if require_suite_sha256 or dev_suite_sha is not None or rerun_suite_sha is not None:
        if not dev_suite_sha or dev_suite_sha != rerun_suite_sha:
            return {
                "decision": "retain_h0",
                "reason": "rerun_suite_mismatch",
                "scope": "offline_cpu_paired_profile_only",
            }
    for pol_key in ("baseline_policy", "candidate_policy"):
        p1, p2 = _policy_sha(dev_report, pol_key), _policy_sha(rerun_report, pol_key)
        if (p1 is not None or p2 is not None) and p1 != p2:
            return {
                "decision": "retain_h0",
                "reason": f"rerun_{pol_key}_mismatch",
                "scope": "offline_cpu_paired_profile_only",
            }
    if (
        dev_report.get("top_k") != rerun_report.get("top_k")
        or dev_report.get("tolerance") != rerun_report.get("tolerance")
    ):
        return {
            "decision": "retain_h0",
            "reason": "rerun_config_mismatch",
            "scope": "offline_cpu_paired_profile_only",
        }
    if dev_sel["decision"] != "advance_to_rerun":
        return {
            "decision": "retain_h0",
            "reason": f"dev_{dev_sel['reason']}",
            "scope": "offline_cpu_paired_profile_only",
        }
    if rerun_sel["decision"] != "advance_to_rerun":
        return {
            "decision": "retain_h0",
            "reason": f"rerun_{rerun_sel['reason']}",
            "scope": "offline_cpu_paired_profile_only",
        }
    if dev_status != rerun_status:
        return {
            "decision": "retain_h0",
            "reason": "rerun_status_mismatch",
            "scope": "offline_cpu_paired_profile_only",
        }

    for float_key in ("top_k_hit_rate", "unavailable_preservation_rate"):
        if not _float_equal(dev_cand.get(float_key), rerun_cand.get(float_key)):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_metric_mismatch:{float_key}",
                "scope": "offline_cpu_paired_profile_only",
            }
    for exact_key in (
        "top_k_hits",
        "empty_available_count",
        "unexpected_unavailable_count",
        "unavailable_preserved_count",
        "exact_replay_consistent",
        "safety_gates_passed",
    ):
        if dev_cand.get(exact_key) != rerun_cand.get(exact_key):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_metric_mismatch:{exact_key}",
                "scope": "offline_cpu_paired_profile_only",
            }
    for delta_float_key in ("top_k_hit_rate", "unavailable_preservation_rate"):
        if not _float_equal(dev_delta.get(delta_float_key), rerun_delta.get(delta_float_key)):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_delta_mismatch:{delta_float_key}",
                "scope": "offline_cpu_paired_profile_only",
            }
    for delta_exact_key in (
        "top_k_hits",
        "empty_available_count",
        "unexpected_unavailable_count",
    ):
        if dev_delta.get(delta_exact_key) != rerun_delta.get(delta_exact_key):
            return {
                "decision": "retain_h0",
                "reason": f"rerun_delta_mismatch:{delta_exact_key}",
                "scope": "offline_cpu_paired_profile_only",
            }
    if dev_report.get("case_changes") != rerun_report.get("case_changes"):
        return {
            "decision": "retain_h0",
            "reason": "rerun_case_changes_mismatch",
            "scope": "offline_cpu_paired_profile_only",
        }
    return {
        "decision": "freeze_for_holdout",
        "reason": "rerun_confirmed",
        "scope": "offline_cpu_paired_profile_only",
    }


def evaluate_holdout_gate(
    holdout_report: Mapping,
    *,
    heldout_split: str = HELDOUT_SPLIT,
    require_zero_regressions: bool = True,
) -> dict:
    """Single-use held-out acceptance rule: accept frozen H1 or retain H0."""
    status, conclusion, cand_summary, delta, _changes = _validate_analyzer_comparison_report(
        holdout_report, label="held-out",
    )
    splits = holdout_report.get("splits", [])
    if splits != [heldout_split]:
        raise ValueError(
            f"Held-out gate requires sole split [{heldout_split!r}], got {splits!r}"
        )
    limitation = conclusion.get(
        "note",
        "Offline CPU paired-Profile held-out check only; establishes no optimization "
        "task gain, service-level PASS, or P0-complete Analyzer rule slot.",
    )
    if not _safety_gates_intact(cand_summary):
        return {
            "decision": "retain_h0",
            "reason": "holdout_safety_gate_failed",
            "scope": "offline_cpu_paired_profile_only",
            "inference": "descriptive_only",
            "is_formal_pass": False,
            "limitation": limitation,
        }
    if status == "improved":
        if require_zero_regressions and _has_regression(holdout_report):
            return {
                "decision": "retain_h0",
                "reason": "holdout_case_regression",
                "scope": "offline_cpu_paired_profile_only",
                "inference": "descriptive_only",
                "is_formal_pass": False,
                "limitation": limitation,
            }
        return {
            "decision": "accept_h1",
            "reason": "holdout_improved",
            "scope": "offline_cpu_paired_profile_only",
            "inference": "descriptive_only",
            "is_formal_pass": False,
            "limitation": limitation,
        }
    if status == "tradeoff":
        if require_zero_regressions:
            return {
                "decision": "retain_h0",
                "reason": "holdout_case_regression",
                "scope": "offline_cpu_paired_profile_only",
                "inference": "descriptive_only",
                "is_formal_pass": False,
                "limitation": limitation,
            }
        if not _net_hit_rate_improved(holdout_report, delta):
            return {
                "decision": "retain_h0",
                "reason": "holdout_tradeoff_no_net_gain",
                "scope": "offline_cpu_paired_profile_only",
                "inference": "descriptive_only",
                "is_formal_pass": False,
                "limitation": limitation,
            }
        return {
            "decision": "accept_h1",
            "reason": "holdout_improved_with_allowed_regressions",
            "scope": "offline_cpu_paired_profile_only",
            "inference": "descriptive_only",
            "is_formal_pass": False,
            "limitation": limitation,
        }
    return {
        "decision": "retain_h0",
        "reason": f"holdout_{status}",
        "scope": "offline_cpu_paired_profile_only",
        "inference": "descriptive_only",
        "is_formal_pass": False,
        "limitation": limitation,
    }


def _decimal(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _format_id_decimal(value: Decimal) -> str:
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def propose_deterministic_weights(
    space_doc: Mapping,
    current_weights: Mapping[str, float],
    tried_weight_vectors: Iterable[tuple[tuple[str, float], ...]],
    *,
    delivery_receipt: Mapping,
    parent_receipt: Mapping,
    round_index: int,
) -> dict | None:
    """Deterministic coordinate-step search control over a frozen AnalysisSpace document."""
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
                if name in _UNIT_INTERVAL_FIELDS and cand_val > 1.0:
                    continue
                cand_weights = {**current_weights, name: cand_val}
                key = canonical_weight_key(cand_weights)
                if key in tried:
                    continue
                direction = "increase" if sign > 0 else "decrease"
                val_token = _format_id_decimal(candidate_dec)
                cid = f"det-r{round_index}-{name}-{val_token}"
                if not _IDENTIFIER.fullmatch(cid):
                    cid = f"det-r{round_index}-{name}-d{distance}"
                return {
                    "parent_rule_id": parent_receipt["id"],
                    "parent_config_sha256": parent_receipt["config_sha256"],
                    "candidate_id": cid,
                    "weight_overrides": {name: cand_val},
                    "hypothesis": (
                        f"Deterministic coordinate control: {direction} {name} "
                        f"from {current_weights[name]:g} to {cand_val:g} within frozen bounds."
                    ),
                    "cited_evidence": delivered,
                    "applicability": (
                        "Offline CPU paired-Profile coordinate-control candidate scoped "
                        "to the frozen development suite."
                    ),
                }
    return None


__all__ = [
    "DEFAULT_REGISTERED_IDS",
    "SCHEMA_VERSION",
    "WEIGHT_FIELDS",
    "canonical_weight_key",
    "check_rerun_agreement",
    "evaluate_holdout_gate",
    "propose_deterministic_weights",
    "select_development_candidate",
    "validate_disjoint_analyzer_suites",
    "validate_evolution_config",
    "validate_proposal_envelope",
]
