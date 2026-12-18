"""Pure unit and negative tests for Benchmark P2 Analyzer evolution rules."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from inferrsi.benchmark.analyzer_evolution import (
    canonical_weight_key,
    check_rerun_agreement,
    evaluate_holdout_gate,
    propose_deterministic_weights,
    select_development_candidate,
    validate_disjoint_analyzer_suites,
    validate_evolution_config,
    validate_proposal_envelope,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests/fixtures/analyzer"

PARENT = {
    "id": "default",
    "version": 1,
    "weights": {
        "paired_candidate_share": 1.0,
        "paired_confirmed_regression": 0.0,
        "paired_uncertain_share": 0.0,
        "min_share": 0.0,
    },
    "config_sha256": "a" * 64,
}
EV1_SHA = "1" * 64
EV2_SHA = "2" * 64
DELIVERY = {
    "schema_version": 1,
    "context_sha256": "c" * 64,
    "context_bytes_used": 512,
    "context_bytes_limit": 1024,
    "delivered_evidence": [
        {"evidence_id": "h0-dev-baseline", "sha256": EV1_SHA, "state": "verified"},
    ],
    "omitted_evidence": [
        {
            "evidence_id": "extra-dev-case",
            "sha256": EV2_SHA,
            "state": "verified",
            "reason": "context_limit",
        },
    ],
}


def test_benchmark_analyzer_evolution_has_no_harness_apps_knowledge_or_io_imports():
    source = (REPO_ROOT / "src/inferrsi/benchmark/analyzer_evolution.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    forbidden = ("inferrsi.harness", "inferrsi.apps", "inferrsi.knowledge", "pathlib", "os")

    def _is_forbidden(name: str) -> bool:
        return any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not _is_forbidden(alias.name), alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0:
                assert node.level == 1 and mod == "analyzer_comparison", (node.level, mod)
            else:
                assert not _is_forbidden(mod), mod


def _valid_proposal():
    return {
        "parent_rule_id": "default",
        "parent_config_sha256": "a" * 64,
        "candidate_id": "cand-r1-reg-1",
        "weight_overrides": {"paired_confirmed_regression": 1.0},
        "hypothesis": "Prioritize confirmed regressions when candidate duration shares are close.",
        "cited_evidence": [{"evidence_id": "h0-dev-baseline", "sha256": EV1_SHA}],
        "applicability": "Offline CPU paired-Profile development cases.",
    }


def _comparison_report(
    *,
    split: str = "development",
    status: str = "improved",
    hit_rate: float = 0.75,
    hits: int = 3,
    regressed: tuple[str, ...] = (),
    safety_passed: bool = True,
    unavail_rate: float = 1.0,
    exact_replay: bool = True,
    unexpected_unavail: int = 0,
    empty_avail: int = 0,
    suite_sha: str = "d" * 64,
    cand_sha: str = "e" * 64,
) -> dict:
    return {
        "schema_version": 1,
        "kind": "analyzer_comparison",
        "primary_metric": "top_k_hit_rate",
        "top_k": 1,
        "tolerance": 0.0,
        "splits": [split],
        "summary": {
            "baseline": {
                "case_count": 7,
                "available_cases": 4,
                "unavailable_cases": 3,
                "top_k": 1,
                "top_k_hits": 2,
                "top_k_hit_rate": 0.5,
                "empty_available_count": 0,
                "unexpected_unavailable_count": 0,
                "unavailable_preserved_count": 3,
                "unavailable_preservation_rate": 1.0,
                "exact_replay_consistent": True,
                "safety_gates_passed": True,
            },
            "candidate": {
                "case_count": 7,
                "available_cases": 4,
                "unavailable_cases": 3,
                "top_k": 1,
                "top_k_hits": hits,
                "top_k_hit_rate": hit_rate,
                "empty_available_count": empty_avail,
                "unexpected_unavailable_count": unexpected_unavail,
                "unavailable_preserved_count": 3 if unavail_rate == 1.0 else 2,
                "unavailable_preservation_rate": unavail_rate,
                "exact_replay_consistent": exact_replay,
                "safety_gates_passed": safety_passed,
            },
        },
        "delta": {
            "top_k_hit_rate": hit_rate - 0.5,
            "top_k_hits": hits - 2,
            "empty_available_count": empty_avail,
            "unexpected_unavailable_count": unexpected_unavail,
            "unavailable_preservation_rate": unavail_rate - 1.0,
        },
        "case_changes": {
            "improved": ["dev02-confirmed-regression"] if status == "improved" else [],
            "regressed": list(regressed),
            "unchanged": ["dev01-dominant-stage"],
        },
        "conclusion": {
            "status": status,
            "reason": "test",
            "is_formal_pass": False,
            "claim_scope": "offline_cpu_paired_profile_comparison_only",
            "note": "Offline CPU only.",
        },
        "metadata": {
            "suite_sha256": suite_sha,
            "baseline_policy": {"config_sha256": "a" * 64},
            "candidate_policy": {"config_sha256": cand_sha},
        },
    }


def test_validate_disjoint_analyzer_suites_accepts_shipped_fixtures_and_rejects_overlap():
    dev = json.loads((FIXTURES_DIR / "development.json").read_text(encoding="utf-8"))
    hold = json.loads((FIXTURES_DIR / "heldout.json").read_text(encoding="utf-8"))
    validate_disjoint_analyzer_suites(dev, hold)

    # Overlapping case ID rejected.
    bad_id = json.loads(json.dumps(hold))
    bad_id["cases"][0]["id"] = dev["cases"][0]["id"]
    with pytest.raises(ValueError, match="overlaps development case ID"):
        validate_disjoint_analyzer_suites(dev, bad_id)

    # Overlapping (directory, manifest) rejected.
    bad_path = json.loads(json.dumps(hold))
    bad_path["cases"][0]["directory"] = dev["cases"][0]["directory"]
    bad_path["cases"][0]["manifest"] = dev["cases"][0]["manifest"]
    with pytest.raises(ValueError, match="shares manifest path"):
        validate_disjoint_analyzer_suites(dev, bad_path)

    # Overlapping manifest_sha256 rejected.
    bad_msha = json.loads(json.dumps(hold))
    bad_msha["cases"][0]["manifest_sha256"] = dev["cases"][0]["manifest_sha256"]
    with pytest.raises(ValueError, match="shares manifest_sha256"):
        validate_disjoint_analyzer_suites(dev, bad_msha)

    # Overlapping raw_sha256 capture digest rejected.
    bad_raw = json.loads(json.dumps(hold))
    first_dev_raw = next(iter(dev["cases"][0]["raw_sha256"].values()))
    first_hold_key = next(iter(bad_raw["cases"][0]["raw_sha256"]))
    bad_raw["cases"][0]["raw_sha256"][first_hold_key] = first_dev_raw
    with pytest.raises(ValueError, match="shares raw_sha256"):
        validate_disjoint_analyzer_suites(dev, bad_raw)


def test_validate_evolution_config_accepts_valid_and_rejects_invalid():
    valid = validate_evolution_config({
        "schema_version": 1,
        "max_rounds": 4,
        "total_budget_units": 10,
        "call_reservation_units": 2.5,
        "context_bytes": 4096,
        "h0_control_repeats": 2,
    })
    assert valid["development_split"] == "development"
    assert valid["heldout_split"] == "heldout"
    assert valid["h0_control_repeats"] == 2

    bad_cases = [
        ({"max_rounds": 0, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100}, "max_rounds"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": math.nan,
          "context_bytes": 100}, "call_reservation_units"),
        ({"max_rounds": 2, "total_budget_units": 4, "call_reservation_units": 5,
          "context_bytes": 100}, "cannot exceed"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100, "development_split": "heldout"}, "cannot be heldout"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100, "h0_control_repeats": 0}, "h0_control_repeats"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100, "h0_control_repeats": -1}, "h0_control_repeats"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100, "tolerance": -0.1}, "tolerance"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 1,
          "context_bytes": 100, "extra": True}, "Unknown"),
    ]
    for cfg, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            validate_evolution_config(cfg)


def test_validate_proposal_envelope_enforces_delivery_boundary_and_parameter_bounds():
    validated = validate_proposal_envelope(
        _valid_proposal(), parent_receipt=PARENT, delivery_receipt=DELIVERY,
    )
    assert validated["candidate_id"] == "cand-r1-reg-1"

    # Evidence omitted at the delivery boundary cannot be cited even with valid SHA.
    omitted = _valid_proposal()
    omitted["cited_evidence"] = [{"evidence_id": "extra-dev-case", "sha256": EV2_SHA}]
    with pytest.raises(ValueError, match="omitted at the delivery boundary"):
        validate_proposal_envelope(omitted, parent_receipt=PARENT, delivery_receipt=DELIVERY)

    mutations = [
        (lambda p: p.update(extra_hook="evil"), "unsupported field"),
        (lambda p: p.update(parent_config_sha256="b" * 64), "parent_config_sha256"),
        (lambda p: p.update(candidate_id="default"), "registered name"),
        (lambda p: p.update(weight_overrides={}), "nonempty weight mapping"),
        (lambda p: p.update(weight_overrides={"scorer": 1.0}), "unsupported weight"),
        (lambda p: p.update(weight_overrides={"min_share": 1.05}), r"\[0\.0, 1\.0\]"),
        (lambda p: p.update(weight_overrides={"paired_candidate_share": -1.0}),
         "finite nonnegative"),
        (lambda p: p.update(weight_overrides={"paired_candidate_share": True}),
         "finite nonnegative"),
        (lambda p: p.update(cited_evidence=[]), "at least one delivered"),
        (
            lambda p: p.update(
                cited_evidence=[{"evidence_id": "h0-dev-baseline", "sha256": "9" * 64}]
            ),
            "sha256 disagrees",
        ),
        (lambda p: p.update(cited_evidence=[{"evidence_id": "unseen", "sha256": EV1_SHA}]),
         "was not delivered"),
    ]
    for mutator, match in mutations:
        bad = _valid_proposal()
        mutator(bad)
        with pytest.raises(ValueError, match=match):
            validate_proposal_envelope(bad, parent_receipt=PARENT, delivery_receipt=DELIVERY)


def test_selection_rerun_agreement_and_holdout_gate_enforce_safety_and_determinism():
    dev = _comparison_report(split="development", status="improved")
    assert select_development_candidate(dev)["decision"] == "advance_to_rerun"

    # Safety gate failure always retains H0 even if conclusion says improved.
    unsafe = _comparison_report(split="development", status="improved", safety_passed=False)
    assert select_development_candidate(unsafe)["reason"] == "development_safety_gate_failed"

    # Case regression retains H0 when require_zero_regressions=True.
    regressed = _comparison_report(split="development", status="improved", regressed=("dev01",))
    assert select_development_candidate(regressed)["reason"] == "development_case_regression"

    # Exact rerun confirms; any drift retains H0.
    assert check_rerun_agreement(dev, dict(dev), require_suite_sha256=True)["decision"] == (
        "freeze_for_holdout"
    )
    drifted_rate = _comparison_report(split="development", status="improved", hit_rate=0.5)
    assert check_rerun_agreement(dev, drifted_rate)["reason"] == (
        "rerun_metric_mismatch:top_k_hit_rate"
    )
    drifted_suite = _comparison_report(split="development", status="improved", suite_sha="f" * 64)
    assert check_rerun_agreement(dev, drifted_suite)["reason"] == "rerun_suite_mismatch"

    # Held-out gate accepts improved & safe; retains H0 on regression or safety failure.
    hold_ok = _comparison_report(split="heldout", status="improved", hit_rate=1.0, hits=2)
    gate_ok = evaluate_holdout_gate(hold_ok)
    assert gate_ok["decision"] == "accept_h1"
    assert gate_ok["is_formal_pass"] is False

    hold_reg = _comparison_report(
        split="heldout", status="improved", hit_rate=1.0, regressed=("hold01",)
    )
    assert evaluate_holdout_gate(hold_reg)["decision"] == "retain_h0"

    hold_unsafe = _comparison_report(
        split="heldout", status="improved", exact_replay=False, safety_passed=False
    )
    assert evaluate_holdout_gate(hold_unsafe)["reason"] == "holdout_safety_gate_failed"

    # Wrong split raises ValueError.
    with pytest.raises(ValueError, match="sole split"):
        evaluate_holdout_gate(dev)


def _p1_s2_indexer_mirror_envelope(*, kind: str = "indexer_comparison", split: str = "development"):
    """Literal P1-S2 indexer_comparison shape (or half-ported hybrid with conclusion.kind)."""
    return {
        "schema_version": 1,
        "kind": kind,
        "splits": [split],
        "policy": {"metrics": ["delivery_rate", "hit_at_1", "hit_at_k", "mrr_at_k"]},
        "summary": {
            "baseline": {"delivery_rate": 1.0, "hit_at_1": 0.5, "hit_at_k": 0.5, "mrr_at_k": 0.5},
            "candidate": {
                "delivery_rate": 1.0, "hit_at_1": 0.75, "hit_at_k": 0.75, "mrr_at_k": 0.75,
            },
        },
        "delta": {"delivery_rate": 0.0, "hit_at_1": 0.25, "hit_at_k": 0.25, "mrr_at_k": 0.25},
        "case_changes": {"improved": ["c1"], "regressed": [], "unchanged": []},
        "conclusion": {"kind": "improved", "reason": "indexer_improved"},
    }


def test_rules_reject_literal_p1_s2_indexer_envelopes_rather_than_failing_closed():
    valid_dev = _comparison_report(split="development", status="improved")

    # 1. Literal indexer_comparison envelope (kind="indexer_comparison", conclusion.kind).
    literal_dev = _p1_s2_indexer_mirror_envelope(kind="indexer_comparison", split="development")
    literal_hold = _p1_s2_indexer_mirror_envelope(kind="indexer_comparison", split="heldout")

    # 2. Half-ported envelope with kind="analyzer_comparison" but conclusion.kind / indexer metrics.
    hybrid_kind_only = _comparison_report(split="development", status="improved")
    hybrid_kind_only["conclusion"] = {"kind": "improved", "reason": "p1_s2_mirror"}
    hybrid_indexer_metrics = _p1_s2_indexer_mirror_envelope(
        kind="analyzer_comparison", split="development"
    )
    hybrid_indexer_metrics["conclusion"] = {"status": "improved", "reason": "missing_analyzer_keys"}

    for bad in (literal_dev, hybrid_kind_only, hybrid_indexer_metrics):
        with pytest.raises(ValueError):
            select_development_candidate(bad)
        with pytest.raises(ValueError):
            check_rerun_agreement(bad, valid_dev)
        with pytest.raises(ValueError):
            check_rerun_agreement(valid_dev, bad)

    hybrid_hold = _comparison_report(split="heldout", status="improved")
    hybrid_hold["conclusion"] = {"kind": "improved", "reason": "p1_s2_mirror"}
    for bad_hold in (literal_hold, hybrid_hold):
        with pytest.raises(ValueError):
            evaluate_holdout_gate(bad_hold)


def test_tradeoff_status_honors_require_zero_regressions_and_rejects_net_neutral():
    # Aggregate top_k_hit_rate improved (0.75 vs 0.50) with one case regressed -> status="tradeoff".
    dev_tradeoff = _comparison_report(
        split="development", status="tradeoff", hit_rate=0.75, hits=3, regressed=("dev01",)
    )
    assert select_development_candidate(dev_tradeoff, require_zero_regressions=True) == {
        "decision": "retain_h0",
        "reason": "development_case_regression",
        "scope": "offline_cpu_paired_profile_only",
    }
    assert select_development_candidate(dev_tradeoff, require_zero_regressions=False) == {
        "decision": "advance_to_rerun",
        "reason": "development_improved_with_allowed_regressions",
        "scope": "offline_cpu_paired_profile_only",
    }
    assert (
        check_rerun_agreement(
            dev_tradeoff, dict(dev_tradeoff), require_zero_regressions=False
        )["decision"]
        == "freeze_for_holdout"
    )

    # Net-neutral tradeoff (delta == 0.0) must still be rejected even with --allow-case-regressions.
    dev_neutral = _comparison_report(
        split="development", status="tradeoff", hit_rate=0.5, hits=2, regressed=("dev01",)
    )
    assert (
        select_development_candidate(dev_neutral, require_zero_regressions=False)["reason"]
        == "development_tradeoff_no_net_gain"
    )

    # Same semantics on held-out gate.
    hold_tradeoff = _comparison_report(
        split="heldout", status="tradeoff", hit_rate=0.75, hits=3, regressed=("hold01",)
    )
    assert (
        evaluate_holdout_gate(hold_tradeoff, require_zero_regressions=True)["reason"]
        == "holdout_case_regression"
    )
    assert (
        evaluate_holdout_gate(hold_tradeoff, require_zero_regressions=False)["decision"]
        == "accept_h1"
    )
    hold_neutral = _comparison_report(
        split="heldout", status="tradeoff", hit_rate=0.5, hits=2, regressed=("hold01",)
    )
    assert (
        evaluate_holdout_gate(hold_neutral, require_zero_regressions=False)["reason"]
        == "holdout_tradeoff_no_net_gain"
    )


def test_propose_deterministic_weights_respects_grid_and_skips_tried():
    space_doc = {
        "version": 1,
        "base": {k: v for k, v in PARENT.items() if k != "config_sha256"},
        "bounds": {
            "min_share": [0.0, 0.2, 0.1],
            "paired_confirmed_regression": [0.0, 1.0, 0.5],
        },
    }
    tried = set()
    proposals = []
    for idx in range(1, 10):
        prop = propose_deterministic_weights(
            space_doc,
            PARENT["weights"],
            tried,
            delivery_receipt=DELIVERY,
            parent_receipt=PARENT,
            round_index=idx,
        )
        if prop is None:
            break
        proposals.append(prop)
        cand_w = {**PARENT["weights"], **prop["weight_overrides"]}
        tried.add(canonical_weight_key(cand_w))
    # 2 steps for min_share (0.1, 0.2) + 2 steps for paired_confirmed_regression (0.5, 1.0) = 4.
    assert len(proposals) == 4
    assert proposals[0]["weight_overrides"] == {"min_share": 0.1}
    assert proposals[1]["weight_overrides"] == {"paired_confirmed_regression": 0.5}

    # Large and small magnitudes must not emit scientific notation ('1e+05') that fails validation.
    extreme_space = {
        "version": 1,
        "base": {k: v for k, v in PARENT.items() if k != "config_sha256"},
        "bounds": {
            "paired_confirmed_regression": [0.0, 200000.0, 100000.0],
            "min_share": [0.0, 0.00002, 0.00001],
        },
    }
    prop_tiny = propose_deterministic_weights(
        extreme_space,
        PARENT["weights"],
        set(),
        delivery_receipt=DELIVERY,
        parent_receipt=PARENT,
        round_index=1,
    )
    assert prop_tiny is not None
    validate_proposal_envelope(prop_tiny, parent_receipt=PARENT, delivery_receipt=DELIVERY)
    assert "+" not in prop_tiny["candidate_id"]

    tried_tiny = {
        canonical_weight_key({**PARENT["weights"], **prop_tiny["weight_overrides"]})
    }
    prop_large = propose_deterministic_weights(
        extreme_space,
        PARENT["weights"],
        tried_tiny,
        delivery_receipt=DELIVERY,
        parent_receipt=PARENT,
        round_index=2,
    )
    assert prop_large is not None
    validate_proposal_envelope(prop_large, parent_receipt=PARENT, delivery_receipt=DELIVERY)
    assert "+" not in prop_large["candidate_id"]
    assert "100000" in prop_large["candidate_id"]
