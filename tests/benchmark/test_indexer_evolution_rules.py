"""Pure unit and negative tests for Benchmark Indexer evolution rules (P1-S2)."""

from __future__ import annotations

import math

import pytest

from inferrsi.benchmark.indexer_evolution import (
    canonical_weight_key,
    check_rerun_agreement,
    evaluate_holdout_gate,
    propose_deterministic_weights,
    select_development_candidate,
    validate_evolution_config,
    validate_proposal_envelope,
)

PARENT = {
    "id": "default",
    "version": 1,
    "weights": {
        "title": 5.0,
        "summary": 4.0,
        "tags": 4.0,
        "findings": 4.0,
        "applicability": 2.0,
        "body": 1.0,
    },
    "config_sha256": "a" * 64,
}
CAP1_SHA = "1" * 64
CAP2_SHA = "2" * 64
DELIVERY = {
    "schema_version": 1,
    "context_sha256": "c" * 64,
    "context_bytes_used": 512,
    "context_bytes_limit": 1024,
    "delivered_evidence": [
        {"evidence_id": "cap1", "sha256": CAP1_SHA, "state": "verified"},
    ],
    "omitted_evidence": [
        {"evidence_id": "cap2", "sha256": CAP2_SHA, "state": "verified", "reason": "context_limit"},
    ],
}


def _valid_proposal():
    return {
        "parent_rule_id": "default",
        "parent_config_sha256": "a" * 64,
        "candidate_id": "cand-r1-app-6",
        "weight_overrides": {"applicability": 6.0},
        "hypothesis": "Raise applicability weight so hardware/scope matches outrank generic hits.",
        "cited_evidence": [{"evidence_id": "cap1", "sha256": CAP1_SHA}],
        "applicability": "Ascend NPU development retrieval queries.",
    }


def _comparison_report(*, split="development", kind="improved", regressed=(), mrr=0.95):
    return {
        "schema_version": 1,
        "kind": "indexer_comparison",
        "splits": [split],
        "summary": {
            "baseline": {
                "case_count": 2,
                "delivery_rate": 1.0,
                "hit_at_1": 0.5,
                "hit_at_k": 1.0,
                "mrr_at_k": 0.75,
            },
            "candidate": {
                "case_count": 2,
                "delivery_rate": 1.0,
                "hit_at_1": 1.0,
                "hit_at_k": 1.0,
                "mrr_at_k": mrr,
            },
        },
        "delta": {"forbidden_hit_cases": 0, "forbidden_delivered_cases": 0},
        "case_changes": {
            "improved": ["c1"] if kind == "improved" else [],
            "regressed": list(regressed),
            "tradeoff": [],
            "unchanged": ["c2"],
        },
        "conclusion": {
            "kind": kind,
            "inference": "descriptive_only",
            "scope": "cpu_retrieval_only",
            "limitation": "CPU retrieval only.",
        },
    }


def test_validate_evolution_config_accepts_valid_and_rejects_invalid():
    valid = validate_evolution_config({
        "schema_version": 1,
        "max_rounds": 3,
        "total_budget_units": 10,
        "call_reservation_units": 6,
        "context_bytes": 4096,
    })
    assert valid["development_split"] == "development"
    assert valid["heldout_split"] == "heldout"
    assert valid["call_reservation_units"] == 6.0

    bad_cases = [
        ({"max_rounds": 0, "total_budget_units": 10, "call_reservation_units": 2,
          "context_bytes": 100}, "max_rounds"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 0,
          "context_bytes": 100}, "call_reservation_units"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": math.nan,
          "context_bytes": 100}, "call_reservation_units"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 10**400,
          "context_bytes": 100}, "call_reservation_units"),
        ({"max_rounds": 2, "total_budget_units": 5, "call_reservation_units": 6,
          "context_bytes": 100}, "cannot exceed"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 2,
          "context_bytes": 100, "development_split": "heldout"}, "cannot be heldout"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 2,
          "context_bytes": 100, "development_split": "dev", "heldout_split": "dev"}, "disjoint"),
        ({"max_rounds": 2, "total_budget_units": 10, "call_reservation_units": 2,
          "context_bytes": 100, "extra": True}, "Unknown"),
    ]
    for cfg, match in bad_cases:
        with pytest.raises(ValueError, match=match):
            validate_evolution_config(cfg)


@pytest.mark.parametrize("version", [True, 1.0, 0, 2, 3, None])
def test_proposal_rejects_unknown_or_incompatible_parent_version(version):
    parent = dict(PARENT, version=version)
    with pytest.raises(ValueError, match="parent ranking"):
        validate_proposal_envelope(
            _valid_proposal(), parent_receipt=parent, delivery_receipt=DELIVERY,
        )


def test_incomplete_vectors_do_not_get_a_key():
    partial = dict(PARENT["weights"], scenario_mismatch_weight=0.5)
    with pytest.raises(ValueError, match="weight vector"):
        canonical_weight_key(partial)


@pytest.mark.parametrize("field", [
    "repo_mismatch_weight", "architecture_mismatch_weight", "neutral_normalization_weight",
])
def test_structural_edits_require_v2_and_have_distinct_vector_keys(field):
    proposal = _valid_proposal()
    proposal["weight_overrides"] = {field: 0.5}
    weights = dict(PARENT["weights"], repo_mismatch_weight=0.0, scenario_mismatch_weight=0.0,
                   backend_mismatch_weight=1.0)
    if field not in weights:
        weights.update(architecture_mismatch_weight=0, neutral_normalization_weight=0)
    parent = dict(PARENT, version=2, weights=weights)
    with pytest.raises(ValueError, match="unsupported weight"):
        validate_proposal_envelope(proposal, parent_receipt=PARENT, delivery_receipt=DELIVERY)
    validated = validate_proposal_envelope(
        proposal, parent_receipt=parent, delivery_receipt=DELIVERY,
    )
    updated = {**weights, **validated["weight_overrides"]}
    assert updated[field] == 0.5
    assert len({canonical_weight_key(w) for w in (PARENT["weights"], weights, updated)}) == 3
    for invalid in (-0.1, 1.01, True, math.inf, 10**400):
        proposal["weight_overrides"] = {field: invalid}
        with pytest.raises(ValueError, match="weight"):
            validate_proposal_envelope(proposal, parent_receipt=parent, delivery_receipt=DELIVERY)


def test_validate_proposal_envelope_enforces_delivery_boundary_and_schema():
    validated = validate_proposal_envelope(
        _valid_proposal(), parent_receipt=PARENT, delivery_receipt=DELIVERY,
    )
    assert validated["candidate_id"] == "cand-r1-app-6"

    # Citing evidence omitted at the delivery boundary is rejected even with valid hash.
    citing_omitted = _valid_proposal()
    citing_omitted["cited_evidence"] = [{"evidence_id": "cap2", "sha256": CAP2_SHA}]
    with pytest.raises(ValueError, match="omitted at the delivery boundary"):
        validate_proposal_envelope(
            citing_omitted, parent_receipt=PARENT, delivery_receipt=DELIVERY,
        )

    mutations = [
        (lambda p: p.update(extra_hook="evil"), "unsupported field"),
        (lambda p: p.update(parent_config_sha256="b" * 64), "parent_config_sha256"),
        (lambda p: p.update(candidate_id="default"), "registered name"),
        (lambda p: p.update(weight_overrides={}), "nonempty weight mapping"),
        (lambda p: p.update(weight_overrides={"scorer": 1.0}), "unsupported weight"),
        (lambda p: p.update(weight_overrides={"body": -1.0}), "finite nonnegative"),
        (lambda p: p.update(weight_overrides={"body": True}), "finite nonnegative"),
        (lambda p: p.update(cited_evidence=[]), "at least one delivered"),
        (lambda p: p.update(cited_evidence=[{"evidence_id": "cap1", "sha256": "9" * 64}]),
         "sha256 disagrees"),
        (lambda p: p.update(cited_evidence=[{"evidence_id": "unseen", "sha256": CAP1_SHA}]),
         "was not delivered"),
    ]
    for mutator, match in mutations:
        bad = _valid_proposal()
        mutator(bad)
        with pytest.raises(ValueError, match=match):
            validate_proposal_envelope(bad, parent_receipt=PARENT, delivery_receipt=DELIVERY)


def test_selection_rerun_and_holdout_rules():
    dev_ok = _comparison_report(split="development", kind="improved", mrr=1.0)
    assert select_development_candidate(dev_ok)["decision"] == "advance_to_rerun"
    assert check_rerun_agreement(dev_ok, dev_ok)["decision"] == "freeze_for_holdout"

    # Inconclusive / regressed dev or mismatched rerun retains H0.
    assert select_development_candidate(
        _comparison_report(split="development", kind="no_change")
    )["decision"] == "retain_h0"
    assert select_development_candidate(
        _comparison_report(split="development", kind="improved", regressed=["c2"])
    )["decision"] == "retain_h0"
    assert check_rerun_agreement(
        dev_ok, _comparison_report(split="development", kind="improved", mrr=0.8)
    )["decision"] == "retain_h0"

    # Identical metrics across different corpus snapshots MUST NOT confirm rerun.
    dev_snap_a = {**dev_ok, "metadata": {"corpora": {"default": {"corpus_sha256": "1" * 64}}}}
    dev_snap_b = {**dev_ok, "metadata": {"corpora": {"default": {"corpus_sha256": "2" * 64}}}}
    assert check_rerun_agreement(dev_snap_a, dev_snap_a)["decision"] == "freeze_for_holdout"
    mismatch_corpus = check_rerun_agreement(dev_snap_a, dev_snap_b)
    assert mismatch_corpus["decision"] == "retain_h0"
    assert mismatch_corpus["reason"] == "rerun_corpus_mismatch"

    # Split isolation enforced on selection and holdout gate.
    with pytest.raises(ValueError, match="Development selection requires split"):
        select_development_candidate(_comparison_report(split="heldout", kind="improved"))
    with pytest.raises(ValueError, match="Held-out gate requires sole split"):
        evaluate_holdout_gate(_comparison_report(split="development", kind="improved"))

    holdout_ok = evaluate_holdout_gate(_comparison_report(split="heldout", kind="improved"))
    assert holdout_ok["decision"] == "accept_h1"
    assert holdout_ok["scope"] == "cpu_retrieval_only"
    holdout_no_gain = evaluate_holdout_gate(_comparison_report(split="heldout", kind="no_change"))
    assert holdout_no_gain["decision"] == "retain_h0"


def test_deterministic_proposer_steps_within_bounds_and_exhausts_cleanly():
    space_doc = {
        "version": 1,
        "base": {k: v for k, v in PARENT.items() if k != "config_sha256"},
        "fixed": {k: v for k, v in PARENT["weights"].items() if k != "applicability"},
        "bounds": {"applicability": [0.0, 4.0, 2.0]},
    }
    tried = {canonical_weight_key(PARENT["weights"])}
    seen_vals = []
    for r in range(1, 5):
        prop = propose_deterministic_weights(
            space_doc,
            PARENT["weights"],
            tried,
            delivery_receipt=DELIVERY,
            parent_receipt=PARENT,
            round_index=r,
        )
        if prop is None:
            break
        val = prop["weight_overrides"]["applicability"]
        seen_vals.append(val)
        tried.add(canonical_weight_key({**PARENT["weights"], "applicability": val}))
    # From 2.0 on [0.0, 4.0] step 2.0, valid neighbors are 4.0 and 0.0, then exhausted.
    assert seen_vals == [4.0, 0.0]


def test_check_rerun_agreement_enforces_frozen_policy_selected_metrics():
    """Rerun check verifies all metrics selected by the frozen comparison policy."""
    policy = {"metrics": ["complete_delivery_rate"], "tolerance": 0.0}
    first = {
        "kind": "indexer_comparison",
        "splits": ["development"],
        "policy": policy,
        "conclusion": {"kind": "improved"},
        "case_changes": {
            "improved": ["c1", "c2"], "regressed": [], "tradeoff": [], "unchanged": [],
        },
        "summary": {
            "baseline": {
                "case_count": 2,
                "delivery_rate": 1.0,
                "hit_at_1": 1.0,
                "hit_at_k": 1.0,
                "mrr_at_k": 1.0,
                "complete_delivery_rate": 0.0,
                "forbidden_hit_cases": 0,
                "forbidden_delivered_cases": 0,
            },
            "candidate": {
                "case_count": 2,
                "delivery_rate": 1.0,
                "hit_at_1": 1.0,
                "hit_at_k": 1.0,
                "mrr_at_k": 1.0,
                "complete_delivery_rate": 1.0,
                "forbidden_hit_cases": 0,
                "forbidden_delivered_cases": 0,
            },
        },
        "delta": {
            "complete_delivery_rate": 1.0,
            "forbidden_hit_cases": 0,
            "forbidden_delivered_cases": 0,
        },
    }
    rerun_dropped = {
        **first,
        "case_changes": {"improved": ["c1"], "regressed": [], "tradeoff": [], "unchanged": ["c2"]},
        "summary": {
            "baseline": first["summary"]["baseline"],
            "candidate": {**first["summary"]["candidate"], "complete_delivery_rate": 0.5},
        },
        "delta": {
            "complete_delivery_rate": 0.5,
            "forbidden_hit_cases": 0,
            "forbidden_delivered_cases": 0,
        },
    }
    res = check_rerun_agreement(first, rerun_dropped)
    assert res["decision"] == "retain_h0"
    assert res["reason"] == "rerun_metric_mismatch:complete_delivery_rate"

    # Matching rerun confirms freeze_for_holdout.
    ok = check_rerun_agreement(first, first)
    assert ok["decision"] == "freeze_for_holdout"
    assert ok["reason"] == "rerun_confirmed"

    # Policy mismatch between dev report and rerun report is rejected.
    mismatch_policy = {**first, "policy": {"metrics": ["hit_at_1"], "tolerance": 0.0}}
    bad_pol = check_rerun_agreement(first, mismatch_policy)
    assert bad_pol["decision"] == "retain_h0"
    assert bad_pol["reason"] == "rerun_policy_mismatch"

    # Workflow strict mode rejects reports missing metadata.corpora.
    missing_corpora = check_rerun_agreement(first, first, require_corpora_metadata=True)
    assert missing_corpora["decision"] == "retain_h0"
    assert missing_corpora["reason"] == "rerun_corpus_mismatch"
    with_corpora = {
        **first,
        "metadata": {"corpora": {"default": {"corpus_sha256": "a" * 64}}},
    }
    strict_ok = check_rerun_agreement(
        with_corpora, with_corpora, require_corpora_metadata=True,
    )
    assert strict_ok["decision"] == "freeze_for_holdout"

    # Per-case added forbidden hits/deliveries block promotion even with net-zero case deltas.
    added_forb = {
        **first,
        "delta": {**first["delta"], "forbidden_hits_added": 1, "forbidden_hits_removed": 1},
    }
    sel_forb = select_development_candidate(added_forb, require_zero_regressions=True)
    assert sel_forb["decision"] == "retain_h0"
    assert sel_forb["reason"] == "development_case_regression"

    holdout_forb = {**added_forb, "splits": ["heldout"]}
    gate_forb = evaluate_holdout_gate(holdout_forb, require_zero_regressions=True)
    assert gate_forb["decision"] == "retain_h0"
    assert gate_forb["reason"] == "holdout_case_regression"

    rerun_delta_drift = {
        **first,
        "delta": {**first["delta"], "forbidden_hits_removed": 1},
    }
    drift = check_rerun_agreement(
        {**first, "delta": {**first["delta"], "forbidden_hits_removed": 0}},
        rerun_delta_drift,
    )
    assert drift["decision"] == "retain_h0"
    assert drift["reason"] == "rerun_metric_mismatch:forbidden_hits_removed"


def test_validate_disjoint_query_suites_rejects_renamed_duplicates_and_overlap():
    from inferrsi.benchmark.indexer_comparison import validate_query_suite
    from inferrsi.benchmark.indexer_evolution import validate_disjoint_query_suites

    dev = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "dev02",
                    "split": "development",
                    "relevance": "P2pNccl KV transfer completion",
                    "filters": {"backend": "cuda", "kinds": ["skill", "record"]},
                    "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
                    "forbidden_ids": ["f1", "f2"],
                },
            ],
        },
        allowed_splits=("development",),
    )
    # Exact copy with only id, split, casing, whitespace and list order changed is refused.
    copied = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "held-renamed",
                    "split": "heldout",
                    "relevance": "  p2pnccl   kv   transfer completion ",
                    "filters": {"backend": "cuda", "kinds": ["record", "skill"]},
                    "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
                    "forbidden_ids": ["f2", "f1"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    with pytest.raises(ValueError, match="duplicates development case 'dev02'"):
        validate_disjoint_query_suites(dev, copied)

    # Same normalized query & scope with altered labels is also refused.
    same_query = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "held-relabeled",
                    "split": "heldout",
                    "relevance": "P2pNccl KV transfer completion",
                    "filters": {"backend": "cuda", "kinds": ["skill", "record"]},
                    "relevant_ids": ["other.skill.id"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    with pytest.raises(ValueError, match="overlaps development case 'dev02'"):
        validate_disjoint_query_suites(dev, same_query)

    # Same case ID across splits is refused even with a different query.
    same_id = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "dev02",
                    "split": "heldout",
                    "relevance": "completely distinct heldout query",
                    "relevant_ids": ["other.skill.id"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    with pytest.raises(ValueError, match="overlaps development case ID 'dev02'"):
        validate_disjoint_query_suites(dev, same_id)

    # Genuinely distinct held-out case passes.
    distinct = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "held-01",
                    "split": "heldout",
                    "relevance": "select diagnose ascend",
                    "relevant_ids": ["inferrsi.ascend.skills.ascend_distributed_parallel"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    validate_disjoint_query_suites(dev, distinct)

    # Empty filters vs explicit default kinds=["case", "skill", "record"] are equivalent.
    dev_default_scope = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "dev-empty-filters",
                    "split": "development",
                    "relevance": "P2pNccl KV transfer completion",
                    "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
                },
            ],
        },
        allowed_splits=("development",),
    )
    held_explicit_defaults = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "held-explicit-defaults",
                    "split": "heldout",
                    "relevance": "P2pNccl KV transfer completion",
                    "filters": {"kinds": ["case", "skill", "record"]},
                    "relevant_ids": ["inferrsi.cuda.skills.audit_afd_p2p_exchanges"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    with pytest.raises(ValueError, match="duplicates development case 'dev-empty-filters'"):
        validate_disjoint_query_suites(dev_default_scope, held_explicit_defaults)

    # Scenario aliases resolve to the same effective scope and are refused.
    dev_scenario_alias = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "dev-t2i",
                    "split": "development",
                    "relevance": "diffusion sampling latency",
                    "filters": {"scenario": "diffusion.t2i"},
                    "relevant_ids": ["inferrsi.common.skills.example"],
                },
            ],
        },
        allowed_splits=("development",),
    )
    held_scenario_canonical = validate_query_suite(
        {
            "schema_version": 1,
            "cases": [
                {
                    "id": "held-t2i",
                    "split": "heldout",
                    "relevance": "diffusion sampling latency",
                    "filters": {
                        "scenario": "diffusion.image_generation",
                        "kinds": ["record", "case", "skill"],
                    },
                    "relevant_ids": ["inferrsi.common.skills.example"],
                },
            ],
        },
        allowed_splits=("heldout",),
    )
    with pytest.raises(ValueError, match="duplicates development case 'dev-t2i'"):
        validate_disjoint_query_suites(
            dev_scenario_alias,
            held_scenario_canonical,
            scenario_aliases={"diffusion.t2i": "diffusion.image_generation"},
        )
