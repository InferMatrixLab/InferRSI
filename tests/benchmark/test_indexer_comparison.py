"""Unit and negative tests for pure Benchmark Indexer comparison rules."""

from __future__ import annotations

import math

import pytest

from inferrsi.benchmark.indexer_comparison import (
    DEFAULT_COMPARISON_POLICY,
    INDEXER_METRICS,
    compare_arms,
    score_case,
    summarize_arm,
    validate_comparison_policy,
    validate_query_suite,
)


def _sample_suite(*, splits=("development", "development")):
    return {
        "schema_version": 1,
        "label_scope": "unit test fixture",
        "cases": [
            {
                "id": "c1",
                "split": splits[0],
                "query": "",
                "relevance": "cgroupv2 cpu quota",
                "filters": {},
                "limit": 5,
                "context_bytes": 16384,
                "relevant_ids": ["package:skill.a"],
                "forbidden_ids": ["skill.bad"],
            },
            {
                "id": "c2",
                "split": splits[1],
                "query": "p2p kv transfer",
                "backend": "ascend",
                "filters": {"kind": "knowledge"},
                "limit": 3,
                "context_bytes": 8192,
                "relevant_ids": ["skill.b"],
                "forbidden_ids": [],
            },
        ],
    }


def _obs(returned, delivered, *, complete=None, omitted=None, used=1024):
    return {
        "returned_ids": list(returned),
        "delivered_ids": list(delivered),
        "omitted_ids": list(omitted or []),
        "complete_relevant_ids": list(delivered if complete is None else complete),
        "context_bytes_used": used,
    }


def test_validate_query_suite_normalizes_ids_and_filters():
    suite = validate_query_suite(_sample_suite(), allowed_splits=("development",))
    assert suite["splits"] == ["development"]
    c1, c2 = suite["cases"]
    assert c1["relevant_ids"] == ["package:skill.a"]
    assert c1["question"] == "cgroupv2 cpu quota"
    assert c2["scope"] == {"backend": "ascend", "kinds": ["record", "skill"]}
    assert c2["limit"] == 3


def test_validate_query_suite_enforces_holdout_split_isolation():
    mixed = _sample_suite(splits=("development", "heldout"))
    with pytest.raises(ValueError, match="Cannot mix heldout"):
        validate_query_suite(mixed)
    with pytest.raises(ValueError, match="Cannot mix heldout"):
        validate_query_suite(mixed, allowed_splits=("development", "heldout"))

    heldout_only = _sample_suite(splits=("heldout", "heldout"))
    assert validate_query_suite(heldout_only)["splits"] == ["heldout"]
    with pytest.raises(ValueError, match="disallowed split"):
        validate_query_suite(heldout_only, allowed_splits=("development",))


@pytest.mark.parametrize(
    "bad_split",
    ["Heldout", "HELDOUT", "held-out", "held_out", "holdout", "dev", " development ", ""],
)
def test_validate_query_suite_rejects_noncanonical_split_names(bad_split):
    typo_mixed = _sample_suite(splits=("development", bad_split))
    with pytest.raises(ValueError, match="unsupported split"):
        validate_query_suite(typo_mixed)
    with pytest.raises(ValueError, match="Unsupported split"):
        validate_query_suite(_sample_suite(), allowed_splits=(bad_split,))


def test_cli_indexer_metrics_match_benchmark_metrics():
    from inferrsi.apps.cli import arguments

    assert arguments._INDEXER_METRICS == INDEXER_METRICS


@pytest.mark.parametrize(
    "mutator, match",
    [
        (lambda d: d.update(schema_version=2), "schema_version"),
        (lambda d: d.update(schema_version=True), "schema_version"),
        (lambda d: d.update(cases=[]), "nonempty list"),
        (lambda d: d["cases"][1].update(id="c1"), "Duplicate query case id"),
        (lambda d: d["cases"][0].update(query="both set"), "either query or relevance"),
        (lambda d: d["cases"][0].update(query="", relevance="   "), "must be nonempty"),
        (lambda d: d["cases"][0].update(limit=0), "positive integer"),
        (lambda d: d["cases"][0].update(limit=True), "positive integer"),
        (lambda d: d["cases"][0].update(context_bytes=-1), "nonnegative integer"),
        (lambda d: d["cases"][0].update(relevant_ids=[]), "must not be empty"),
        (lambda d: d["cases"][0].update(forbidden_ids=["skill.a"]), "overlap"),
        (lambda d: d["cases"][1].update(filters={"backend": "cuda"}), "conflicting backend"),
        (lambda d: d["cases"][0].update(filters={"unknown": "x"}), "unsupported filter"),
        (
            lambda d: d["cases"][1].update(filters={"kind": "skill", "kinds": ["skill"]}),
            "at most one",
        ),
        (lambda d: d["cases"][0].update(filters={"kinds": ["skill", "skill"]}), "duplicates"),
    ],
)
def test_validate_query_suite_rejects_malformed_inputs(mutator, match):
    doc = _sample_suite()
    mutator(doc)
    with pytest.raises(ValueError, match=match):
        validate_query_suite(doc)


@pytest.mark.parametrize(
    "bad_policy, match",
    [
        ({"metrics": [], "tolerance": 0.0}, "Select unique"),
        ({"metrics": ["bogus"], "tolerance": 0.0}, "Select unique"),
        ({"metrics": ["hit_at_1", "hit_at_1"], "tolerance": 0.0}, "Select unique"),
        ({"metrics": ["hit_at_1"], "tolerance": -0.01}, "finite nonnegative"),
        ({"metrics": ["hit_at_1"], "tolerance": math.nan}, "finite nonnegative"),
        ({"metrics": ["hit_at_1"], "tolerance": math.inf}, "finite nonnegative"),
        ({"metrics": ["hit_at_1"], "tolerance": True}, "finite nonnegative"),
        ({"metrics": ["hit_at_1"], "tolerance": 10**400}, "finite nonnegative"),
        ({"metrics": ["hit_at_1"], "tolerance": 0.0, "extra": 1}, "requires metrics and tolerance"),
    ],
)
def test_validate_comparison_policy_rejects_invalid_values(bad_policy, match):
    with pytest.raises(ValueError, match=match):
        validate_comparison_policy(bad_policy)


def test_validate_comparison_policy_default_and_custom():
    assert validate_comparison_policy(None) == DEFAULT_COMPARISON_POLICY
    custom = validate_comparison_policy({"metrics": list(INDEXER_METRICS), "tolerance": 0.05})
    assert custom["metrics"] == list(INDEXER_METRICS)
    assert custom["tolerance"] == 0.05


def test_compare_arms_improved_regressed_tradeoff_and_no_change():
    suite = validate_query_suite(_sample_suite())

    # 1. Improved: c1 rank 3->1, c2 unchanged
    base = {
        "c1": _obs(["x", "y", "package:skill.a"], ["package:skill.a"]),
        "c2": _obs(["package:skill.b", "z"], ["package:skill.b"]),
    }
    cand_improved = {
        "c1": _obs(["package:skill.a", "x", "y"], ["package:skill.a"]),
        "c2": _obs(["package:skill.b", "z"], ["package:skill.b"]),
    }
    res_imp = compare_arms(suite, base, cand_improved)
    assert res_imp["conclusion"]["kind"] == "improved"
    assert res_imp["conclusion"]["inference"] == "descriptive_only"
    assert res_imp["conclusion"]["scope"] == "cpu_retrieval_only"
    assert res_imp["case_changes"]["improved"] == ["c1"]
    assert res_imp["case_changes"]["unchanged"] == ["c2"]
    assert res_imp["delta"]["hit_at_1"] == pytest.approx(0.5)
    assert res_imp["delta"]["mrr_at_k"] == pytest.approx((1.0 - 1 / 3) / 2)

    # 2. No change within tolerance
    res_tol = compare_arms(
        suite, base, cand_improved, policy={"metrics": ["mrr_at_k"], "tolerance": 0.5},
    )
    assert res_tol["conclusion"]["kind"] == "no_change"

    # 3. Regressed: c2 drops out of delivered context
    cand_regressed = {
        "c1": _obs(["x", "y", "package:skill.a"], ["package:skill.a"]),
        "c2": _obs(["z", "package:skill.b"], ["z"], complete=[]),
    }
    res_reg = compare_arms(suite, base, cand_regressed)
    assert res_reg["conclusion"]["kind"] == "regressed"
    assert res_reg["case_changes"]["regressed"] == ["c2"]
    assert res_reg["delta"]["delivery_rate"] == pytest.approx(-0.5)

    # 4. Tradeoff: c1 rank improves, but candidate introduces a forbidden hit
    cand_tradeoff = {
        "c1": _obs(["package:skill.a", "package:skill.bad"], ["package:skill.a"]),
        "c2": _obs(["package:skill.b", "z"], ["package:skill.b"]),
    }
    res_trade = compare_arms(suite, base, cand_tradeoff)
    assert res_trade["conclusion"]["kind"] == "tradeoff"
    assert res_trade["case_changes"]["tradeoff"] == ["c1"]
    assert res_trade["delta"]["forbidden_hit_cases"] == 1

    # 5. Forbidden delivery regression even when both arms retrieve the same forbidden hit
    base_forb_undelivered = {
        "c1": _obs(["x", "package:skill.bad"], ["x"], complete=[]),
        "c2": _obs(["package:skill.b", "z"], ["package:skill.b"]),
    }
    cand_forb_delivered = {
        "c1": _obs(["package:skill.bad", "x"], ["package:skill.bad"], complete=[]),
        "c2": _obs(["package:skill.b", "z"], ["package:skill.b"]),
    }
    res_forb_deliv = compare_arms(suite, base_forb_undelivered, cand_forb_delivered)
    assert res_forb_deliv["conclusion"]["kind"] == "regressed"
    assert res_forb_deliv["case_changes"]["regressed"] == ["c1"]
    assert res_forb_deliv["case_changes"]["unchanged"] == ["c2"]
    assert res_forb_deliv["delta"]["forbidden_delivered_cases"] == 1


def test_compare_arms_opposite_forbidden_hit_and_delivery_deltas_report_tradeoff():
    """Decreasing forbidden_hit_cases while increasing forbidden_delivered_cases is a tradeoff."""
    suite = validate_query_suite({
        "schema_version": 1,
        "label_scope": "forbidden tradeoff",
        "cases": [
            {
                "id": "x",
                "split": "development",
                "query": "q1",
                "limit": 2,
                "context_bytes": 1024,
                "relevant_ids": ["r"],
                "forbidden_ids": ["f"],
            },
            {
                "id": "y",
                "split": "development",
                "query": "q2",
                "limit": 2,
                "context_bytes": 1024,
                "relevant_ids": ["r"],
                "forbidden_ids": ["f"],
            },
        ],
    })
    base = {
        "x": _obs(["n", "f"], ["n"], complete=[]),
        "y": _obs(["n", "f"], ["n"], complete=[]),
    }
    cand = {
        "x": _obs(["f", "n"], ["f"], complete=[]),
        "y": _obs(["n", "m"], ["n"], complete=[]),
    }
    res = compare_arms(suite, base, cand)
    assert res["delta"]["forbidden_hit_cases"] == -1
    assert res["delta"]["forbidden_delivered_cases"] == 1
    assert res["case_changes"]["regressed"] == ["x"]
    assert res["case_changes"]["improved"] == ["y"]
    assert res["conclusion"]["kind"] == "tradeoff"


def test_compare_arms_single_case_extra_forbidden_item_reports_tradeoff_with_clean_control():
    """Adding a second forbidden item on the same case is a tradeoff even at net case delta 0."""
    suite = validate_query_suite({
        "schema_version": 1,
        "label_scope": "single-case additional forbidden item",
        "cases": [
            {
                "id": "q1",
                "split": "development",
                "query": "Single query with two forbidden labels",
                "limit": 3,
                "context_bytes": 4096,
                "relevant_ids": ["rel.1"],
                "forbidden_ids": ["forb.a", "forb.b"],
            },
        ],
    })
    base = {
        "q1": _obs(
            ["forb.a", "rel.1", "normal.1"],
            ["forb.a", "rel.1", "normal.1"],
            complete=["rel.1"],
        ),
    }
    cand_extra_forb = {
        "q1": _obs(
            ["rel.1", "forb.a", "forb.b"],
            ["rel.1", "forb.a", "forb.b"],
            complete=["rel.1"],
        ),
    }
    res = compare_arms(suite, base, cand_extra_forb)
    assert res["delta"]["forbidden_hit_cases"] == 0
    assert res["delta"]["forbidden_delivered_cases"] == 0
    assert res["delta"]["forbidden_hits_added"] == 1
    assert res["delta"]["forbidden_delivered_added"] == 1
    assert res["delta"]["forbidden_hits_removed"] == 0
    assert res["delta"]["forbidden_delivered_removed"] == 0
    assert res["case_changes"]["tradeoff"] == ["q1"]
    assert res["cases"][0]["delta"]["forbidden_hits_added"] == ["forb.b"]
    assert res["cases"][0]["delta"]["forbidden_delivered_added"] == ["forb.b"]
    assert res["conclusion"]["kind"] == "tradeoff"

    # Control: identical rank improvement with no new forbidden item remains 'improved'.
    cand_clean = {
        "q1": _obs(
            ["rel.1", "forb.a", "normal.1"],
            ["rel.1", "forb.a", "normal.1"],
            complete=["rel.1"],
        ),
    }
    res_clean = compare_arms(suite, base, cand_clean)
    assert res_clean["delta"]["forbidden_hit_cases"] == 0
    assert res_clean["delta"]["forbidden_delivered_cases"] == 0
    assert res_clean["delta"]["forbidden_hits_added"] == 0
    assert res_clean["delta"]["forbidden_delivered_added"] == 0
    assert res_clean["case_changes"]["improved"] == ["q1"]
    assert res_clean["conclusion"]["kind"] == "improved"


def test_compare_arms_cross_case_canceling_forbidden_changes_report_tradeoff():
    """Adding forbidden hits/deliveries on case A and removing them on case B cannot hide as win."""
    suite = validate_query_suite({
        "schema_version": 1,
        "label_scope": "cross-case net-zero forbidden cancellation",
        "cases": [
            {
                "id": "case-a",
                "split": "development",
                "query": "Case A",
                "limit": 2,
                "context_bytes": 4096,
                "relevant_ids": ["rel.a"],
                "forbidden_ids": ["forb.a"],
            },
            {
                "id": "case-b",
                "split": "development",
                "query": "Case B",
                "limit": 2,
                "context_bytes": 4096,
                "relevant_ids": ["rel.b"],
                "forbidden_ids": ["forb.b"],
            },
        ],
    })
    base = {
        "case-a": _obs(["other.a", "rel.a"], ["other.a", "rel.a"], complete=["rel.a"]),
        "case-b": _obs(["rel.b", "forb.b"], ["rel.b", "forb.b"], complete=["rel.b"]),
    }
    cand = {
        "case-a": _obs(["rel.a", "forb.a"], ["rel.a", "forb.a"], complete=["rel.a"]),
        "case-b": _obs(["rel.b", "other.b"], ["rel.b", "other.b"], complete=["rel.b"]),
    }
    res = compare_arms(suite, base, cand)
    assert res["delta"]["forbidden_hit_cases"] == 0
    assert res["delta"]["forbidden_delivered_cases"] == 0
    assert res["delta"]["forbidden_hits_added"] == 1
    assert res["delta"]["forbidden_hits_removed"] == 1
    assert res["delta"]["forbidden_delivered_added"] == 1
    assert res["delta"]["forbidden_delivered_removed"] == 1
    assert res["case_changes"]["tradeoff"] == ["case-a"]
    assert res["case_changes"]["improved"] == ["case-b"]
    case_by_id = {row["id"]: row for row in res["cases"]}
    assert case_by_id["case-a"]["delta"]["forbidden_hits_added"] == ["forb.a"]
    assert case_by_id["case-a"]["delta"]["forbidden_delivered_added"] == ["forb.a"]
    assert case_by_id["case-b"]["delta"]["forbidden_hits_removed"] == ["forb.b"]
    assert case_by_id["case-b"]["delta"]["forbidden_delivered_removed"] == ["forb.b"]
    assert res["conclusion"]["kind"] == "tradeoff"


def test_score_case_enforces_explicit_source_prefix():
    suite = validate_query_suite(_sample_suite())
    c1 = suite["cases"][0]  # relevant_ids == ["package:skill.a"]
    wrong_source = score_case(c1, _obs(["checkout:skill.a"], ["checkout:skill.a"]))
    assert wrong_source["hit_at_1"] is False
    assert wrong_source["delivered_relevant"] is False
    assert wrong_source["complete_delivery"] is False
    right_source = score_case(c1, _obs(["package:skill.a"], ["package:skill.a"]))
    assert right_source["hit_at_1"] is True
    assert right_source["delivered_relevant"] is True
    assert right_source["complete_delivery"] is True


def test_observation_validation_rejects_gaps_and_inconsistent_completeness():
    suite = validate_query_suite(_sample_suite())
    with pytest.raises(ValueError, match="missing case observation"):
        compare_arms(suite, {"c1": _obs(["skill.a"], ["skill.a"])}, {})
    with pytest.raises(ValueError, match="subset of delivered_ids"):
        score_case(
            suite["cases"][0],
            _obs(["skill.a"], [], complete=["skill.a"]),
        )
    assert summarize_arm([])["case_count"] == 0
