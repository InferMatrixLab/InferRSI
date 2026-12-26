"""Check the released paired study offline, without fetching sources or reranking."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from inferrsi.benchmark.indexer_comparison import compare_arms, validate_query_suite
from inferrsi.knowledge.atomic.ranking_policy import RankingPolicy

ROOT = Path(__file__).parents[1] / "fixtures" / "indexer" / "inference" / "scoped"
STRATA = ("cuda_text", "ascend_text", "cuda_image", "cuda_video")


def _read(name):
    return json.loads((ROOT / name).read_bytes())


def _agreed(row, field):
    return set(row["one"][field]) & set(row["two"][field])


def test_study_inputs_are_pinned_and_disjoint():
    manifest = _read("manifest.json")
    for name, expected in manifest["sha256"].items():
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == expected
    policy = RankingPolicy.from_configuration(_read("candidate.json"))
    assert policy.version == 2
    assert policy.receipt()["config_sha256"] == manifest["policy_sha256"]["v2"]
    rows = list(map(json.loads, (ROOT / "audit.jsonl").read_bytes().splitlines()))
    for key in ("id", "source"):
        assert len({row[key] for row in rows}) == len(rows) == 120
    for stratum in STRATA:
        group = [r for r in rows if r["stratum"] == stratum]
        seed = "rsi932-independent-20261226-v1|"
        ordered = sorted(group, key=lambda r: hashlib.sha256((seed + r["id"]).encode()).digest())
        assert [r["split"] for r in ordered] == ["development"] * 6 + ["heldout"] * 24
    refs = manifest["material_refs"]
    assert len(set(refs.values())) == len(refs) == 86
    for split, filename, per_group in (
        ("development", "development.json", 6),
        ("heldout", "released.json", 24),
    ):
        subset = [row for row in rows if row["split"] == split]
        assert Counter(r["stratum"] for r in subset) == dict.fromkeys(STRATA, per_group)
        suite = _read(filename)
        validate_query_suite(suite, allowed_splits=[split])
        by_id = {q["id"]: q for q in suite["cases"]}
        assert len(by_id) == manifest["splits"][split]["paired"]
        assert by_id.keys() == {r["id"] for r in subset if _agreed(r, "relevant_ids")}
        for row in subset:
            backend = row["stratum"].split("_")[0]
            for vote in (row["one"], row["two"]):
                relevant, forbidden = set(vote["relevant_ids"]), set(vote["forbidden_ids"])
                assert not relevant & forbidden
                assert (relevant | forbidden) <= set(manifest["eligible"][backend])
            if row["id"] in by_id:
                case = by_id[row["id"]]
                assert (case["backend"], case["limit"], case["context_bytes"]) == (
                    backend,
                    5,
                    262144,
                )
                for field in ("relevant_ids", "forbidden_ids"):
                    assert set(case[field]) == {refs[i] for i in _agreed(row, field)}
            else:
                assert row["unscored_query"].strip()


def _observations(rows, arm, manifest):
    obs = {}
    forbidden_cases = 0
    refs = manifest["material_refs"]
    for row in rows:
        result = row[arm]
        ranked = result["ranked"]
        eligible = manifest["eligible"][row["stratum"].split("_")[0]]
        assert len(ranked) == len(set(ranked)) == 5
        assert set(ranked) <= set(eligible)
        assert 0 < result["context_bytes_used"] <= 262144
        sent = result.get("delivered", ranked)
        complete = result.get("complete", sent)
        assert complete == sent == ranked
        forbidden_cases += bool(_agreed(row, "forbidden_ids") & set(ranked))
        positive = _agreed(row, "relevant_ids")
        if positive:
            obs[row["id"]] = {
                "returned_ids": [refs[i] for i in ranked],
                "delivered_ids": [refs[i] for i in sent],
                "omitted_ids": [refs[i] for i in ranked if i not in sent],
                "complete_relevant_ids": [refs[i] for i in complete if i in positive],
                "context_bytes_used": result["context_bytes_used"],
            }
    return obs, forbidden_cases


@pytest.mark.parametrize(
    "split,filename,all_hits,paired_hits,first,top_five,mrr",
    [
        ("development", "development.json", (0, 0), (0, 0), 5, 13, (77 / 200, 59 / 150)),
        ("heldout", "released.json", (2, 3), (0, 1), 24, 54, (2117 / 4680, 419 / 936)),
    ],
)
def test_released_observations_reproduce_paired_result(
    split, filename, all_hits, paired_hits, first, top_five, mrr
):
    manifest = _read("manifest.json")
    audit = (ROOT / "audit.jsonl").read_bytes().splitlines()
    rows = [r for r in map(json.loads, audit) if r["split"] == split]
    suite = validate_query_suite(_read(filename), allowed_splits=[split])
    before, hits_before = _observations(rows, "v1", manifest)
    after, hits_after = _observations(rows, "v2", manifest)
    assert (hits_before, hits_after) == all_hits
    summary = compare_arms(suite, before, after)["summary"]
    for i, key in enumerate(("baseline", "candidate")):
        forbidden = paired_hits[i]
        metrics = summary[key]
        assert metrics["forbidden_hit_cases"] == metrics["forbidden_delivered_cases"] == forbidden
        assert metrics["hit_at_1"] == first / len(before)
        assert metrics["hit_at_k"] == top_five / len(before)
        assert metrics["delivery_rate"] == metrics["complete_delivery_rate"] == metrics["hit_at_k"]
        assert abs(metrics["mrr_at_k"] - mrr[i]) < 1e-12
