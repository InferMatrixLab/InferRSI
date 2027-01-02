"""Check the released paired study offline, without fetching sources or reranking."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

import pytest

from inferrsi.benchmark.indexer_comparison import compare_arms, validate_query_suite
from inferrsi.knowledge.atomic.ranking_policy import RankingPolicy

ROOT = Path(__file__).parents[1] / "fixtures" / "indexer" / "inference"
STRATA = ("cuda_text", "ascend_text", "cuda_image", "cuda_video")


def _read(path):
    return json.loads(path.read_bytes())


def _rows(study):
    return list(map(json.loads, (ROOT / study / "audit.jsonl").read_bytes().splitlines()))


def _agreed(row, field):
    return set(row["one"][field]) & set(row["two"][field])


def _source_key(url):
    """GitHub issues and pull requests use one number space per repository."""
    parsed = urlsplit(url)
    assert parsed.hostname == "github.com"
    owner, repo, kind, number = parsed.path.strip("/").casefold().split("/")
    assert owner and repo and kind in {"issues", "pull"} and number.isdecimal()
    return owner, repo, int(number)


def _query_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _public_history():
    pilot = _read(ROOT / "cases.json")
    extra = _read(ROOT / "review.json")["additional_cases"]
    expanded = list(map(json.loads, (ROOT / "expanded" / "cases.jsonl").read_bytes().splitlines()))
    development = _read(ROOT.parent / "development.json")["cases"]
    assert (len(pilot), len(extra), len(expanded), len(development)) == (24, 12, 463, 8)
    public = pilot + extra + expanded
    sources = {_source_key(r["url"]): r["id"] for r in public}
    sources.update({_source_key(r["pr"]): r["id"] for r in expanded})
    assert len(sources) == len(public) + len(expanded)
    queries = {_query_key(r["query"] or r["relevance"]) for r in public + development}
    assert len(queries) == len(public) + len(development) and "" not in queries
    return sources, queries


def test_studies_are_disjoint():
    _, unique = _public_history()
    rows = _rows("scoped") + _rows("explicit")
    assert len({_source_key(row["source"]) for row in rows}) == len(rows)
    for key in ("id", "source", "source_sha256"):
        assert len({row[key].casefold() for row in rows}) == len(rows)
    for study in ("scoped", "explicit"):
        folder = ROOT / study
        questions = {}
        for filename in ("development.json", "released.json"):
            if (folder / filename).exists():
                for case in _read(folder / filename)["cases"]:
                    questions[case["id"]] = case["query"]
        for row in _rows(study):
            text = questions.get(row["id"]) or row["unscored_query"]
            query = _query_key(text)
            assert query and query not in unique
            unique.add(query)
    first, second = (_read(ROOT / study / "manifest.json") for study in ("scoped", "explicit"))
    for key in ("corpus_revision", "corpus_sha256", "eligible", "material_refs"):
        assert first[key] == second[key]
    assert first["policy_sha256"]["v1"] == second["policy_sha256"]["v1"]
    assert first["policy_sha256"]["v2"] != second["policy_sha256"]["v2"]


def test_initial_split_assignment():
    rows = _rows("scoped")
    for stratum in STRATA:
        group = [r for r in rows if r["stratum"] == stratum]
        seed = "rsi932-independent-20261226-v1|"
        ordered = sorted(group, key=lambda r: hashlib.sha256((seed + r["id"]).encode()).digest())
        assert [r["split"] for r in ordered] == ["development"] * 6 + ["heldout"] * 24


@pytest.mark.parametrize("study", ["scoped", "explicit"])
def test_study_inputs_are_pinned(study):
    folder = ROOT / study
    manifest = _read(folder / "manifest.json")
    for name, expected in manifest["sha256"].items():
        data = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == expected
    policy = RankingPolicy.from_configuration(_read(folder / "candidate.json"))
    assert policy.version == 2
    assert policy.receipt()["config_sha256"] == manifest["policy_sha256"]["v2"]
    rows = _rows(study)
    counts = (
        {"development": (6,) * 4, "heldout": (24,) * 4}
        if study == "scoped"
        else {"heldout": (60, 60, 60, 60)}
    )
    assert {row["split"] for row in rows} == manifest["splits"].keys() == counts.keys()
    if study == "explicit":
        assert manifest["splits"]["heldout"]["lock_sha256"] == (
            "eca9087c65ef648586bde25e0829e9b71d28fedc1be0070b6ae141d2dbd6535d"
        )
    refs = manifest["material_refs"]
    assert len(set(refs.values())) == len(refs) == 86
    for split, sizes in counts.items():
        subset = [row for row in rows if row["split"] == split]
        assert Counter(r["stratum"] for r in subset) == Counter(
            dict(zip(STRATA, sizes, strict=True))
        )
        assert len(subset) == manifest["splits"][split]["queries"]
        filename = "development.json" if split == "development" else "released.json"
        if manifest["splits"][split]["paired"]:
            suite = _read(folder / filename)
            validate_query_suite(suite, allowed_splits=[split])
        else:
            assert not (folder / filename).exists()
            suite = {"cases": []}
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
    forbidden_cases = delivered_cases = 0
    refs = manifest["material_refs"]
    for row in rows:
        result = row[arm]
        ranked = result["ranked"]
        eligible = manifest["eligible"][row["stratum"].split("_")[0]]
        assert len(ranked) == len(set(ranked)) <= 5
        assert set(ranked) <= set(eligible)
        assert 0 <= result["context_bytes_used"] <= 262144
        sent = result.get("delivered", ranked)
        complete = result.get("complete", sent)
        assert set(complete) <= set(sent) <= set(ranked)
        assert len(sent) == len(set(sent)) and len(complete) == len(set(complete))
        assert bool(sent) == bool(result["context_bytes_used"])
        forbidden = _agreed(row, "forbidden_ids")
        forbidden_cases += bool(forbidden & set(ranked))
        delivered_cases += bool(forbidden & set(sent))
        positive = _agreed(row, "relevant_ids")
        if positive:
            obs[row["id"]] = {
                "returned_ids": [refs[i] for i in ranked],
                "delivered_ids": [refs[i] for i in sent],
                "omitted_ids": [refs[i] for i in ranked if i not in sent],
                "complete_relevant_ids": [refs[i] for i in complete if i in positive],
                "context_bytes_used": result["context_bytes_used"],
            }
    return obs, (forbidden_cases, delivered_cases)


class Counts(NamedTuple):
    forbidden: tuple[int, int]  # returned, delivered across all queries
    paired_forbidden: tuple[int, int]
    hits: tuple[int, int]  # Hit@1, Hit@5
    mrr: float | None
    deliveries: tuple[int, int]  # delivered and complete positives


@pytest.mark.parametrize(
    "study,split,expected",
    [
        (
            "scoped",
            "development",
            (
                Counts((0, 0), (0, 0), (5, 13), 77 / 200, (13, 13)),
                Counts((0, 0), (0, 0), (5, 13), 59 / 150, (13, 13)),
            ),
        ),
        (
            "scoped",
            "heldout",
            (
                Counts((2, 2), (0, 0), (24, 54), 2117 / 4680, (54, 54)),
                Counts((3, 3), (1, 1), (24, 54), 419 / 936, (54, 54)),
            ),
        ),
        (
            "explicit",
            "heldout",
            (
                Counts((3, 3), (2, 2), (74, 157), 635 / 1242, (157, 157)),
                Counts((3, 3), (2, 2), (73, 157), 6313 / 12420, (157, 157)),
            ),
        ),
    ],
)
def test_released_observations_reproduce_paired_result(study, split, expected):
    folder = ROOT / study
    manifest = _read(folder / "manifest.json")
    rows = [r for r in _rows(study) if r["split"] == split]
    if study == "explicit":
        assert sum(r["v1"]["ranked"] != r["v2"]["ranked"] for r in rows) == 69
    expected_totals = (
        ((1200, 1200, 1200), (1200, 1200, 1200))
        if study == "explicit"
        else ((len(rows) * 5,) * 3,) * 2
    )
    for arm, totals in zip(("v1", "v2"), expected_totals, strict=True):
        results = [r[arm] for r in rows]
        ranked = [r["ranked"] for r in results]
        sent = [r.get("delivered", r["ranked"]) for r in results]
        complete = [r.get("complete", s) for r, s in zip(results, sent, strict=True)]
        assert tuple(sum(map(len, group)) for group in (ranked, sent, complete)) == totals
    filename = "development.json" if split == "development" else "released.json"
    document = _read(folder / filename)
    assert len(document["cases"]) == manifest["splits"][split]["paired"]
    _assert_summary(rows, manifest, document, split, expected)


def _assert_summary(rows, manifest, document, split, expected):
    before, hits_before = _observations(rows, "v1", manifest)
    after, hits_after = _observations(rows, "v2", manifest)
    assert (hits_before, hits_after) == tuple(arm.forbidden for arm in expected)
    assert len(before) == len(after) == len(document["cases"])
    if not before:
        assert all(arm.mrr is None for arm in expected)
        return
    suite = validate_query_suite(document, allowed_splits=[split])
    summary = compare_arms(suite, before, after)["summary"]
    for key, arm in zip(("baseline", "candidate"), expected, strict=True):
        _, (forbidden, sent), (first, top_five), mrr, (delivered, complete) = arm
        metrics = summary[key]
        assert metrics["forbidden_hit_cases"] == forbidden
        assert metrics["forbidden_delivered_cases"] == sent
        assert metrics["hit_at_1"] == first / len(before)
        assert metrics["hit_at_k"] == top_five / len(before)
        assert metrics["delivery_rate"] == delivered / len(before)
        assert metrics["complete_delivery_rate"] == complete / len(before)
        assert abs(metrics["mrr_at_k"] - mrr) < 1e-12


@pytest.mark.parametrize(
    "study,overlaps,remaining,paired,expected",
    [
        (
            "scoped",
            {"i2fcde8ff7f9d": "V9"},
            95,
            77,
            (
                Counts((2, 2), (0, 0), (24, 53), 2087 / 4620, (53, 53)),
                Counts((3, 3), (1, 1), (24, 53), 59 / 132, (53, 53)),
            ),
        ),
        (
            "explicit",
            {"i60085e45f39a": "I8", "ie01bc784df26": "I9"},
            238,
            205,
            (
                Counts((3, 3), (2, 2), (74, 156), 316 / 615, (156, 156)),
                Counts((3, 3), (2, 2), (73, 156), 6283 / 12300, (156, 156)),
            ),
        ),
    ],
)
def test_sensitivity_to_shared_pilot_sources(study, overlaps, remaining, paired, expected):
    """Recount saved observations only. Neither sample can be used as a new holdout."""
    sources, _ = _public_history()
    rows = _rows(study)
    shared = {r["id"]: sources[key] for r in rows if (key := _source_key(r["source"])) in sources}
    assert shared == overlaps
    for row in rows:
        if row["id"] in shared:
            assert row["split"] == "heldout" and _agreed(row, "relevant_ids")
            assert not _agreed(row, "forbidden_ids")
            assert row["v1"]["ranked"] == row["v2"]["ranked"]
    retained = [r for r in rows if r["split"] == "heldout" and r["id"] not in shared]
    suite = _read(ROOT / study / "released.json")
    suite["cases"] = [c for c in suite["cases"] if c["id"] not in shared]
    assert (len(retained), len(suite["cases"])) == (remaining, paired)
    manifest = _read(ROOT / study / "manifest.json")
    _assert_summary(retained, manifest, suite, "heldout", expected)
