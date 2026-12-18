"""Offline checks for the standalone Find ranking experiment."""

import hashlib
import json
import shutil
import sys

import pytest

from inferrsi.knowledge.atomic import knowledge_operations
from tools.experiments import indexer_replay as replay


def _reference_drift():
    """Check the local inputs independently of the runner's error handling."""
    manifest = json.loads((replay.FIXTURES / "manifest.json").read_bytes())
    if replay.DEFAULT_RANKING_POLICY.receipt()["config_sha256"] != manifest["policy_sha256"]:
        return "Default ranking policy changed"
    for scope, digest in manifest["corpus_sha256"].items():
        corpus = replay.load_corpus(
            replay.installed_skill_root(), store=None, include_package=True,
            backend=None if scope == "all" else scope, scenario=None,
        )
        if replay.corpus_digest(corpus) != digest:
            return f"Corpus drift for {scope}: use the frozen checkout"
    return None


def test_failed_replay_releases_resource_digests(monkeypatch):
    calls = []

    def counted(data):
        calls.append(data)
        return hashlib.sha256(data).hexdigest()

    def fail():
        for _ in range(2):
            knowledge_operations._resource_hashes({"a": b"resource"})
        raise ValueError("invalid inputs")

    monkeypatch.setattr(knowledge_operations, "_hash", counted)
    monkeypatch.setattr(replay, "load_inputs", fail)
    for _ in range(2):
        with pytest.raises(ValueError, match="invalid inputs"):
            replay.replay()
        knowledge_operations._resource_hashes({"a": b"resource"})
    assert calls == [b"resource"] * 4


def _record_worker_peak(request, when):
    if sys.platform == "linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        request.node.user_properties.append((f"worker_maxrss_{when}_replay_kib", peak))


def test_complete_frozen_replay(request):
    drift = _reference_drift()
    if drift:
        # An evolving library must still reject replay against stale inputs.
        with pytest.raises(ValueError) as exc:
            replay.replay()
        assert str(exc.value) == drift
        pytest.xfail(drift)  # --runxfail continues to the strict replay below.

    _record_worker_peak(request, "before")
    report = replay.replay()
    _record_worker_peak(request, "after")
    assert {k: len(v) for k, v in report["scopes"].items()} == {
        "all": 94, "cuda": 74, "ascend": 79,
    }
    results = report["results"]
    assert set(results) == {f"{group}{i}" for group in "CAIV" for i in range(1, 10)}
    for key, row in results.items():
        assert row["backend"] == ("ascend" if key.startswith("A") else "cuda")
        assert len(row["top"]) == 5
        assert row["unreadable_at_k"] == 0
        assert all(hit["readable"] for hit in row["top"])

    # First readable positives from the reference run, including those outside K.
    shared = {
        "C1": (1, "diagnose-vllm-admission-pressure"),
        "A1": (5, "diagnose-vllm-admission-pressure"),
        "A2": (2, "audit-vllm-kv-lifetimes"),
        "A3": (1, "budget-speculative-verification"),
        "A4": (2, "ascend-aclgraph-capture-replay"),
        "A6": (15, "torchnpu-device-memory-lifecycle"),
    }
    pilot = {**shared, "V2": (16, "host-memory-management"), "V3": (8, "host-memory-management")}
    direct = {"A8": (2, "ascend-aclgraph-capture-replay"), "C7": (13, "host-memory-management")}
    reviewed = {
        **shared, **direct,
        "A7": (1, "ascend-aclgraph-capture-replay"),
        "A9": (3, "ascend-aclgraph-capture-replay"),
        "I2": (6, "video-diffusion-optimization"),
        "I7": (42, "weight-loading-optimization"),
        "V1": (2, "video-diffusion-optimization"),
        "V3": (1, "video-diffusion-optimization"),
        "V4": (3, "video-diffusion-optimization"),
        "V9": (5, "video-diffusion-optimization"),
    }
    for label, expected in (("pilot", pilot), ("reviewed", reviewed), ("direct", direct)):
        grades = {k: r["grades"][label] for k, r in results.items() if label in r["grades"]}
        size = 6 if label == "pilot" else 9
        assert set(grades) == {f"{g}{i}" for g in "CAIV" for i in range(1, size + 1)}
        assert {k for k, grade in grades.items() if grade["eligible"]} == set(expected)
        for key, (rank, doc) in expected.items():
            grade, row = grades[key], results[key]
            assert grade["first_readable_rank"] == rank, (label, key)
            assert grade["rank_at_k"] == (rank if rank <= 5 else None), (label, key)
            assert doc in grade["eligible"]
            if rank <= 5:
                assert row["top"][rank - 1]["id"] == doc, (label, key)
            else:
                assert (rank, doc) in {
                    (h["rank"], h["id"]) for h in row["diagnostic"] if h["readable"]
                }, (label, key)

        # Recompute from the reference ranks, independently of the runner's summary().
        for group in ("all", "C", "A", "I", "V"):
            ranks = [r for k, (r, _) in expected.items() if group == "all" or k.startswith(group)]
            reciprocal = sum(1 / r for r in ranks if r <= 5)
            assert report["summary"][label][group] == {
                "queries": size * 4 if group == "all" else size,
                "scored": len(ranks),
                "hit_at_1": ranks.count(1),
                "hit_at_k": sum(r <= 5 for r in ranks),
                "mrr_at_k": pytest.approx(reciprocal / len(ranks)) if ranks else None,
            }, (label, group)


def test_frozen_pilot_and_review_stay_separate():
    manifest, cases, pilot, reviews = replay.load_inputs()
    assert len(cases) == 36
    assert len(pilot) == 24
    assert sum(bool(p) for p in pilot.values()) == 8
    assert manifest["limit"] == 5
    assert len(manifest["revisions"]) == 94
    useful = {k: replay.judgments(v) for k, v in reviews.items()}
    assert sum(bool(u) for u, _, _ in useful.values()) == 16
    assert {k for k, (_, d, _) in useful.items() if d} == {"C7", "A8"}
    assert pilot["V2"] == {"host-memory-management"}
    assert useful["V2"] == (set(), set(), "disputed")
    assert "C7" not in pilot


def test_compact_votes_reproduce_the_original_label_digest():
    manifest, _, _, _ = replay.load_inputs()
    votes = json.loads((replay.FIXTURES / "votes.json").read_bytes())
    labels = {
        who: {k: {f"D{i:02}": value for i, value in enumerate(row, 1)}
              for k, row in rows.items()}
        for who, rows in votes.items()
    }
    labels["agreed"] = {
        k: {d: v if v == labels["fable"][k][d] else "U" for d, v in row.items()}
        for k, row in labels["codex"].items()
    }
    raw = (json.dumps(labels, indent=2) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == manifest["original_labels_sha256"]


def test_changed_input_rejected(tmp_path):
    root = shutil.copytree(replay.FIXTURES, tmp_path / "suite")
    (root / "review.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed frozen input"):
        replay.load_inputs(root)


def test_real_unreadable_leader_keeps_its_position(tmp_path):
    root = shutil.copytree(replay.FIXTURES.parent / "ranking-corpus", tmp_path / "corpus")
    (root / "demo/cases/alpha.md").unlink()
    reader = replay.KnowledgeReader(skill_root=root, include_package=False)
    plan = {"ranking_policy": replay.DEFAULT_RANKING_POLICY.receipt()}
    policy = replay.resolve_frozen_ranking(plan, replay.managed_ranking_policy)
    hits = replay.find(reader, "qxrankprobe", None, 5, plan, policy, explain=False)
    bad, good = hits
    assert "unreadable" in bad and "material_ref" not in bad
    source = ("--skill-root", "SKILL_ROOT")
    slots = [
        replay.slot(bad, "checkout:case.qxrankprobe", "previous", checkout=source),
        replay.slot(good, "checkout:case.alternate", good["revision"], checkout=source),
    ]
    assert slots[0]["ref"] == "checkout:case.qxrankprobe"
    assert [s["readable"] for s in slots] == [False, True]
    scope = {"case.qxrankprobe", "case.alternate"}
    second = replay.grade(slots, {"case.alternate"}, scope, 5)
    assert second["rank_at_k"] == 2
    assert replay.summary([second]) == {
        "queries": 1, "scored": 1, "hit_at_1": 0, "hit_at_k": 1, "mrr_at_k": 0.5,
    }
    missing = replay.grade(slots, {"case.qxrankprobe"}, scope, 5)
    assert missing["reason"] == "unreadable"
    assert replay.summary([missing])["scored"] == 1
    assert replay.summary([missing])["hit_at_k"] == 0


@pytest.mark.parametrize("change", [
    {"material_ref": None}, {"revision": ""}, {"revision": "later"},
    {"material_read_args": []}, {"unreadable": False},
    {"material_read_args": ["read", "package:x", "--material", "--omit-resources",
                            "--revision", "rev", "--store", "STORE"]},
])
def test_audit_identity_alone_cannot_earn_credit(change):
    hit = dict(id="x", authority="package", ref="package:x", score=1,
               material_ref="package:x", revision="rev",
               material_read_args=["read", "package:x", "--material", "--omit-resources",
                                   "--revision", "rev"])
    assert replay.slot(hit, "package:x", "rev")["readable"]
    assert not replay.slot(hit | change, "package:x", "rev")["readable"]


def test_diagnostic_tail_and_unknown_labels_do_not_inflate_scores():
    ranking = [dict(id=d, readable=True, score=1) for d in "abcdef"]
    scope = set("abcdefg")
    rows = [replay.grade(ranking, positive, scope, 5)
            for positive in ({"e"}, {"f"}, {"g"}, {"x"}, set())]
    assert [r["reason"] for r in rows] == [
        "lower_rank", "lower_rank", "not_returned", "excluded", "unresolved",
    ]
    assert rows[1]["first_readable_rank"] == 6 and rows[1]["rank_at_k"] is None
    assert replay.summary(rows) == {
        "queries": 5, "scored": 3, "hit_at_1": 0, "hit_at_k": 1, "mrr_at_k": 0.2 / 3,
    }
    assert replay.summary(rows[3:])["mrr_at_k"] is None
