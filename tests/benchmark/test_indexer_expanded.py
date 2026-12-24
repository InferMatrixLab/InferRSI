"""Offline boundaries for the opt-in issue-title set."""

import hashlib
import json
from collections import Counter

import pytest

from tools.experiments import indexer_replay as replay

ROOT = replay.FIXTURES / "expanded"


def _cases():
    manifest, original, _, _ = replay.load_inputs()
    # Check ballots offline even after the installed knowledge base has changed.
    scopes = dict.fromkeys(("ascend", "cuda"), manifest["revisions"])
    return replay.load_expanded(ROOT, original, scopes)[0]


def test_expanded_coverage_and_ballots():
    cases = _cases()
    counts = Counter()
    positives = Counter()
    for row in cases:
        assert row["url"].split("/issues/")[0] == row["pr"].split("/pull/")[0]
        assert len(row["merge"]) == 40
        for ballot in (row["codex"], row["fable"]):
            if ballot is not None:
                assert len(ballot) <= 3
                assert all(n > 0 and why.strip() for n, why in ballot.values())
        targets, reason = replay.expanded_targets(row)
        counts["scored" if targets else reason] += 1
        if targets:
            positives[row["group"]] += 1
    assert counts == {"scored": 130, "incomplete": 17, "disputed": 166, "no_nomination": 150}
    assert positives == {"C": 77, "A": 24, "I": 18, "V": 11}


def test_spot_check_stays_out_of_grades():
    cases = {row["id"]: row for row in _cases()}
    checks = [json.loads(line) for line in (ROOT / "audit.jsonl").read_bytes().splitlines()]
    assert len(checks) == len({r["id"] for r in checks}) == 42
    counts = Counter()
    for row in checks:
        targets, reason = replay.expanded_targets(cases[row["id"]])
        articles = row["articles"]
        assert len(articles) == 3 and targets <= articles.keys()
        if not any(articles.values()):
            counts["missing"] += 1
            continue
        accepted = {doc for doc, (label, _, _) in articles.items() if label in {"D", "R"}}
        if targets:
            counts["reconfirmed"] += bool(accepted & targets)
        else:
            assert reason == row["stratum"]
            counts["unscored_with_lead"] += bool(accepted)
    assert counts == {"missing": 1, "reconfirmed": 23, "unscored_with_lead": 7}


def test_expanded_rejects_changed_or_invalid_cases(tmp_path):
    data = (ROOT / "cases.jsonl").read_bytes().splitlines()[0]
    path = tmp_path / "cases.jsonl"
    fingerprint = tmp_path / "cases.sha256"
    path.write_bytes(data)
    fingerprint.write_text((ROOT / "cases.sha256").read_text())
    with pytest.raises(ValueError, match="Changed frozen input"):
        replay.load_expanded(tmp_path, [], {})
    fingerprint.write_text(hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="Duplicate expanded url"):
        replay.load_expanded(tmp_path, [{"url": json.loads(data)["url"]}], {})
    with pytest.raises(ValueError, match="Out-of-scope"):
        replay.load_expanded(tmp_path, [], {"cuda": [], "ascend": []})


def test_expanded_replay_uses_workload_and_preserves_misses(monkeypatch):
    manifest, original, _, _ = replay.load_inputs()
    scopes = dict.fromkeys(("cuda", "ascend"), sorted(manifest["revisions"]))
    cases, digest = replay.load_expanded(ROOT, original, scopes)
    miss = next(c for c in cases if c["id"] == "T58726")
    unknown = next(c for c in cases if c["fable"] is None)
    target = "host-memory-management"
    ranking = [doc for doc in scopes["cuda"] if doc != target][:5] + [target]
    monkeypatch.setattr(replay, "load_expanded", lambda *_: ([miss, unknown], digest))
    monkeypatch.setattr(replay, "inventory", lambda *_: (scopes, {}))
    monkeypatch.setattr(replay, "observe", lambda *_: [
        {"id": doc, "readable": True} for doc in ranking
    ])
    # The live policy can move independently of the frozen sample.
    monkeypatch.setattr(replay, "load_inputs", lambda: (manifest, original, {}, {}))
    manifest["policy_sha256"] = replay.DEFAULT_RANKING_POLICY.receipt()["config_sha256"]
    report = replay.replay(expanded=True)
    assert set(report["summary"]) == {"expanded"}
    groups = report["summary"]["expanded"]
    assert groups["C"]["scored"] == 1 and groups["A"]["scored"] == 0
    assert groups["all"]["queries"] == 2 and groups["all"]["hit_at_k"] == 0
    results = report["results"]
    assert results[miss["id"]]["diagnostic"][0]["rank"] == 6
    assert results[unknown["id"]]["grades"]["expanded"]["reason"] == "incomplete"
