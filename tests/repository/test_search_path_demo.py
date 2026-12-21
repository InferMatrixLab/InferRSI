"""Check the generated demo through the same log and capture readers as the dashboard."""

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from inferrsi.apps.workflows.campaign import verify_capture
from inferrsi.harness.records.optimization_log import read_latest_log
from tests.fixtures.search_path_demo import SKILLS, TIER, build_demo
from tools.evidence.search_path import from_campaign


def test_demo_cli_is_repeatable_and_never_replaces_an_existing_directory(tmp_path):
    root = tmp_path / "demo"
    subprocess.run([sys.executable, "-B", "-m", "tests.fixtures.search_path_demo",
                    "--out", str(root)], cwd=Path(__file__).resolve().parents[2], check=True)
    before = from_campaign(root)
    assert before == from_campaign(build_demo(tmp_path / "second"))
    assert before["source"] == "simulated" and before["allowed_use"] == "review_only"
    assert before["eligible_for_evolver"] is False
    assert not (root / "runs").exists()
    with pytest.raises(FileExistsError):
        build_demo(root)
    assert from_campaign(root) == before


def test_find_hits_and_read_bodies_have_distinct_pinned_receipts(tmp_path):
    root = build_demo(tmp_path / "campaign")
    manifest = json.loads((root / "campaign.json").read_bytes())
    log, versions, state = read_latest_log(root)
    assert manifest == {"campaign_id": log["campaign_id"], "synthetic": True}
    assert state == "present" and len(versions) == 1
    assert log["schema_version"] == 2 and log["reviewed_by_caller"] is True
    for entry in log["knowledge"]:
        cid = entry["context_id"]
        raw = (root / "knowledge" / f"{cid}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        doc, status = verify_capture(raw)
        assert status == "verified" and doc["context_id"] == cid
        assert doc["campaign_id"] == manifest["campaign_id"]
    view = from_campaign(root)
    assert all(row["state"] == "verified" for row in view["retrievals"])
    finds = {r["context_id"]: r for r in view["retrievals"] if r["entrypoint"] == "find"}
    reads = [r for r in view["retrievals"] if r["entrypoint"] == "read"]
    assert len(finds) == len({f["query"] for f in finds.values() if f["query"]}) == 3
    hits = [item for f in finds.values() for item in f["items"]]
    assert len(hits) == 6 and all(not hit["delivered"] for hit in hits)
    assert {item["ref"] for item in hits} == set(SKILLS)
    assert len(reads) == 5
    for row in reads:
        item, = row["items"]
        parent = finds[row["search_context_id"]]
        assert (item["ref"], item["revision"]) in {
            (hit["ref"], hit["revision"]) for hit in parent["items"]
        }
        assert item["delivered"] and item["declared_used"] and item["ref"] != TIER
    assert not any(body and body in json.dumps(view, ensure_ascii=False)
                   for _, body in SKILLS.values())


def test_rounds_reuse_options_without_linking_unread_hits_or_pruned_choices(tmp_path):
    view = from_campaign(build_demo(tmp_path / "campaign"))
    dimensions = view["search_space"]["dimensions"]
    options = {d["id"] + "." + o["id"]: o for d in dimensions for o in d["options"]}
    assert len(dimensions) == 3
    assert Counter(o["status"] for o in options.values()) == {"tried": 6, "pruned": 1, "untried": 1}
    assert all(o["source_refs"] and TIER not in o["source_refs"] for o in options.values())
    retrievals = {r["context_id"]: r for r in view["retrievals"]}
    rounds = view["iterations"]
    assert [r["round"] for r in rounds] == list(range(1, 7))
    assert {r["decision"]["outcome"] for r in rounds} == {
        "adopted", "rejected", "no_gain", "rolled_back",
    }
    assert len(rounds[0]["candidates"]) == 2
    used = Counter()
    for row in rounds:
        contexts = [retrievals[cid] for cid in row["context_ids"]]
        bodies = {i["ref"] for r in contexts for i in r["items"] if i["delivered"]}
        assert all(r["search_context_id"] in row["context_ids"]
                   for r in contexts if r["entrypoint"] == "read")
        choices = [k for c in row["candidates"] for k in c["option_ids"]]
        used.update(choices)
        assert {ref for k in choices for ref in options[k]["source_refs"]} == bodies
        assert set(row["knowledge_refs"]) == bodies
    assert set(used) == {k for k, o in options.items() if o["status"] == "tried"}
    final, = rounds[-1]["candidates"]
    assert len(final["option_ids"]) == 2
    assert all(used[k] == 2 for k in final["option_ids"])
