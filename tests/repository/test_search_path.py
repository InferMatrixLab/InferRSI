"""A review graph preserves the caller's choices and only hash-bound capture metadata."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from inferrsi.harness.records.campaign_records import create_campaign
from inferrsi.harness.records.knowledge_capture import prepare_capture, store_capture
from inferrsi.harness.records.optimization_log import read_latest_log, record_log
from inferrsi.knowledge.atomic.delivery import assemble_context_text
from tests.apps.test_optimization_story import log_document
from tests.fixtures.knowledge_retrieval import build
from tools.evidence.optimization_records import CAMPAIGN_TRACE_ARTIFACTS, load_record
from tools.evidence.search_path import from_campaign, from_log

ROOT = Path(__file__).resolve().parents[2]


def test_reconstructed_h3_preserves_unselected_options_without_inventing_retrievals():
    _, files = load_record(ROOT / "trace/evidence/records/20261203T135346Z-bb5499bd8788")
    raw = files[CAMPAIGN_TRACE_ARTIFACTS["optimization_log"]]
    result = from_log(raw)
    assert result == from_log(json.loads(raw))
    assert result["source"] == "reconstructed" and result["retrievals"] == []
    assert result["allowed_use"] == "review_only" and result["eligible_for_evolver"] is False
    assert len(result["iterations"]) == 36 and result["iterations"][25]["round"] == 27
    space = result["search_space"]
    assert space == json.loads(raw)["search_space"]
    assert Counter(o["status"] for d in space["dimensions"] for o in d["options"]) == {
        "tried": 20, "pruned": 1, "untried": 1,
    }
    assert all("observations" not in row for row in result["iterations"])


def test_retained_fixture_no_delivery_by_adjacency(tmp_path):
    root = build(tmp_path, runs=())
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    result = from_campaign(root)
    assert {f: f.read_bytes() for f in root.rglob("*") if f.is_file()} == before
    assert result["source"] == "simulated"
    rows = {r["context_id"]: r for r in result["retrievals"]}
    assert all(r["state"] == "verified" for r in rows.values())
    assert rows["collect"]["query"] is None and rows["collect"]["relevance"] == "launch"
    assert rows["catalog"]["query"] == "launch"
    assert sum(item["delivered"] for item in rows["collect"]["items"]) == 2
    assert not any(item["delivered"] for item in rows["catalog"]["items"])
    assert rows["capture"]["items"][-1]["declared_used"] is True
    assert rows["capture"]["items"][-1]["delivered"] is False
    assert "Synthetic launch guidance." not in json.dumps(result)


def capture(root, name, action, *, revision="v1", link="knowledge/find.json"):
    context = {"ref": "package:graphs", "revision": revision}
    request = {"query": "launch overhead"}
    resources = []
    if action == "read":
        request["search_ref"] = link
        secret = "private-sentinel"
        resources = [{**context, "omissions": [], "resources": [{
            "path": "SKILL.md", "content": secret,
            "sha256": hashlib.sha256(secret.encode()).hexdigest(),
        }]}]
    document = prepare_capture(
        campaign_id="camp", context_id=name, request=request, selection={},
        retrieval={"entrypoint": action, "schema_version": 1},
        items=[{**context, "title": "Graph capture", "body": "private-sentinel"}],
        omissions=[], contexts=resources, context_omissions=[],
        context_budget=None, context_bytes_used=0 if not resources else len(secret),
        assembled_text=assemble_context_text(resources),
    )
    return store_capture(root, document)


def save(root, log):
    source = root / "input.json"
    source.write_text(json.dumps(log), encoding="utf-8")
    return record_log(root, source)[0]


def scoped(root, **read_options):
    create_campaign(root, "camp")
    _, find_sha = capture(root, "find", "find")
    _, read_sha = capture(root, "read", "read", **read_options)
    log = log_document(find_sha)
    # Intentionally reversed. Only the exact search reference binds a read.
    find = {**log["knowledge"][0], "context_id": "find", "used_refs": []}
    read = {**find, "context_id": "read", "sha256": read_sha, "used_refs": ["package:graphs"]}
    log["knowledge"] = [read, find]
    step = log["iterations"][0]
    step.update(context_ids=["read"], observations=["private-sentinel"])
    step["candidates"].append({"candidate_id": "alt", "option_ids": ["launch.fuse"],
                               "why": "Other route", "expected": "Lower launch overhead"})
    save(root, log)
    return log


def test_exact_scoped_read_multicandidate_and_no_assumed_inheritance(tmp_path):
    log = scoped(tmp_path)
    result = from_campaign(tmp_path)
    assert result["source"] == "campaign"
    read, find = result["retrievals"]
    assert read["search_context_id"] == find["context_id"] == "find"
    assert read["items"][0]["delivered"] and read["items"][0]["declared_used"]
    assert not find["items"][0]["delivered"] and not find["items"][0]["declared_used"]
    one, two = result["iterations"]
    assert one["candidates"] == log["iterations"][0]["candidates"]
    assert one["decision"]["candidate_id"] == "a"
    assert "context_ids" not in two and two["knowledge_refs"] == []
    assert "private-sentinel" not in json.dumps(result)


@pytest.mark.parametrize("options", [{"revision": "v2"}, {"link": "knowledge/other.json"}])
def test_mismatched_read_never_exposes_items(tmp_path, options):
    scoped(tmp_path, **options)
    read, find = from_campaign(tmp_path)["retrievals"]
    assert read["state"] == "search_binding_mismatch"
    assert read["query"] is None and not read["items"]
    assert find["state"] == "verified" and not find["items"][0]["delivered"]


def test_tampered_find_cannot_supply_read_or_fall_back_to_prior_log(tmp_path):
    log = scoped(tmp_path)
    log["goal"]["statement"] = "Latest goal"
    latest = save(tmp_path, log)
    with (tmp_path / "knowledge/find.json").open("ab") as stream:
        stream.write(b" ")
    review = from_campaign(tmp_path)
    assert review["goal"] == "Latest goal"
    assert [r["state"] for r in review["retrievals"]] == [
        "search_binding_mismatch", "hash_mismatch",
    ]
    assert all(not r["items"] and r["query"] is None for r in review["retrievals"])
    latest.write_bytes(latest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="latest_hash_mismatch"):
        from_campaign(tmp_path)


def test_capture_identity_and_log_pin_required(tmp_path):
    scoped(tmp_path)
    log, _, _ = read_latest_log(tmp_path)
    raw = (tmp_path / "knowledge/read.json").read_bytes()
    log["knowledge"][1]["sha256"] = hashlib.sha256(raw).hexdigest()
    rows = from_log(log, retrievals=[("find", raw)])["retrievals"]
    assert [r["state"] for r in rows] == ["not_provided", "identity_mismatch"]
    assert all(not r["items"] for r in rows)
    with pytest.raises(ValueError, match="duplicate"):
        from_log(log, retrievals=[("read", raw), ("read", raw)])
    del log["knowledge"][0]["sha256"]
    with pytest.raises(ValueError, match="optimization-log"):
        from_log(log)
    (tmp_path / "campaign.json").write_text(json.dumps({"campaign_id": "another"}))
    with pytest.raises(ValueError, match="identity mismatch"):
        from_campaign(tmp_path)


def test_ambiguous_round_and_unreviewed_text_rejected():
    log = log_document("1" * 64)
    row = log["iterations"][0]
    row["candidates"].append(dict(row["candidates"][0]))
    with pytest.raises(ValueError, match="Ambiguous"):
        from_log(log)
    row["candidates"].pop()
    row["decision"]["candidate_id"] = "another"
    with pytest.raises(ValueError, match="invalid candidate"):
        from_log(log)
    log["reviewed_by_caller"] = False
    with pytest.raises(ValueError, match="optimization-log"):
        from_log(log)


def test_duplicate_pin_withholds_capture_and_its_dependent_read(tmp_path):
    log = scoped(tmp_path)
    path = tmp_path / "knowledge/find.json"
    doc = json.loads(path.read_bytes())
    doc["items"].append({**doc["items"][0], "revision": "v2"})
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    log["knowledge"][1]["sha256"] = hashlib.sha256(raw).hexdigest()
    save(tmp_path, log)
    read, find = from_campaign(tmp_path)["retrievals"]
    assert find["state"] == "ambiguous" and not find["items"]
    assert read["state"] == "search_binding_mismatch" and not read["items"]


def test_private_extensions_rejected_or_omitted_without_disclosing_names(tmp_path):
    log = scoped(tmp_path)
    log["goal"]["statement"] = "Review password=private-sentinel"
    log["knowledge"][1]["rejected_refs"] = [{"ref": "package:graphs", "reason": "Too costly"}]
    log["search_space"].update(state="redacted", missing_reason="Not public")
    log["iterations"][0]["candidates"][0]["option_ids"] = ["private-sentinel"]
    save(tmp_path, log)
    result = from_campaign(tmp_path)
    assert result["search_space"]["dimensions"] == []
    assert result["retrievals"][1]["items"][0]["rejected_reason"] == "Too costly"
    assert "private-sentinel" not in json.dumps(result)
    with pytest.raises(ValueError, match="raw capture"):
        from_log(log, retrievals=[{"state": "verified", "context_id": "read"}])
    log["iterations"][0]["candidates"][0]["measured"] = {"timing": 100}
    with pytest.raises(ValueError, match="optimization-log"):
        from_log(log)


def test_reference_cannot_follow_symlink_or_read_extra_capture(tmp_path):
    scoped(tmp_path)
    path = tmp_path / "knowledge/find.json"
    original = tmp_path / "knowledge/not-in-log.json"
    path.rename(original)
    try:
        path.symlink_to(original)
    except OSError:
        pytest.skip("Symlinks are unavailable")
    rows = from_campaign(tmp_path)["retrievals"]
    assert len(rows) == 2 and rows[1]["state"] == "unsafe_path"
    assert not any(row["items"] for row in rows)


@pytest.mark.parametrize("change", ["ref", "revision", "body"])
def test_bad_read_binding_or_body_fails_even_after_repin(tmp_path, change):
    log = scoped(tmp_path)
    path = tmp_path / "knowledge/read.json"
    doc = json.loads(path.read_bytes())
    if change == "body":
        doc["contexts"][0]["resources"][0]["content"] = "private-changed"
    else:
        doc["request"][change] = "private-changed"
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    log["knowledge"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    save(tmp_path, log)
    read, find = from_campaign(tmp_path)["retrievals"]
    assert read["state"] == ("resource_hash_mismatch" if change == "body" else "identity_mismatch")
    assert read["items"] == [] and read["query"] is None
    assert find["state"] == "verified"
