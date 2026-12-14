"""Managed Find registers facts, while Read reopens and verifies the scoped decision."""

import json
import re
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.delivery.snapshot import Snapshot
from inferrsi.apps.views.capture_delivery import capture_event, portable_find_return
from inferrsi.apps.views.retrieval_projection import managed_knowledge
from inferrsi.apps.workflows import benchmark_compare
from inferrsi.apps.workflows.campaign import verify_capture
from inferrsi.harness.records import knowledge_capture
from inferrsi.knowledge.atomic import knowledge_operations, records
from inferrsi.knowledge.atomic.json import stable_json
from inferrsi.knowledge.atomic.library import InstalledKnowledge
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.knowledge.test_eligibility import END, NOW, TARGET
from tests.knowledge.test_installed_decisions import prepare


@pytest.fixture
def scoped(session, tmp_path, monkeypatch):
    library, request, basis = prepare(monkeypatch, retain=True)
    monkeypatch.setattr(InstalledKnowledge, "installed", classmethod(lambda cls, **_: library))
    clock = [NOW]
    for module in records, knowledge_operations:
        monkeypatch.setattr(module, "_now", lambda: clock[0])
    target = tmp_path / "conditions.json"
    target.write_bytes(stable_json(TARGET))
    find = ["find", "cache", "--limit", "1", "--backend", "ascend", "--purpose", "action",
            "--conditions", str(target), "--session", str(session)]
    return library, request, basis, clock, find


def run(args, capsys):
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def reject(args, capsys, session):
    before = (session / "state.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 2
    streams = capsys.readouterr()
    assert not streams.out and "unrecognized arguments" not in streams.err
    assert (session / "state.json").read_bytes() == before


def test_manual_capture_checks_the_same_sealed_decision(scoped, tmp_path, capsys):
    library, request, _, _, find = scoped
    root = tmp_path / "manual"
    root.mkdir()
    (root / "campaign.json").write_bytes(stable_json({"campaign_id": "manual"}))
    found = run([*find[:-1], str(root)], capsys)
    hit, = found["items"]
    assert hit["ref"] == request.ref
    opened = run(hit["read_args"], capsys)
    assert opened["knowledge_generation"] == library.generation
    saved = knowledge_capture.read_retained(root, opened["reference"])
    assert saved["assembled_text"].encode() == stable_json(opened["decision_view"])
    assert saved["contexts"][0]["decision_receipt"] == opened["decision_receipt"]


def test_legacy_capture_cannot_claim_unchecked_decision_content():
    context = {"ref": "r", "revision": "v", "resources": [], "omissions": []}
    doc = {
        "kind": knowledge_capture.CAPTURE_KIND, "schema_version": 1, "campaign_id": "a",
        "context_id": "b", "request": {}, "items": [], "omissions": [], "context_omissions": [],
        "assembled_text": "", "assembled_sha256": sha256(b"").hexdigest(), "contexts": [context],
    }
    assert verify_capture(stable_json(doc)) == (doc, "verified")
    for partial in (dict(doc, request={"mode": "decision_view"}),
                    dict(doc, items=[{"decision_receipt": {}}])):
        assert verify_capture(stable_json(partial)) == (None, "invalid_format")
    context.update(kind="decision_view", content="unchecked", decision_receipt={})
    doc.update(assembled_text="unchecked", assembled_sha256=sha256(b"unchecked").hexdigest())
    assert knowledge_capture.verify_capture(stable_json(doc)) == (None, "invalid_format")
    assert verify_capture(stable_json(doc)) == (None, "invalid_format")


def test_relocation_only_changes_the_session_of_a_matching_find(scoped, session, capsys):
    result = run(scoped[-1], capsys)
    hit, = result["items"]
    original = stable_json(result).decode()
    args = hit["read_args"]
    pos = args.index("--session") + 1
    assert args[pos] == str(session)
    args[pos] = "."
    assert portable_find_return(original) == stable_json(result).decode()
    args[pos] = str(session)
    args[args.index("--search-ref") + 1] = "different"
    edited = stable_json(result).decode()
    assert portable_find_return(edited) == edited


def test_read_rechecks_registered_target_and_captures_the_actual_bytes(
    scoped, session, capsys, tmp_path,
):
    library, request, basis, clock, find = scoped
    found = run(find, capsys)
    hit, = found["items"]
    assert hit["ref"] == request.ref and hit["revision"] == request.revision
    assert "material_ref" not in hit and "15.80%" not in repr(found)
    search = knowledge_capture.read_retained(session, found["reference"])
    raw = (session / found["reference"]["path"]).read_bytes()
    assert verify_capture(raw) == (search, "verified")
    assert search["request"]["decision"] == {"purpose": "action", "target": TARGET}
    receipt = hit["decision_receipt"]
    assert [i["id"] for i in receipt["delivered"]] == ["a", "b", "c"]
    assert {i["ref"] for i in receipt["sources"]} == {request.ref, basis}
    args = hit["read_args"]
    (tmp_path / "conditions.json").unlink()
    clock[0] = END
    read = run([*args, "--max-bytes", "65536"], capsys)
    saved = knowledge_capture.read_retained(session, read["reference"])
    assert read["decision_receipt"]["binding"] == receipt["binding"]
    assert read["decision_receipt"]["as_of"] != receipt["as_of"]
    assert read["knowledge_generation"] == library.generation
    assert [i["id"] for i in read["decision_view"]["items"]] == ["a", "c"]
    assert "15.80%" not in repr(saved) and "15.80%" not in repr(read)
    expected = stable_json(read["decision_view"])
    # Compare the same sealed revision. Adding retain changes the composition pin.
    direct = library.read(replace(request, max_bytes=65536))
    assert stable_json(direct["decision_view"]) == expected
    assert direct["decision_receipt"] == read["decision_receipt"]
    assert saved["context_budget"] == 65536 and saved["context_bytes_used"] == len(expected)
    context, = knowledge_capture.delivered_contexts(saved)
    assert context["content"].encode() == expected
    assert expected == saved["assembled_text"].encode()
    assert context["decision_receipt"] == read["decision_receipt"]
    assert sha256(expected).hexdigest() == read["decision_receipt"]["sha256"]
    assert verify_capture((session / read["reference"]["path"]).read_bytes()) == (saved, "verified")
    extra = saved["assembled_text"] + "\n15.80%"
    forged = dict(saved, assembled_text=extra, assembled_sha256=sha256(extra.encode()).hexdigest())
    assert verify_capture(stable_json(forged)) == (None, "invalid_format")
    context["decision_receipt"]["sha256"] = "0" * 64
    assert verify_capture(stable_json(saved)) == (None, "invalid_format")
    short = run([*args, "--max-bytes", "1"], capsys)
    assert short["status"] == "over_budget" and short["decision_view"] is None
    saved = knowledge_capture.read_retained(session, short["reference"])
    assert not saved["contexts"] and not saved["context_bytes_used"]
    assert saved["context_omissions"] == [{"ref": request.ref, "reason": "context_limit"}]
    assert not short["decision_receipt"]["delivered"]
    raw = (session / short["reference"]["path"]).read_bytes()
    assert verify_capture(raw) == (saved, "verified")
    assert verify_capture(stable_json(dict(saved, contexts=[None]))) == (None, "invalid_format")


def test_comparison_requires_the_frozen_decision_in_a_linked_read(scoped, session, capsys):
    _, request, _, clock, _ = scoped
    target = {"purpose": "action", "target": TARGET}
    requirement = {"query": "cache", "scenario": "diffusion.image_generation",
                   "ref": request.ref, "decision": target}
    manifest = {"backend": "ascend", "knowledge_delivery": requirement}
    unscoped = {k: v for k, v in requirement.items() if k != "decision"}
    with pytest.raises(ValueError, match="requires installed Knowledge and a decision target"):
        benchmark_compare._freeze_knowledge_delivery(
            {**manifest, "knowledge_delivery": unscoped}, "test-work",
        )
    with pytest.raises(ValueError, match="conflicts with decision target"):
        benchmark_compare._freeze_knowledge_delivery({**manifest, "backend": "cuda"}, "test-work")
    frozen = benchmark_compare._freeze_knowledge_delivery(manifest, "test-work")
    config = {**benchmark_compare.DEFAULT_CONFIG, "task_arguments": {"test-work": ""}}
    settings = {"knowledge_delivery": frozen, "evaluation_prefix": ""}
    plan = {"config": config, "knowledge_command": "find", "task_settings": {"test-work": settings}}
    trial = {"task": "test-work", "id": "test-work-on", "condition": "on",
             "knowledge_conditions_file": "conditions.json"}
    prompt = benchmark_compare._prompt(session.parent, plan, trial, session.parent)
    find = json.loads(re.search(r"Knowledge argv .*?: (\[.*\])\n", prompt).group(1))[4:]
    assert "whose ref equals " + request.ref in prompt
    find[find.index("--session") + 1] = str(session)
    clock[0] += timedelta(seconds=1)
    found = run(find, capsys)
    search = found["reference"]
    campaign = knowledge_capture.read_retained(session, search)["campaign_id"]
    args = next(hit["read_args"] for hit in found["items"] if hit["ref"] == request.ref)
    clock[0] += timedelta(seconds=1)
    read = run(args, capsys)
    receipt = read["reference"]
    size = len(stable_json(read["decision_view"]))

    def check(*refs, **changes):
        return benchmark_compare._card_delivery(
            Snapshot(session, "test"), campaign, refs, {**frozen, **changes},
        )

    report, gap = check(search, receipt)
    assert not gap and report["capture"] == receipt
    assert report["requests"][0]["delivered_bytes"] == size
    report, gap = check(search, receipt, receipt, context_bytes=size)
    assert "budget exceeded" in gap and report["requests"][0]["delivered_bytes"] == 2 * size
    assert check(search)[1] and check(receipt)[1]
    assert check(search, receipt, view_sha256="0" * 64)[1]
    assert check(search, receipt, decision={**target, "target": {}})[1]
    pin = frozen["decision_receipt"]
    other = {**pin, "binding": {**pin["binding"], "generation": "sha256:" + "0" * 64}}
    assert check(search, receipt, decision_receipt=other)[1]
    short = run([*args, "--max-bytes", "1"], capsys)
    assert "context budget omission" in check(search, short["reference"])[1]
    clock[0] = END
    expired = run(args, capsys)
    assert expired["decision_receipt"]["delivered"] != pin["delivered"]
    assert check(search, expired["reference"])[1]


def test_reject_self_consistent_forged_delivery(scoped, session, capsys, monkeypatch):
    _, _, _, _, find = scoped
    args = run(find, capsys)["items"][0]["read_args"]
    read_hit = knowledge_operations.KnowledgeReader.read_hit

    def forge(*args, **kwargs):
        display, context = read_hit(*args, **kwargs)
        display["decision_view"]["items"][0]["text"] = "forged at 15.80%"
        raw = stable_json(display["decision_view"])
        context.update(content=raw.decode(), content_bytes=len(raw))
        for record in display, context:
            record["decision_receipt"].update(bytes=len(raw), sha256=sha256(raw).hexdigest())
        return display, context

    monkeypatch.setattr(knowledge_operations.KnowledgeReader, "read_hit", forge)
    reject(args, capsys, session)


def test_audit_joins_exact_returns_and_distinguishes_visibility_from_preparation(
    scoped, session, capsys,
):
    _, request, _, clock, find = scoped

    def observe(args):
        assert main(args) == 0
        output = capsys.readouterr().out
        payload = json.loads(output)
        ref = payload["reference"]
        doc = knowledge_capture.read_retained(session, ref)
        captured = doc, ref["path"], ref["sha256"]

        def event(text):
            return capture_event(doc["context_id"], captured, return_chunks=[text], return_line=3)

        assert "delivery" not in event(output[:-12])
        return payload, event(output)["delivery"]

    found, visible = observe(find)
    assert visible["visible_refs"] == [request.ref]
    clock[0] = END
    args = found["items"][0]["read_args"]
    read, visible = observe(args)
    assert visible["visible_resources"] == [{"ref": request.ref, "path": "decision_view"}]
    short = run([*args, "--max-bytes", "1"], capsys)
    refs = json.loads((session / "state.json").read_bytes())["contexts"]
    queries, citations = managed_knowledge(session, refs)
    hit, = queries[0]["items"]
    assert hit["delivered"]
    assert hit["reads"] == [
        {"path": read["reference"]["path"], "resource": "decision_view"},
        {"path": short["reference"]["path"], "resource": None, "omission": "context_limit"},
    ]
    assert read["reference"]["path"] in citations
    assert short["reference"]["path"] not in citations
    assert "15.80%" not in repr(queries)


@pytest.mark.parametrize("tamper", [None, "facts", "raw", "display", "sources", "extra", "type"])
def test_delegation_binds_facts_and_allows_only_a_decision_read(
    scoped, session, capsys, tamper,
):
    _, _, _, clock, find = scoped
    ticket = run([*find, "--delegate-indexer"], capsys)["ticket"]
    tail = ["--session", str(session), "--ticket", ticket]
    run(["session", "indexer-ticket", "prepare", *tail], capsys)
    commit = ["session", "indexer-ticket", "commit", *tail]
    if tamper:
        path = session / "indexer-tickets" / ticket / "prepared.json"
        prepared = json.loads(path.read_bytes())
        context = prepared["context"]
        if tamper == "facts":
            for part in context, context["retrieval"]:
                part["request"]["decision"]["purpose"] = "effect"
        elif tamper == "display":
            context["retrieval"]["display"]["material_read_args"] = ["read", "forged"]
        elif tamper == "sources":
            context["items"][0]["decision_receipt"]["sources"] = []
        elif tamper in ("extra", "type"):
            visible = context["items"][0]["decision_receipt"]["delivered"][0]
            if tamper == "extra":
                visible["text"] = "15.80%"
            else:
                visible["id"] = {"material_read_args": ["read", "forged"]}
        else:
            context["items"][0]["material_read_args"] = ["read", "forged"]
        raw = knowledge_capture.capture_bytes(context)
        prepared["reference"]["sha256"] = sha256(raw).hexdigest()
        path.write_bytes(knowledge_capture.capture_bytes(prepared))
        reject(commit, capsys, session)
        return
    clock[0] = END
    committed = run(commit, capsys)
    assert committed == run(commit, capsys)
    ref = committed["reference"]
    search = knowledge_capture.read_retained(session, ref)
    hit, = knowledge_capture.scoped_response(search, ref, str(session))["items"]
    read = run(hit["read_args"], capsys)
    assert [i["id"] for i in read["decision_view"]["items"]] == ["a", "c"]
    assert "15.80%" not in repr(read)


def test_no_material_or_scope_overrides_and_no_generation_swap(scoped, session, capsys):
    library, _, _, _, find = scoped
    args = run(find, capsys)["items"][0]["read_args"]
    for change in (
        ["--material"], ["--resource", "record.json"], ["--byte-range", "0", "1"],
        ["--layer", "L3"], ["--purpose", "effect"], ["--store", "."],
        ["--revision", "other"], ["--max-bytes", "-1"],
    ):
        reject([*args, *change], capsys, session)
    library.source.generation = "different"
    reject(args, capsys, session)


def test_read_grant_alone_cannot_authorize_session_retention(
    scoped, monkeypatch, session, capsys,
):
    _, _, _, _, find = scoped
    library, _, _ = prepare(monkeypatch)
    monkeypatch.setattr(InstalledKnowledge, "installed", classmethod(lambda cls: library))
    assert not run(find, capsys)["items"]
    reject([*find, "--kinds", "skill"], capsys, session)
    monkeypatch.setattr(InstalledKnowledge, "installed", classmethod(lambda cls: None))
    reject(find, capsys, session)
