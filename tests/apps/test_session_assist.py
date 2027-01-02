import json
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Event, Thread
from zipfile import ZipFile

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.integrations import session_assist
from inferrsi.harness.manager import consult_session
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_optimization_session import session as session
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start
from tests.fixtures.diagnosis import diagnosis_args
from tests.fixtures.service_reuse import call
from tests.fixtures.service_reuse import campaign as campaign
from tests.knowledge.test_atomic_casebooks import install_cases
from tests.knowledge.test_atomic_casebooks import originals as originals


@pytest.fixture
def assist(monkeypatch, capsys):
    def run(session, question, *, provider):
        def make_provider(**_):
            return lambda stage, payload, *, deadline: provider(stage, payload)

        monkeypatch.setattr(session_assist, "make_provider", make_provider)
        args = ["session", "assist", "knowledge", "--advice", "--session", str(session),
                "--question", question]
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)
    return run


def test_direct_client_needs_no_provider():
    assert consult_session(None, "Which source?") == {"status": "disabled"}


@pytest.mark.parametrize("options", [[], ["--limit", "3"]], ids=["default", "explicit"])
def test_knowledge_assistant_uses_find_limit(session, monkeypatch, capsys, options):
    query = "inference"
    assert main(["find", query, "--session", str(session), "--no-external",
                 *(options or ["--limit", "20"])]) == 0
    hits = [hit for hit in json.loads(capsys.readouterr().out)["items"] if hit.get("read_args")]
    assert len(hits) == (3 if options else 20)
    stages = []

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        if stage == "query":
            return query
        if stage == "select":
            assert payload["hits"] == [{"title": h["title"][:256],
                                        "summary": (h.get("summary") or "")[:512]} for h in hits]
            return len(hits) - 1
        return {"excerpt": 0, "quote": payload["excerpts"][0][:10], "suggestion": "Read on."}

    monkeypatch.setattr(session_assist, "make_provider", lambda **kwargs: provider)
    assert main(["session", "assist", "knowledge", "--advice", "--session", str(session),
                 "--question", "Which source?", *options]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["citation"]["revision"] == hits[-1]["revision"]
    assert stages == ["query", "select", "advise"]


def test_default_returns_five_pinned_hits_from_three_finds(session, monkeypatch, capsys):
    from inferrsi.apps import cli

    queries = ["inference", "cache", "kernel"]
    results = []
    find = cli._session_find

    def observe(args):
        assert args.limit == 20 and args.query == queries[len(results)]
        result = find(args)
        results.append(result)
        return result

    monkeypatch.setattr(cli, "_session_find", observe)
    expected = []

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            assert not results
            return queries
        assert stage == "shortlist" and len(results) == 3
        unique = {}
        for result in results:
            for hit in result["items"]:
                if hit.get("read_args"):
                    key = (hit["authority"], hit["kind"], hit["id"], hit["revision"])
                    unique.setdefault(key, hit)
        picks = list(range(len(unique) - 1, len(unique) - 6, -1))
        assert len(payload["hits"]) == len(unique)
        assert payload["count"] == 5
        for i in picks:
            hit = list(unique.values())[i]
            assert payload["hits"][i]["index"] == i
            expected.append(hit["read_args"])
        return picks

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert main(["session", "assist", "knowledge", "--session", str(session),
                 "--question", "Which sources should I read?"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["status"] == "shortlist"
    assert answer["references"] == [r["reference"] for r in results]
    assert [hit["read_args"] for hit in answer["items"]] == expected
    assert main(expected[0]) == 0


@pytest.mark.parametrize("picks", [[], [0, 0], [0, 2], [True, 0]])
def test_shortlist_rejects_invalid_picks(picks):
    from inferrsi.harness.manager._session_assist import _shortlist

    hits = [{"kind": "record", "id": k, "title": k, "read_args": ["read", k]} for k in ("a", "b")]
    def find(root, query):
        return {"reference": query, "items": hits}

    def provider(stage, payload):
        return ["a", "b", "c"] if stage == "plan" else picks

    with pytest.raises(ValueError, match="Expected 2 distinct"):
        _shortlist(None, "What should I read?", provider, find, lambda: None)


def test_no_readable_hits_skips_ranking():
    from inferrsi.harness.manager._session_assist import _shortlist

    def provider(stage, payload):
        assert stage == "plan"
        return ["a", "b", "c"]

    def find(root, query):
        return {"reference": query, "items": [{"id": "hidden"}]}

    result = _shortlist(None, "What should I read?", provider, find, lambda: None)
    assert result == {"status": "shortlist", "references": ["a", "b", "c"], "items": []}


@pytest.mark.parametrize("plan", [["a"], ["a", "b", " C ", "d"], ["A", " a ", "b"],
                                  ["a", "b", " "], ["a", "b", "x" * 513]])
def test_invalid_plan_creates_no_find_receipts(session, monkeypatch, capsys, plan):
    from inferrsi.apps import cli

    monkeypatch.setattr(cli, "_session_find", lambda *_: pytest.fail("invalid plan reached Find"))
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: lambda *a, **k: plan)
    with pytest.raises(SystemExit):
        main(["session", "assist", "knowledge", "--session", str(session), "--question", "Why?"])
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(("limit", "message"), [("0", "positive integer"), ("21", "at most 20")])
def test_invalid_knowledge_limit_rejected_before_model_call(capsys, limit, message):
    with pytest.raises(SystemExit) as error:
        main(["session", "assist", "knowledge", "--session", ".", "--question", "Why?",
              "--limit", limit])
    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
@pytest.mark.parametrize("mapped", [False, True], ids=["preview-only", "three-reads"])
def test_ripgrep_read_budget_from_receipts(session, monkeypatch, capsys, mapped):
    from inferrsi.apps import cli
    from inferrsi.knowledge.atomic import _ripgrep

    queries = ["inference", "inferen", "infer"]
    if not mapped:
        # Exercise the real scan and session receipts, failing only the offset mapping.
        def unmappable(*args):
            raise ValueError("Invalid ripgrep match offset")

        monkeypatch.setattr(_ripgrep, "match_read_start", unmappable)
        monkeypatch.setattr(cli, "_session_read", lambda *_: pytest.fail("unexpected Read"))

    def provider(stage, payload, *, deadline):
        if stage == "literal":
            return queries[len(payload["searches"])]
        if stage == "open_hit":
            assert mapped
            return 0
        assert stage == "shortlist"
        if not mapped:
            assert all("excerpt" not in m for h in payload["hits"] for m in h["matches"])
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert main(["session", "assist", "knowledge", "--session", str(session), "--limit", "2",
                 "--search-mode", "ripgrep", "--question", "Which sources?"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] and len(result["references"]) == 3
    for ref, query in zip(result["references"], queries, strict=True):
        search = read_retained(session, ref)
        assert search["request"]["query"] == query
        assert search["request"]["search_mode"] == "ripgrep"
        assert search["selection"]["method"] == "ripgrep-literal-v1"
        assert search["items"] and search["context_bytes_used"] == 0
        if not mapped:
            assert all("match_read_start" not in hit for hit in search["items"])

    reads = result["read_references"]
    assert len(reads) == (3 if mapped else 0)
    total = 0
    for i, ref in enumerate(reads):
        delivery = read_retained(session, ref)
        assert delivery["request"]["search_ref"] == result["references"][i]["path"]
        context, = delivery["contexts"]
        resource, = context["resources"]
        size = len(resource["content"].encode("utf-8"))
        assert 0 < size == delivery["context_bytes_used"] <= 1024
        total += size
    assert total <= 3 * 1024


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_ripgrep_shortlist_records_unranked_searches_and_pinned_reads(session, monkeypatch, capsys):
    from inferrsi.knowledge.atomic import knowledge_find, ranking_replay

    queries = ["inference", "inferen", "no-such-identifier-9805ed"]
    stages = []

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        hits = payload["hits"]
        if stage == "open_hit":
            assert hits and all(set(h) == {"title", "summary"} for h in hits)
            return 0
        if stage == "literal":
            prior = payload["searches"]
            assert payload["remaining"] == 3 - len(prior)
            assert [s["literal"] for s in prior] == queries[:len(prior)]
            if not prior:
                assert hits == []
                return queries[0]
            assert prior[0]["truncated"] and prior[0]["matched"] > 2
            assert len(hits) == 2
            assert all(set(hit) == {"title", "summary", "matches"} for hit in hits)
            opened = [h["matches"][0] for h in hits if "excerpt" in h["matches"][0]]
            assert len(opened) == 1 and opened[0]["literal"] == queries[0]
            snippet = opened[0]["excerpt"].lower()
            # Derive the second literal from the pinned first-round Read.
            if len(prior) == 1:
                return snippet[snippet.index("inference"):][:7]
            return queries[2]
        assert stage == "shortlist"
        assert all(set(hit) == {"title", "summary", "index", "matches"} for hit in hits)
        assert [m["literal"] for m in hits[0]["matches"]] == queries[:2]
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    monkeypatch.setattr(knowledge_find, "rank", lambda *a: pytest.fail("unexpected Find ranking"))
    assert main(["session", "assist", "knowledge", "--session", str(session), "--limit", "2",
                 "--search-mode", "ripgrep", "--question", "Which sources should I read?"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert stages == ["literal", "open_hit", "literal", "open_hit", "literal", "shortlist"]
    assert result["search_mode"] == "ripgrep" and len(result["references"]) == 3
    for ref, query in zip(result["references"], queries, strict=True):
        receipt = read_retained(session, ref)
        assert receipt["request"]["query"] == query
        assert ref["kind"] == "knowledge_search"
        assert receipt["contexts"] == [] and receipt["context_bytes_used"] == 0
        assert "match_snippet" not in json.dumps(receipt)
        assert receipt["request"]["external_source"] == "none"
        assert receipt["selection"]["method"] == "ripgrep-literal-v1"
        assert receipt["selection"]["ranking_applied"] is False
        with pytest.raises(ValueError, match="unranked ripgrep"):
            ranking_replay.verify_replay({}, receipt, knowledge_find.Corpus([]))
        display = receipt["retrieval"]["display"]
        assert display["truncated"] is (display["matched"] > 2)
        assert len(receipt["items"]) == min(2, display["matched"])
    assert receipt["retrieval"]["display"]["no_match"]
    assert len(result["read_references"]) == 2
    for i, ref in enumerate(result["read_references"]):
        delivery = read_retained(session, ref)
        assert ref["kind"] == "delivered_context"
        assert delivery["request"]["search_ref"] == result["references"][i]["path"]
        assert delivery["request"]["byte_range"][1] == 1024
        assert 0 < delivery["context_bytes_used"] <= 1024
        body = delivery["contexts"][0]["resources"][0]["content"]
        assert queries[i] in body.lower()
        assert body not in json.dumps(read_retained(session, result["references"][i]))
    hit = result["items"][0]
    assert "match_snippet" not in hit and "score" not in hit
    assert hit["revision"] in hit["read_args"]
    assert result["references"][0]["path"] in hit["read_args"]
    assert main(hit["read_args"]) == 0


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_ripgrep_recovers_from_miss_then_stops_and_ranks_five(session, monkeypatch, capsys):
    state = json.loads((session / "state.json").read_bytes())
    plan = json.loads((session / "plan.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    monkeypatch.setattr(time, "time", lambda: cutoff - 60)
    stages, deadlines = [], []

    def capture(argv, *, stage, data, cwd, deadline):
        stages.append(stage)
        deadlines.append(deadline)
        payload = json.loads(data.split("\n", 1)[1])
        if stage == "shortlist":
            assert len(payload["hits"]) == 12 and payload["count"] == 5
            action = [4, 3, 2, 1, 0]
        elif stage == "open_hit":
            assert payload["hits"]
            action = None
        else:
            assert stage == "literal"
            previous = payload["searches"]
            if not previous:
                action = "no-such-identifier-9805ed"
            elif len(previous) == 1:
                assert previous[0]["matched"] == 0 and not payload["hits"]
                action = "inference"
            else:
                assert len(payload["hits"]) == 12 and previous[1]["truncated"]
                assert all(h["matches"] == [{"literal": "inference"}] for h in payload["hits"])
                action = None
        (cwd / "reply.json").write_text(json.dumps({"action": action}))
        return ""

    monkeypatch.setattr(session_assist, "_run_until", capture)
    assert main(["session", "assist", "knowledge", "--session", str(session),
                 "--search-mode", "ripgrep", "--question", "Which documents?"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert stages == ["literal", "literal", "open_hit", "literal", "shortlist"]
    assert result["read_references"] == []
    assert len(result["references"]) == 2
    receipt = read_retained(session, result["references"][1])
    assert receipt["request"]["limit"] == 12
    assert [h["id"] for h in result["items"]] == [h["id"] for h in receipt["items"][4::-1]]
    assert len(set(deadlines)) == 1


def test_ripgrep_no_readable_hits_skips_ranking_and_withholds_text():
    from inferrsi.harness.manager._session_assist import _ripgrep_shortlist

    def provider(stage, payload):
        assert stage == "literal" and not payload["hits"]
        return str(payload["remaining"])

    def find(root, query, *, search_mode):
        assert search_mode == "ripgrep"
        return {"reference": query, "matched": 1, "truncated": False,
                "items": [{"id": "hidden", "match_snippet": "private"}]}

    result = _ripgrep_shortlist(None, "Which?", provider, find, lambda: None, read=None)
    assert result == {"status": "shortlist", "references": ["3", "2", "1"], "items": [],
                      "read_references": []}


@pytest.mark.parametrize("invalid", [None, "", "中" * 171, "a\0b", "a\rb", ["A", "B"]])
def test_ripgrep_rejects_invalid_first_action(invalid):
    from inferrsi.harness.manager._session_assist import _ripgrep_shortlist

    with pytest.raises(ValueError):
        _ripgrep_shortlist(None, "Which?", lambda *_: invalid,
                            lambda *a, **k: pytest.fail("unexpected search"),
                            lambda: None, read=None)


def test_ripgrep_rejects_a_repeated_literal_before_searching_again():
    from inferrsi.harness.manager._session_assist import _ripgrep_shortlist

    calls = []

    def find(root, query, *, search_mode):
        calls.append(query)
        return {"reference": query, "matched": 0, "truncated": False, "items": []}

    actions = iter(["attention", " ATTENTION "])
    with pytest.raises(ValueError, match="new search literal"):
        _ripgrep_shortlist(None, "Which?", lambda *_: next(actions), find, lambda: None,
                            read=None)
    assert calls == ["attention"]


@pytest.mark.parametrize("choice", [False, -1, 1, "0"])
def test_ripgrep_rejects_unlisted_reads(choice):
    from inferrsi.harness.manager._session_assist import _ripgrep_shortlist

    def find(*args, **kwargs):
        return {"matched": 1, "truncated": False, "reference": {"path": "search"},
                "items": [{"id": "one", "kind": "skill", "title": "one", "read_args": ["read"],
                           "match_read_start": 3}]}

    def provider(stage, payload):
        return "name" if stage == "literal" else choice

    with pytest.raises(ValueError, match="Read choice"):
        _ripgrep_shortlist(None, "Which?", provider, find, lambda: None,
                           read=lambda *_: pytest.fail("invalid choice triggered a Read"))


def test_ripgrep_metadata_only_hit_cannot_trigger_an_excerpt():
    from inferrsi.harness.manager._session_assist import _ripgrep_shortlist

    def find(*args, **kwargs):
        return {"matched": 1, "truncated": False, "reference": {"path": "search"},
                "items": [{"id": "one", "kind": "record", "title": "one",
                           "summary": "allowed", "read_args": ["read"]}]}

    def provider(stage, payload):
        assert stage in ("literal", "shortlist")
        if not payload["hits"]:
            return "needle"
        assert payload["hits"][0]["summary"] == "allowed"
        assert payload["hits"][0]["matches"] == [{"literal": "needle"}]
        return None if stage == "literal" else [0]

    result = _ripgrep_shortlist(None, "Which?", provider, find, lambda: None,
                                 read=lambda *_: pytest.fail("unmapped body was read"))
    assert result["items"][0]["id"] == "one" and not result["read_references"]


@pytest.mark.parametrize("wrong", ["search", "revision", "digest", "range", "oversize"])
def test_ripgrep_rejects_mismatched_read_delivery(monkeypatch, wrong):
    import hashlib

    from inferrsi.harness.manager import _session_assist as manager

    content = "x" * (1025 if wrong == "oversize" else 1024)
    hit = {"ref": "skill", "revision": "v1", "body_resource": "SKILL.md",
           "read_args": ["read", "skill"], "match_read_start": 33}
    resource = {"path": "SKILL.md", "content": content, "content_range": {"start": 33},
                "sha256": hashlib.sha256(content.encode()).hexdigest()}
    context = {"ref": "skill", "revision": "v1", "resources": [resource]}
    request = {"search_ref": "registered", "byte_range": [33, 1024]}
    if wrong == "search":
        request["search_ref"] = "another search"
    if wrong == "revision":
        context["revision"] = "v2"
    if wrong == "digest":
        resource["sha256"] = "0" * 64
    if wrong == "range":
        request["byte_range"] = [0, 1024]

    def read(args):
        assert args == ["read", "skill", "--byte-range", "33", "1024"]
        return {"reference": {"kind": "delivered_context"}}

    monkeypatch.setattr(manager.knowledge_capture, "read_retained", lambda *_: {
        "request": request, "contexts": [context], "context_bytes_used": len(content),
    })
    with pytest.raises(ValueError, match="pinned search hit"):
        manager._read_match(None, hit, {"path": "registered"}, read)


def test_missing_ripgrep_fails_before_starting_the_model(monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda *_: None)
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: pytest.fail("model started"))
    with pytest.raises(SystemExit):
        main(["session", "assist", "knowledge", "--session", ".", "--question", "Which?",
              "--search-mode", "ripgrep"])
    assert "Install ripgrep" in capsys.readouterr().err


def test_ripgrep_validates_literal_before_any_search(monkeypatch, session, capsys):
    from inferrsi.apps import cli

    monkeypatch.setattr(shutil, "which", lambda *_: "rg")
    monkeypatch.setattr(cli, "_session_find", lambda *a, **k: pytest.fail("unexpected search"))
    monkeypatch.setattr(session_assist, "make_provider",
                        lambda **_: lambda *a, **k: "three\nfour")
    argv = ["session", "assist", "knowledge", "--session", str(session),
            "--search-mode", "ripgrep", "--question", "Why?"]
    with pytest.raises(SystemExit):
        main(argv)
    assert "single-line" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*argv, "--advice"])
    assert "--advice" in capsys.readouterr().err


@pytest.mark.parametrize("roots", [(), ("origin-state", "sources")], ids=["single", "shared"])
def test_advice_delivers_the_selected_case_finding_with_limits(
        session, assist, originals, tmp_path, monkeypatch, roots):
    from inferrsi.knowledge.atomic_generation import InstalledGeneration

    installed = install_cases(tmp_path, originals, extra_roots=roots)
    monkeypatch.setattr(InstalledGeneration, "from_package", lambda **kw: installed)
    quote = "No cross-device or HTTP-serving qualification"

    def provider(stage, payload):
        if stage == "query":
            return "fusion attention precise"
        if stage == "select":
            return next(i for i, hit in enumerate(payload["hits"])
                        if hit["title"] == "qwen-ascend-rejected-directions")
        excerpts = payload["excerpts"]
        assert len(excerpts) == 3
        assert all(len(body.encode()) <= 4096 for body in excerpts)
        assert any("910B1" in body and "1280x704" in body for body in excerpts)
        assert any("Qualify fusion attention" in body and "no_gain" in body for body in excerpts)
        index = next(i for i, body in enumerate(excerpts) if quote in body)
        return {"excerpt": index, "quote": quote, "suggestion": "Check the execution route."}

    cite = assist(session, "Which observation applies?", provider=provider)["citation"]
    capture = read_retained(session, cite["receipt"])
    delivered = capture["selection"]["delivered"]
    assert len(delivered) == 5
    assert sum(len(atom["paths"]) > 1 for atom in delivered) == len(roots)
    resource, = [r for ctx in capture["contexts"] for r in ctx["resources"]
                 if ctx["ref"] == cite["ref"] and ctx["revision"] == cite["revision"]
                 and r["path"] == cite["resource"]]
    assert resource["content"].encode()[cite["start_byte"]:cite["end_byte"]] == quote.encode()


def test_research_returns_a_quote_from_the_scoped_read(session, assist):
    stages = []

    def provider(stage, payload):
        stages.append(stage)
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            assert payload["hits"] and "read_args" not in payload["hits"][0]
            return 0
        excerpt = payload["excerpts"][0].strip()[:40]
        return {"excerpt": 0, "quote": excerpt, "suggestion": "Inspect this source."}

    result = assist(session, "Where is CPU quota documented?", provider=provider)
    assert stages == ["query", "select", "advise"]
    cite = result["citation"]
    capture = read_retained(session, cite["receipt"])
    resource = next(r for ctx in capture["contexts"] for r in ctx["resources"]
                    if ctx["ref"] == cite["ref"] and ctx["revision"] == cite["revision"]
                    and r["path"] == cite["resource"])
    raw = resource["content"].encode()
    assert raw[cite["start_byte"]:cite["end_byte"]] == cite["quote"].encode()
    assert capture["diagnosis_binding"]["diagnosis_id"] == result["scope"]["diagnosis_id"]


@pytest.mark.parametrize("schema", [3, 5], ids=["legacy-service", "attempt-service"])
def test_service_rejected_before_provider(schema, campaign, tmp_path, monkeypatch, capsys):
    if schema == 3:
        sample = "service-blocked-pending"
        archive = Path(__file__).parents[1] / "fixtures/optimization-session/rfc-766-freeze"
        with ZipFile(archive / "samples.zip") as frozen:
            members = [name for name in frozen.namelist() if name.startswith(sample + "/")]
            frozen.extractall(tmp_path, members)
        root = tmp_path / sample
    else:
        call(campaign, "start")
        root = campaign["root"]
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["schema_version"] == schema

    def unexpected_call(*args, **kwargs):
        pytest.fail("Service consultation called the model")

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: unexpected_call)
    with pytest.raises(SystemExit) as error:
        main(["session", "assist", "knowledge", "--session", str(root), "--question", "Search?"])
    assert error.value.code == 2
    assert "Assistant prototype requires an ordinary session" in capsys.readouterr().err


def test_project_knowledge_off_rejects_before_query(project, capsys, assist):
    start(project, capsys, extra=("--knowledge", "off"))
    with pytest.raises(SystemExit) as error:
        assist(project[3], "Search?", provider=lambda *_: pytest.fail("called"))
    assert error.value.code == 2
    assert "disabled by the frozen condition" in capsys.readouterr().err


def test_research_refuses_an_unlisted_hit(session, capsys, assist):
    def provider(stage, payload):
        return "cgroupv2" if stage == "query" else -1

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=provider)
    assert error.value.code == 2
    assert "Unknown search hit" in capsys.readouterr().err


def test_knowledge_refuses_a_quote_absent_from_the_pinned_read(session, capsys, assist):
    def fabricate(stage, payload):
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            return 0
        quote = "A fabricated sentence about this specific device."
        assert payload["excerpts"] and all(quote not in text for text in payload["excerpts"])
        return {"excerpt": 0, "quote": quote, "suggestion": "Inspect the device."}

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=fabricate)
    assert error.value.code == 2
    assert "not in the delivered excerpt" in capsys.readouterr().err


def test_knowledge_rechecks_diagnosis_after_advice(session, capsys, assist):
    def change_diagnosis(stage, payload):
        if stage == "query":
            return "cgroupv2"
        if stage == "select":
            return 0
        quote = payload["excerpts"][0].strip()[:40]
        assert main(diagnosis_args(session, "benchmarks", "session")) == 0
        assert json.loads(capsys.readouterr().out)["diagnosis"]
        return {"excerpt": 0, "quote": quote, "suggestion": "Read this source."}

    with pytest.raises(SystemExit) as error:
        assist(session, "Which source?", provider=change_diagnosis)
    assert error.value.code == 2
    assert "scope changed" in capsys.readouterr().err


@pytest.mark.parametrize(("options", "model", "effort"), [
    ([], "gpt-6.2-sol", "high"),
    (["--model", "other-codex-model"], "other-codex-model", None),
    (["--model", "other-codex-model", "--effort", "low"], "other-codex-model", "low"),
])
def test_cli_selects_codex_model(session, capsys, monkeypatch, options, model, effort):
    actions = iter(["cgroupv2", None])

    def fake_run(args, *, cwd, deadline, **kwargs):
        assert 0 < deadline - time.monotonic() <= 180
        assert args[args.index("--model") + 1] == model
        settings = [arg for arg in args if arg.startswith("model_reasoning_effort=")]
        expected = [] if effort is None else ["model_reasoning_effort=" + json.dumps(effort)]
        assert settings == expected
        (cwd / "reply.json").write_text(json.dumps({"action": next(actions)}), encoding="utf-8")
        return ""

    monkeypatch.setattr(session_assist, "_run_until", fake_run)
    assert main(["session", "assist", "knowledge", "--advice", "--session", str(session),
                 "--question", "Why?", *options]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "no_evidence"


@pytest.mark.parametrize("stage", ["query", "select", "advise"])
@pytest.mark.parametrize("invalid_source", ["event", "reply"])
def test_codex_invalid_json_reports_stage(monkeypatch, stage, invalid_source):
    def emit_events(args, *, cwd, **kwargs):
        reply = "{" if invalid_source == "reply" else '{"action": null}'
        (cwd / "reply.json").write_text(reply, encoding="utf-8")
        return "{" if invalid_source == "event" else '{"type": "turn.completed"}'

    monkeypatch.setattr(session_assist, "_run_until", emit_events)
    with pytest.raises(ValueError, match=rf"Invalid JSON.*{stage}.*line 1 column"):
        session_assist.make_provider()(stage, {}, deadline=time.monotonic() + 10)


def test_codex_jsonl_preserves_unicode_line_separator_in_quote(monkeypatch):
    quote = "first sample\u2028second sample"
    advice = {"excerpt": 0, "quote": quote, "suggestion": "Compare the samples."}

    def emit_events(args, *, cwd, **kwargs):
        reply = json.dumps({"action": advice}, ensure_ascii=False)
        (cwd / "reply.json").write_text(reply, encoding="utf-8")
        event = {"item": {"type": "agent_message", "text": reply}}
        return json.dumps(event, ensure_ascii=False) + '\r\n\r\n{"type":"turn.completed"}\n'

    monkeypatch.setattr(session_assist, "_run_until", emit_events)
    provider = session_assist.make_provider()
    assert provider("advise", {"question": "Why?", "excerpts": [quote]},
                    deadline=time.monotonic() + 10) == advice


@pytest.mark.parametrize("effort", [None, "low"])
def test_cli_uses_compatible_endpoint_for_every_stage(effort, session, capsys):
    calls = []
    actions = iter(["cgroupv2", 0, None])

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers.get("Authorization"), body))
            content = json.dumps({"action": next(actions)})
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            args = ["session", "assist", "knowledge", "--advice", "--session", str(session),
                    "--question", "Why?",
                    "--provider-base-url", f"http://127.0.0.1:{server.server_port}/v1",
                    "--model", "my-deployed-model"]
            if effort:
                args.extend(["--effort", effort])
            assert main(args) == 0
        finally:
            server.shutdown()
            thread.join()
    assert json.loads(capsys.readouterr().out)["status"] == "no_evidence"
    assert len(calls) == 3
    for path, auth, body in calls:
        assert path == "/v1/chat/completions" and auth is None
        assert body["model"] == "my-deployed-model"
        assert body.get("reasoning_effort") == effort


def test_dot_inside_sequential_session(project, monkeypatch, capsys, assist):
    from tests.apps.test_project_optimization import approved_start, start_arguments

    root = project[3]
    guard = root.with_name("guard.json")
    guard.write_text('{"max_rounds_without_refresh": 1}')
    args = start_arguments(project, comparison=None,
                           extra=("--reference-guard", str(guard), "--knowledge", "on"))
    assert main(approved_start(args)) == 0
    assert main(["session", "baseline", "--session", str(root)]) == 0
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    monkeypatch.chdir(root)

    def abstain(stage, _):
        return "cgroupv2" if stage == "query" else None

    assert assist(".", "Why?", provider=abstain)["status"] == "no_evidence"


def test_knowledge_stages_share_the_pre_reserve_deadline(session, capsys, monkeypatch):
    state = json.loads((session / "state.json").read_bytes())
    plan = json.loads((session / "plan.json").read_bytes())
    cutoff = state["deadline"] - plan["final_reserve_seconds"]
    monkeypatch.setattr(time, "time", lambda: cutoff - 1)
    stages = []
    deadlines = []
    actions = iter(["cgroupv2", 0, None])

    def capture(argv, *, stage, cwd, deadline, **kwargs):
        stages.append(stage)
        deadlines.append(deadline)
        (cwd / "reply.json").write_text(json.dumps({"action": next(actions)}))
        return ""

    monkeypatch.setattr(session_assist, "_run_until", capture)
    before = time.monotonic()
    assert main(["session", "assist", "knowledge", "--advice", "--session", str(session),
                 "--question", "Which control?"]) == 0
    assert stages == ["query", "select", "advise"]
    assert len(set(deadlines)) == 1
    assert before + 1 <= deadlines[0] <= time.monotonic() + 1
    capsys.readouterr()


def test_slow_command_stops_at_deadline(tmp_path):
    with pytest.raises(ValueError, match="advise exceeded its deadline"):
        session_assist._run_until(
            [sys.executable, "-c", "import time; time.sleep(10)"], stage="advise", data="",
            cwd=tmp_path, deadline=time.monotonic() + 0.3,
        )


def test_http_deadline_includes_a_continuously_streaming_body():
    stop = Event()
    started = Event()

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            started.set()
            for _ in range(120):
                if stop.wait(0.05):
                    break
                try:
                    self.wfile.write(b" ")
                except OSError:
                    break

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.handle_request, daemon=True)
        thread.start()
        provider = session_assist.make_provider(
            base_url=f"http://127.0.0.1:{server.server_port}", model="test",
        )
        try:
            with pytest.raises(ValueError, match="advise exceeded its deadline"):
                provider("advise", {"question": "Why?", "excerpts": ["data"]},
                         deadline=time.monotonic() + 2)
            assert started.is_set()
        finally:
            stop.set()
            thread.join(timeout=2)


def test_compatible_endpoint_requires_explicit_model():
    with pytest.raises(ValueError, match="requires --model"):
        session_assist.make_provider(base_url="https://example.org/v1")
