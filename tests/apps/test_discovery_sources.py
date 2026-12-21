"""Exercise each approved public provider through the same assistant and registry."""

import base64
import hashlib
import json
import socket
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from inferrsi.apps import cli
from inferrsi.apps.integrations import discovery_sources as sources
from inferrsi.apps.integrations import public_repository as public
from inferrsi.apps.integrations import session_assist
from inferrsi.apps.integrations.external_channels import assistant_channels
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start
from tests.apps.test_public_repository import (
    _RECIPIENT,
    _SHA,
    _SPEC,
    _TREE,
    _assist,
    _blob,
    _catalog_grant,
    _no_network,
)

_PAGE = "https://docs.example.org/guide"
_HTML = (
    b"<html><style>forbidden</style><script>forbidden</script>"
    b"<p>buffer <b>release</b> uses a fence</p></html>"
)
_TEXT = b"buffer release uses a fence"
_TERM = "buffer release"
_GITLAB = f"gitlab:group/eng/runtime@{_SHA}:docs"
_GITEE = f"gitee:group/eng@{_SHA}:docs"
_SOURCES = [
    _SPEC,
    _GITLAB,
    _GITEE,
    "docs:docs.example.org",
    "arxiv:cs.LG",
    "web:search.example.org",
]


def _entries():
    entries = []
    for spec in _SOURCES:
        entry = {"source": spec, "max_files": 3, "max_bytes": 256 * 1024}
        if spec.startswith(("docs:", "arxiv:", "web:")):
            entry["terms_url"] = "https://example.org/terms"
            if spec.startswith("docs:"):
                entry["pages"] = {_PAGE: hashlib.sha256(_HTML).hexdigest()}
            else:
                entry["allow_query_export"] = True
        else:
            entry["license_path"] = "LICENSE"
        entries.append(entry)
    return entries


def _policy(monkeypatch, root, entries=None):
    path = _catalog_grant(monkeypatch, root)
    grant = json.loads(path.read_text())
    grant["sources"] = entries if entries is not None else _entries()
    path.write_text(json.dumps(grant))
    return path


def _inline(*args, data, **kwargs):
    args = json.loads(data)
    if sources.kind(args["spec"]) in sources.QUERY_APIS:
        assert args["remote_query"] == _TERM
    else:
        assert "remote_query" not in args
    return json.dumps(public._snapshot(**args))


def _transport(monkeypatch, chosen):
    calls = []
    doc = _blob("docs/guide.md", _TEXT)
    rows = [
        _blob("LICENSE", b"terms"),
        doc,
        _blob("outside/guide.md", b"outside"),
        {**doc, "path": "docs/link.md", "mode": "120000"},
    ]
    arxiv = b"""<feed xmlns="http://www.w3.org/2005/Atom">
    <entry><id>http://arxiv.org/abs/2410.12345v3</id><title>Transfer paper</title>
    <summary>buffer release uses a fence</summary></entry></feed>"""

    def fetch(url, limit):
        calls.append(url)
        parsed = urlsplit(url)
        args = parse_qs(parsed.query)
        if chosen == 0:
            repo = "https://api.github.com/repos/example/engine/git"
            data = {
                f"{repo}/commits/{_SHA}": {"sha": _SHA, "tree": {"sha": _TREE}},
                f"{repo}/trees/{_TREE}?recursive=1": {
                    "sha": _TREE,
                    "tree": rows,
                    "truncated": False,
                },
                f"https://raw.githubusercontent.com/example/engine/{_SHA}/docs/guide.md": _TEXT,
            }[url]
        elif chosen == 1:
            assert parsed.hostname == "gitlab.com"
            repo = "/api/v4/projects/group%2Feng%2Fruntime/repository"
            if parsed.path == repo + "/tree":
                assert args["ref"] == [_SHA] and args["recursive"] == ["true"]
                data = [{**r, "id": r["sha"]} for r in rows]
            else:
                assert parsed.path == f"{repo}/blobs/{doc['sha']}/raw"
                data = _TEXT
        elif chosen == 2:
            repo = "https://gitee.com/api/v5/repos/group/eng/git"
            data = {
                f"{repo}/trees/{_SHA}?recursive=1": {"tree": rows, "truncated": False},
                f"{repo}/blobs/{doc['sha']}": {
                    "sha": doc["sha"],
                    "encoding": "base64",
                    "content": base64.b64encode(_TEXT).decode(),
                },
            }[url]
        elif chosen == 3:
            assert url == _PAGE
            data = _HTML
        elif chosen == 4:
            assert parsed.hostname == "export.arxiv.org" and parsed.path == "/api/query"
            assert args["search_query"] == ['cat:cs.LG AND all:"buffer release"']
            assert args["max_results"] == ["3"]
            data = arxiv
        else:
            assert parsed.hostname == "search.example.org" and parsed.path == "/search"
            assert args == {"q": [_TERM], "format": ["json"]}
            data = {
                "results": [
                    {"url": "file:///unsafe", "title": "unusable"},
                    {
                        "url": "https://papers.example.org/post",
                        "title": _TERM,
                        "content": "<b>buffer release</b> uses a fence",
                    },
                ]
            }
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        assert len(raw) <= limit
        return raw

    monkeypatch.setattr(public, "_get", fetch)
    monkeypatch.setattr(sources, "public_https", fetch)
    monkeypatch.setattr(public, "_run_until", _inline)
    return calls


@pytest.mark.parametrize(
    "chosen", range(6), ids=["github", "gitlab", "gitee", "docs", "arxiv", "web"]
)
def test_assistant_uses_only_one_selected_provider(project, monkeypatch, capsys, chosen):
    _policy(monkeypatch, project[0])
    requests = _transport(monkeypatch, chosen)
    start(project, capsys, extra=["--public-sources"])
    assert not requests
    stages = []
    export = chosen >= 4

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        if stage == "plan":
            return ["inference", "cache", _TERM]
        if stage == "public_source":
            assert payload["sources"] == _SOURCES
            if export:
                assert payload["queries_by_source"][chosen] == [2]
            assert payload["eligible_source_indices"] == list(range(6 if export else 4))
            return {"source_index": chosen, "query_index": 2}
        assert stage == "public_shortlist"
        hit = payload["hits"][-1]
        assert "uses a fence" in hit["snippet"] and "forbidden" not in hit["snippet"]
        return [hit["index"], 0]

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    if not public.shutil.which("rg"):
        monkeypatch.setattr(public.shutil, "which", lambda _: "rg")
        monkeypatch.setattr(public, "_snippet", lambda body, term, deadline: body)
    opts = ["--allow-query-export", _TERM] if export else []
    assert cli.main(_assist(project, "--search-public", *opts)) == 0
    result = json.loads(capsys.readouterr().out)
    assert stages == ["plan", "public_source", "public_shortlist"]
    status = result["public_search"]
    assert len(requests) == [3, 2, 2, 1, 1, 1][chosen]
    assert all("private" not in url for url in requests)
    assert status["state"] == "ok" and status["source"] == _SOURCES[chosen]
    assert status["provider"] == sources.kind(_SOURCES[chosen])
    assert status["query_exported"] is export
    (lead,) = result["public_leads"]
    assert lead["rank"] == 1 and not lead["locally_verified"] and "read_args" not in lead
    assert lead["url"].startswith("https://") and lead["revision"] and lead["sha256"]
    assert result["items"][0]["read_args"]
    receipt = read_retained(project[3], status["reference"])
    assert _TERM not in json.dumps(receipt) and "uses a fence" not in json.dumps(receipt)
    assert len(receipt["local_searches"]) == 3


@pytest.mark.parametrize("chosen", [4, 5])
def test_dynamic_search_needs_recipient_grant_and_export_opt_in(monkeypatch, tmp_path, chosen):
    entry = _entries()[chosen]
    grant = _policy(monkeypatch, tmp_path, [entry])
    frozen = public.approved_sources(tmp_path)
    monkeypatch.setattr(public, "_run_until", _no_network)
    registry = assistant_channels(grant.stem, frozen, recipient=_RECIPIENT)
    status = registry.discover(entry["source"], "deny", limit=3, deadline=time.monotonic() + 3)
    assert status.record["state"] == "not_enabled"
    entry["allow_query_export"] = False
    _policy(monkeypatch, tmp_path, [entry])
    with pytest.raises(ValueError, match="administrator"):
        public.approved_sources(tmp_path)


def test_gitlab_unknown_size_charges_a_skipped_download(monkeypatch, tmp_path):
    entry = {**_entries()[1], "max_bytes": 2 * public._MAX_FILE_BYTES, "max_files": 2}
    project = _policy(monkeypatch, tmp_path, [entry]).stem
    catalog = public.approved_sources(tmp_path)
    rows = [_blob("LICENSE", b"terms"), _blob("docs/a.md", b"large"),
            _blob("docs/b.md", _TEXT), _blob("docs/c.md", b"extra")]
    attempts = []

    def fetch(url, limit):
        if "/tree?" in url:
            return json.dumps([{**r, "id": r["sha"]} for r in rows]).encode()
        attempts.append(limit)
        if len(attempts) == 1:
            raise public._ResponseTooLarge
        assert rows[2]["sha"] in url
        return _TEXT

    monkeypatch.setattr(public, "_get", fetch)
    digest = public.approval(project, catalog)
    snapshot = public._snapshot(_GITLAB, project, digest, catalog=catalog)
    assert attempts == [public._MAX_FILE_BYTES] * 2
    assert snapshot["truncated"]
    assert [d["path"] for d in snapshot["documents"]] == ["docs/b.md"]


@pytest.mark.parametrize("address", ["127.0.0.1", "64:ff9b::7f00:1"])
def test_document_safety(monkeypatch, tmp_path, address):
    docs = _entries()[3]
    for url in (
        "https://elsewhere.example.org/guide",
        "https://user@docs.example.org/guide",
        "http://docs.example.org/guide",
        "https://docs.example.org/guide?token=bad",
    ):
        _policy(monkeypatch, tmp_path, [{**docs, "pages": {url: "a" * 64}}])
        with pytest.raises(ValueError, match="administrator"):
            public.approved_sources(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        sources.documentation(docs, lambda *_: b"changed")
    for missing in ("terms_url", "pages"):
        _policy(monkeypatch, tmp_path, [{k: v for k, v in docs.items() if k != missing}])
        with pytest.raises(ValueError, match="administrator"):
            public.approved_sources(tmp_path)
    _policy(monkeypatch, tmp_path, [{**docs, "pages": {_PAGE: 123}}])
    with pytest.raises(ValueError, match="administrator"):
        public.approved_sources(tmp_path)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **kw: [(0, 0, 0, "", (address, 443))])
    monkeypatch.setattr(socket, "socket", _no_network)
    with pytest.raises(ValueError, match="public unicast"):
        sources.public_https(_PAGE, 1024)


def test_service_response_boundaries():
    api = _entries()[5]
    valid = {"title": "Guide", "url": "https://docs.example.org/guide"}
    rows = [None, {}, {**valid, "title": None}, {"title": "no URL"}, valid]
    found = sources.query_service(api, _TERM, lambda *_: json.dumps({"results": rows}).encode())
    assert [d["title"] for d in found["documents"]] == ["Guide"]
    feed = b"""<feed xmlns="http://www.w3.org/2005/Atom"
        xmlns:os="http://a9.com/-/spec/opensearch/1.1/"><os:totalResults>40</os:totalResults>
        <entry><id>http://arxiv.org/abs/2410.12345v3</id><title>Runtime</title></entry></feed>"""
    assert sources.query_service(_entries()[4], _TERM, lambda *_: feed)["truncated"]


def test_rss_results_are_bounded_and_external_links_never_fetched():
    entry = {**_entries()[5], "source": "web:bing-rss", "max_files": 1}
    assert sources.validate_entry(entry, public._safe_path) == ("web", "bing-rss")
    calls = []

    def fetch(url, limit):
        calls.append(url)
        return b"""<rss><channel>
            <item><link>https://missing.example.org/title</link></item>
            <item><title>Runtime</title><link>https://runtime.example.org/api</link>
              <description>explicit release</description></item>
            <item><title>Engine</title><link>https://engine.example.org/setup</link></item>
            </channel></rss>"""

    result = sources.query_service(entry, _TERM, fetch)
    assert result["truncated"] and len(result["documents"]) == 1
    assert result["documents"][0]["preview"] == "explicit release"
    assert calls == ["https://www.bing.com/search?q=buffer+release&format=rss"]


@pytest.mark.parametrize("chosen", [4, 5])
def test_export_consent_is_bound_to_exact_text(monkeypatch, tmp_path, chosen):
    entry = _entries()[chosen]
    grant = _policy(monkeypatch, tmp_path, [entry])
    registry = assistant_channels(grant.stem, public.approved_sources(tmp_path),
                                  recipient=_RECIPIENT, export_queries=(_TERM,))
    monkeypatch.setattr(public, "_run_until", _no_network)
    result = registry.discover(entry["source"], _TERM + " private",
                               limit=2, deadline=time.monotonic() + 5)
    assert result.record == {"state": "not_enabled", "items": []}


def test_arxiv_preserves_approved_query_after_url_decoding():
    phrase = "KV  缓存 + C++ & 50%"
    terms = []

    def fetch(url, limit):
        terms.extend(parse_qs(urlsplit(url).query)["search_query"])
        return b'<feed xmlns="http://www.w3.org/2005/Atom"/>'

    sources.query_service(_entries()[4], phrase, fetch)
    assert terms == [f'cat:cs.LG AND all:"{phrase}"']


def test_arxiv_never_rewrites_quoted_text(project, capsys, monkeypatch):
    phrase = 'transfer "buffer"'
    grant = _policy(monkeypatch, project[0])
    policy = public.approved_sources(project[0])
    start(project, capsys, extra=["--public-sources"])
    monkeypatch.setattr(public, "_run_until", _no_network)

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            return ["inference", "cache", phrase]
        if stage == "public_source":
            assert 4 not in payload["eligible_source_indices"]
            assert payload["queries_by_source"][5] == [2]
            return {"source_index": 4, "query_index": 2}
        assert stage == "shortlist"
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert cli.main(_assist(project, "--search-public", "--allow-query-export", phrase)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] and result["public_search"]["reason"] == "invalid_selection"
    lookup = public.search_public(_SOURCES[4], phrase, project_id=grant.stem, catalog=policy,
                                  deadline=time.monotonic() + 10, export_queries=(phrase,))
    assert lookup["state"] == "not_enabled"
    with pytest.raises(ValueError, match="verbatim"):
        sources.query_service(_entries()[4], phrase, _no_network)
    urls = []

    def fetch(url, limit):
        urls.append(url)
        return b'{"results":[]}'

    sources.query_service(_entries()[5], phrase, fetch)
    assert parse_qs(urlsplit(urls[0]).query)["q"] == [phrase]


def test_arxiv_only_skips_selection_when_no_phrase_is_eligible(project, capsys, monkeypatch):
    phrase = '"buffer"'
    grant = _policy(monkeypatch, project[0], [_entries()[4]])
    policy = public.approved_sources(project[0])
    start(project, capsys, extra=["--public-sources"])
    monkeypatch.setattr(public, "_run_until", _no_network)
    for terms, expected in [((phrase,), None), ((phrase, _TERM), policy["grant_sha256"])]:
        registry = assistant_channels(grant.stem, policy, recipient=_RECIPIENT,
                                      export_queries=terms)
        assert registry.discovery_named(_SOURCES[4]).approval() == expected

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            return ["inference", "cache", phrase]
        assert stage == "shortlist"
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert cli.main(_assist(project, "--search-public", "--allow-query-export", phrase)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] and result["public_search"]["reason"] == "query_export_disabled"


def test_remote_query_denied_by_manager_before_dispatch(project, capsys, monkeypatch):
    _policy(monkeypatch, project[0])
    start(project, capsys, extra=["--public-sources"])
    monkeypatch.setattr(public, "_run_until", _no_network)

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            assert payload["approved_public_phrases"] == [_TERM]
            return ["inference", "cache", _TERM]
        if stage == "public_source":
            assert payload["queries_by_source"][4] == [2]
            return {"source_index": 4, "query_index": 1}
        assert stage == "shortlist"
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert cli.main(_assist(project, "--search-public", "--allow-query-export", _TERM)) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] and result["public_search"]["reason"] == "query_export_disabled"
