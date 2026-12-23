"""Exercise each approved public provider through the same assistant and registry."""

import base64
import hashlib
import json
import socket
from urllib.parse import parse_qs, urlsplit

import pytest

from inferrsi.apps import cli
from inferrsi.apps.integrations import discovery_sources as sources
from inferrsi.apps.integrations import public_repository as public
from inferrsi.apps.integrations import session_assist
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start
from tests.apps.test_public_repository import (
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
]


def _entries():
    entries = []
    for spec in _SOURCES:
        entry = {"source": spec, "max_files": 3, "max_bytes": 256 * 1024}
        if spec.startswith("docs:"):
            entry["terms_url"] = "https://example.org/terms"
            entry["pages"] = {_PAGE: hashlib.sha256(_HTML).hexdigest()}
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
    assert set(args) == {"spec", "project_id", "expected"} and _TERM not in data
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
                assert args["ref"] == [_SHA]
                if args["recursive"] == ["true"]:
                    assert args["path"] == ["docs"]
                    data = [{**doc, "id": doc["sha"]}]
                else:
                    assert "path" not in args
                    data = [{**rows[0], "id": rows[0]["sha"]}]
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
        else:
            assert chosen == 3 and url == _PAGE
            data = _HTML
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        assert len(raw) <= limit
        return raw

    monkeypatch.setattr(public, "_get", fetch)
    monkeypatch.setattr(sources, "public_https", fetch)
    monkeypatch.setattr(public, "_run_until", _inline)
    return calls


@pytest.mark.parametrize(
    "chosen", range(4), ids=["github", "gitlab", "gitee", "docs"]
)
def test_assistant_uses_only_one_selected_provider(project, monkeypatch, capsys, chosen):
    _policy(monkeypatch, project[0])
    requests = _transport(monkeypatch, chosen)
    start(project, capsys, extra=["--public-sources"])
    assert not requests
    stages = []

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        if stage == "plan":
            return ["inference", "cache", _TERM]
        if stage == "public_source":
            assert payload["sources"] == _SOURCES
            assert payload["eligible_query_indices"] == [0, 1, 2]
            return {"source_index": chosen, "query_index": 2}
        assert stage == "public_shortlist"
        hit = payload["hits"][-1]
        assert "uses a fence" in hit["snippet"] and "forbidden" not in hit["snippet"]
        return [hit["index"], 0]

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    if not public.shutil.which("rg"):
        monkeypatch.setattr(public.shutil, "which", lambda _: "rg")
        monkeypatch.setattr(public, "_snippet", lambda body, term, deadline: body)
    assert cli.main(_assist(project, "--search-public")) == 0
    result = json.loads(capsys.readouterr().out)
    assert stages == ["plan", "public_source", "public_shortlist"]
    status = result["public_search"]
    assert len(requests) == [3, 3, 2, 1][chosen]
    assert all("private" not in url for url in requests)
    assert status["state"] == "ok" and status["source"] == _SOURCES[chosen]
    assert status["provider"] == sources.kind(_SOURCES[chosen])
    (lead,) = result["public_leads"]
    assert lead["rank"] == 1 and not lead["locally_verified"] and "read_args" not in lead
    assert lead["url"].startswith("https://") and lead["revision"] and lead["sha256"]
    assert result["items"][0]["read_args"]
    receipt = read_retained(project[3], status["reference"])
    assert _TERM not in json.dumps(receipt) and "uses a fence" not in json.dumps(receipt)
    assert len(receipt["local_searches"]) == 3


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
    snapshot = public._snapshot(_GITLAB, project, catalog["grant_sha256"])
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

@pytest.mark.parametrize("licensed", [True, False])
def test_gitlab_directory_and_licence_paginate_independently(monkeypatch, tmp_path, licensed):
    entry = {**_entries()[1], "license_path": "legal/LICENSE"}
    project = _policy(monkeypatch, tmp_path, [entry]).stem
    policy = public.approved_sources(tmp_path)
    doc = _blob("docs/guide.md", _TEXT)
    calls = []

    def fetch(url, limit):
        if "/tree?" not in url:
            assert licensed and doc["sha"] in url
            return _TEXT
        args = parse_qs(urlsplit(url).query)
        assert args["ref"] == [_SHA]
        path, page = args["path"][0], int(args["page"][0])
        calls.append((path, page))
        assert args["recursive"] == ["true" if path == "docs" else "false"]
        if page == 1:
            entries = [_blob(f"{path}/{i}.txt", b"x") for i in range(100)]
        elif path == "docs":
            entries = [doc]
        else:
            entries = [_blob("legal/LICENSE", b"terms")] if licensed else []
        return json.dumps([{**row, "id": row["sha"]} for row in entries]).encode()

    monkeypatch.setattr(public, "_get", fetch)
    if licensed:
        snapshot = public._snapshot(_GITLAB, project, policy["grant_sha256"])
        assert [d["path"] for d in snapshot["documents"]] == ["docs/guide.md"]
    else:
        with pytest.raises(ValueError, match="licence"):
            public._snapshot(_GITLAB, project, policy["grant_sha256"])
    assert calls == [("docs", 1), ("docs", 2), ("legal", 1), ("legal", 2)]


def test_gitlab_capped_subtree_can_still_check_root_licence(monkeypatch, tmp_path):
    project = _policy(monkeypatch, tmp_path).stem
    policy = public.approved_sources(tmp_path)
    calls = []

    def fetch(url, limit):
        args = parse_qs(urlsplit(url).query)
        calls.append(args.get("path"))
        if "path" in args:
            page = args["page"][0]
            rows = [_blob(f"docs/{page}-{i}.txt", b"unused") for i in range(100)]
        else:
            rows = [_blob("LICENSE", b"terms")]
        return json.dumps([{**row, "id": row["sha"]} for row in rows]).encode()

    monkeypatch.setattr(public, "_get", fetch)
    snapshot = public._snapshot(_GITLAB, project, policy["grant_sha256"])
    assert calls == [["docs"]] * 8 + [None]
    assert snapshot["truncated"] and not snapshot["documents"]


def test_document_text_preserves_boundaries_and_wrapped_prose():
    html = ("<h4>Notes</h4><p>buffer\n release<br>next</p><table><tr><td>one</td>"
            "<td>two</td></tr></table><pre>a\nb</pre>")
    text = sources._text(html)
    assert text.split() == ["Notes", "buffer", "release", "next", "one", "two", "a", "b"]
    assert "buffer release" in text
    assert "a\nb" in text


def test_document_definition_list_keeps_terms_and_definitions_separate():
    html = ("<article><dl><dt>flag</dt><dd>description</dd></dl></article>"
            "<blockquote>note</blockquote>")
    assert sources._text(html).split() == ["flag", "description", "note"]
