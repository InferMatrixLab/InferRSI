"""Public documentation is an opt-in discovery aid, isolated from local Read receipts."""

import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from inferrsi.apps import cli
from inferrsi.apps.integrations import public_repository as public
from inferrsi.apps.integrations import session_assist
from inferrsi.apps.integrations.project_binding import checkout_identity
from inferrsi.harness.records.knowledge_capture import read_retained
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start, start_arguments
from tests.fixtures.campaign_intake import approved_start, preparation_arguments

_SHA = "a" * 40
_TREE = "b" * 40
_SPEC = f"example/engine@{_SHA}:docs"
_ARGS = ["--public-repo", _SPEC]


def _grant(monkeypatch, root, spec=_SPEC):
    (root / ".git").mkdir(exist_ok=True)
    home = root.parent / "operator"
    monkeypatch.setattr(Path, "home", lambda: home)
    project_id = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
    path = home / ".config/inferrsi/public-repositories" / (project_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "project": str(root.resolve()), "checkout": checkout_identity(root),
        "source": spec, "license_path": "LICENSE", "allow_model_previews": True,
    }))
    path.chmod(0o600)
    return path


def _assist(project, *extra):
    return ["session", "assist", "knowledge", "--session", str(project[3]),
            "--question", "private task question", *extra]


def _no_network(*args, **kwargs):
    pytest.fail("unexpected request")


@pytest.mark.parametrize("value", [
    "engine@main", "org/repo@main", "org/repo@1234", f"org/..@{_SHA}", _SPEC + "/../etc",
    f"https://example.com/engine@{_SHA}", _SPEC + "?ref=main", _SPEC + "//other", _SPEC + "#x",
])
def test_reject_arbitrary_targets(value):
    with pytest.raises(ValueError):
        public.repository_spec(value)


def _blob(path, raw):
    return {"path": path, "type": "blob", "mode": "100644", "size": len(raw),
            "sha": hashlib.sha1(b"blob %d\0" % len(raw) + raw, usedforsecurity=False).hexdigest()}


def _source(monkeypatch, rows, responses, *, truncated=False):
    requests = []
    api = "https://api.github.com/repos/example/engine/git"
    data = {
        f"{api}/commits/{_SHA}": json.dumps({"sha": _SHA, "tree": {"sha": _TREE}}).encode(),
        f"{api}/trees/{_TREE}?recursive=1": json.dumps({
            "sha": _TREE, "truncated": truncated, "tree": rows,
        }).encode(),
        **{f"https://raw.githubusercontent.com/example/engine/{_SHA}/{path}": body
           for path, body in responses.items()},
    }

    def fetch(request, *, timeout, direct_only):
        assert direct_only and timeout <= 5
        assert request.data is None and request.get_method() == "GET"
        assert request.header_items() == [("User-agent", "InferRSI-public-docs")]
        requests.append(request.full_url)
        response = io.BytesIO(data[request.full_url])
        response.status = 200
        return response

    monkeypatch.setattr(public, "open_provider_request", fetch)
    return requests


def test_file_window_is_pinned_capped_and_skips_symlinks(monkeypatch):
    raw = b"document"
    rows = [_blob(f"docs/{i}.md", raw) for i in range(15)]
    rows.extend([_blob("docs/SKILL.md", raw), _blob("outside/SKILL.md", raw),
                 {**_blob("docs/a.md", raw), "mode": "120000"},
                 {**_blob("docs/b.md", raw), "size": 200000}, _blob("docs/xx.py", raw)])
    requests = _source(monkeypatch, rows, {row["path"]: raw for row in rows})
    snapshot = public._snapshot(_SPEC)
    assert snapshot["truncated"] and len(requests) == 14
    assert snapshot["documents"][0]["path"] == "docs/SKILL.md"
    assert all(d["path"].startswith("docs/") and d["path"].endswith(".md")
               and d["path"] not in ("docs/a.md", "docs/b.md") for d in snapshot["documents"])


def test_incomplete_tree_or_wrong_blob_fails_closed(monkeypatch):
    rows = [_blob("docs/test.md", b"correct")]
    _source(monkeypatch, rows, {}, truncated=True)
    with pytest.raises(ValueError, match="tree"):
        public._snapshot(_SPEC)
    _source(monkeypatch, rows, {"docs/test.md": b"changed"})
    with pytest.raises(ValueError, match="content"):
        public._snapshot(_SPEC)


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_assistant_uses_public_source_only_after_local_previews(project, capsys, monkeypatch):
    grant = _grant(monkeypatch, project[0])
    start(project, capsys, extra=_ARGS)
    raw = "private line\n缓冲区 --KV.[wait] after transfer\nother line".encode()
    path = "docs/usage/SKILL.md"
    requests = _source(monkeypatch, [_blob(path, raw)], {path: raw})
    stages = []

    def worker(argv, *, data, stage, deadline, cwd):
        assert json.loads(data) == _SPEC and stage == "public snapshot"
        assert 0 < deadline - time.monotonic() <= 20
        return json.dumps(public._snapshot(_SPEC))

    def provider(stage, payload, *, deadline):
        stages.append(stage)
        if stage == "plan":
            return ["inference", "cache", "kernel"]
        if stage == "public_query":
            assert payload["hits"] and not requests and payload["source"] == _SPEC
            return "--kv.[wait]"
        assert stage == "public_shortlist" and payload["count"] == 5
        public_hit = payload["hits"][-1]
        assert public_hit["snippet"] == "缓冲区 --KV.[wait] after transfer"
        assert public_hit["unverified_public_source"] == "example/engine"
        return [public_hit["index"], 0]

    monkeypatch.setattr(public, "_run_until", worker)
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert cli.main(_assist(project, "--search-public")) == 0
    result = json.loads(capsys.readouterr().out)
    assert stages == ["plan", "public_query", "public_shortlist"]
    assert len(requests) == 3 and len(result["references"]) == 3
    lead, = result["public_leads"]
    local, = result["items"]
    assert lead["rank"] == 1
    assert not lead["locally_verified"] and "read_args" not in lead and "snippet" not in lead
    assert lead["url"] == f"https://github.com/example/engine/blob/{_SHA}/{path}"
    assert lead["sha256"] == hashlib.sha256(raw).hexdigest()
    ref = result["public_search"]["reference"]
    receipt = read_retained(project[3], ref)
    assert receipt["scope"]["public_repo"] == _SPEC and receipt["matched"] == 1
    assert receipt["local_searches"] == result["references"]
    assert "snippet" not in json.dumps(receipt) and "--kv.[wait]" not in json.dumps(receipt)
    assert ref not in json.loads((project[3] / "state.json").read_text())["contexts"]
    assert cli.main(local["read_args"]) == 0
    capsys.readouterr()

    # Reopen this session after revocation. No requests or previous excerpts.
    grant.unlink()
    monkeypatch.setattr(public, "_run_until", _no_network)

    def resumed(stage, payload, *, deadline):
        assert "KV.[wait]" not in json.dumps(payload)
        if stage == "plan":
            return ["inference", "cache", "kernel"]
        if stage == "public_query":
            return "--kv.[wait]"
        assert stage == "shortlist"
        return list(range(payload["count"]))

    monkeypatch.setattr(session_assist, "make_provider", lambda **_: resumed)
    assert cli.main(_assist(project, "--search-public")) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["public_search"]["state"] == "not_enabled" and not second["public_leads"]
    assert len(requests) == 3 and len(second["items"]) == 5


@pytest.mark.parametrize("mode", ["default", "sufficient", "unavailable"])
def test_preserves_local_results_and_distinguishes_unavailable(mode, project, capsys, monkeypatch):
    _grant(monkeypatch, project[0])
    start(project, capsys, extra=_ARGS)
    calls = []

    def provider(stage, payload, *, deadline):
        calls.append(stage)
        if stage == "plan":
            return ["inference", "cache", "kernel"]
        if stage == "public_query":
            return None if mode == "sufficient" else "literal"
        assert stage == "shortlist"
        return list(range(payload["count"]))

    def worker(*args, **kwargs):
        assert mode == "unavailable"
        raise ValueError("worker timed out")

    monkeypatch.setattr(public, "_run_until", worker)
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    opts = [] if mode == "default" else ["--search-public"]
    assert cli.main(_assist(project, *opts)) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(result["items"]) == 5 and all(i["read_args"] for i in result["items"])
    if mode == "default":
        assert calls == ["plan", "shortlist"] and "public_search" not in result
    else:
        assert calls == ["plan", "public_query", "shortlist"]
        assert result["public_search"]["state"] == (
            "skipped" if mode == "sufficient" else "unavailable"
        )


def test_cannot_add_grant_after_approval_or_reuse_it_for_advice(project, capsys, monkeypatch):
    args = approved_start(start_arguments(project))
    assert cli.main([*args, *_ARGS]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "launch_changed"
    assert not project[3].exists()
    monkeypatch.setattr(public, "search_public", _no_network)
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: _no_network)
    start(project, capsys)
    for options, error in [([], "--public-repo"), (["--advice"], "--advice")]:
        with pytest.raises(SystemExit):
            cli.main(_assist(project, "--search-public", *options))
        assert error in capsys.readouterr().err


def test_knowledge_off_rejects_public_grant(project, capsys):
    args = start_arguments(project, extra=[*_ARGS, "--knowledge", "off"])
    with pytest.raises(SystemExit):
        cli.main(preparation_arguments(args))
    assert "--knowledge on" in capsys.readouterr().err


def test_sealed_knowledge_never_starts_a_provider(monkeypatch, tmp_path, capsys):
    from inferrsi.apps.cli.atomic_knowledge import AtomicKnowledgeCLI

    monkeypatch.setattr(AtomicKnowledgeCLI, "installed", lambda: object())
    monkeypatch.setattr(session_assist, "make_provider", _no_network)
    with pytest.raises(SystemExit):
        cli.main(["session", "assist", "knowledge", "--session", str(tmp_path),
                  "--question", "Which version?", "--search-public"])
    assert "sealed" in capsys.readouterr().err


def test_no_request_when_deadline_expires_or_ripgrep_is_missing(monkeypatch, tmp_path):
    project_id = _grant(monkeypatch, tmp_path).stem
    monkeypatch.setattr(public, "_run_until", _no_network)
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    assert public.search_public(
        _SPEC, "query", project_id=project_id, deadline=time.monotonic(),
    )["state"] == "unavailable"
    monkeypatch.setattr(shutil, "which", lambda _: None)
    result = public.search_public(_SPEC, "query", project_id=project_id,
                                  deadline=time.monotonic() + 30)
    assert result["state"] == "unavailable" and "matched" not in result


@pytest.mark.parametrize("term", ["", "line\nother", "x\0y", "text" * 65, ["x"]])
def test_bad_model_actions_cannot_fetch(term):
    from inferrsi.harness.manager._session_assist import _public_lookup

    with pytest.raises(ValueError):
        _public_lookup("why?", [], lambda *_: term, _no_network, lambda: None,
                       {"public_repo": _SPEC}, 100)


def test_recheck_scope_after_the_model_requests_public_search():
    from inferrsi.harness.manager._session_assist import _public_lookup

    def changed():
        raise ValueError("scope changed")

    with pytest.raises(ValueError, match="scope changed"):
        _public_lookup("why?", [], lambda *_: "transfer", _no_network, changed,
                       {"public_repo": _SPEC}, 100)


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_a_real_miss_is_distinct_from_an_unavailable_source(monkeypatch, tmp_path):
    project_id = _grant(monkeypatch, tmp_path).stem
    snapshot = {"documents": [{"path": "docs/test.md", "sha256": "a" * 64,
                               "body": "not a literal match"}], "truncated": True}
    monkeypatch.setattr(public, "_run_until", lambda *a, **k: json.dumps(snapshot))
    result = public.search_public(_SPEC, "transfer", project_id=project_id,
                                  deadline=time.monotonic() + 10)
    assert result["state"] == "ok" and result["matched"] == 0 and result["truncated"]

@pytest.mark.parametrize("reason", ["missing", "wrong_pin", "bad_json", "permission", "checkout"])
def test_missing_or_revoked_operator_approval_prevents_fetch(monkeypatch, tmp_path, reason):
    path = _grant(monkeypatch, tmp_path)
    assert public._approval(path.stem, _SPEC)
    if reason == "missing":
        path.unlink()
    elif reason == "bad_json":
        path.write_text("{")
    elif reason == "checkout":
        (tmp_path / ".git").rename(tmp_path / "old")
        (tmp_path / ".git").mkdir()
    else:
        grant = json.loads(path.read_text())
        if reason == "wrong_pin":
            grant["source"] = _SPEC + "/other"
        else:
            grant["allow_model_previews"] = False
        path.write_text(json.dumps(grant))
    monkeypatch.setattr(public, "_run_until", _no_network)
    assert public.search_public(_SPEC, "cache", project_id=path.stem,
                                deadline=time.monotonic() + 20) == {
        "state": "not_enabled", "items": [],
    }


def test_revocation_during_fetch_discards_results(monkeypatch, tmp_path):
    path = _grant(monkeypatch, tmp_path)

    def worker(*args, **kwargs):
        path.unlink()
        return json.dumps({"documents": [], "truncated": False})

    monkeypatch.setattr(public, "_run_until", worker)
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    assert public.search_public(_SPEC, "cache", project_id=path.stem,
                                deadline=time.monotonic() + 20)["state"] == "not_enabled"
