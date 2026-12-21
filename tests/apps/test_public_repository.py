"""Public documentation is an opt-in discovery aid, isolated from local Read receipts."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import time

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
    monkeypatch.setattr(public, "_runtime_uid", lambda: 1051)
    project_id = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
    path = root.parent / "operator" / (project_id + ".json")
    monkeypatch.setattr(public, "_policy_bytes",
                        lambda key: (path.parent / (key + ".json")).read_bytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "uid": 1051, "project": str(root.resolve()), "checkout": checkout_identity(root),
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


def test_file_window_is_pinned_capped_and_skips_symlinks(monkeypatch, tmp_path):
    grant = _grant(monkeypatch, tmp_path)
    raw = b"document"
    rows = [_blob(f"docs/{i}.md", raw) for i in range(15)]
    rows.extend([_blob("docs/SKILL.md", raw), _blob("outside/SKILL.md", raw),
                 {**_blob("docs/a.md", raw), "mode": "120000"},
                 {**_blob("docs/b.md", raw), "size": 200000}, _blob("docs/xx.py", raw)])
    requests = _source(monkeypatch, rows, {row["path"]: raw for row in rows})
    snapshot = public._snapshot(_SPEC, grant.stem, public.approval(grant.stem, _SPEC))
    assert snapshot["truncated"] and len(requests) == 14
    assert snapshot["documents"][0]["path"] == "docs/SKILL.md"
    assert all(d["path"].startswith("docs/") and d["path"].endswith(".md")
               and d["path"] not in ("docs/a.md", "docs/b.md") for d in snapshot["documents"])


@pytest.mark.parametrize("permission", [None, False, True])
def test_only_explicit_grant_can_promote_a_late_path(monkeypatch, tmp_path, permission):
    grant = _grant(monkeypatch, tmp_path)
    if permission is not None:
        grant.write_text(json.dumps({**json.loads(grant.read_text()),
                                     "allow_path_ranking": permission}))
    literal = "private KV cache"
    target = "docs/zz-kv_cache.md"
    first = [f"docs/{i:02}/SKILL.md" for i in range(12)]
    files = {path: b"other" for path in first}
    files[target] = literal.encode()
    rows = [_blob(path, raw) for path, raw in files.items()]
    rows.extend([_blob("outside/private-kv-cache.md", b"other"),
                 {**_blob("docs/private-kv-cache.md", b"other"), "mode": "120000"}])
    requests = _source(monkeypatch, rows[::-1], files)

    def worker(*args, data, **kwargs):
        request = json.loads(data)
        assert ("path_terms" in request) == bool(permission)
        return json.dumps(public._snapshot(**request))

    def run(argv, *, input, **kwargs):
        assert argv[-3:] == ["-e", literal, "-"]
        if input == literal.encode():
            return subprocess.CompletedProcess(argv, 0, b"1:" + input)
        return subprocess.CompletedProcess(argv, 1, b"")

    monkeypatch.setattr(public, "_run_until", worker)
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    monkeypatch.setattr(subprocess, "run", run)
    result = public.search_public(_SPEC, literal, project_id=grant.stem,
                                  deadline=time.monotonic() + 20)
    assert result["state"] == "ok" and result["truncated"]
    assert result["matched"] == int(bool(permission))
    assert result["selection"] == {"method": "path_terms" if permission else "fixed",
                                   "eligible": 13, "fetched": 12}
    expected = first[:-1] + [target] if permission else first
    assert [doc["path"] for doc in result["files"]] == expected
    assert len(requests) == 14 and all("private" not in url for url in requests)
    assert [url.split(_SHA + "/")[1] for url in requests[2:]] == expected


def test_ranking_prefers_phrases_and_uses_parent_names():
    paths = [f"docs/{i:02}-kv-other-cache.md" for i in range(12)]
    skill = "docs/zz-KV_cache/SKILL.md"
    phrase = "docs/zz-kv-cache.md"
    window, method = public._window(paths + [skill, phrase], public._terms("ＫＶ Cache"))
    assert method == "path_terms" and window == [skill, *paths[:10], phrase]
    assert public._window(paths + [phrase], public._terms("--")) == (paths, "fixed")
    assert public._window(paths + [phrase], ["unrelated"]) == (paths, "fixed")
    assert public._window(paths + [phrase], ["docs"]) == (paths, "fixed")
    assert public._window(paths[:2], ["kv"]) == (paths[:2], "all")


def test_worker_rejects_terms_without_ranking_permission(monkeypatch, tmp_path):
    grant = _grant(monkeypatch, tmp_path)
    requests = _source(monkeypatch, [], {})
    with pytest.raises(public._Revoked):
        public._snapshot(_SPEC, grant.stem, public.approval(grant.stem, _SPEC), ["cache"])
    assert not requests


@pytest.mark.parametrize(("code", "output", "expected"), [
    (0, "4:中KV:cache\r\n".encode(), "中KV:cache"), (1, b"", None),
    (2, b"", ValueError), (1, b"1:KV", ValueError), (0, b"bad", ValueError),
    (0, b"0:KV", ValueError), (0, b"10:KV", ValueError),
])
def test_snippet_parses_byte_columns_and_distinguishes_errors(monkeypatch, code, output, expected):
    monkeypatch.setattr(subprocess, "run",
                        lambda argv, **kw: subprocess.CompletedProcess(argv, code, output))
    deadline = time.monotonic() + 10
    if expected is ValueError:
        with pytest.raises(ValueError, match="search failed"):
            public._snippet("中KV:cache", "KV", deadline)
    else:
        assert public._snippet("中KV:cache", "KV", deadline) == expected


def test_incomplete_tree_or_wrong_blob_fails_closed(monkeypatch, tmp_path):
    grant = _grant(monkeypatch, tmp_path)
    rows = [_blob("docs/test.md", b"correct")]
    _source(monkeypatch, rows, {}, truncated=True)
    with pytest.raises(ValueError, match="tree"):
        public._snapshot(_SPEC, grant.stem, public.approval(grant.stem, _SPEC))
    _source(monkeypatch, rows, {"docs/test.md": b"changed"})
    with pytest.raises(ValueError, match="content"):
        public._snapshot(_SPEC, grant.stem, public.approval(grant.stem, _SPEC))


@pytest.mark.skipif(not shutil.which("rg"), reason="requires ripgrep")
def test_assistant_uses_public_source_only_after_local_previews(project, capsys, monkeypatch):
    grant = _grant(monkeypatch, project[0])
    start(project, capsys, extra=_ARGS)
    raw = "private line\n缓冲区 --KV.[wait] after transfer\nother line".encode()
    path = "docs/usage/SKILL.md"
    requests = _source(monkeypatch, [_blob(path, raw)], {path: raw})
    stages = []

    def worker(argv, *, data, stage, deadline, cwd):
        assert json.loads(data) == {"spec": _SPEC, "project_id": grant.stem,
                                    "expected": public.approval(grant.stem, _SPEC)}
        assert stage == "public snapshot"
        assert 0 < deadline - time.monotonic() <= 20
        return json.dumps(public._snapshot(**json.loads(data)))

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
    assert receipt["selection"] == result["public_search"]["selection"] == {
        "method": "all", "eligible": 1, "fetched": 1,
    }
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
    snapshot["selection"] = {"method": "fixed", "eligible": 1, "fetched": 1}
    monkeypatch.setattr(public, "_run_until", lambda *a, **k: json.dumps(snapshot))
    result = public.search_public(_SPEC, "transfer", project_id=project_id,
                                  deadline=time.monotonic() + 10)
    assert result["state"] == "ok" and result["matched"] == 0 and result["truncated"]


@pytest.mark.parametrize("reason", [
    "missing", "wrong_pin", "bad_json", "permission", "checkout", "uid", "license_type",
    "ranking_type",
])
def test_missing_or_revoked_operator_approval_prevents_fetch(monkeypatch, tmp_path, reason):
    path = _grant(monkeypatch, tmp_path)
    assert public.approval(path.stem, _SPEC)
    if reason == "missing":
        path.unlink()
    elif reason == "bad_json":
        path.write_text("{")
    elif reason == "checkout":
        (tmp_path / ".git").rename(tmp_path / "old")
        (tmp_path / ".git").mkdir()
    else:
        grant = json.loads(path.read_text())
        if reason == "uid":
            grant["uid"] = 1052
        elif reason == "ranking_type":
            grant["allow_path_ranking"] = 1
        elif reason == "license_type":
            grant["license_path"] = ["LICENSE"]
        elif reason == "wrong_pin":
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


@pytest.mark.skipif(os.name != "posix", reason="POSIX grant directory")
@pytest.mark.parametrize("case", [
    "regular", "short_read", "shrink", "grow", "oversized", "owner", "writable",
    "symlink", "file", "root",
])
def test_policy_walk_ignores_home_and_checks_every_component(monkeypatch, tmp_path, case):
    from types import SimpleNamespace

    project_id = "d" * 64
    base = tmp_path / "system"
    directory = base / "etc/inferrsi/public-repositories"
    directory.mkdir(parents=True)
    for path in (base, base / "etc", directory.parent, directory):
        path.chmod(0o755)
    grant = directory / (project_id + ".json")
    content = b"system policy"
    grant.write_bytes(content)
    grant.chmod(0o640)
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    if case == "writable":
        directory.parent.chmod(0o777)
    if case == "symlink":
        directory.rename(base / "other")
        directory.symlink_to(base / "other", target_is_directory=True)
    if case == "file":
        grant.chmod(0o666)

    class Sandbox:
        def __getattr__(self, key):
            return getattr(os, key)

        def open(self, name, flags, *, dir_fd):
            if dir_fd is None:
                assert name == "/"
                return os.open(base, flags)
            return os.open(name, flags, dir_fd=dir_fd)

        def fstat(self, fd):
            info = os.fstat(fd)
            owner = 1051 if case == "owner" and info.st_ino == directory.stat().st_ino else 0
            size = info.st_size
            if info.st_ino == grant.stat().st_ino:
                # Model a file changing size between fstat and the first read.
                size = {"shrink": size + 1, "grow": size - 1, "oversized": 8193}.get(case, size)
            return SimpleNamespace(st_uid=owner, st_mode=info.st_mode, st_size=size)

        def read(self, fd, count):
            assert case != "oversized"
            return os.read(fd, min(3, count) if case == "short_read" else count)

    monkeypatch.setattr(public, "os", Sandbox())
    if case == "root":
        monkeypatch.setattr(public.os, "geteuid", lambda: 0)
        monkeypatch.setattr(public, "_policy_bytes", _no_network)
        assert public.approval(project_id, _SPEC) is None
    elif case in ("regular", "short_read"):
        assert public._policy_bytes(project_id) == content
    else:
        with pytest.raises((ValueError, OSError)):
            public._policy_bytes(project_id)


@pytest.mark.parametrize("withdraw_after", [1, 2, 3])
def test_revoke_before_next_http_request(monkeypatch, tmp_path, withdraw_after):
    grant = _grant(monkeypatch, tmp_path)
    files = {f"docs/{i}.md": b"cache" for i in range(3)}
    calls = _source(monkeypatch, [_blob(p, raw) for p, raw in files.items()], files)
    fetch = public.open_provider_request

    def withdraw(*args, **kwargs):
        response = fetch(*args, **kwargs)
        if len(calls) == withdraw_after:
            grant.unlink()
        return response

    monkeypatch.setattr(public, "open_provider_request", withdraw)
    with pytest.raises(public._Revoked):
        public._snapshot(_SPEC, grant.stem, public.approval(grant.stem, _SPEC))
    assert len(calls) == withdraw_after


def test_worker_rechecks_policy_in_real_subprocess(monkeypatch):
    # The child gets no grant from its parent. An invalid project key cannot access a file.
    monkeypatch.setattr(public, "_approved_grant", lambda *_: {"parent": "test-only"})
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    result = public.search_public(_SPEC, "cache", project_id="invalid",
                                  deadline=time.monotonic() + 10)
    assert result == {"state": "not_enabled", "items": []}


@pytest.mark.parametrize("failure", ["invalid_index", "provider_error", "revoke_before_model"])
def test_record_precedes_ranking_even_on_failure(project, capsys, monkeypatch, failure):
    from inferrsi.harness.manager import _session_assist

    grant = _grant(monkeypatch, project[0])
    start(project, capsys, extra=_ARGS)
    records = []
    retain = _session_assist._retain_public

    def save(*args):
        saved = retain(*args)
        records.append(read_retained(project[3], saved["reference"]))
        if failure == "revoke_before_model":
            grant.unlink()
        return saved

    def search(*args, **kwargs):
        return {"state": "ok", "matched": 1, "grant_sha256": public.approval(grant.stem, _SPEC),
                "items": [{"repository": "example/engine", "title": "README.md", "revision": _SHA,
                           "snippet": "transient excerpt", "path": "README.md"}]}

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            return ["inference", "cache", "kernel"]
        if stage == "public_query":
            return "private-literal"
        assert len(records) == 1 and records[0]["matched"] == 1
        assert "transient excerpt" not in json.dumps(records)
        assert "private-literal" not in json.dumps(records)
        if failure == "revoke_before_model":
            assert stage == "shortlist" and "transient excerpt" not in json.dumps(payload)
            return list(range(payload["count"]))
        assert stage == "public_shortlist"
        if failure == "provider_error":
            raise ValueError("ranking unavailable")
        return [999]

    monkeypatch.setattr(public, "search_public", search)
    monkeypatch.setattr(_session_assist, "_retain_public", save)
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    if failure == "revoke_before_model":
        assert cli.main(_assist(project, "--search-public")) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["public_search"]["previews_withheld"] and not result["public_leads"]
    else:
        with pytest.raises(SystemExit):
            cli.main(_assist(project, "--search-public"))
        assert len(records) == 1
        assert len(list((project[3] / "knowledge").glob("public_search-*.json"))) == 1


_OTHER = f"example/runtime@{'c' * 40}:manual"


def _catalog_grant(monkeypatch, root):
    path = _grant(monkeypatch, root)
    grant = json.loads(path.read_text())
    del grant["source"], grant["license_path"]
    grant["allow_snapshot_cache"] = True
    grant["sources"] = [
        {"source": pin, "license_path": "LICENSE", "max_files": 16, "max_bytes": 65536}
        for pin in (_OTHER, _SPEC)
    ]
    path.write_text(json.dumps(grant))
    return path


@pytest.mark.parametrize("problem", [
    "duplicate", "case", "url", "unknown", "no_consent", "mixed", "too_many", "too_large", "bool",
])
def test_reject_bad_catalog_before_fetch(monkeypatch, tmp_path, problem):
    path = _catalog_grant(monkeypatch, tmp_path)
    grant = json.loads(path.read_text())
    source = grant["sources"][0]
    if problem == "no_consent":
        grant["allow_snapshot_cache"] = False
    elif problem == "mixed":
        grant["source"] = _SPEC
    else:
        source.update({
            "duplicate": {"source": _SPEC}, "url": {"source": "https://example.invalid"},
            "case": {"source": _SPEC.replace("example/", "EXAMPLE/")},
            "unknown": {"secret": "not public"}, "too_many": {"max_files": 64},
            "too_large": {"max_bytes": 4 * 1024 * 1024}, "bool": {"max_files": True},
        }[problem])
    path.write_text(json.dumps(grant))
    monkeypatch.setattr(public, "_get", _no_network)
    with pytest.raises(ValueError, match="administrator"):
        public.approved_sources(tmp_path)


def test_intake_freezes_sources_and_limits(project, monkeypatch, capsys):
    path = _catalog_grant(monkeypatch, project[0])
    monkeypatch.setattr(public, "_get", _no_network)
    args = approved_start(start_arguments(project, extra=["--public-sources"]))
    grant = json.loads(path.read_text())
    grant["sources"][0]["max_bytes"] += 1
    path.write_text(json.dumps(grant))
    assert cli.main(args) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "launch_changed"
    assert not project[3].exists()


def _inline_snapshot(*args, data, **kwargs):
    request = json.loads(data)
    assert "path_terms" not in request and "literal" not in request
    return json.dumps(public._snapshot(**request))


def test_assistant_switches_sources_and_refines_on_cached_body(project, capsys, monkeypatch):
    _catalog_grant(monkeypatch, project[0])
    start(project, capsys, extra=["--public-sources"])
    first = {f"docs/{i:02}.md": b"other" for i in range(12)}
    first["docs/overview.md"] = (b"wait_for_transfer invokes runtime_sync\n"
                                 b"buffer release calls wait_for_transfer")
    first["docs/usage.md"] = b"also see wait_for_transfer"
    rows = [_blob(p, v) for p, v in first.items()] + [_blob("LICENSE", b"terms")]
    requests = _source(monkeypatch, rows, first)
    calls = []
    second = b"runtime_sync completes the transfer"
    original = public._get

    def fetch(url, limit):
        calls.append(url)
        if "example/engine/" in url:
            return original(url, limit)
        revision = "c" * 40
        api = "https://api.github.com/repos/example/runtime/git"
        return {
            f"{api}/commits/{revision}": json.dumps({
                "sha": revision, "tree": {"sha": _TREE}}).encode(),
            f"{api}/trees/{_TREE}?recursive=1": json.dumps({
                "sha": _TREE, "truncated": False,
                "tree": [_blob("manual/intro.md", second), _blob("LICENSE", b"terms")]}).encode(),
            f"https://raw.githubusercontent.com/example/runtime/{revision}/manual/intro.md": second,
        }[url]

    def provider(stage, payload, *, deadline):
        if stage == "plan":
            return ["inference", "cache", "kernel"]
        if stage == "public_step":
            assert payload["sources"] == [_OTHER, _SPEC]
            previous = payload["previous"]
            if not previous:
                assert payload["hits"] and not calls
                return {"source_index": 1, "literal": "buffer release"}
            if len(previous) == 1:
                assert previous[0]["matches"][0]["path"] == "docs/overview.md"
                assert "wait_for_transfer" in previous[0]["matches"][0]["snippet"]
                return {"source_index": 1, "literal": "wait_for_transfer"}
            assert len(previous) == 2 and "runtime_sync" in json.dumps(previous[-1])
            return {"source_index": 0, "literal": "runtime_sync"}
        assert stage == "public_shortlist"
        public_hits = [h for h in payload["hits"] if "unverified_public_source" in h]
        assert len(public_hits) == 3 and public_hits[-1]["revision"] == "c" * 40
        assert public_hits[0]["snippet"] == "wait_for_transfer invokes runtime_sync"
        return [public_hits[-1]["index"], public_hits[0]["index"], 0]

    monkeypatch.setattr(public, "_get", fetch)
    monkeypatch.setattr(public, "_run_until", _inline_snapshot)
    # Keep the whole workflow test runnable on CI hosts without ripgrep.
    if not shutil.which("rg"):
        monkeypatch.setattr(shutil, "which", lambda _: "rg")
        monkeypatch.setattr(public, "_snippet", lambda body, term, deadline: next(
            (line for line in body.splitlines() if term in line), None))
    monkeypatch.setattr(session_assist, "make_provider", lambda **_: provider)
    assert cli.main(_assist(project, "--search-public")) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(calls) == 19 and len(requests) == 16
    assert all("wait_for_transfer" not in url and "runtime_sync" not in url for url in calls)
    assert [i["revision"] for i in result["public_leads"]] == ["c" * 40, _SHA]
    assert result["items"][0]["read_args"]
    assert result["public_search"]["state"] == "ok"
    steps = result["public_search"]["steps"]
    assert [s["source"] for s in steps] == [_SPEC, _SPEC, _OTHER]
    assert [s["cache_hit"] for s in steps] == [False, True, False]
    assert [s["matched"] for s in steps] == [1, 2, 1]
    assert steps[0]["selection"] == {"method": "snapshot", "eligible": 14, "fetched": 14}
    for step in steps:
        receipt = read_retained(project[3], step["reference"])
        assert receipt["source"] == step["source"] and receipt["files"]
        assert receipt["local_searches"] == result["references"]
        assert "runtime_sync" not in json.dumps(receipt) and "snippet" not in json.dumps(receipt)


def test_catalog_worker_enforces_scope_and_both_limits(monkeypatch, tmp_path):
    path = _catalog_grant(monkeypatch, tmp_path)
    grant = json.loads(path.read_text())
    grant["sources"][1].update(max_bytes=6, max_files=2)
    path.write_text(json.dumps(grant))
    policy = public.approved_sources(tmp_path)
    expected = policy["grant_sha256"]
    files = {"docs/large.md": b"a" * 10, "docs/m.md": b"one", "docs/n.md": b"two",
             "docs/o.md": b"x", "other/secret.md": b"x", "docs/zero.py": b"x"}
    rows = [_blob(p, v) for p, v in files.items()]
    calls = _source(monkeypatch, rows, files)
    with pytest.raises(public._Revoked):
        public._snapshot(_SPEC + "/unlisted", path.stem, expected, catalog=policy)
    with pytest.raises(public._Revoked):
        public._snapshot(_SPEC, path.stem, expected, ["private"], catalog=policy)
    assert not calls
    with pytest.raises(ValueError, match="licence"):
        public._snapshot(_SPEC, path.stem, expected, catalog=policy)
    assert len(calls) == 2
    calls = _source(monkeypatch, rows + [_blob("LICENSE", b"terms")], files)
    snapshot = public._snapshot(_SPEC, path.stem, expected, catalog=policy)
    assert snapshot["truncated"] and len(calls) == 4
    assert [d["path"] for d in snapshot["documents"]] == ["docs/m.md", "docs/n.md"]
    assert snapshot["selection"] == {"method": "snapshot", "eligible": 4, "fetched": 2}


def test_cache_scoped_to_one_consultation_and_revoked_between_reads(monkeypatch, tmp_path):
    path = _catalog_grant(monkeypatch, tmp_path)
    catalog = public.approved_sources(tmp_path)
    options = {"project_id": path.stem, "deadline": time.monotonic() + 20, "catalog": catalog}
    rows = [_blob("docs/a.md", b"cached"), _blob("LICENSE", b"terms")]
    calls = _source(monkeypatch, rows, {"docs/a.md": b"cached"})
    monkeypatch.setattr(public, "_run_until", _inline_snapshot)
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    monkeypatch.setattr(public, "_snippet", lambda body, term, deadline: body)
    search = public.public_searcher()
    assert not search(_SPEC, "cache", **options)["cache_hit"]
    assert search(_SPEC, "cached", **options)["cache_hit"] and len(calls) == 3
    assert not public.public_searcher()(_SPEC, "cache", **options)["cache_hit"]
    assert len(calls) == 6
    path.unlink()
    monkeypatch.setattr(public, "_snippet", _no_network)
    assert search(_SPEC, "cache", **options) == {"state": "not_enabled", "items": []}
    assert len(calls) == 6


def test_failed_snapshot_is_not_downloaded_twice(monkeypatch, tmp_path):
    path = _catalog_grant(monkeypatch, tmp_path)
    catalog = public.approved_sources(tmp_path)
    options = {"project_id": path.stem, "deadline": time.monotonic() + 20, "catalog": catalog}
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    calls = _source(monkeypatch, [], {}, truncated=True)
    monkeypatch.setattr(public, "_run_until", _inline_snapshot)
    search = public.public_searcher()
    for term in ("first", "second"):
        assert search(_SPEC, term, **options)["state"] == "unavailable"
    assert len(calls) == 2


def test_cache_hit_cannot_reset_the_shared_time_budget(monkeypatch, tmp_path):
    path = _catalog_grant(monkeypatch, tmp_path)
    catalog = public.approved_sources(tmp_path)
    options = {"project_id": path.stem, "deadline": 500, "catalog": catalog}
    now = 100
    monkeypatch.setattr(public.time, "monotonic", lambda: now)
    monkeypatch.setattr(shutil, "which", lambda _: "rg")
    rows = [_blob("docs/a.md", b"cached"), _blob("LICENSE", b"terms")]
    calls = _source(monkeypatch, rows, {"docs/a.md": b"cached"})
    monkeypatch.setattr(public, "_run_until", _inline_snapshot)

    def match(body, term, deadline):
        nonlocal now
        assert deadline == 120
        now = 120
        return body

    monkeypatch.setattr(public, "_snippet", match)
    search = public.public_searcher()
    assert search(_SPEC, "cache", **options)["state"] == "ok"
    monkeypatch.setattr(public, "_snippet", _no_network)
    assert search(_SPEC, "cached", **options)["state"] == "unavailable"
    assert len(calls) == 3


@pytest.mark.parametrize("action", [
    None, {"source_index": -1, "literal": "bogus"}, {"source_index": True, "literal": "x"},
    {"source_index": 1, "literal": "no"}, {"source_index": 0, "literal": "two\nlines"},
    {"source_index": 0, "literal": "x", "url": "https://example.invalid"},
])
def test_bad_or_declined_catalog_actions_never_fetch(action):
    from inferrsi.harness.manager._session_assist import _search_sources

    catalog = {"sources": [{"source": _SPEC}], "grant_sha256": "frozen"}
    result, items = _search_sources(
        "why?", [], lambda *_: action, _no_network, lambda: None,
        {"public_repo": catalog}, 100, lambda: "frozen", lambda r: {**r, "reference": "saved"},
    )
    assert not items
    if action is None:
        assert result["state"] == "skipped"
    else:
        assert result["state"] == "unavailable"
        assert result["steps"][0]["reason"] == "invalid_action"


@pytest.mark.parametrize("stop", ["repeat", "revoked", "early"])
def test_catalog_rechecks_before_next_turn_and_preserves_earlier_work(stop):
    from inferrsi.harness.manager._session_assist import _search_sources

    catalog = {"sources": [{"source": _SPEC}], "grant_sha256": "frozen"}
    calls, saved = [], []

    def provider(stage, payload):
        if saved:
            assert stop != "revoked" and "temporary" in json.dumps(payload["previous"])
            if stop == "early":
                return None
        return {"source_index": 0, "literal": "first" if not saved else "FIRST"}

    def search(*args, **kwargs):
        calls.append(args)
        return {"state": "ok", "grant_sha256": "frozen",
                "items": [{"path": "a.md", "url": "link", "snippet": "temporary"}]}

    def retain(report):
        saved.append(report)
        return {"state": report["state"], "reference": "saved"}

    result, items = _search_sources(
        "why?", [], provider, search, lambda: None, {"public_repo": catalog, "project_id": "p"},
        100, lambda: None if saved and stop == "revoked" else "frozen", retain,
    )
    assert len(calls) == 1 and saved[0]["source"] == _SPEC
    assert bool(items) == (stop != "revoked")
    assert result["state"] == {"repeat": "partial", "revoked": "not_enabled", "early": "ok"}[stop]
