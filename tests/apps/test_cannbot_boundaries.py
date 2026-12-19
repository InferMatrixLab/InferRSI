"""Synthetic upstream processes exercise the actual CLI and raw-byte boundary."""

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from inferrsi.apps.integrations.cannbot import project
from inferrsi.apps.integrations.cannbot.read_worker import _MAX_UPSTREAM, _SCRIPT

REPO = Path(__file__).resolve().parents[2]
REVISION = "ab" * 20


def cli(*args, cwd=None, timeout=12):
    return subprocess.run(
        [sys.executable, "-m", "inferrsi", *args],
        cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False,
    )


def discovery():
    return {"schema_version": "knowledge-discovery.v1", "cards": 1,
            "index": {"built_repository_state": {"commit": REVISION}}}


def commit_revision(source):
    subprocess.run(
        ["git", "-C", str(source), "-c", "user.name=Synthetic Fixture",
         "-c", "user.email=fixture@example.invalid", "-c", "commit.gpgsign=false",
         "commit", "--allow-empty", "-qm", "synthetic revision"], check=True,
    )
    return subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True,
    ).strip()


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    root = tmp_path / "project"
    root.mkdir()
    (root / ".git").mkdir()
    monkeypatch.chdir(root)
    source = tmp_path / "upstream"
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    monkeypatch.setattr(sys.modules[__name__], "REVISION", commit_revision(source))
    (source / "knowledge/ops").mkdir(parents=True)
    card = source / "knowledge/ops/card.md"
    card.write_text("\n".join(f"synthetic line {i}" for i in range(401)))
    script = source / ".agents/skills/knowledge-query/scripts/knowledge_query.py"
    script.parent.mkdir(parents=True)
    native = script.parent / "retrieval"
    native.mkdir()
    (native / "__init__.py").touch()
    (native / "index.py").write_text(
        "import hashlib\n"
        "def load_contract(root):\n"
        "    return None, lambda text: ({}, text)\n"
        "def card_fingerprint(metadata, body):\n"
        "    return hashlib.sha256(body.encode()).hexdigest()\n"
    )
    script.write_text(f"import json\nprint(json.dumps({discovery()!r}))\n")
    project.enable(upstream=source, python=Path(sys.executable), platforms=["a2"])
    return source, script, card


def search_payload(card):
    return {"schema_version": "knowledge-search.v5", "index": discovery()["index"],
            "results": [{"path": "ops/card", "title": "synthetic", "score": 1.0,
                         "platforms": ["a2"],
                         "card_sha256": hashlib.sha256(card.read_bytes()).hexdigest()}]}


def set_source(script, raw):
    script.write_text(f"import sys\nsys.stdout.buffer.write({raw!r})\n")


@pytest.mark.parametrize("change", ["revoked", "git_marker", "git_admin"])
def test_managed_calls_recheck_the_original_checkout(upstream, tmp_path, monkeypatch, change):
    from inferrsi.apps.integrations.external_channels import freeze_project, round_provider

    root = Path.cwd().resolve()
    marker = root / ".git"
    grant_path = project._grant_path(root)
    grant = project.load_grant(root)
    if change == "git_admin":
        marker.rmdir()
        admin = tmp_path / "git admin"
        admin.mkdir()
        marker.write_text(f"gitdir: ../{admin.name}\n", encoding="utf-8")
        grant["checkout_identity"] = project.checkout_identity(root)
        grant_path.write_bytes(project._json(grant))
    binding = freeze_project(root, source="cannbot-knowledge")
    assert binding is not None
    settings = {"channel": "cannbot-knowledge", "backend": "ascend", "platform": "a2"}
    provider = round_provider({
        "external_knowledge_project": binding, "external_knowledge": settings,
    })
    calls = []
    card_digest = "a" * 64

    def native(grant, action, arguments, *, timeout, request=None):
        assert grant["project_root"] == str(root)
        calls.append(action)
        return {"state": "ok", "revision": REVISION, "items": [], "page": 1, "pages": 1,
                "text": "test card", "locator": "ops/card", "card_sha256": card_digest}

    monkeypatch.setattr(project, "_run", native)
    other = tmp_path / "unrelated"
    (other / ".git").mkdir(parents=True)
    monkeypatch.chdir(other)
    assert provider.search("query", settings=settings, limit=1, timeout=5)["state"] == "ok"
    provider.read("ops/card", revision=REVISION, expected_sha256=card_digest, page=1, timeout=5)
    assert calls == ["discover", "search", "read"]
    calls.clear()
    if change == "revoked":
        grant_path.unlink()
    elif change == "git_marker":
        marker.rename(root / "previous-git")
        marker.mkdir()
        grant["checkout_identity"] = project.checkout_identity(root)
        grant_path.write_bytes(project._json(grant))
        assert project.load_grant(root) == grant
    else:
        # The marker still names the same path and the ordinary grant is valid.
        admin.rename(tmp_path / "previous-admin")
        admin.mkdir()
        assert project.load_grant(root) == grant
    assert provider.search("query", settings=settings, limit=1, timeout=5)["state"] != "ok"
    with pytest.raises(ValueError, match="CANNBot read failed"):
        provider.read("ops/card", revision=REVISION, expected_sha256=card_digest, page=1, timeout=5)
    assert not calls


@pytest.mark.parametrize("raw", [
    b'{"cards": 1, "cards": 2}', b'{"x": NaN}', b'{"x": Infinity}',
    b'{"x": -Infinity}', b'{"x": 1e999}', b'[]', b'{"x": {"y": 1, "y": 2}}',
    b'\xff', b'{"schema_version": "knowledge-discovery.v1", "cards": 1, "index": []}',
])
def test_rejects_original_source_bytes(upstream, raw):
    _, script, _ = upstream
    set_source(script, raw)
    assert project.describe()["state"] == "rejected"


@pytest.mark.parametrize("mutation", [
    {"results": {}}, {"results": [42]},
    {"results": [{"path": "ops/card", "score": "bad"}]},
    {"index": []},
    {"index": {"built_repository_state": {}}},
    {"index": {"built_repository_state": {"commit": "unversioned"}}},
])
def test_search_shape_is_rejected(upstream, mutation):
    _, script, card = upstream
    set_source(script, json.dumps({**search_payload(card), **mutation}).encode())
    with pytest.raises(project.ChannelFailure) as error:
        project.search("query")
    assert error.value.state == "rejected"


def test_source_cap_precedes_card_reads(upstream):
    _, script, card = upstream
    payload = search_payload(card)
    first = payload["results"][0]
    # These extra rows are well-shaped, but their files do not exist. Reading
    # either of them would reject the query instead of returning the first hit.
    payload["results"].extend([
        {**first, "path": "ops/not-requested-a"},
        {**first, "path": "ops/not-requested-b"},
    ])
    script.write_text(
        "import json, sys\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {payload!r}))\n"
    )
    result = cli("find", "tiling", "--external-limit", "1", "--json")
    assert result.returncode == 0, result.stderr
    response = json.loads(result.stdout)["external"][0]
    assert response["state"] == "ok"
    assert [hit["locator"] for hit in response["items"]] == ["ops/card"]


def test_search_reads_non_ascii_json_from_isolated_upstream(upstream):
    _, script, card = upstream
    title = "中文标题"
    payload = search_payload(card)
    payload["results"][0]["title"] = title
    script.write_text(
        "import json, sys\n"
        "assert sys.flags.isolated\n"
        "python_options = sys.orig_argv[1:-len(sys.argv)]\n"
        "assert ('-X', 'utf8') in zip(python_options, python_options[1:])\n"
        "assert sys.flags.utf8_mode\n"
        f"print(json.dumps({payload!r}, ensure_ascii=False))\n",
        encoding="utf-8",
    )

    response = project.search("query")
    assert response["items"][0]["title"] == title


def test_unknown_schema_is_version_mismatch(upstream):
    _, script, _ = upstream
    set_source(script, json.dumps({**discovery(), "schema_version": "future"}).encode())
    assert project.describe()["state"] == "version_mismatch"


@pytest.mark.parametrize("pipe", ["stdout", "stderr"])
def test_output_cap_stops_a_producer_before_it_finishes(upstream, pipe):
    source, script, _ = upstream
    marker = source / "finished"
    script.write_text(
        "import sys, time\nfrom pathlib import Path\n"
        f"sys.{pipe}.buffer.write(b'x' * {_MAX_UPSTREAM + 1})\n"
        f"sys.{pipe}.flush()\ntime.sleep(3)\n"
        "Path('finished').touch()\n"
    )
    started = time.monotonic()
    assert project.describe(timeout=6)["state"] == "rejected"
    assert time.monotonic() - started < 2
    assert not marker.exists()


def test_read_binds_all_pages_to_search_digest(upstream):
    _, script, card = upstream
    script.write_text(
        "import json, sys\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {search_payload(card)!r}))\n"
    )
    result = cli("find", "synthetic", "--backend", "ascend", "--json")
    assert result.returncode == 0, result.stderr
    hit = json.loads(result.stdout)["external"][0]["items"][0]
    opened = cli(*shlex.split(hit["open"])[1:])
    body = json.loads(opened.stdout)
    assert body["revision"] == REVISION
    assert body["card_sha256"] == hit["card_sha256"]
    assert body["has_more"]
    page = cli(*shlex.split(hit["open"])[1:], "--page", "2")
    assert json.loads(page.stdout)["card_sha256"] == hit["card_sha256"]
    assert json.loads(page.stdout)["revision"] == REVISION
    card.write_text("changed")
    changed = cli(*shlex.split(hit["open"])[1:], "--page", "2")
    assert changed.returncode != 0
    assert "changed since the search" in changed.stderr
    assert not changed.stdout
    bookmarked = cli("read", "--locator", "cannbot://ops/card")
    assert bookmarked.returncode == 0, bookmarked.stderr
    current = json.loads(bookmarked.stdout)
    assert current["card_sha256"] == hashlib.sha256(card.read_bytes()).hexdigest()


@pytest.mark.parametrize("locator", ["-pages", "--session", "--", "notes-2", "ops/-another"])
def test_cannbot_find_and_read_arguments_replay(upstream, locator):
    source, script, card = upstream
    (source / "knowledge" / f"{locator}.md").write_bytes(card.read_bytes())
    payload = search_payload(card)
    payload["results"][0]["path"] = locator
    script.write_text(
        "import json, sys\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' else {payload!r}))\n"
    )
    found = cli("find", "synthetic", "--backend", "ascend", "--json")
    assert found.returncode == 0, found.stderr
    hit = json.loads(found.stdout)["external"][0]["items"][0]
    assert shlex.split(hit["open"])[1:] == hit["read_args"]
    opened = cli(*hit["read_args"])
    # A prefixed first read exercises continuation independently of the Find command.
    first = json.loads(cli("read", "--locator", "cannbot://" + locator).stdout)
    replay = cli(*first["next_read_args"])
    assert (opened.returncode, replay.returncode) == (0, 0), (opened.stderr, replay.stderr)
    if not locator.startswith("-"):
        assert hit["read_args"][1:3] == ["--locator", locator]
    assert first["next_read_args"] == [*hit["read_args"], "--page", "2"]
    second = json.loads(replay.stdout)
    assert second["page"] == 2 and second["text"].startswith("synthetic line 200\n")
    for page in (json.loads(opened.stdout), first, second):
        assert page["locator"] == locator
        assert page["revision"] == REVISION
        assert page["card_sha256"] == hit["card_sha256"]


def test_read_refuses_path_escape(upstream):
    source, _, _ = upstream
    (source / "private.md").write_text("not knowledge")
    result = cli("read", "--locator", "cannbot://../private")
    assert result.returncode != 0
    assert "not knowledge" not in result.stdout + result.stderr


@pytest.mark.parametrize("page", [1, 2])
def test_read_rejects_revision_drift_with_unchanged_card(upstream, page):
    source, script, card = upstream
    script.write_text(
        "import json, sys\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {search_payload(card)!r}))\n"
    )
    found = json.loads(cli("find", "synthetic", "--json").stdout)["external"][0]
    hit = found["items"][0]
    assert f"--revision {found['revision']}" in hit["open"]
    changed_revision = commit_revision(source)
    assert changed_revision != found["revision"]
    result = cli(*shlex.split(hit["open"])[1:], "--page", str(page))
    assert result.returncode != 0
    assert "revision changed since the search" in result.stderr
    assert "synthetic line" not in result.stdout + result.stderr
    current = project.read(hit["locator"], page=page)
    assert current["revision"] == changed_revision
    assert current["card_sha256"] == hit["card_sha256"]


def test_read_rejects_revision_change_during_read(upstream, monkeypatch, capsys):
    from inferrsi.apps.integrations.cannbot import read_worker

    source, _, _ = upstream
    original = read_worker._card_bytes

    def changing_card(root, locator):
        raw = original(root, locator)
        commit_revision(source)
        return raw

    monkeypatch.setattr(read_worker, "_card_bytes", changing_card)
    with pytest.raises(SystemExit):
        read_worker.read(source, {"locator": "ops/card", "expected_revision": REVISION})
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "version_mismatch"
    assert "text" not in result


def test_read_uses_approved_checkout_not_inherited_git_directory(upstream, monkeypatch):
    source, _, _ = upstream
    monkeypatch.setenv("GIT_DIR", str(source / "nonexistent-git-directory"))
    assert project.read("ops/card", expected_revision=REVISION)["revision"] == REVISION


@pytest.mark.parametrize("revision", ["", "HEAD", "abc", "A" * 40, "a" * 39, 42])
def test_read_rejects_invalid_expected_revision_before_worker(monkeypatch, revision):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid revision started a worker")

    monkeypatch.setattr(project, "_run", unexpected)
    with pytest.raises(project.ChannelFailure, match="expected_revision"):
        project.read("ops/card", expected_revision=revision)


def test_native_fingerprint_and_raw_byte_digest_are_distinct(upstream):
    _, script, card = upstream
    native = script.parent / "retrieval/index.py"
    native.write_text(native.read_text().replace(
        "hashlib.sha256(body.encode())", "hashlib.sha256(b'parsed:' + body.encode())"
    ))
    raw_digest = hashlib.sha256(card.read_bytes()).hexdigest()
    native_digest = hashlib.sha256(b"parsed:" + card.read_bytes()).hexdigest()
    payload = search_payload(card)
    payload["results"][0]["card_sha256"] = native_digest
    set_source(script, json.dumps(payload).encode())
    hit = project.search("query")["items"][0]
    assert hit["source_card_sha256"] == native_digest
    assert hit["card_sha256"] == raw_digest != native_digest
    assert project.read(hit["locator"], expected_sha256=raw_digest)["card_sha256"] == raw_digest
    card.write_text("different indexed content")
    with pytest.raises(project.ChannelFailure) as error:
        project.search("query")
    assert error.value.state == "index_stale"


def test_missing_native_index_keeps_local_find(upstream, capsys):
    from inferrsi.apps.cli import main

    _, script, _ = upstream
    script.write_text("import sys\nsys.exit('knowledge index is missing: private-index-path')\n")
    args = ["find", "cache per-step masks ran out of device memory", "--json"]
    assert main([*args, "--no-external"]) == 0
    local = json.loads(capsys.readouterr().out)
    assert local["items"]
    assert main(args) == 0
    rendered = capsys.readouterr().out
    answer = json.loads(rendered)
    assert answer["items"] == local["items"]
    source, = answer["external"]
    assert source["state"] == "index_stale" and source["count"] == 0
    assert "knowledge_index.py build" in source["fix"]
    assert "private-index-path" not in rendered


@pytest.mark.parametrize("backend", [[], ["--backend", "ascend"]])
def test_outside_git_project_reports_not_enabled(tmp_path, monkeypatch, backend):
    root = tmp_path.resolve()
    if any((parent / ".git").exists() for parent in (root, *root.parents)):
        pytest.skip("temporary directory is inside a Git project")
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    result = cli("find", "tiling", *backend, "--json", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["items"]
    assert payload["external"][0]["state"] == "not_enabled"
    assert "Git project" in payload["external"][0]["fix"]
    assert project.SETUP_GUIDE in payload["external"][0]["fix"]


@pytest.mark.parametrize("backend_args", [(), ("--backend", "ascend")])
@pytest.mark.parametrize("query, local_empty", [("tiling", False), ("qzxvjkqzxvjk", True)])
@pytest.mark.parametrize("json_output", [False, True])
def test_uninstalled_channel_suggests_setup_with_complete_link(
    tmp_path, monkeypatch, backend_args, query, local_empty, json_output,
):
    home, root = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (root / ".git").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    local_only = cli("find", query, *backend_args, "--no-external", "--json", cwd=root)
    assert local_only.returncode == 0, local_only.stderr
    local_payload = json.loads(local_only.stdout)

    output_flags = ["--json"] if json_output else []
    result = cli("find", query, *backend_args, *output_flags, cwd=root)
    assert result.returncode == 0, result.stderr
    if json_output:
        payload = json.loads(result.stdout)
        assert payload["items"] == local_payload["items"]
        assert payload["matched"] == local_payload["matched"]
        expected_no_match = (
            (None if backend_args else True) if local_empty else False
        )
        assert payload["no_match"] is expected_no_match
        entry = payload["external"][0]
        assert entry["channel"] == "cannbot-knowledge"
        assert entry["state"] == "not_enabled"
        guidance = entry["fix"]
    else:
        assert ("local_no_match\t" in result.stdout) is local_empty
        assert "[not_enabled]" in result.stdout
        guidance = result.stdout
    assert "install cannbot-knowledge if needed" in guidance
    assert project.SETUP_GUIDE in guidance
    assert "--platform <platform>" in guidance
    assert "--no-external" in guidance
    # A suggestion must not silently install or authorize an external source.
    assert not (home / ".config/inferrsi/cannbot-projects").exists()


@pytest.mark.parametrize("args", [("--backend", "cuda"), ("--backend", "ascend", "--no-external")])
def test_explicit_local_only_conditions_omit_setup_suggestion(upstream, args):
    _, script, _ = upstream
    project.disable()
    script.write_text("raise RuntimeError('source must not be probed')\n")
    result = cli("find", "tiling", *args, "--json")
    assert result.returncode == 0, result.stderr
    assert "external" not in json.loads(result.stdout)
    assert project.SETUP_GUIDE not in result.stdout + result.stderr


def test_installed_but_disabled_source_suggests_setup_without_probing(upstream):
    source, script, _ = upstream
    project.disable()
    marker = source / "unexpected-probe"
    script.write_text("from pathlib import Path\nPath('unexpected-probe').touch()\n")
    info = json.loads(cli("cannbot", "describe").stdout)
    assert info["state"] == "not_enabled"
    assert project.SETUP_GUIDE in info["fix"]
    assert "if needed" in info["fix"]
    assert not marker.exists()


def test_unreadable_grant_suggests_permissions_repair_not_reinstall(upstream, monkeypatch):
    grant_path = project._grant_path(project.project_root())
    assert grant_path.is_file()
    real_open = Path.open

    def deny_grant(self, *args, **kwargs):
        if self == grant_path:
            raise PermissionError("permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_grant)
    info = project.describe()
    assert info["state"] == "not_enabled"
    assert "could not be read" in info["detail"]
    assert "ownership and permissions" in info["fix"]
    assert "install cannbot-knowledge" not in info["fix"]
    assert project.SETUP_GUIDE in info["fix"]


@pytest.mark.parametrize("missing", ["checkout", "knowledge_dir", "query_script", "interpreter"])
def test_missing_or_incomplete_approved_dependency_includes_installation_guidance(
    upstream, missing,
):
    source, script, _ = upstream
    marker = source / "unexpected-probe"
    if missing == "checkout":
        source.rename(source.with_name("missing-checkout"))
    elif missing == "knowledge_dir":
        script.write_text("from pathlib import Path\nPath('unexpected-probe').touch()\n")
        shutil.rmtree(source / "knowledge")
    elif missing == "query_script":
        (source / _SCRIPT).unlink()
    else:
        path = project._grant_path(project.project_root())
        grant = project.load_grant()
        grant["python"] = str(source / "missing-python")
        path.write_text(json.dumps(grant))
    result = cli("find", "tiling", "--backend", "ascend", "--json")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["items"]
    assert payload["external"][0]["state"] == "unreachable"
    assert project.SETUP_GUIDE in payload["external"][0]["fix"]
    assert not marker.exists()


def test_print_external_keeps_long_and_multiline_fix_untruncated_on_one_line(capsys):
    from inferrsi.apps.cli import _print_external

    long_fix = "line1\nline2\t" + project.SETUP_GUIDE + " " + ("x" * 160)
    _print_external({
        "external": [{
            "channel": "cannbot-knowledge",
            "state": "not_enabled",
            "detail": "not enabled",
            "fix": long_fix,
        }],
    })
    output = capsys.readouterr().out
    fix_lines = [line for line in output.splitlines() if line.startswith("     fix: ")]
    assert len(fix_lines) == 1
    assert project.SETUP_GUIDE in fix_lines[0]
    assert "x" * 160 in fix_lines[0]
    assert "\\n" in fix_lines[0] and "\\t" in fix_lines[0]


def test_docs_setup_fix_and_guide_anchors_stay_in_sync():
    guide = REPO / "docs/guides/knowledge/external-channels.md"
    operations = REPO / "docs/guides/operations.md"
    guide_text = guide.read_text(encoding="utf-8")
    operations_text = operations.read_text(encoding="utf-8")
    assert project.SETUP_GUIDE.endswith(
        "/docs/guides/knowledge/external-channels.md#setting-one-up"
    )
    assert project._SETUP_FIX in guide_text
    assert "## Setting one up" in guide_text
    assert "### Verify the installation" in guide_text
    assert "knowledge/external-channels.md#verify-the-installation" in operations_text


def test_platform_override_and_cuda_gate(upstream):
    _, script, card = upstream
    script.write_text(
        "import json, sys\n"
        "if sys.argv[1] == 'search':\n"
        "    assert sys.argv[sys.argv.index('--platform') + 1] == 'a3'\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {search_payload(card)!r}))\n"
    )
    result = cli("find", "synthetic", "--platform", "a3", "--json")
    assert json.loads(result.stdout)["external"][0]["state"] == "ok"
    retired = cli("find", "tiling", "--external-source", "cannbot-knowledge")
    assert retired.returncode == 2 and "invalid choice" in retired.stderr
    script.write_text("raise RuntimeError('must not be called')\n")
    for args in (("--backend", "cuda"), ("--no-external",)):
        result = cli("find", "tiling", *args, "--json")
        assert "external" not in json.loads(result.stdout)


def test_public_find_displays_an_external_only_hit_and_managed_capture_stays_local(upstream):
    from inferrsi.apps.views.codex_knowledge import decode, invocation

    _, script, card = upstream
    invoked = script.with_suffix(".invoked")
    script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "Path(__file__).with_suffix('.invoked').touch()\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {search_payload(card)!r}))\n"
    )
    query = "zzcanaryexternalonlyqv"
    encoded = cli("find", query, "--backend", "ascend", "--json")
    assert encoded.returncode == 0, encoded.stderr
    result = json.loads(encoded.stdout)
    assert result["no_match"] is False and result["items"] == []
    external, = result["external"]
    assert external["state"] == "ok" and external["count"] == 1
    assert external["items"][0]["locator"] == "ops/card"
    rendered = cli("find", query, "--backend", "ascend")
    assert rendered.returncode == 0 and "ops/card" in rendered.stdout
    assert rendered.stdout.startswith("local_no_match\t")
    historical_json = json.dumps({**result, "no_match": True})
    historical_text = rendered.stdout.replace("local_no_match\t", "no_match\t", 1)
    for flags, output in ((["--json"], encoded.stdout), ([], rendered.stdout),
                          (["--json"], historical_json), ([], historical_text)):
        call = invocation(["inferrsi", "find", query, "--backend", "ascend", *flags])
        event, complete, _ = decode(call, 0, output)
        assert complete and event["materials"] == [{"ref": "cannbot-knowledge:ops/card"}]
    assert invoked.exists()
    invoked.unlink()

    campaign = Path.cwd() / "campaign"
    created = cli("evidence", "init", "--directory", str(campaign), "--id", "local-lookup")
    assert created.returncode == 0, created.stderr
    captured = cli("find", query, "--session", str(campaign),
                   "--backend", "ascend")
    assert captured.returncode == 0, captured.stderr
    doc = json.loads((campaign / json.loads(captured.stdout)["reference"]["path"]).read_text())
    assert doc["retrieval"]["calls"] == ["find"]
    assert doc["items"] == [] and doc["contexts"] == []
    assert not invoked.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
@pytest.mark.parametrize("phase", ["discover", "search"])
def test_cli_deadline_kills_upstream_descendants(upstream, phase):
    source, script, _ = upstream
    script.write_text(
        "import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
        f"if sys.argv[1] == {phase!r}:\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    Path('pids.json').write_text(json.dumps([os.getpid(), child.pid]))\n"
        "    time.sleep(30)\n"
        f"print(json.dumps({discovery()!r}))\n"
    )
    started = time.monotonic()
    result = cli("find", "tiling", "--external-timeout", "0.8", "--json", timeout=5)
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 4
    entry = json.loads(result.stdout)["external"][0]
    assert entry["state"] == "timeout"
    assert entry["elapsed_ms"] >= 700
    assert "items" not in entry
    pids = json.loads((source / "pids.json").read_text())
    for pid in pids:
        # Linux may briefly retain a reparented zombie; it cannot execute work.
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                               capture_output=True, text=True, check=False).stdout.strip()
        assert not state or state.startswith("Z"), (pid, state)


def test_cli_larger_budget_reaches_subprocess(upstream):
    _, script, card = upstream
    script.write_text(
        "import json, sys, time\ntime.sleep(0.4)\n"
        f"print(json.dumps({discovery()!r} if sys.argv[1] == 'discover' "
        f"else {search_payload(card)!r}))\n"
    )
    short = cli("find", "tiling", "--external-timeout", "0.6", "--json")
    assert json.loads(short.stdout)["external"][0]["state"] == "timeout"
    long = cli("find", "tiling", "--external-timeout", "5", "--json")
    assert json.loads(long.stdout)["external"][0]["state"] == "ok"


@pytest.mark.parametrize("count", [1, 3])
def test_nonreturning_adapter_cannot_hold_cli_exit(count):
    code = f'''
import json, threading, time
from inferrsi.knowledge.channels import ChannelRegistry, search_channels
class Hung:
    name = "hung"
    backend = "ascend"
    def describe(self, *, request):
        threading.Event().wait()
started = time.monotonic()
results = search_channels(ChannelRegistry([Hung() for _ in range({count})]),
                          "q", backend="ascend", timeout=0.1)
print(json.dumps({{"elapsed": time.monotonic() - started,
                  "states": [r.status.state for r in results],
                  "times": [r.elapsed_ms for r in results]}}))
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            timeout=3, check=True)
    data = json.loads(result.stdout)
    assert data["states"] == ["timeout"] * count
    assert data["elapsed"] < 0.25
    assert all(t >= 80 for t in data["times"])
