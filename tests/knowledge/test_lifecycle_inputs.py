"""Immutable Git inputs and accounting boundaries for Knowledge maintenance."""

import json
import subprocess
from pathlib import Path

import pytest

from tools.knowledge import lifecycle_inputs
from tools.knowledge.lifecycle_inputs import (
    DATA,
    INVENTORIES,
    Incomplete,
    ParentMismatch,
    Tree,
    accounting,
    compare,
    revisions,
)


def git(*args):
    return subprocess.check_output(["git", *args], encoding="utf-8").strip()


def put(path, content):
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())


def commit(*parents, message="fixture"):
    git("add", "-A")
    return git("commit-tree", git("write-tree"), "-m", message,
               *(flag for parent in parents for flag in ("-p", parent)))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    # A calling checkout may expose its index and fixed baseline via Git's environment.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Fixture")
    git("config", "core.autocrlf", "false")
    git("config", "commit.gpgsign", "false")


def test_unrelated_base_growth_is_not_a_submission_or_a_deletion(repo):
    put(DATA + "old.json", b"123")
    common = commit()
    put(DATA + "new.json", b"456")
    head = commit(common)
    Path(DATA + "new.json").unlink()
    put("evidence/base-only/file", b"large")
    base = commit(common)
    put(DATA + "new.json", b"changed at merge")
    merge = commit(base, head)
    git("update-ref", "HEAD", merge)
    put(DATA + "new.json", b"uncommitted")
    pins = revisions(head, base)
    assert pins == {"base": base, "head": head, "fork": common, "candidate": merge}
    assert revisions(head, None) == {"head": head}
    left, right = Tree.load(common), Tree.load(head)
    assert compare(left, right) == {DATA + "new.json": {"before": None, "after": 3}}
    final = Tree.load(merge)
    assert compare(Tree.load(base), final) == {
        DATA + "new.json": {"before": None, "after": 16}
    }
    assert final.read([DATA + "new.json"])[DATA + "new.json"] == b"changed at merge"
    assert git("rev-parse", "HEAD") == merge
    assert Path(DATA + "new.json").read_bytes() == b"uncommitted"
    with pytest.raises(Incomplete, match="parents"):
        revisions(base, head)
    with pytest.raises(Incomplete):
        revisions("HEAD", None)
    with pytest.raises(Incomplete):
        revisions("0" * 40, None)


def test_newer_main_is_compared_and_other_parent_shapes_stay_rejected(repo):
    put(DATA + "old.json", b"old")
    event = commit()
    put(DATA + "pr.json", b"pr-only")
    head = commit(event)
    Path(DATA + "pr.json").unlink()
    put(DATA + "main.json", b"main-only")
    advanced = commit(event)
    put(DATA + "pr.json", b"pr-only")
    merge = commit(advanced, head)
    git("update-ref", "HEAD", merge)
    pins = revisions(head, event)
    assert pins == {
        "base": advanced, "head": head, "fork": event, "candidate": merge, "event_base": event,
    }
    assert "event_base" not in revisions(head, advanced)
    assert compare(Tree.load(event), Tree.load(head)) == {
        DATA + "pr.json": {"before": None, "after": 7},
    }
    assert compare(Tree.load(advanced), Tree.load(merge)) == {
        DATA + "pr.json": {"before": None, "after": 7},
    }
    put(".git/shallow", (event + "\n").encode())
    with pytest.raises(Incomplete, match="shallow"):
        revisions(head, event)
    Path(".git/shallow").unlink()
    unrelated = commit(message="unrelated")
    for parents, requested in (
        ([unrelated, head], event),
        ([head, advanced], event),
        ([advanced, event], event),
        ([event, head], advanced),
        ([advanced], event),
        ([], event),
        ([advanced, head, unrelated], advanced),
    ):
        git("update-ref", "HEAD", commit(*parents, message="rejected"))
        with pytest.raises(ParentMismatch, match="parents"):
            revisions(head, requested)


def test_ambiguous_or_shallow_history_never_falls_back_to_two_dots(repo):
    put("a", b"")
    left = commit()
    put("b", b"")
    right = commit()
    base, head = commit(left, right), commit(right, left)
    git("update-ref", "HEAD", commit(base, head))
    with pytest.raises(Incomplete, match="merge base"):
        revisions(head, base)
    put(".git/shallow", (left + "\n").encode())
    with pytest.raises(Incomplete, match="shallow"):
        revisions(head, base)
    assert revisions(head, None) == {"head": head}


def _manifest(name, **extras):
    return {"path": name, "schema": "archive-sha256", **extras}


def inventory(path, entries):
    put(path, {"version": 1, "bundles": {"legacy": {"manifests": entries}}})


def test_archive_accounting_follows_each_revision_and_rejects_split_roots(repo):
    inventory(INVENTORIES[0], [_manifest("assets.json")])
    asset = {"bytes": 40, "sha256": "a" * 64}
    put("evidence/legacy/assets.json", asset)
    original = commit()
    put("trace/example/case.json", {})
    Path("evidence").rename("trace/evidence")
    moved = commit(original)
    before, after = (accounting(Tree.load(rev)) for rev in (original, moved))
    assert before["evidence"] == after["evidence"] and after["evidence"]["files"] == 1
    for totals, root in ((before, "evidence"), (after, "trace/evidence")):
        assert totals["external"]["bytes"] == 40
        assert totals["external"]["assets"][asset["sha256"]]["paths"] == [
            f"{root}/legacy/assets.json"
        ]
    put("evidence/legacy/assets.json", asset)
    with pytest.raises(ValueError, match="ambiguous evidence roots"):
        accounting(Tree.load(commit(moved)))


def test_buckets_count_paths_but_managed_declarations_count_distinct_digests(repo, monkeypatch):
    current, historical = INVENTORIES
    put(DATA + "skill_library/records/a.json", b"hello")
    put(DATA + "other", b"hello")
    put(DATA + "skill_library/_compiled/x", b"index")
    put(DATA + "skill_library/skill-index.json", b"index")
    put(".github/release-knowledge/grant.json", b"grant")
    put("tests/fixtures/atomic-reader/sample", b"data")
    put("tests/fixtures/other/unrelated", b"xx")
    inventory(historical, [_manifest("results/artifacts.json", field="archive"),
                           _manifest("old.json"), _manifest("copy.json", field="archive")])
    asset = {"bytes": 100, "sha256": "a" * 64}
    put("evidence/legacy/results/artifacts.json", {"archive": asset})
    put("evidence/legacy/old.json", {"bytes": 20, "sha256": "b" * 64})
    put("evidence/legacy/copy.json", {"archive": asset})
    baseline = commit()
    Path(current).parent.mkdir()
    Path(historical).rename(current)
    cutover = commit(baseline)
    monkeypatch.setattr(lifecycle_inputs, "TOOLS_CUTOVER", cutover)
    totals = accounting(Tree.load(cutover))
    assert accounting(Tree.load(baseline)) == totals
    assert totals["source"] == {"files": 2, "bytes": 10}
    assert totals["derived"] == {"files": 3, "bytes": 15}
    assert totals["fixtures"] == {"files": 1, "bytes": 4}
    assert totals["evidence"]["files"] == 3
    declared = totals["external"]
    assert declared["bytes"] == 120 and declared["legacy_budget_bytes"] == 100
    assert len(declared["assets"]) == 2 and declared["physical_bytes"] is None
    assert declared["assets"]["b" * 64]["paths"] == ["evidence/legacy/old.json"]
    put("evidence/legacy/copy.json", {"archive": {**asset, "bytes": 101}})
    with pytest.raises(ValueError, match="conflicting"):
        accounting(Tree.load(commit(cutover)))
    Path(current).rename(historical)
    with pytest.raises(ValueError, match="conflicting"):
        accounting(Tree.load(commit(baseline)))


def test_flat_inventory_only_for_verified_pre_cutover_snapshots(repo, monkeypatch):
    for key in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE"):
        monkeypatch.setenv(key, "2000-01-01T00:00:00Z")
    current, historical = INVENTORIES
    put(historical, {"version": 1, "bundles": {}})
    baseline = commit()
    branch = commit(baseline)
    Path(current).parent.mkdir()
    Path(historical).rename(current)
    cutover = commit(baseline)
    Path(current).rename(historical)
    regression = commit(cutover)
    monkeypatch.setattr(lifecycle_inputs, "TOOLS_CUTOVER", cutover)
    for revision in (baseline, branch, cutover):
        assert accounting(Tree.load(revision))["external"]["bytes"] == 0
    with pytest.raises(ValueError, match="retired"):
        accounting(Tree.load(regression))
    # Same tree and timestamp as the baseline, but an independent root.
    unrelated = commit(message="unrelated")
    assert unrelated != baseline
    with pytest.raises(Incomplete):
        accounting(Tree.load(unrelated))
    with monkeypatch.context() as patch:
        patch.setattr(lifecycle_inputs, "TOOLS_CUTOVER", "0" * len(cutover))
        with pytest.raises(Incomplete):
            accounting(Tree.load(baseline))
    put(".git/shallow", (branch + "\n").encode())
    with pytest.raises(Incomplete, match="shallow"):
        accounting(Tree.load(branch))
    assert accounting(Tree.load(cutover))["external"]["bytes"] == 0


def test_missing_input_is_unknown_and_unsafe_or_ambiguous_pointers_fail_closed(repo):
    put("evidence/legacy/a", {})
    with pytest.raises(Incomplete):
        accounting(Tree.load(commit()))
    inventory(INVENTORIES[0], [_manifest("gone")])
    with pytest.raises(Incomplete):
        accounting(Tree.load(commit()))
    inventory(INVENTORIES[0], [_manifest("../escape")])
    with pytest.raises(ValueError, match="path"):
        accounting(Tree.load(commit()))
    inventory(INVENTORIES[1], [])
    with pytest.raises(ValueError, match="ambiguous"):
        accounting(Tree.load(commit()))


@pytest.mark.parametrize("entries", [
    None, {}, [None], [{"schema": "other"}], [_manifest("a")],
    [_manifest("a", field="wrong")], [_manifest("b", field="archive")],
    [_manifest("a", field=None)], [_manifest("c")],
])
def test_malformed_pointers_do_not_report_a_zero_or_unrelated_size(repo, entries):
    asset = {"sha256": "a" * 64, "bytes": 123}
    put("evidence/legacy/a", {"archive": asset, "wrong": asset, **asset})
    put("evidence/legacy/b", asset)
    put("evidence/legacy/c", {"bytes": True, "sha256": "a" * 64})
    inventory(INVENTORIES[0], entries)
    with pytest.raises(ValueError):
        accounting(Tree.load(commit()))
