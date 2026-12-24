"""Exercise both baselines through the documented, offline invocation."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.doc_navigation.markdown import links, parse, tables
from tools.doc_navigation.snapshot import Snapshot, Unchecked
from tools.knowledge.git_read import GitVersionError, require_git_version

ROOT = Path(__file__).resolve().parents[2]
OPERATIONS = "docs/guides/operations.md"


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.org",
         "-c", "commit.gpgsign=false", *args],
        cwd=root, text=True,
    ).strip()


def commit(root, **files):
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-qm", "fixture")
    return git(root, "rev-parse", "HEAD")


def run(root, *args, parents=(), runner=None, fail=False):
    env = {**os.environ, "PYTHONPATH": str(root.parent / "shadow")}
    env.pop("GITHUB_ACTIONS", None)
    env.update(runner or {})
    if parents:
        env["PR_BASE_SHA"], env["PR_HEAD_SHA"] = parents
    result = subprocess.run(
        [sys.executable, "-B", "-E", "-S", "-m", "tools.doc_navigation",
         "--report", "json", "--head", "HEAD", *args],
        capture_output=True, text=True, cwd=root, env=env,
    )
    assert result.returncode == (2 if fail else 0), result.stderr + result.stdout
    report = json.loads(result.stdout)
    if fail:
        assert report["status"] == "unchecked" and report["reason"]
        assert "findings" not in report
    else:
        assert report["status"] == "complete"
    return report


def merge_context(merge):
    return dict(
        GITHUB_ACTIONS="true", GITHUB_EVENT_NAME="pull_request", GITHUB_BASE_REF="main",
        GITHUB_REF="refs/pull/42/merge", GITHUB_SHA=merge,
    )


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "source with spaces"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    shutil.copytree(ROOT / "tools/doc_navigation", root / "tools/doc_navigation",
                    ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tools/knowledge").mkdir()
    shutil.copy(ROOT / "tools/knowledge/git_read.py", root / "tools/knowledge")
    assert not (root / "tools/__init__.py").exists()
    shadow = tmp_path / "shadow/tools"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("raise RuntimeError('shadow')", encoding="utf-8")
    commit(root, **{"README.md": "# Start\n", "target.md": "## Before\n"})
    return root


def test_ignoring_environment_blocks_shadow_package(repo):
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "tools.doc_navigation", "--head", "HEAD"],
        capture_output=True, text=True, cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo.parent / "shadow")},
    )
    assert result.returncode != 0 and "RuntimeError: shadow" in result.stderr
    assert run(repo)["status"] == "complete"


def test_local_and_ready_see_different_trees(repo, tmp_path):
    ancestor = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "topic")
    tip = commit(repo, **{"README.md": "# Start\n[guide](target.md#before)\n"})
    git(repo, "checkout", "-q", "main")
    base = commit(repo, **{"target.md": "## After\n"})
    git(repo, "checkout", "-q", "topic")
    local = run(repo, "--base", "main", "--expected-base", base)
    assert local["revisions"] == {
        "mode": "local", "base_tip": base, "base": ancestor, "head": tip,
    }
    assert not local["findings"]
    run(repo, "--base", "main", "--expected-base", ancestor, fail=True)
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-edit", "topic")
    clone = tmp_path / "shallow checkout"
    git(tmp_path, "clone", "-q", "--depth=2", repo.as_uri(), str(clone))
    assert git(clone, "rev-parse", "--is-shallow-repository") == "true"
    nested = clone / "tools/doc_navigation"
    root = Path(git(nested, "rev-parse", "--show-toplevel"))
    ready = run(root, "--ready", "--base", "HEAD^1", parents=(base, tip))
    assert ready["revisions"] == {
        "mode": "ready", "base": base, "pr_head": tip, "head": git(repo, "rev-parse", "HEAD"),
    }
    assert ready["trees"] == {
        "base": git(repo, "rev-parse", "HEAD^1^{tree}"),
        "head": git(repo, "rev-parse", "HEAD^{tree}"),
    }
    assert [f["target"] for f in ready["findings"]] == ["target.md#before"]
    # The event base is outside depth two. Only the merged tree breaks the link.
    merge = ready["revisions"]["head"]
    git(root, "update-ref", "refs/remotes/pull/42/merge", merge)
    runner = merge_context(merge)
    drift = run(root, "--ready", "--base", "HEAD^1", parents=(ancestor, tip), runner=runner)
    assert drift["revisions"] == {
        "mode": "ready-merge", "base": base, "pr_head": tip, "head": merge,
        "event_base": ancestor, "event_base_status": "unchecked", "merge_ref": "refs/pull/42/merge",
    }
    assert drift["trees"] == ready["trees"]
    assert drift["findings"] == ready["findings"]
    assert not drift["remote_freshness_verified"]
    run(root, "--ready", "--base", "HEAD^1", parents=(ancestor, tip), fail=True)
    run(root, "--ready", "--base", "HEAD^1", parents=(tip, base), fail=True)
    run(root, "--ready", "--base", "HEAD^1", parents=(base, ancestor), fail=True)
    assert not list(clone.rglob("*.pyc"))
    single = tmp_path / "depth one"
    git(tmp_path, "clone", "-q", "--depth=1", repo.as_uri(), str(single))
    report = run(single, "--ready", "--base", "HEAD^1", parents=(base, tip), fail=True)
    assert "ordered event parents" in report["reason"]
    git(single, "update-ref", "refs/remotes/pull/42/merge", merge)
    run(single, "--ready", "--base", "HEAD^1", parents=(ancestor, tip), runner=runner, fail=True)


def test_ready_base_drift_requires_the_run_merge_and_exact_pr_head(repo):
    ancestor = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "topic")
    head = commit(repo, **{"README.md": "[bad](missing.md)"})
    git(repo, "checkout", "-q", "main")
    base = commit(repo, **{"target.md": "changed"})
    git(repo, "merge", "-q", "--no-edit", "topic")
    merge = git(repo, "rev-parse", "HEAD")
    runner = merge_context(merge)

    def reject(parents=(ancestor, head), **overrides):
        run(repo, "--ready", "--base", "HEAD^1", parents=parents,
            runner={**runner, **overrides}, fail=True)

    tracking = "refs/remotes/pull/42/merge"
    reject()  # Missing checkout ref.
    git(repo, "update-ref", tracking, base)
    reject()
    git(repo, "update-ref", tracking, merge)
    reject(GITHUB_SHA=base)
    reject((base, head), GITHUB_SHA=base)
    reject(GITHUB_BASE_REF="release")
    reject(GITHUB_EVENT_NAME="pull_request_target")
    reject(GITHUB_REF="refs/pull/42/head")
    reject(GITHUB_REF="refs/pull/43/merge")
    reject((ancestor, base))
    reject((head, base))
    for invalid in ("", "0" * 40, ancestor[:8], head, merge):
        reject((invalid, head))


def test_missing_base_unrelated_histories_and_missing_blob(repo):
    run(repo, "--base", "not-a-branch", fail=True)
    git(repo, "checkout", "-q", "--orphan", "unrelated")
    commit(repo, **{"README.md": "new root"})
    run(repo, "--base", "main", fail=True)
    with pytest.raises(Unchecked, match="missing blob"):
        Snapshot("tree", {"README.md": "0" * 40}).read({"README.md"})
    with pytest.raises(GitVersionError, match="2.45"):
        require_git_version("git version 2.44.0")


def test_deleted_entry_cannot_silently_reduce_coverage(repo):
    commit(repo, **{"AGENTS.md": "[read](README.md)"})
    git(repo, "rm", "-q", "AGENTS.md")
    commit(repo)
    assert "AGENTS.md" in run(repo, "--base", "HEAD^", fail=True)["reason"]


def test_committed_content_duplicates_and_unchanged_entries(repo):
    link = "[x](target.md#before)"
    commit(repo, **{"README.md": "# Read\n" + link})
    git(repo, "mv", "target.md", "other.md")
    commit(repo)
    issue, = run(repo, "--base", "HEAD^")["findings"]
    assert (issue["page"], issue["section"], issue["target"]) == ("README.md", "read", "target.md")
    commit(repo, **{"README.md": f"\n# Read\n\n{link} {link}"})
    (repo / "README.md").write_text("[dirty](ignored)", encoding="utf-8")
    report = run(repo, "--base", "HEAD^")
    assert report["existing"] == 1 and len(report["findings"]) == 1
    assert len(run(repo)["findings"]) == 2
    commit(repo)
    assert run(repo, "--base", "HEAD^")["fixed"] == 2


def test_local_anchors_and_unsupported_syntax(repo):
    text = (
        "# One\n## Two\n[link](#two-1) [ok](#custom) [web](https://example.org)\n"
        "~~~~txt\n## Two\n~~~\n[missing](absent)\n~~~~\n"
        "`[example](absent)`\n<a id='custom'></a>\n## Two\n"
        "[encoded](#%E4%B8%AD%E6%96%87)\n## 中文\n"
    )
    commit(repo, **{"README.md": text})
    assert run(repo)["findings"] == []
    commit(repo, **{"README.md": "[x][ref]\n[ref]: absent\n"})
    run(repo, fail=True)


def test_custom_anchors_do_not_renumber_headings():
    text = "<a id='start'></a>\n\n## Start\n<a name='start-1'></a>\n\n## Start\n"
    doc = parse("README.md", text)
    assert doc.anchors == {"start", "start-1"}
    assert [line.section for line in doc.lines if line.text == "## Start"] == ["start", "start-1"]


def test_block_comment_ends_after_the_whole_line_but_inline_comment_does_not():
    text = "<!-- note --> [raw](other.md)\nprefix <!-- note --> [link](target.md)"
    (line, target, _), = links("README.md", parse("README.md", text))
    assert (line.number, target) == (2, "target.md")


def test_commenting_out_only_the_target_breaks_an_unchanged_link(repo):
    commit(repo, **{"README.md": "[go](target.md#start)\n", "target.md": "## Start\n"})
    commit(repo, **{"target.md": "<!--\n## Start\n-->\n"})
    issue, = run(repo, "--base", "HEAD^")["findings"]
    assert (issue["rule"], issue["target"]) == ("missing-anchor", "target.md#start")


def test_comments_hide_links_and_anchors_without_starting_fences():
    text = (
        "  <!--\n## Start\n<a id='hidden'></a>\n[bad](missing)\n```\n-->\n"
        "## Start\n`<!--` <!-- [bad](missing) <a name='also-hidden'></a> --> [go](#start)\n"
        "```\n<!--\n```\n"
    )
    doc = parse("README.md", text)
    assert doc.anchors == {"start"}
    (line, target, anchor), = links("README.md", doc)
    assert (line.number, target, anchor) == (8, "README.md", "start")


@pytest.mark.parametrize("text", ["<!--\n## Start", "prefix <!--\n## Start"])
def test_unclosed_comments_are_unchecked(text):
    with pytest.raises(Unchecked, match="comment"):
        parse("README.md", text)


def test_operation_row_and_following_row():
    text = (ROOT / OPERATIONS).read_text(encoding="utf-8")
    valid = r"knowledge\|inferrsi\|indexer\|analyzer"
    assert valid in text and not list(tables(OPERATIONS, parse(OPERATIONS, text)))
    original = text.replace(valid, valid.replace(r"\|", "|"))
    issue, = tables(OPERATIONS, parse(OPERATIONS, original))
    assert issue.section == "intent-map"
    assert "Effect class, Boundary" in issue.advice and r"\|" in issue.advice
    assert "--focus" in original.splitlines()[issue.line - 1]
