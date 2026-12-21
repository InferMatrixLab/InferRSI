"""Exercise the retained-evidence and GitHub write boundaries of upstream publication."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows import upstream
from inferrsi.harness.executor import candidates
from inferrsi.harness.executor.candidates import describe, isolated_git_environment
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments, submit
from tests.apps.test_result_delivery import make_campaign
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args


def git(repo, *args):
    return subprocess.check_output(
        ["git", *args], cwd=repo, env=isolated_git_environment(), stderr=subprocess.PIPE,
    ).decode().strip()


def init(repo):
    git(repo, "init", "--initial-branch=main", "--template=")
    git(repo, "config", "user.name", "Fixture Contributor")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "config", "core.autocrlf", "false")


def commit(repo, message):
    git(repo, "add", "--all")
    git(repo, "commit", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("platform", ["nt", "posix"])
def test_upstream_git_keeps_its_isolated_environment(monkeypatch, platform):
    inherited = {
        "PATH": "tools", "GIT_DIR": "other", "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "core.longpaths", "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "user.name", "GIT_CONFIG_VALUE_1": "other",
        "GIT_ALLOW_PROTOCOL": "ssh", "GH_PROMPT_DISABLED": "0",
    }
    host = SimpleNamespace(name=platform, environ=inherited.copy(), devnull=os.devnull)
    monkeypatch.setattr(candidates, "os", host)
    calls = []

    def capture(args, stage, *, cwd, env, **kwargs):
        calls.append((cwd, env))

    monkeypatch.setattr(upstream, "_run", capture)
    repo, scratch = Path("repo"), Path("scratch.git")
    upstream._git(repo, "ls-tree", "HEAD", stage="Read tree")
    upstream._git(scratch, "diff", "HEAD", stage="Preview", protocol="file")
    expected = {
        "PATH": "tools", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1", "GH_PROMPT_DISABLED": "1",
    }
    assert calls == [
        (repo, {**expected, "GIT_ALLOW_PROTOCOL": ""}),
        (scratch, {**expected, "GIT_ALLOW_PROTOCOL": "file"}),
    ]
    assert host.environ == inherited


def test_project_final_to_draft_with_retry(project, tmp_path, capsys, monkeypatch):
    repo, _, _, session = project
    init(repo)
    baseline = commit(repo, "Baseline")
    guard = tmp_path / "guard.json"
    guard.write_text('{"max_rounds_without_refresh":3}', encoding="utf-8")
    start = start_arguments(project, comparison=None, extra=("--reference-guard", str(guard)))
    assert main(approved_start(start)) == 0
    assert main(["session", "baseline", "--session", str(session)]) == 0
    assert main(diagnosis_args(session, "session")) == 0
    capsys.readouterr()
    assert submit(project, capsys, 20)[0] == 0
    candidate = commit(repo, "Optimize synthetic workload")
    body = tmp_path / "pr.md"
    reviewed_body = "Synthetic-only fixture\n\nValidation: local control."
    body.write_text(reviewed_body + "\n", encoding="utf-8")
    prepare = [
        "upstream", "review", "--session", str(session), "--target", "inference-org/framework",
        "--base", "main", "--fork", "contributor/custom-fork", "--title", "Test the measured patch",
        "--body-file", str(body),
    ]

    fork = tmp_path / "fork.git"
    fork.mkdir()
    git(fork, "init", "--bare", "--template=")
    git(repo, "push", str(fork), f"{baseline}:refs/heads/main")
    branch = f"inferrsi/{candidate}"
    upstream_base = "repos/inference-org/framework"
    remote_fork = "contributor/custom-fork"
    calls, writes, pulls = [], [], []
    defect = None

    def github(endpoint, *, stage, payload=None):
        calls.append(endpoint)
        path = urlsplit(endpoint).path
        if path == "user":
            return {"login": "other" if defect == "account" else "Contributor"}
        if path == f"repos/{remote_fork}":
            return {"full_name": remote_fork, "fork": True, "permissions": {"push": True},
                    "owner": {"login": "contributor", "type": "User"},
                    "parent": {"full_name": "inference-org/other" if defect == "fork"
                               else "inference-org/framework", "private": False}}
        if path == f"{upstream_base}/compare/{baseline}...main":
            return {"merge_base_commit": {"sha": candidate if defect == "base" else baseline}}
        if path == f"repos/{remote_fork}/git/matching-refs/heads/{branch}":
            found = git(fork, "for-each-ref", "--format=%(objectname)", f"refs/heads/{branch}")
            return [{"ref": f"refs/heads/{branch}", "object": {"sha": found}}] if found else []
        if path == f"repos/{remote_fork}/rules/branches/inferrsi%2F{candidate}":
            if defect == "unprotected":
                return []
            owner = {"ruleset_id": 11, "ruleset_source_type": "Repository",
                     "ruleset_source": remote_fork}
            return [
                {"type": "update", **owner,
                 "parameters": {"update_allows_fetch_and_merge": defect == "fork_sync"}},
                {"type": "deletion", **owner},
            ]
        if path == f"repos/{remote_fork}/rulesets/11":
            updated = "2026-01-01T00:01:00Z" if defect == "rules_changed" and writes else (
                "2026-01-01T00:00:00Z"
            )
            bypass = [{"actor_type": "RepositoryRole"}] if defect == "bypass" else []
            return {"id": 11, "target": "branch", "enforcement": "active",
                    "source_type": "Repository", "source": remote_fork,
                    "bypass_actors": bypass, "updated_at": updated}
        assert path == f"{upstream_base}/pulls", (stage, endpoint)
        if payload is None:
            assert parse_qs(urlsplit(endpoint).query)["head"] == [f"contributor:{branch}"]
            return pulls
        assert payload == {"title": "Test the measured patch", "body": reviewed_body,
                           "base": "main", "head": f"contributor:{branch}", "draft": True,
                           "maintainer_can_modify": False}
        assert git(fork, "rev-parse", f"refs/heads/{branch}") == candidate
        writes.append("create_pr")
        if defect == "create_pr":
            raise upstream.UpstreamError("Simulated PR creation failure after branch push")
        pulls.append({"number": 42, "state": "open", "draft": True,
                      "title": payload["title"], "body": payload["body"],
                      "base": {"repo": {"full_name": "inference-org/framework"}, "ref": "main"},
                      "head": {"repo": {"full_name": remote_fork}, "ref": branch,
                               "sha": candidate}})
        raise upstream.UpstreamError("Simulated lost response after pull request creation")

    push = upstream._push

    def push_to_local_fork(source, url, account, ref, sha):
        assert (url, account, ref, sha) == (
            f"https://github.com/{remote_fork}.git", "contributor", branch, candidate,
        )
        writes.append("push")
        push(source, str(fork), account, ref, sha)
        if defect == "branch_moved":
            git(fork, "update-ref", f"refs/heads/{branch}", baseline)
        if defect == "create_pr":
            raise upstream.UpstreamError("Simulated lost response after branch creation")

    monkeypatch.setattr(upstream, "_github", github)
    monkeypatch.setattr(upstream, "_push", push_to_local_fork)

    monkeypatch.chdir(repo)
    with pytest.raises(SystemExit, match="2"):
        main([*prepare, "--account", "contributor"])
    assert "verified final PASS" in capsys.readouterr().err
    assert not (session / "upstream-review.json").exists()
    assert main(["session", "final", "--session", str(session),
                 "--reason", "Synthetic comparison complete"]) == 0
    final = json.loads(capsys.readouterr().out)
    assert Path(final["session"]) == session
    conclusion = final["delivery"]["conclusion"]
    assert conclusion["acceptance"]["verdict"] == "PASS"
    assert conclusion["acceptance"]["delivery_accepted"]
    assert conclusion["outcome"]["kind"] == "improved"

    assert main(prepare) == 0
    review = json.loads(capsys.readouterr().out)
    assert review["status"] == "ready_for_review"
    assert review["evidence"]["verdict"] == "PASS"
    assert review["changed_paths"] == ["config.json"]
    assert review["patch"].startswith("diff --git a/config.json b/config.json\n")
    measured_line = (repo / "config.json").read_text(encoding="utf-8").strip()
    assert f"+{measured_line}" in review["patch"]
    assert (review["baseline"], review["candidate"], review["account"]) == (
        baseline, candidate, "contributor",
    )
    assert calls == ["user"] and not writes
    calls.clear()
    assert main([*prepare, "--account", "contributor"]) == 0
    assert json.loads(capsys.readouterr().out) == review

    publish = [
        "upstream", "publish", "--session", str(session), "--approved-review", review["review_id"],
    ]
    assert main([*prepare, "--account", "contributor", "--title", "Revised title"]) == 0
    assert json.loads(capsys.readouterr().out)["review_id"] != review["review_id"]
    with pytest.raises(SystemExit, match="2"):
        main(publish)
    assert "Review digest differs" in capsys.readouterr().err
    assert main([*prepare, "--account", "contributor"]) == 0
    assert json.loads(capsys.readouterr().out) == review

    monkeypatch.chdir(tmp_path)
    preview = Path(review["review_path"])
    frozen = preview.read_bytes()
    for field, changed in {
        "target": "inference-org/other",
        "base": "release",
        "candidate": baseline,
        "patch": "Unreviewed patch",
        "account": "other",
        "title": "Unreviewed title",
        "body": "Unreviewed body",
    }.items():
        preview.write_text(json.dumps({**json.loads(frozen), field: changed}), encoding="utf-8")
        with pytest.raises(SystemExit, match="2"):
            main(publish)
        assert "Review digest differs" in capsys.readouterr().err
    preview.write_bytes(frozen)

    state = json.loads((session / "state.json").read_bytes())
    observation = session / state["final"]["path"] / "observation.json"
    original_observation = observation.read_bytes()
    observation.unlink()
    with pytest.raises(SystemExit, match="2"):
        main(publish)
    assert "verified final PASS" in capsys.readouterr().err
    observation.write_bytes(original_observation)
    assert not calls and not writes

    for defect, message in [
        ("account", "reviewed account"), ("fork", "writable personal fork"),
        ("base", "upstream base branch history"),
        ("unprotected", "active fork ruleset"),
        ("fork_sync", "active fork ruleset"),
        ("bypass", "active fork ruleset"),
    ]:
        with pytest.raises(SystemExit, match="2"):
            main(publish)
        assert message in capsys.readouterr().err
        assert not writes
    defect = None

    git(fork, "update-ref", f"refs/heads/{branch}", baseline)
    with pytest.raises(SystemExit, match="2"):
        main(publish)
    assert "different commit" in capsys.readouterr().err
    assert not writes
    with pytest.raises(upstream.UpstreamError, match="Create the reviewed branch"):
        push(repo, str(fork), "contributor", branch, candidate)
    assert git(fork, "rev-parse", f"refs/heads/{branch}") == baseline
    git(fork, "update-ref", "-d", f"refs/heads/{branch}")

    for defect in ["rules_changed", "branch_moved"]:
        with pytest.raises(SystemExit, match="2"):
            main(publish)
        assert "branch or its rules changed" in capsys.readouterr().err
        assert writes == ["push"] and not pulls
        git(fork, "update-ref", "-d", f"refs/heads/{branch}")
        writes.clear()

    # The host can resume using the preview after the working tree or source Markdown changes.
    (repo / "config.json").write_text('{"metric":15}', encoding="utf-8")
    body.unlink()
    defect = "create_pr"
    with pytest.raises(SystemExit, match="2"):
        main(publish)
    assert "retry the same approved review" in capsys.readouterr().err
    assert git(fork, "rev-parse", f"refs/heads/{branch}") == candidate
    defect = None
    assert main(publish) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["pull_request"] == "https://github.com/inference-org/framework/pull/42"
    assert receipt["candidate"] == candidate
    assert receipt["branch"] == branch
    assert receipt["review_id"] == review["review_id"]
    assert receipt["status"] == "existing" and receipt["draft"]
    assert git(fork, "rev-parse", f"refs/heads/{branch}") == candidate
    assert main(publish) == 0
    assert json.loads(capsys.readouterr().out) == receipt
    assert writes == ["push", "create_pr", "create_pr"]


def test_review_patch_reflects_the_pinned_content(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    session = tmp_path / "session"
    repo.mkdir()
    session.mkdir()
    init(repo)
    source = repo / "engine.py"
    source.write_bytes(b"result = 1\n")
    baseline = commit(repo, "Baseline")
    _, baseline_manifest, _ = describe(repo)
    body = tmp_path / "pr.md"
    body.write_bytes(b"Synthetic test evidence\n")

    def prepare(value):
        git(repo, "checkout", "--detach", baseline)
        source.write_bytes(b"result = " + value + b"\n")
        candidate = commit(repo, "Measured optimization")
        _, candidate_manifest, _ = describe(repo)
        monkeypatch.setattr(upstream, "_delivery_proof",
                            lambda _: ({}, [baseline_manifest, candidate_manifest]))
        return upstream.prepare_review(
            session, repo, target="inference-org/framework", base="main", account="contributor",
            fork=None, candidate=candidate, title="Measured optimization", body_file=body,
        )

    first = prepare(b"2")
    second = prepare(b"3")
    assert first["changed_paths"] == second["changed_paths"] == ["engine.py"]
    assert "-result = 1\n+result = 2\n" in first["patch"]
    assert "-result = 1\n+result = 3\n" in second["patch"]
    assert first["review_id"] != second["review_id"]
    with pytest.raises(upstream.UpstreamError, match="cannot be displayed as UTF-8"):
        prepare(b"\xff")
    assert json.loads(Path(second["review_path"]).read_bytes())["patch"] == second["patch"]


@pytest.mark.parametrize("case", ["outside_snapshot", "different_bytes", "stacked"])
def test_patch_must_match_measured_inputs_and_reviewed_history(tmp_path, case):
    repo = tmp_path / "repo"
    repo.mkdir()
    init(repo)
    (repo / "engine.py").write_bytes(b"before\n")
    initial = describe(repo)[1]
    baseline = commit(repo, "Baseline")
    (repo / "engine.py").write_bytes(b"measured\n")
    measured = describe(repo)[1]
    if case == "outside_snapshot":
        (repo / "unexpected.log").write_bytes(b"outside declared inputs\n")
    if case == "different_bytes":
        (repo / "engine.py").write_bytes(b"different\n")
    candidate = measured_revision = commit(repo, "Candidate")
    if case == "stacked":
        git(repo, "commit", "--allow-empty", "-m", "Second candidate")
        candidate = git(repo, "rev-parse", "HEAD")
        grafts = repo / ".git/info/grafts"
        grafts.parent.mkdir(exist_ok=True)
        grafts.write_bytes(f"{candidate} {baseline}\n".encode("ascii"))

    parent = upstream._candidate_parent(repo, candidate)
    assert parent == (measured_revision if case == "stacked" else baseline)
    message = {"outside_snapshot": "outside the measured", "different_bytes": "Git bytes differ",
               "stacked": "has no file changes"}[case]
    with pytest.raises(upstream.UpstreamError, match=message):
        upstream._verified_patch(repo, parent, candidate, [initial, measured])


@pytest.mark.parametrize("case", ["failed", "cached", "benchmark"])
def test_other_delivery_outcomes_do_not_authorize_contribution(tmp_path, case):
    root = make_campaign(tmp_path, final_verdict="FAIL" if case == "failed" else "PASS",
                         benchmark=case == "benchmark")
    if case == "cached":
        control = json.loads((root / "state.json").read_bytes())
        (root / control["final"]["path"] / "observation.json").unlink()
    with pytest.raises(upstream.UpstreamError, match="verified final PASS"):
        upstream._delivery_proof(root)
