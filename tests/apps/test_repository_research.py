import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.host.targets import history
from inferrsi.apps.host.targets.history import report_bytes, research_history


def git(repo, *args, date="2026-01-01T00:00:00+0000"):
    env = {**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date,
           "GIT_AUTHOR_NAME": "Example", "GIT_AUTHOR_EMAIL": "example@example.invalid",
           "GIT_COMMITTER_NAME": "Example", "GIT_COMMITTER_EMAIL": "example@example.invalid"}
    return subprocess.check_output(["git", "-C", str(repo), *args], env=env).decode().strip()


def commit(repo, path, text, message):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    git(repo, "add", "--", path)
    git(repo, "commit", "-qm", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    commit(root, "docs/readme.txt", "start", "Initial documentation")
    commit(root, "src/cache.py", "cache = 1\n", "feat: cache allocation\n\nReduce memory copies")
    commit(root, "src/scheduler.py", "batch = 1\n", "fix: scheduler batch latency")
    commit(root, "src/cache.py", "cache = 0\n", "revert: cache allocation")
    return root


def test_query_scores_reasons_and_determinism(repo):
    report = research_history(repo, query="cache memory")
    assert report == research_history(repo, query="cache memory")
    assert report["status"] == "candidate_unvalidated"
    assert report["repository"]["revision"] == git(repo, "rev-parse", "HEAD")
    assert report["scan"]["visited_commits"] == 4
    assert not report["scan"]["truncated"]
    assert len(report["items"]) == 2
    first = report["items"][0]
    assert first["subject"] == "feat: cache allocation"
    assert first["matched_terms"] == ["cache", "memory"]
    assert "subject:cache:+4" in first["reasons"]
    assert "body:memory:+2" in first["reasons"]
    assert first["stats"] == {"files": 1, "insertions": 1, "deletions": 0, "binary_files": 0}
    assert first["date"] == "2026-01-01"
    assert report["repository"]["remote"] is None


def test_path_topic_and_revision(repo):
    result = research_history(repo, query="cache", paths=["src"],
                              topics={"allocation": "allocation|allocator"}, limit=1)
    assert len(result["items"]) == 1
    assert result["items"][0]["matched_topics"] == ["allocation"]
    assert "path_filter:+2" in result["items"][0]["reasons"]
    assert result["scan"]["result_limit_reached"]
    assert not research_history(repo, query="cache", paths=["docs"])["items"]
    assert not research_history(repo, query="cache", topics={"other": "scheduler"})["items"]
    assert not research_history(repo, query="cache", revision="HEAD~3")["items"]


def test_read_only_even_with_dirty_index_and_untracked(repo, tmp_path):
    (repo / "src/cache.py").write_text("staged change")
    git(repo, "add", "src/cache.py")
    (repo / "src/cache.py").write_text("working change")
    (repo / "untracked.txt").write_text("retain this")
    before = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    index = subprocess.check_output(["git", "-C", str(repo), "show", ":src/cache.py"])
    files = {p: p.read_bytes() for p in repo.rglob("*") if p.is_file() and ".git" not in p.parts}
    output = tmp_path / "report.json"
    research_history(repo, query="cache", output=output)
    assert git(repo, "status", "--porcelain=v1", "--untracked-files=all") == before
    assert subprocess.check_output(["git", "-C", str(repo), "show", ":src/cache.py"]) == index
    assert all(p.read_bytes() == raw for p, raw in files.items())
    assert json.loads(output.read_bytes())["kind"] == "repository_history_research"


def test_all_parents_equal_timestamps_and_window(repo):
    git(repo, "checkout", "-qb", "side")
    side = commit(repo, "side.txt", "cache", "cache side")
    git(repo, "checkout", "-q", "main")
    main_sha = commit(repo, "main.txt", "cache", "cache main")
    git(repo, "merge", "--no-ff", "-qm", "cache merge", "side")
    merge = git(repo, "rev-parse", "HEAD")
    result = research_history(repo, query="cache")
    assert {side, main_sha} <= {item["sha"] for item in result["items"]}
    assert merge not in {item["sha"] for item in result["items"]}
    assert result["scan"]["visited_commits"] == 7
    assert result["scan"]["merge_commits"] == 1
    bounded = research_history(repo, query="cache", max_commits=2)
    assert bounded == research_history(repo, query="cache", max_commits=2)
    assert bounded["scan"]["visited_commits"] == 2
    assert bounded["scan"]["history_truncated"]
    assert bounded["items"][0]["sha"] == min(side, main_sha)


def test_shallow_rejected(repo, tmp_path):
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", repo.as_uri(), str(shallow))
    with pytest.raises(ValueError, match="shallow"):
        research_history(shallow, query="cache")


@pytest.mark.parametrize("options, message", [
    ({}, "query or diagnosis"),
    ({"query": " "}, "query or diagnosis"),
    ({"query": "cache", "limit": 0}, "limit"),
    ({"query": "cache", "limit": True}, "limit"),
    ({"query": "cache", "limit": 501}, "limit"),
    ({"query": "cache", "max_commits": 0}, "max_commits"),
    ({"query": "cache", "max_bytes": 100}, "max_bytes"),
    ({"query": "cache", "timeout": 0}, "timeout"),
    ({"query": "cache", "topics": {"bad": "["}}, "regex"),
    ({"query": "cache", "paths": ["../outside"]}, "path filter"),
    ({"query": "cache", "paths": ["/absolute"]}, "path filter"),
    ({"query": "cache", "revision": "--all"}, "revision"),
])
def test_invalid_options(repo, options, message):
    with pytest.raises(ValueError, match=message):
        research_history(repo, **options)


def test_missing_repo_and_revision(tmp_path, repo):
    with pytest.raises(ValueError, match="repository"):
        research_history(tmp_path / "missing", query="cache")
    with pytest.raises(ValueError, match="Git read failed"):
        research_history(repo, query="cache", revision="not-a-ref")


def test_diagnosis_file_and_cli(repo, tmp_path, capsys):
    diagnosis = tmp_path / "diagnosis.json"
    diagnosis.write_text(json.dumps({"bottleneck": "cache",
                                     "measurement_summary": "memory copies"}))
    original = diagnosis.read_bytes()
    output = tmp_path / "result.json"
    assert main(["research", "history", "--repo", str(repo), "--diagnosis", str(diagnosis),
                 "--output", str(output), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads(output.read_bytes())
    assert result["query"]["source"] == "diagnosis"
    assert result["query"]["text"] is None
    assert diagnosis.read_bytes() == original
    assert str(repo) not in output.read_text()
    assert str(diagnosis) not in output.read_text()


@pytest.mark.parametrize("arguments", [["research", "--help"], ["research", "history", "--help"]])
def test_help(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 0
    assert "history" in capsys.readouterr().out


def test_cli_failures(repo, capsys):
    for arguments, expected in [
        (["--repo", str(repo)], "query or diagnosis"),
        (["--repo", str(repo), "--query", "cache", "--topic", "broken"], "NAME=REGEX"),
        (["--repo", str(repo), "--query", "cache", "--topic", "x=["], "regex"),
    ]:
        with pytest.raises(SystemExit) as error:
            main(["research", "history", *arguments])
        assert error.value.code == 2
        assert expected in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(["research", "history", "--query", "cache"])
    assert error.value.code == 2


def test_unsafe_output_destinations(repo, tmp_path):
    existing = tmp_path / "existing.json"
    existing.write_text("retain")
    link = tmp_path / "link.json"
    link.symlink_to(repo / "new.json")
    for output in [existing, repo / "report.json", repo / ".git/report.json", link]:
        with pytest.raises(ValueError, match="output"):
            research_history(repo, query="cache", output=output)
    assert existing.read_text() == "retain"
    assert not (repo / "new.json").exists()


def test_byte_cap(repo):
    for n in range(8):
        commit(repo, f"large{n}.txt", "cache", "cache " + "x" * 1500)
    report = research_history(repo, query="cache", max_bytes=4096)
    encoded = (json.dumps(report, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode()
    assert len(encoded) <= 4096
    assert report["scan"]["output_truncated"]


def test_slow_git_read_times_out_without_partial_report(repo, tmp_path, monkeypatch):
    clock = [100.0]
    reads = []
    read_git = history._Git.__call__

    def slow_git(self, *args, **kwargs):
        if args[:2] == ("cat-file", "commit"):
            reads.append(args[2])
            if len(reads) == 2:
                clock[0] += 31
        return read_git(self, *args, **kwargs)

    monkeypatch.setattr(history, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(history._Git, "__call__", slow_git)
    output = tmp_path / "not-created.json"
    with pytest.raises(ValueError, match="timeout; no partial result returned"):
        research_history(repo, query="cache", output=output)
    assert len(reads) == 2
    assert not output.exists()


def test_no_lazy_fetch_or_replace_and_environment_isolation(repo, monkeypatch):
    other = commit(repo, "other.txt", "other", "nothing relevant")
    replacement = git(repo, "rev-parse", "HEAD~1")
    git(repo, "replace", other, replacement)
    monkeypatch.setenv("GIT_DIR", "/nonexistent/foreign.git")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "alias.cat-file")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "!exit 91")
    result = research_history(repo, query="nothing")
    assert result["items"][0]["sha"] == other
    assert result["items"][0]["subject"] == "nothing relevant"


def test_unusual_paths_and_binary_stats(repo):
    commit(repo, "tab\tnewline\n.txt", "cache", "cache strange path")
    binary = repo / "binary.dat"
    binary.write_bytes(b"\0cache\xff")
    git(repo, "add", "binary.dat")
    git(repo, "commit", "-qm", "cache binary")
    result = research_history(repo, query="cache")
    strange = next(item for item in result["items"] if "strange" in item["subject"])
    assert strange["paths"] == ["tab\tnewline\n.txt"]
    binary_item = next(item for item in result["items"] if "binary" in item["subject"])
    assert binary_item["stats"]["binary_files"] == 1


def test_sensitive_remote_is_never_read_or_emitted(repo):
    git(repo, "remote", "add", "origin", "https://fake-user:fake-password@example.invalid/private.git")
    report = json.dumps(research_history(repo, query="cache"))
    assert "fake-password" not in report
    assert "fake-user" not in report
    assert "example.invalid" not in report


def test_public_api_is_the_same_operation():
    from inferrsi.apps.api import research_history as public

    assert public is research_history


@pytest.mark.parametrize("options", [
    {"topics": []}, {"topics": {"bad name": "cache"}}, {"topics": {"x": "a" * 257}},
    {"paths": "src"}, {"paths": [None]}, {"query": 4}, {"timeout": float("nan")},
    {"timeout": 31}, {"max_commits": 501}, {"max_bytes": 1048577}, {"revision": 4},
])
def test_more_input_bounds(repo, options):
    with pytest.raises(ValueError):
        research_history(repo, **({"query": "cache"} | options))


@pytest.mark.parametrize("contents", [b"[]", b'{"bottleneck": 3}', b"not json", b"x" * 16385])
def test_invalid_diagnosis_file(repo, tmp_path, contents):
    diagnosis = tmp_path / "diagnosis.json"
    diagnosis.write_bytes(contents)
    with pytest.raises(ValueError):
        research_history(repo, diagnosis=diagnosis)


def test_text_diagnosis_combines_query(repo, tmp_path):
    diagnosis = tmp_path / "diagnosis.txt"
    diagnosis.write_text("memory copies")
    result = research_history(repo, query="cache", diagnosis=diagnosis)
    assert result["query"]["source"] == "diagnosis+argument"
    assert result["items"][0]["matched_terms"] == ["cache", "copies", "memory"]


def test_does_not_accept_session_or_touch_its_records(repo, tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    plan = session / "plan.json"
    state = session / "state.json"
    plan.write_text(json.dumps({"working_candidate": str(repo)}))
    state.write_text(json.dumps({"reference_epoch": 2, "diagnoses": [
        {"reference_epoch": 1, "bottleneck": "cache", "measurement_summary": "stale"},
    ]}))
    before = (plan.read_bytes(), state.read_bytes())
    with pytest.raises(SystemExit) as error:
        main(["research", "history", "--repo", str(repo), "--query", "cache",
              "--session", str(session)])
    assert error.value.code == 2
    assert (plan.read_bytes(), state.read_bytes()) == before
    assert sorted(p.name for p in session.iterdir()) == ["plan.json", "state.json"]


def test_git_response_cap_and_regex_deadline(repo):
    import time

    from inferrsi.apps.host.targets.history import _Git, _topic_matches

    with pytest.raises(ValueError, match="byte limit"):
        _Git(repo, time.monotonic() + 10)("cat-file", "commit", "HEAD", cap=1)
    with pytest.raises(ValueError, match="timeout"):
        _topic_matches({"pathological": "(a+)+$"}, ["a" * 10000 + "!"],
                       time.monotonic() + 0.1)


def test_oversized_commit_is_error_not_partial_success(repo, tmp_path):
    tree = git(repo, "rev-parse", "HEAD^{tree}")
    parent = git(repo, "rev-parse", "HEAD")
    raw = (f"tree {tree}\nparent {parent}\n"
           "author Example <example@example.invalid> 1767225600 +0000\n"
           "committer Example <example@example.invalid> 1767225600 +0000\n\ncache ").encode()
    sha = subprocess.check_output(["git", "-C", str(repo), "hash-object", "-t", "commit",
                                   "-w", "--stdin"], input=raw + b"x" * 262144).decode().strip()
    output = tmp_path / "not-created.json"
    with pytest.raises(ValueError, match="byte limit"):
        research_history(repo, revision=sha, query="cache", output=output)
    assert not output.exists()


def test_missing_object_fails_closed(repo):
    with pytest.raises(ValueError, match="Git read failed"):
        research_history(repo, query="cache", revision="a" * 40)


def test_new_report_does_not_overwrite_diagnosis(repo, tmp_path):
    diagnosis = tmp_path / "diagnosis.txt"
    diagnosis.write_text("cache")
    with pytest.raises(ValueError, match="output"):
        research_history(repo, diagnosis=diagnosis, output=diagnosis)
    assert diagnosis.read_text() == "cache"


def test_real_cli_entrypoint_matches_python(repo, tmp_path):
    output = tmp_path / "report.json"
    result = subprocess.run([
        sys.executable, "-m", "inferrsi", "research", "history", "--repo", str(repo),
        "--query", "cache", "--path", "src", "--topic", "allocation=allocation|allocator",
        "--limit", "2", "--max-bytes", "4096", "--output", str(output), "--json",
    ], capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report == research_history(repo, query="cache", paths=["src"],
                                     topics={"allocation": "allocation|allocator"}, limit=2,
                                     max_bytes=4096)
    assert result.stdout == output.read_bytes()
    assert len(result.stdout) <= 4096
    if os.name != "nt":
        assert output.stat().st_mode & 0o077 == 0
    print(json.dumps({"synthetic_cli": "ok", "status": report["status"],
                      "visited_commits": report["scan"]["visited_commits"],
                      "candidate_items": len(report["items"])}))


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_cli_stdout_preserves_canonical_bytes_with_text_newline_translation(
    repo, tmp_path, monkeypatch, newline,
):
    commit(repo, "src/unicode.py", "cache = 1\n", "cache 字符\n\n" + "x" * 2048)
    max_bytes = len(report_bytes(research_history(repo, query="cache")))
    output = tmp_path / "report.json"
    raw = io.BytesIO()
    with io.TextIOWrapper(raw, encoding="utf-8", newline=newline) as stream:
        with monkeypatch.context() as patch:
            patch.setattr(sys, "stdout", stream)
            assert main(["research", "history", "--repo", str(repo), "--query", "cache",
                         "--max-bytes", str(max_bytes), "--output", str(output)]) == 0
        stream.flush()
        stdout = raw.getvalue()
    assert stdout == output.read_bytes()
    assert stdout == report_bytes(research_history(repo, query="cache", max_bytes=max_bytes))
    assert len(stdout) <= max_bytes


@pytest.mark.parametrize("save_report", [False, True])
def test_cli_supports_stringio_stdout(repo, tmp_path, save_report):
    output = tmp_path / "report.json"
    arguments = ["research", "history", "--repo", str(repo), "--query", "cache",
                 "--max-bytes", "4096"]
    if save_report:
        arguments.extend(["--output", str(output)])
    capture = io.StringIO()
    with redirect_stdout(capture):
        assert main(arguments) == 0
    raw = capture.getvalue().encode("utf-8")
    assert raw == report_bytes(research_history(repo, query="cache", max_bytes=4096))
    assert len(raw) <= 4096
    if save_report:
        assert raw == output.read_bytes()
    else:
        assert not output.exists()


def test_invalid_filename_is_not_silently_replaced():
    from inferrsi.apps.host.targets.history import _changes

    with pytest.raises(ValueError, match="UTF-8"):
        _changes(b"1\t0\tbad-\xff.txt\0")


def test_worktree_attributes_do_not_change_pinned_stats(repo):
    before = research_history(repo, query="cache")
    (repo / ".gitattributes").write_text("* -diff\n")
    assert research_history(repo, query="cache") == before
    info = repo / ".git/info/attributes"
    info.write_text("* -diff\n")
    with pytest.raises(ValueError, match="info/attributes"):
        research_history(repo, query="cache")


@pytest.mark.parametrize("pattern, binary", [("*.PROBE", False), ("*.probe", True)])
def test_attribute_case_matching_is_independent_of_local_config(
    repo, tmp_path, capsys, pattern, binary,
):
    commit(repo, ".gitattributes", pattern + " -diff\n", "Define case-sensitive attributes")
    sha = commit(repo, "cache.probe", "x\n" * 10000, "cache " + "s" * 480 + "\n\n" + "b" * 2040)
    git(repo, "config", "--local", "core.ignoreCase", "false")
    options = {"revision": sha, "query": "cache", "paths": ["cache.probe"]}
    full = research_history(repo, **options)
    sized = full | {"scan": full["scan"] | {"output_truncated": True, "truncated": True}}
    byte_limit = len(report_bytes(sized)) - 1
    while sized["scan"]["max_bytes"] != byte_limit:
        sized["scan"]["max_bytes"] = byte_limit
        byte_limit = len(report_bytes(sized)) - 1
    bounded = research_history(repo, **options, max_bytes=byte_limit)
    assert full["items"][0]["stats"] == {
        "files": 1, "insertions": 0 if binary else 10000, "deletions": 0,
        "binary_files": int(binary),
    }
    assert not bounded["items"]
    assert bounded["scan"]["output_truncated"]
    for index, ignore_case in enumerate(("false", "true", "false")):
        git(repo, "config", "--local", "core.ignoreCase", ignore_case)
        config = (repo / ".git/config").read_bytes()
        for max_bytes, expected in ((byte_limit, bounded), (None, full)):
            output = tmp_path / f"report-{index}-{max_bytes}.json"
            arguments = ["research", "history", "--repo", str(repo), "--revision", sha,
                         "--query", "cache", "--path", "cache.probe", "--json",
                         "--output", str(output)]
            if max_bytes is not None:
                arguments.extend(["--max-bytes", str(max_bytes)])
            assert main(arguments) == 0
            capture = capsys.readouterr()
            raw = capture.out.encode("utf-8")
            assert not capture.err
            assert len(json.loads(raw)["items"]) == len(expected["items"])
            assert raw == report_bytes(expected) == output.read_bytes()
            if max_bytes is not None:
                assert len(raw) <= max_bytes
        assert (repo / ".git/config").read_bytes() == config
    assert git(repo, "rev-parse", "HEAD") == sha


@pytest.mark.parametrize("binary", ["false", "true"])
@pytest.mark.parametrize("source", ["local", "include", "worktree"])
def test_local_diff_driver_config_is_rejected(repo, tmp_path, capsys, binary, source):
    commit(repo, ".gitattributes", "*.txt diff=custom\n", "Define custom diff attributes")
    sha = commit(repo, "a.txt", "cache\n", "cache driver example")
    baseline = research_history(repo, revision=sha, query="cache", max_commits=1)
    assert baseline["items"][0]["stats"]["insertions"] == 1
    assert baseline["items"][0]["stats"]["binary_files"] == 0
    included = tmp_path / "driver.gitconfig"
    if source == "include":
        included.write_text(f'[diff "custom"]\n    binary = {binary}\n')
        git(repo, "config", "--local", "include.path", included.as_posix())
    else:
        if source == "worktree":
            git(repo, "config", "--local", "extensions.worktreeConfig", "true")
        git(repo, "config", "--" + source, "diff.custom.binary", binary)
    configs = [repo / ".git/config", repo / ".git/config.worktree", included]
    before = {path: path.read_bytes() for path in configs if path.is_file()}
    output = tmp_path / "not-created.json"
    with pytest.raises(ValueError, match="Local diff configuration"):
        research_history(repo, revision=sha, query="cache", max_commits=1, output=output)
    with pytest.raises(SystemExit) as error:
        main(["research", "history", "--repo", str(repo), "--revision", sha,
              "--query", "cache", "--output", str(output)])
    assert error.value.code == 2
    capture = capsys.readouterr()
    assert not capture.out
    assert "Local diff configuration" in capture.err
    assert not output.exists()
    assert git(repo, "rev-parse", "HEAD") == sha
    assert all(path.read_bytes() == raw for path, raw in before.items())


@pytest.mark.parametrize("threshold", ["0", "1g"])
def test_local_big_file_threshold_is_rejected(repo, tmp_path, threshold):
    baseline = research_history(repo, query="cache")
    assert baseline["items"][0]["stats"]["binary_files"] == 0
    git(repo, "config", "--local", "core.bigFileThreshold", threshold)
    config = (repo / ".git/config").read_bytes()
    output = tmp_path / "not-created.json"
    with pytest.raises(ValueError, match="Local diff configuration"):
        research_history(repo, query="cache", output=output)
    assert not output.exists()
    assert (repo / ".git/config").read_bytes() == config


def test_rank_ties_at_equal_timestamps_break_by_sha(repo):
    sha1 = commit(repo, "one.txt", "cache", "cache identical")
    sha2 = commit(repo, "two.txt", "cache", "cache identical")
    items = research_history(repo, query="identical")["items"]
    assert [item["sha"] for item in items] == sorted([sha1, sha2])


@pytest.mark.parametrize("history_size", [500, 501])
def test_default_window_stops_at_500_unique_commits(repo, monkeypatch, history_size):
    shas = [f"{n:040x}" for n in range(1, history_size + 1)]
    reads, changes = [], []
    read_git = history._Git.__call__

    def synthetic_git(self, *args, **kwargs):
        if args == ("rev-parse", "--verify", "--end-of-options", "HEAD^{commit}"):
            return shas[-1].encode()
        if args[:2] == ("cat-file", "commit"):
            sha = args[2]
            reads.append(sha)
            index = shas.index(sha)
            parent = f"parent {shas[index - 1]}\n" if index else ""
            return (f"tree {'a' * 40}\n{parent}"
                    "author Example <example@example.invalid> 1767225600 +0000\n"
                    "committer Example <example@example.invalid> 1767225600 +0000\n"
                    "\ncache\n").encode()
        if args[0].startswith("--attr-source="):
            changes.append(args[-2])
            return b"1\t0\tcache.py\0"
        return read_git(self, *args, **kwargs)

    monkeypatch.setattr(history, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(history._Git, "__call__", synthetic_git)
    result = research_history(repo, query="cache")
    expected = shas[-500:]
    assert reads == list(reversed(expected))
    assert changes == reads
    assert result["scan"]["max_commits"] == result["scan"]["visited_commits"] == 500
    assert result["scan"]["timeout_seconds"] == 30
    assert result["scan"]["ranked_candidates"] == 500
    assert result["scan"]["history_truncated"] == (history_size > 500)
    assert result["repository"]["reachable_commits"] == (None if history_size > 500 else 500)
    assert result["scan"]["result_limit_reached"]
    assert len(result["items"]) == 20
    assert [item["sha"] for item in result["items"]] == expected[:20]
