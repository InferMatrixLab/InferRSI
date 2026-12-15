"""Exercise both Ready commands without an Issue lookup or an Actions runner."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.repository.test_ci_pytest_reports import _bash
from tests.repository.test_doc_navigation import commit, git, merge_context
from tests.repository.test_doc_navigation import repo as repo

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/ci-ready.yml"
JOB = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["pr-references"]


def test_navigation_runs_after_either_reference_result():
    checkout, refs, docs, summary = JOB["steps"]
    assert JOB["timeout-minutes"] == 5 and JOB["permissions"] == {"contents": "read"}
    assert JOB["if"] == "github.event_name == 'pull_request'"
    assert checkout["id"] == "checkout"
    assert checkout["with"] == {"fetch-depth": 2, "persist-credentials": False}
    assert refs["run"] == "python3 tools/governance/check_pr_references.py"
    assert not refs.get("continue-on-error") and not JOB.get("continue-on-error")
    assert refs["env"]["PR_BODY"] == "${{ github.event.pull_request.body }}"
    assert docs["env"] == {k: refs["env"][k] for k in ("PR_BASE_SHA", "PR_HEAD_SHA")}
    assert docs["working-directory"] == "${{ github.workspace }}"
    assert docs["id"] == "navigation" and docs["timeout-minutes"] == 1
    assert docs["shell"] == "bash"
    for step in (docs, summary):
        assert step["if"] == "${{ !cancelled() && steps.checkout.outcome == 'success' }}"
        assert step["continue-on-error"] is True
    assert summary["env"] == {
        "OUTCOME": "${{ steps.navigation.outcome }}",
        "COMPLETE": "${{ steps.navigation.outputs.complete }}",
    }


def shell(step, cwd, env):
    python = shlex.quote(Path(sys.executable).as_posix())
    script = f'python3() {{ {python} "$@"; }}\n' + step["run"]
    return subprocess.run(
        [_bash(), "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        cwd=cwd, env=env, text=True, capture_output=True, timeout=20,
    )


def summarize(folder, outcome, marker):
    step = JOB["steps"][-1]
    assert step["shell"] == "python3 -I -S {0}"
    target = folder / "summary.md"
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", step["run"]], check=True,
        env=dict(os.environ, RUNNER_TEMP=str(folder), GITHUB_STEP_SUMMARY=str(target),
                 OUTCOME=outcome, COMPLETE=marker),
        text=True, capture_output=True, timeout=10,
    )
    return target.read_text(encoding="utf-8"), result.stdout


@pytest.mark.parametrize("closing", [True, False])
def test_reference_result_and_new_doc_finding(repo, tmp_path, closing):
    _, refs, docs, _ = JOB["steps"]
    checker = Path("tools/governance/check_pr_references.py")
    (repo / checker.parent).mkdir()
    shutil.copy(ROOT / checker, repo / checker)
    base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "topic")
    (repo / "docs/contracts").mkdir(parents=True)
    head = commit(repo, **{"docs/contracts/x.md": "change", "README.md": "[bad](missing.md)"})
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "--no-ff", "-qm", "fixture", "topic")
    marker = tmp_path / "output"
    env = dict(os.environ, PR_BASE_SHA=base, PR_HEAD_SHA=head,
               GITHUB_OUTPUT=marker.as_posix(), RUNNER_TEMP=tmp_path.as_posix(),
               **merge_context(git(repo, "rev-parse", "HEAD")))
    body = "Closes #1" if closing else "No reference"
    result = shell(refs, repo, dict(env, PR_BODY=body, GITHUB_API_URL="https://example.invalid",
                                    GITHUB_REPOSITORY="owner/test"))
    assert result.returncode == int(closing)
    assert "::warning::A9" in result.stdout
    assert ("closing syntax in PR body" in result.stdout) == closing
    result = shell(docs, repo, env)
    assert result.returncode == 0, result.stderr
    assert marker.read_text().strip() == "complete=true"
    report, log = summarize(tmp_path, "success", "true")
    assert not log and "missing-target" in report and "missing.md" in report
    assert base in report and head in report

    marker.write_text("")
    result = shell(docs, repo, dict(env, PR_HEAD_SHA=base))
    assert result.returncode == 2 and not marker.read_text()
    assert "expected ordered event parents" in (tmp_path / "navigation.txt").read_text()


def test_ready_summary_distinguishes_the_merge_from_the_unchecked_event_base(repo, tmp_path):
    event_base = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-qb", "topic")
    head = commit(repo, **{"README.md": "[guide](target.md#before)"})
    git(repo, "checkout", "-q", "main")
    base = commit(repo, **{"target.md": "## After"})
    git(repo, "merge", "-q", "--no-edit", "topic")
    merge = git(repo, "rev-parse", "HEAD")
    marker = tmp_path / "output"
    env = dict(os.environ, PR_BASE_SHA=event_base, PR_HEAD_SHA=head,
               GITHUB_OUTPUT=marker.as_posix(), RUNNER_TEMP=tmp_path.as_posix(),
               **merge_context(merge))
    docs = JOB["steps"][2]
    result = shell(docs, repo, env)
    assert result.returncode == 2 and not marker.exists()
    report, log = summarize(tmp_path, "failure", "")
    assert "incomplete" in report and "::warning::" in log and "New: 0" not in report

    git(repo, "update-ref", "refs/remotes/pull/42/merge", merge)
    result = shell(docs, repo, env)
    assert result.returncode == 0 and marker.read_text().strip() == "complete=true"
    report, log = summarize(tmp_path, "success", "true")
    assert not log and "Documentation navigation (complete)" in report
    assert f"first parent {base}" in report and f"Event base {event_base} was not checked" in report
    assert "target.md#before" in report and "New: 1" in report


@pytest.mark.parametrize(("outcome", "marker"), [
    ("cancelled", ""), ("failure", "true"), ("success", ""),
])
def test_timeout_failure_or_missing_marker_keeps_summary_incomplete(tmp_path, outcome, marker):
    (tmp_path / "navigation.txt").write_text("partial\n::error::source text")
    report, log = summarize(tmp_path, outcome, marker)
    assert "incomplete" in report and "::warning::" in log
    assert "::error::" not in log and "    ::error::source text" in report


def test_empty_report_cannot_claim_completion(tmp_path):
    report, log = summarize(tmp_path, "success", "true")
    assert "incomplete" in report and "::warning::" in log


def test_summary_limits_large_reports(tmp_path):
    (tmp_path / "navigation.txt").write_text("x" * 65536 + "trailing text")
    report, log = summarize(tmp_path, "success", "true")
    assert not log and "Report truncated" in report and "trailing text" not in report
