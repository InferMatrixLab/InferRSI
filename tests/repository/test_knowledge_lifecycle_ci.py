"""Exercise the read-only PR and nightly workflow invocations without running Actions."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.repository.test_ci_pytest_reports import _bash
from tests.repository.test_doc_navigation import git

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
ENTRY = "tools.knowledge.check_knowledge_lifecycle"


def _merge_candidate(root):
    git(root, "init", "-q", "-b", "main")
    git(root, "commit", "-q", "--allow-empty", "-m", "Event base")
    event_base = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-qb", "topic")
    git(root, "commit", "-q", "--allow-empty", "-m", "PR head")
    head = git(root, "rev-parse", "HEAD")
    git(root, "checkout", "-q", "main")
    git(root, "commit", "-q", "--allow-empty", "-m", "Advanced main")
    base = git(root, "rev-parse", "HEAD")
    git(root, "merge", "-q", "--no-ff", "--no-edit", "topic")
    return event_base, base, head


@pytest.mark.parametrize("event_base", [None, "current", "advanced", "divergent"],
                         ids=["nightly", "current-base", "advanced-base", "divergent-base"])
def test_knowledge_check_preserves_inputs_exit_status_and_report(tmp_path, event_base):
    pr = event_base is not None
    workflow = "ci-ready.yml" if pr else "ci-nightly.yml"
    config = yaml.safe_load((WORKFLOWS / workflow).read_text("utf-8"))
    job = config["jobs"]["knowledge-lifecycle" if pr else "safety-net"]
    assert job["runs-on"] == "ubuntu-latest"
    assert set(job["permissions"].values()) == {"read"}
    checkout, = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    assert checkout["with"]["fetch-depth"] == 0
    assert checkout["with"]["persist-credentials"] is False
    step, = [s for s in job["steps"] if ENTRY in s.get("run", "")]
    assert step["shell"] == "bash" and not step.get("continue-on-error")
    assert "$" + "{{" not in step["run"]
    upload = job["steps"][job["steps"].index(step) + 1]
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert upload["if"] == "always()" and upload["with"]["retention-days"] <= 7
    assert upload["with"]["path"] == "$" + "{{ runner.temp }}/knowledge-lifecycle.json"
    assert upload["with"]["if-no-files-found"] == "error"
    env = {"RUNNER_TEMP": ".", "GITHUB_SHA": "c" * 40}
    if pr:
        assert any('pip install "PyYAML>=6.0"' in s.get("run", "") for s in job["steps"])
        assert job["if"] == "github.event_name == 'pull_request'"
        assert job["permissions"] == {"contents": "read"}
        assert step["env"] == {
            "PR_BASE": "$" + "{{ github.event.pull_request.base.sha }}",
            "PR_HEAD": "$" + "{{ github.event.pull_request.head.sha }}",
        }
        assert checkout["with"]["ref"] == "$" + "{{ github.sha }}"
        previous, base, head = _merge_candidate(tmp_path)
        event_bases = {"current": base, "advanced": previous, "divergent": head}
        env.update(
            GITHUB_SHA=git(tmp_path, "rev-parse", "HEAD"),
            PR_BASE=event_bases[event_base],
            PR_HEAD=head,
        )
    else:
        assert "env" not in step
        env["GITHUB_EVENT_PATH"] = "event.json"
    # Override only the CLI. Exercise the real dispatch reader and argument assembly.
    run = """
    function python() {
        if [[ "$1" == "-I" ]]; then command python "$@"; return; fi
        printf "%s\\n" "$@"
        return 3
    }
    """ + step["run"]
    report = tmp_path / "knowledge-lifecycle.json"
    payload = json.dumps({"revision": "c" * 40, "urls": ["$(touch execute)"]})
    for events in ([payload, "", None] if not pr else [None]):
        event = {} if events is None else {"inputs": {"knowledge_events": events}}
        (tmp_path / "event.json").write_text(json.dumps(event), encoding="utf-8")
        result = subprocess.run(
            [_bash(), "-eu", "-o", "pipefail", "-c", run], cwd=tmp_path,
            env={**os.environ, **env}, capture_output=True,
        )
        assert b"touch execute" not in result.stdout + result.stderr
        if event_base == "divergent":
            assert result.returncode == 1, result.stderr
            assert not report.exists()
            return
        assert result.returncode == 3, result.stderr
        args = report.read_text().splitlines()
        assert args[:3] == ["-B", "-m", ENTRY]
        assert args[args.index("--head") + 1] == (env["PR_HEAD"] if pr else env["GITHUB_SHA"])
        assert ("--base" in args) == pr
        if pr:
            assert args[args.index("--base") + 1] == base
        assert args[args.index("--as-of") + 1].endswith("Z")
        assert ("--events" in args) == bool(events)
        if events:
            file = tmp_path / args[args.index("--events") + 1]
            assert json.loads(file.read_text()) == json.loads(events)
            assert not (tmp_path / "execute").exists()
