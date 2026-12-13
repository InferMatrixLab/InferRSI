"""Exercise the read-only PR and nightly workflow invocations without running Actions."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.repository.test_ci_pytest_reports import _bash

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github/workflows"
ENTRY = "tools.knowledge.check_knowledge_lifecycle"


@pytest.mark.parametrize("pr", [True, False])
def test_knowledge_check_preserves_inputs_exit_status_and_report(tmp_path, pr):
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
        env.update(PR_BASE="a" * 40, PR_HEAD="b" * 40)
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
    payload = json.dumps({"revision": "c" * 40, "urls": ["$(touch execute)"]})
    for events in ([payload, "", None] if not pr else [None]):
        event = {} if events is None else {"inputs": {"knowledge_events": events}}
        (tmp_path / "event.json").write_text(json.dumps(event), encoding="utf-8")
        result = subprocess.run(
            [_bash(), "-eu", "-o", "pipefail", "-c", run], cwd=tmp_path,
            env={**os.environ, **env}, capture_output=True,
        )
        assert b"touch execute" not in result.stdout + result.stderr
        assert result.returncode == 3, result.stderr
        args = (tmp_path / "knowledge-lifecycle.json").read_text().splitlines()
        assert args[:3] == ["-B", "-m", ENTRY]
        assert args[args.index("--head") + 1] == ("b" if pr else "c") * 40
        assert ("--base" in args) == pr
        if pr:
            assert args[args.index("--base") + 1] == "a" * 40
        assert args[args.index("--as-of") + 1].endswith("Z")
        assert ("--events" in args) == bool(events)
        if events:
            file = tmp_path / args[args.index("--events") + 1]
            assert json.loads(file.read_text()) == json.loads(events)
            assert not (tmp_path / "execute").exists()
