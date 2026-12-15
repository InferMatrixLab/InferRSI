"""Exercise CLI import boundaries without relying on pytest's module cache."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps import cli
from inferrsi.harness import manager

SRC = Path(__file__).resolve().parents[2] / "src"
LIBRARY = SRC / "inferrsi/knowledge/data/skill_library"
CAMPAIGN_AND_REPORT = {
    "inferrsi.apps.workflows.campaign",
    "inferrsi.apps.legacy.reporting",
    "inferrsi.apps.views.summary_chart",
}
EXECUTION = {
    "inferrsi.harness.manager",
    "inferrsi.harness.executor",
    "inferrsi.harness.evaluator",
}


def _fresh_json(script: str, *args: str) -> dict:
    """Run against this checkout in a fresh interpreter and decode its JSON output."""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script, *args], cwd=SRC,
        capture_output=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _dispatch(argv: list[str], *, compare_preloaded: bool = False) -> dict:
    """Check import isolation. Only replay read-only, idempotent commands for comparison."""
    result = _fresh_json("""
import io, json, sys
from contextlib import redirect_stderr, redirect_stdout
from inferrsi.apps import cli

assert callable(cli.create_campaign)
assert callable(cli.inspect_environment)
assert callable(cli.write_report)

def dispatch(argv):
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
        try:
            code = cli.main(argv)
        except SystemExit as exc:
            code = exc.code
    return {"code": code, "stdout": out.getvalue(), "stderr": err.getvalue()}

mode, *argv = sys.argv[1:]
before = set(sys.modules)
result = dispatch(argv)
# Snapshot the cold run before deliberately loading the two implementations.
loaded = before.union(sys.modules)
if mode == "compare":
    import inferrsi.apps.legacy.reporting
    import inferrsi.apps.workflows.campaign

    preloaded = dispatch(argv)
    assert preloaded == result, (preloaded, result)
result["modules"] = sorted(name for name in loaded if name.startswith("inferrsi."))
print(json.dumps(result))
""", "compare" if compare_preloaded else "once", *argv)
    assert not CAMPAIGN_AND_REPORT.intersection(result["modules"])
    return result


@pytest.mark.parametrize(("argv", "expected"), [
    (["--version"], 0),
    (["session", "--help"], 0),
    (["find", "--help"], 0),
    (["plugin", "capabilities", "--json"], 0),
    (["read", "--task", "task-performance", "--root", str(LIBRARY)], 0),
    (["report"], 2),
], ids=["version", "session-help", "find-help", "capabilities", "task-read", "parser-error"])
def test_standalone_dispatch_skips_execution_and_rendering(argv, expected):
    result = _dispatch(argv, compare_preloaded=True)
    assert not EXECUTION.intersection(result["modules"])
    assert result["code"] == expected
    assert bool(result["stdout"]) == (expected == 0)
    assert bool(result["stderr"]) == (expected != 0)


def test_run_status_only_reads_recorded_state(tmp_path):
    (tmp_path / "run.lock.json").write_text("{}", encoding="utf-8")
    (tmp_path / "status.json").write_text('{"state": "completed"}', encoding="utf-8")
    result = _dispatch(["status", "--output-dir", str(tmp_path.parent), "--run-id", tmp_path.name])
    assert not EXECUTION.intersection(result["modules"])
    assert result["code"] == 0 and not result["stderr"]
    assert json.loads(result["stdout"]) == {"state": "completed"}


def test_session_read_uses_manager_without_loading_campaign_or_report(tmp_path, capsys):
    cli.create_campaign(tmp_path, "trial")
    assert cli.main([
        "find", "task-performance", "--session", str(tmp_path), "--no-external",
        "--skill-root", str(LIBRARY), "--kinds", "skill", "--limit", "1",
    ]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    result = _dispatch(hit["read_args"])
    assert "inferrsi.harness.manager" in result["modules"]
    assert result["code"] == 0 and not result["stderr"]
    assert json.loads(result["stdout"])["search_ref"] == found["reference"]["path"]


@pytest.mark.parametrize("operation", ["campaign", "report"])
def test_first_use_retries_and_preserves_the_implementation_signature(tmp_path, operation):
    tmp_path = tmp_path.resolve()
    if operation == "campaign":
        module = "inferrsi.apps.workflows.campaign"
        hook = "create_campaign"
        argv = ["evidence", "init", "--directory", str(tmp_path), "--id", "trial",
                "--backend", "cpu", "--synthetic", "--profile-first",
                "--target-pct", "12", "--noise-pct", "0.5"]
        artifact = tmp_path / "campaign.json"
    else:
        module = "inferrsi.apps.legacy.reporting"
        hook = "write_report"
        argv = ["report", "--output-dir", str(tmp_path.parent), "--run-id", tmp_path.name]
        (tmp_path / "run.lock.json").write_text("{}", encoding="utf-8")
        evaluation = {"baseline": {"median": 100}, "candidate": {"median": 80}}
        (tmp_path / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
        artifact = tmp_path / "report.html"

    result = _fresh_json("""
import inspect, io, sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

module, hook, artifact, *argv = sys.argv[1:]
sys.modules[module] = None
from inferrsi.apps import cli

with redirect_stdout(io.StringIO()):
    assert cli.main(["plugin", "capabilities", "--json"]) == 0
    try:
        cli.main(argv)
    except ModuleNotFoundError as error:
        assert error.name == module
    else:
        raise AssertionError("command bypassed the missing implementation")
    assert not Path(artifact).exists()
del sys.modules[module]
wrapper = getattr(cli, hook)
with patch.object(cli, hook, wraps=wrapper) as dispatch:
    assert cli.main(argv) == 0
dispatch.assert_called_once()

# Compare the implementation the CLI actually loaded, including resolved annotations.
implementation = getattr(sys.modules[module], hook)
expected = inspect.signature(implementation, eval_str=True)
actual = inspect.signature(wrapper, eval_str=True)
assert actual == expected, (hook, actual, expected)
""", module, hook, str(artifact), *argv)
    if operation == "campaign":
        assert result == {"record": str(artifact)}
        assert json.loads(artifact.read_text(encoding="utf-8")) == {
            "campaign_id": "trial", "backend": "cpu", "synthetic": True,
            "review_layout": "profile_first", "goal": {"target_improvement_pct": 12},
            "noise": {"band_pct": 0.5},
        }
    else:
        assert result == {"report": str(artifact)}
        svg = (tmp_path / "summary-chart.svg").read_text(encoding="utf-8")
        assert "<svg" in svg and svg in artifact.read_text(encoding="utf-8")


@pytest.mark.parametrize(("action", "entry", "request_type"), [
    ("status", "inspect_session_status", Path),
    ("baseline", "run_session", manager.BaselineSession),
    ("resume", "run_session", manager.ResumeSession),
])
def test_missing_session_reaches_manager_once(tmp_path, capsys, action, entry, request_type):
    argv = ["session", action, "--session", str(tmp_path)]
    if action == "resume":
        argv.extend(["--reason", "retry"])
    with patch.object(manager, entry, wraps=getattr(manager, entry)) as dispatch:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
    dispatch.assert_called_once()
    request = dispatch.call_args.args[0]
    assert isinstance(request, request_type)
    assert (request if action == "status" else request.session) == tmp_path.resolve()
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "plan.json" in captured.err
