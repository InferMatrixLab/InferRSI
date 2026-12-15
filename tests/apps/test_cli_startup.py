"""Exercise CLI import boundaries without relying on pytest's module cache."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from inferrsi.apps import cli
from inferrsi.harness import manager
from tests.apps.test_summary_chart import evaluation
from tests.contracts.test_contracts_package import _fresh

LIBRARY = Path(__file__).resolve().parents[2] / "src/inferrsi/knowledge/data/skill_library"
DEFERRED = {
    "inferrsi.apps.workflows.campaign",
    "inferrsi.apps.legacy.reporting",
    "inferrsi.apps.views.summary_chart",
    "inferrsi.harness.manager",
    "inferrsi.harness.executor",
    "inferrsi.harness.evaluator",
}


@pytest.mark.parametrize(("argv", "expected"), [
    (["--version"], 0),
    (["session", "--help"], 0),
    (["find", "--help"], 0),
    (["plugin", "capabilities", "--json"], 0),
    (["read", "--task", "task-performance", "--root", str(LIBRARY)], 0),
    (["report"], 2),
], ids=["version", "session-help", "find-help", "capabilities", "task-read", "parser-error"])
def test_standalone_dispatch_skips_execution_and_rendering(argv, expected):
    result = _fresh("""
import io, json, sys
from contextlib import redirect_stderr, redirect_stdout
from inferrsi.apps import cli

assert callable(cli.create_campaign)
assert callable(cli.inspect_environment)
assert callable(cli.write_report)
before = set(sys.modules)
with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
    try:
        code = cli.main(sys.argv[1:])
    except SystemExit as exc:
        code = exc.code
print(json.dumps({
    "code": code, "stdout": bool(out.getvalue()), "stderr": bool(err.getvalue()),
    "modules": sorted(before.union(sys.modules)),
}))
""", *argv)
    assert not DEFERRED.intersection(result["modules"])
    assert result["code"] == expected
    assert result["stdout"] == (expected == 0)
    assert result["stderr"] == (expected != 0)


@pytest.mark.parametrize("operation", ["campaign", "report"])
def test_first_use_surfaces_missing_implementation_and_allows_retry(tmp_path, operation):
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
        (tmp_path / "evaluation.json").write_text(json.dumps(evaluation()), encoding="utf-8")
        artifact = tmp_path / "report.html"

    result = _fresh("""
import io, sys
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
with patch.object(cli, hook, wraps=getattr(cli, hook)) as dispatch:
    assert cli.main(argv) == 0
dispatch.assert_called_once()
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
