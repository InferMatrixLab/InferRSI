"""Ready must run every non-serial test exactly once per interpreter."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.repository import ready_shards as shards
from tests.repository.test_ci_pytest_reports import _bash

EXAMPLES = {
    "apps": ["tests/apps/test_cli.py::test_app[::]", "tests/repository/test_layout.py::test_repo"],
    "runtime": ["tests/harness/test_main.py::test_harness", "tests/benchmark/test_a.py::test_x"],
    "other": [
        "tests/new/test_future.py::test_y",
        "tests/test_top.py::test_z",
        "tests/apps/test_indexer_compare.py::test_compare",
        "tests/apps/test_project_service_reuse.py::test_reuse",
        "tests/benchmark/test_benchmark_compare.py::test_compare",
    ],
}


def test_compare_finished_reports_with_independent_collection(tmp_path):
    expected = []
    for group, nodes in EXAMPLES.items():
        expected.extend(nodes)
        folder = tmp_path / f"ready-pytest-3.11-parallel-{group}"
        folder.mkdir()
        (folder / "pytest-nodes.json").write_text(json.dumps(nodes[::-1]), encoding="utf-8")
    shards.verify(tmp_path, "3.11", expected)
    with pytest.raises(FileNotFoundError):
        shards.verify(tmp_path, "3.10", expected)
    for bad_reference in ([], expected * 2):
        with pytest.raises(ValueError):
            shards.verify(tmp_path, "3.11", bad_reference)

    report = tmp_path / "ready-pytest-3.11-parallel-apps/pytest-nodes.json"
    apps = EXAMPLES["apps"]
    for invalid in ([], {}, apps[:1], apps * 2, [apps[0], EXAMPLES["runtime"][0]]):
        report.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            shards.verify(tmp_path, "3.11", expected)
    report.unlink()
    with pytest.raises(FileNotFoundError):
        shards.verify(tmp_path, "3.11", expected)


def test_required_checks_cannot_skip_shard_failures_or_missing_reports():
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci-ready.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML's YAML 1.1 loader maps the unquoted workflow key "on" to True.
    events = workflow.get("on", workflow.get(True))
    assert events["pull_request"]["types"] == [
        "opened", "synchronize", "reopened", "ready_for_review",
    ]
    assert events["merge_group"]["types"] == ["checks_requested"]
    jobs = workflow["jobs"]
    matrix, gate = jobs["pytest-shards"], jobs["full-check"]
    versions = ["3.10", "3.11"]
    active = "github.event_name != 'pull_request' || !github.event.pull_request.draft"
    assert matrix["if"] == "${{ " + active + " }}"
    assert gate["needs"] == "pytest-shards"
    assert gate["if"] == "${{ always() && (" + active + ") }}"
    assert gate["name"] == (
        "${{ github.event_name == 'pull_request' && github.event.pull_request.draft "
        "&& 'deferred-on-draft' || 'full-check' }} (${{ matrix.python }})"
    )
    assert gate["strategy"]["matrix"] == {"python": versions}
    assert matrix["strategy"]["matrix"] == {"python": versions, "shard": list(shards.SHARDS)}
    for job in (matrix, gate):
        assert not job["strategy"]["fail-fast"] and not job.get("continue-on-error")
        assert job["permissions"] == {"contents": "read"}
    steps = gate["steps"]
    stop = steps[0]
    assert stop["if"] == "${{ cancelled() || needs.pytest-shards.result == 'cancelled' }}"
    assert stop["run"] == "exit 1" and not stop.get("continue-on-error")
    # Checkout, setup and install must respect the early failure. Explicit status
    # functions below can still run on failure, including after a cancelled matrix.
    install = next(s for s in steps if s.get("id") == "install")
    assert all("if" not in s for s in steps[1:steps.index(install) + 1])
    coverage = next(s for s in steps if s.get("id") == "coverage")
    assert "python -m tests.repository.ready_shards" in coverage["run"]
    assert not coverage.get("continue-on-error")
    assert "steps.reports.outcome == 'success'" in coverage["if"]
    reports = next(s for s in steps if s.get("id") == "reports")
    assert "needs.pytest-shards.result == 'success'" in reports["if"]
    serial = next(s for s in steps if s.get("id") == "serial-tests")
    assert "steps.install.outcome == 'success'" in serial["if"]
    check = next(s for s in steps if "SHARDS" in s.get("env", {}))
    assert steps.index(reports) < steps.index(coverage) < steps.index(serial) < steps.index(check)
    assert check["if"] == "always()" and check["shell"] == "bash"
    assert not check.get("continue-on-error")
    assert check["env"] == {
        "SHARDS": "${{ needs.pytest-shards.result }}",
        "COVERAGE": "${{ steps.coverage.outcome }}",
        "SERIAL": "${{ steps.serial-tests.outcome }}",
    }
    success = dict.fromkeys(check["env"], "success")
    for key, value in [
        ("SHARDS", "success"), ("SHARDS", "failure"), ("SHARDS", "cancelled"),
        ("SHARDS", "skipped"), ("COVERAGE", "failure"), ("COVERAGE", ""),
        ("SERIAL", "skipped"), ("SERIAL", "failure"),
    ]:
        result = subprocess.run(
            [_bash(), "--noprofile", "--norc", "-eo", "pipefail", "-c", check["run"]],
            env={**os.environ, **success, key: value},
            timeout=10,
            check=False,
        )
        assert (result.returncode == 0) == (value == "success"), (key, value)
