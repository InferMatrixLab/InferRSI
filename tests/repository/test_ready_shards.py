"""Ready must run every non-serial test exactly once per interpreter."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.repository import ready_shards as shards
from tests.repository.test_ci_pytest_reports import _bash

EXAMPLES = {
    "a": ["tests/apps/test_cli.py::test_app[::]", "tests/apps/test_indexer_compare.py::test_x"],
    "b": ["tests/apps/test_project_service_reuse.py::test_reuse"],
    "c": ["tests/apps/test_staged_evaluation.py::test_stage", "tests/benchmark/test_a.py::test_x"],
    "d": ["tests/benchmark/test_qwen4_pd_decode_benchmark.py::test_decode"],
    "e": ["tests/harness/test_box_resident_supervisor.py::test_box"],
    "f": ["tests/harness/test_s4.py::test_matrix"],
    "g": ["tests/harness/test_stream_pool_search.py::test_search"],
    "h": [
        "tests/knowledge/test_compare_find_layouts.py::test_layout",
        "tests/new/test_future.py::test_y",
        "tests/repository/test_layout.py::test_repo",
        "tests/test_top.py::test_z",
    ],
}


def test_sorted_boundaries_start_whole_module_groups():
    assert tuple(EXAMPLES) == shards.SHARDS
    assert len(shards.BOUNDARIES) + 1 == len(shards.SHARDS)
    assert tuple(sorted(set(shards.BOUNDARIES))) == shards.BOUNDARIES
    for group, path in zip(shards.SHARDS[1:], shards.BOUNDARIES):
        assert shards.shard_for(path) == group
        assert shards.shard_for(f"{path}::TestClass::test_case[a::b]") == group


def test_early_filter_only_excludes_other_groups_test_files(tmp_path):
    config = SimpleNamespace(rootpath=tmp_path)
    partition = shards.Partition("a")
    package = tmp_path / "tests" / "knowledge"
    package.mkdir(parents=True)
    other = package / "test_later.py"
    other.touch()
    assert partition.pytest_ignore_collect(other, config) is True
    own = tmp_path / "test_probe.py"
    own.touch()
    conftest = package / "conftest.py"
    conftest.touch()
    directory = package / "test_directory.py"
    directory.mkdir()
    for path in (own, package, conftest, directory, Path(__file__)):
        assert partition.pytest_ignore_collect(path, config) is None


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

    report = tmp_path / "ready-pytest-3.11-parallel-a/pytest-nodes.json"
    first = EXAMPLES["a"]
    for invalid in ([], {}, first[:1], first * 2, [first[0], EXAMPLES["b"][0]]):
        report.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            shards.verify(tmp_path, "3.11", expected)
    report.unlink()
    with pytest.raises(FileNotFoundError):
        shards.verify(tmp_path, "3.11", expected)


@pytest.mark.parametrize(("command", "patterns"), [
    ("rg --version", [
        "tests/apps/test_public_repository.py",
        "tests/apps/test_session_assist.py",
        "tests/knowledge/test_ripgrep.py",
    ]),
    (".[gpu-s1]", ["tests/harness/test_gpu_s1_*.py"]),
])
def test_dependency_install_follows_the_modules_that_need_it(command, patterns):
    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/ci-ready.yml").read_text("utf-8"))
    steps = workflow["jobs"]["pytest-shards"]["steps"]
    install, = (step for step in steps if command in step.get("run", ""))
    groups = set()
    for pattern in patterns:
        modules = [path for path in root.glob(pattern) if path.is_file()]
        assert modules, pattern
        groups.update(shards.shard_for(path.relative_to(root).as_posix()) for path in modules)
    condition = " || ".join(f"matrix.shard == '{group}'" for group in sorted(groups))
    assert install["if"] == "${{ " + condition + " }}"
    assert not install.get("continue-on-error")
    tests = next(step for step in steps if step.get("id") == "parallel-tests")
    assert steps.index(install) < steps.index(tests)


def test_moved_ripgrep_test_cannot_silently_skip_on_ready(tmp_path):
    (tmp_path / "test_search.py").write_text(
        "import pytest\n"
        "@pytest.mark.skipif(True, reason='requires ripgrep')\n"
        "def test_marker(): pass\n"
        "def test_body(): pytest.skip('requires ripgrep')\n"
        "def test_other(): pytest.skip('unrelated')\n"
        "def test_expected_failure(): pytest.xfail('requires ripgrep')\n",
        encoding="utf-8",
    )
    env = dict(os.environ, RUNNER_TEMP=str(tmp_path), PYTEST_DEBUG_TEMPROOT=str(tmp_path),
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    env.pop("PYTEST_ADDOPTS", None)
    env.pop("PYTEST_PLUGINS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.repository.ready_shards",
         "--ready-shard", "a", "-n", "2", "-q"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "test_marker requires ripgrep on shard a" in result.stdout
    assert "test_body requires ripgrep on shard a" in result.stdout
    assert "1 failed, 1 skipped, 1 xfailed, 1 error" in result.stdout
    assert not (tmp_path / "pytest-nodes.json").exists()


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
