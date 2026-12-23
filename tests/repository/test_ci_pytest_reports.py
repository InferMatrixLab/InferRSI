"""Exercise the workflow's real pytest/tee pipelines, including a failing test."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORT_STEPS = [
    ("ci-ready.yml", "pytest-shards", "Tests (smoke + unit)", "parallel"),
    ("ci-ready.yml", "full-check", "Tests that inspect every user process (serial)", "serial"),
    ("ci-nightly.yml", "safety-net", "Full test suite", "full"),
]


def _report_steps(workflow, job, name):
    config = yaml.safe_load((ROOT / ".github" / "workflows" / workflow).read_text("utf-8"))
    steps = config["jobs"][job]["steps"]
    index = next(i for i, step in enumerate(steps) if step.get("name") == name)
    return steps[index], steps[index + 1]


def _bash():
    if os.name == "nt":
        # Prefer Git's Bash over the Windows WSL launcher: run the same Python
        # interpreter and temporary files as this test, without requiring WSL.
        git = shutil.which("git")
        if git:
            for parent in Path(git).resolve().parents:
                candidate = parent / "bin" / "bash.exe"
                if candidate.is_file():
                    return str(candidate)
        pytest.skip("Git Bash is required to exercise the CI shell on Windows")
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("Bash is required to exercise the CI shell")
    return bash


@pytest.mark.parametrize("workflow,job,name,report", REPORT_STEPS)
@pytest.mark.parametrize("failing", [False, True], ids=["success", "failure"])
def test_real_pytest_reports_preserve_exit_status(tmp_path, workflow, job, name, report, failing):
    step, upload = _report_steps(workflow, job, name)
    assert step["shell"] == "bash"
    assert upload["if"] == "always()"
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert not step.get("continue-on-error", False)

    # An isolated suite lets the unchanged workflow command run real pytest
    # without recursively executing this repository's tests.
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "pytest.ini").write_text(
        "[pytest]\naddopts = -q\nmarkers = serial: synthetic serial test\n", encoding="utf-8"
    )
    (suite / "test_probe.py").write_text(
        "from pathlib import Path\n"
        "import pytest\n"
        + ("pytestmark = pytest.mark.serial\n" if report == "serial" else "")
        + "def test_probe(tmp_path):\n"
        + "    assert Path.cwd().resolve().parent in tmp_path.resolve().parents\n"
        + f"    assert {not failing!r}, 'deliberate report probe'\n"
        + "def test_skip():\n    pytest.skip('retained skip reason')\n"
        + "@pytest.mark.xfail(reason='retained xfail reason', strict=True)\n"
        + "def test_xfail():\n    assert False\n",
        encoding="utf-8",
    )
    reports = tmp_path / "reports with spaces"
    reports.mkdir()
    # Keep nested sessions out of the outer pytest directory rotation. Otherwise
    # the next serial run can end up deleting the entire parallel test tree.
    environment = dict(
        os.environ, RUNNER_TEMP=reports.as_posix(), PYTEST_DEBUG_TEMPROOT=tmp_path.as_posix(),
    )
    for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTHONPATH"):
        environment.pop(key, None)
    if report == "parallel":
        environment.update(READY_SHARD="other", PYTHONPATH=str(ROOT))
    elif report == "serial":
        environment["PYTHONOPTIMIZE"] = "1"
    python = shlex.quote(Path(sys.executable).as_posix())
    # Bind both entry points to this interpreter and run the YAML pipeline unchanged.
    command = f'python() {{ {python} "$@"; }}\npytest() {{ python -m pytest "$@"; }}\n'
    command += step["run"]
    result = subprocess.run(
        [_bash(), "--noprofile", "--norc", "-eo", "pipefail", "-c", command],
        cwd=suite,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    assert result.returncode == int(failing), result.stdout + result.stderr
    # Check the paths consumed by the next upload step, not just any files
    # pytest happened to create. The upload itself is verified in hosted CI.
    paths = [
        Path(path.replace("${{ runner.temp }}", str(reports)))
        for path in upload["with"]["path"].splitlines()
    ]
    if report == "parallel":
        junit, log, manifest = paths
        if failing:
            assert not manifest.exists()
        else:
            assert sorted(json.loads(manifest.read_text("utf-8"))) == [
                "test_probe.py::test_probe", "test_probe.py::test_skip",
                "test_probe.py::test_xfail",
            ]
    else:
        junit, log = paths
    cases = ElementTree.parse(junit).findall(".//testcase")
    assert len(cases) == 3
    assert sum(case.find("failure") is not None for case in cases) == int(failing)
    assert sum(case.find("skipped") is not None for case in cases) == 2
    assert all(case.find("error") is None for case in cases)
    text = log.read_text("utf-8")
    assert "slowest" in text and "durations" in text
    assert "retained skip reason" in junit.read_text("utf-8")
    assert "retained xfail reason" in junit.read_text("utf-8")
    assert ("deliberate report probe" in text) is failing


def test_reports_have_distinct_workflow_python_step_names():
    names = []
    for workflow, job, name, report in REPORT_STEPS:
        _, upload = _report_steps(workflow, job, name)
        template = upload["with"]["name"]
        for python in (["3.10", "3.11"] if workflow == "ci-ready.yml" else ["3.11"]):
            artifact = template.replace("${{ matrix.python }}", python)
            assert python in artifact and report in artifact
            assert ("ready" if workflow == "ci-ready.yml" else "nightly") in artifact
            if report == "parallel":
                for shard in ("apps", "runtime", "other"):
                    names.append(artifact.replace("${{ matrix.shard }}", shard))
            else:
                names.append(artifact)
    assert len(names) == len(set(names))
