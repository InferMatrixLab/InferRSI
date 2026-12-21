"""Keep both CPU grades required when they run alongside the full test matrix."""

from pathlib import Path

import yaml

READY = Path(__file__).resolve().parents[2] / ".github/workflows/ci-ready.yml"


def test_ready_grades_each_python_after_the_isolated_wheel_smoke():
    jobs = yaml.safe_load(READY.read_text(encoding="utf-8"))["jobs"]
    package = jobs["installed-package"]
    full = jobs["full-check"]
    matrix = package["strategy"]["matrix"]
    assert matrix == full["strategy"]["matrix"] == {"python": ["3.10", "3.11"]}
    assert full["needs"] == "pytest-shards"
    assert not package.get("needs")
    assert package["timeout-minutes"] == 40
    assert package["permissions"] == {"contents": "read"}
    assert not package.get("if") and not package.get("continue-on-error")
    assert not package["strategy"]["fail-fast"]
    assert not any("test_phibench_cpu_integration.py" in s.get("run", "") for s in full["steps"])

    steps = package["steps"]
    smoke = next(s for s in steps if "-I check_installed.py" in s.get("run", ""))
    setup = next(s for s in steps if s.get("id") == "phibench-env")
    checkout = next(s for s in steps if s.get("id") == "phibench-checkout")
    grade, upload = steps[steps.index(checkout) + 1 : steps.index(checkout) + 3]
    assert steps.index(smoke) < steps.index(setup) < steps.index(checkout)
    assert "wheel-env/bin/python" in smoke["run"]
    assert 'python -m venv "$RUNNER_TEMP/phibench-env"' in setup["run"]
    assert '"$RUNNER_TEMP/phibench-env/bin/python" -m pip install' in setup["run"]
    assert setup["if"] == checkout["if"] == "${{ !cancelled() }}"
    assert checkout["with"]["persist-credentials"] is False
    assert not any(s.get("continue-on-error") for s in (smoke, setup, checkout, grade))
    assert grade["if"] == (
        "${{ !cancelled() && steps.phibench-env.outcome == 'success' "
        "&& steps.phibench-checkout.outcome == 'success' }}"
    )
    test = "tests/benchmark/test_phibench_cpu_integration.py"
    assert f'"$RUNNER_TEMP/phibench-env/bin/python" -m pytest {test}' in grade["run"]
    assert "INFERRSI_TEST_PHIBENCH_CPU_ROOT" in grade["env"]
    assert upload["if"] == "always()"
    assert upload["uses"] == "actions/upload-artifact@v4"
    assert upload["with"]["name"] == "phibench-cpu-results-${{ matrix.python }}"
    for artifact in ("phibench-cpu-junit.xml", "result.json", "reward.json", "runner.log"):
        assert artifact in upload["with"]["path"]
    sample = steps[steps.index(upload) + 1]
    assert sample["if"] == "${{ !cancelled() }}"
    assert sample["continue-on-error"] is True
    assert sample["run"].startswith("df -B1 ")
