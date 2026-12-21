"""Offline checks for Ready's read-only runner observations."""

import json
from pathlib import Path

import pytest
import yaml

from tests.repository import ready_runner_counters as runner


def test_runner_counters_use_current_group_and_vm_totals(tmp_path):
    proc, mount = tmp_path / "proc", tmp_path / "cgroup"
    group = mount / "private" / "worker"
    group.mkdir(parents=True)
    (proc / "self").mkdir(parents=True)
    (proc / "pressure").mkdir()
    (proc / "self/cgroup").write_text("0::/private/worker\n")
    (proc / "stat").write_text("cpu  10 1 5 4 3 0 0 2 6 1\ncpu0 1 2 3\n")
    (proc / "pressure/cpu").write_text("some avg10=1.50 total=120\n")
    (proc / "pressure/io").write_text("some total=40\nfull total=5\n")
    (mount / "cpu.stat").write_text("nr_throttled 900\n")
    (group / "cpu.max").write_text("200000 100000\n")
    (group / "cpu.stat").write_text(
        "usage_usec 90\nnr_periods 8\nnr_throttled 2\nthrottled_usec 10\n"
    )
    (group / "cpu.stat.local").write_text("throttled_usec 15\n")
    start = runner.snapshot(proc, mount)
    assert "private" not in json.dumps(start)
    assert (start["quota_usec"], start["period_usec"]) == (200000, 100000)
    assert start["counters"]["vm_total_ticks"] == 25  # Excludes both guest fields.
    (proc / "stat").write_text("cpu  20 1 7 6 8 0 0 3 9 1\n")
    (proc / "pressure/io").write_text("some total=55\nfull total=9\n")
    (group / "cpu.stat").write_text(
        "usage_usec 140\nnr_periods 14\nnr_throttled 3\nthrottled_usec 22\n"
    )
    (group / "cpu.stat.local").write_text("throttled_usec 31\n")
    end = runner.snapshot(proc, mount)
    end["monotonic_usec"] = start["monotonic_usec"] + 100
    assert runner.interval(start, end) == {
        "elapsed_usec": 100, "same_group": True,
        "group_usage_usec": 50, "group_nr_periods": 6, "group_nr_throttled": 1,
        "group_throttled_usec": 12, "group_local_throttled_usec": 16,
        "vm_total_ticks": 20, "vm_iowait_ticks": 5, "vm_idle_ticks": 2,
        "vm_steal_ticks": 1, "vm_cpu_some_usec": 0,
        "vm_io_some_usec": 15, "vm_io_full_usec": 4,
    }


@pytest.mark.parametrize("membership", ["", "1:cpu:/worker", "0::/../outside", "0:://outside"])
def test_missing_or_unsafe_membership_never_substitutes_the_root(tmp_path, membership):
    (tmp_path / "self").mkdir()
    (tmp_path / "self/cgroup").write_text(membership)
    (tmp_path / "cpu.stat").write_text("nr_throttled 0\n")
    (tmp_path / "stat").write_text("cpu 1 2 bad\n")
    data = runner.snapshot(tmp_path, tmp_path)
    assert data["group_inode"] is None
    assert all(value is None for value in data["counters"].values())


def test_missing_reset_and_changed_scope_are_not_zero(tmp_path):
    (tmp_path / "self").mkdir()
    (tmp_path / "self/cgroup").write_text("0::/\n")
    (tmp_path / "cpu.max").write_text("max 100000\n")
    (tmp_path / "cpu.stat").write_text("nr_throttled 0\nthrottled_usec invalid\n")
    start = runner.snapshot(tmp_path, tmp_path)
    assert start["quota_usec"] == "max"
    start["counters"]["vm_iowait_ticks"] = 9
    end = runner.snapshot(tmp_path, tmp_path)
    end["monotonic_usec"] = start["monotonic_usec"] + 1
    end["counters"]["vm_iowait_ticks"] = 8
    delta = runner.interval(start, end)
    assert delta["group_nr_throttled"] == 0
    assert delta["group_throttled_usec"] is None
    assert delta["vm_iowait_ticks"] is None
    end["group_inode"] += 1
    assert runner.interval(start, end)["group_nr_throttled"] is None


def test_snapshot_round_trip_and_missing_start(tmp_path, monkeypatch, capsys):
    output = tmp_path / "step-output"
    values = runner.snapshot(tmp_path, tmp_path)
    monkeypatch.setattr(runner, "snapshot", lambda: values)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("READY_COUNTER_START", raising=False)
    runner.main()
    (line,) = output.read_text(encoding="utf-8").splitlines()
    name, encoded = line.split("=", 1)
    assert name == "snapshot" and json.loads(encoded) == values
    monkeypatch.setenv("READY_COUNTER_START", encoded)
    values["monotonic_usec"] += 200
    runner.main()
    delta = capsys.readouterr().out.split("Runner delta ")[-1]
    assert json.loads(delta)["elapsed_usec"] == 200
    monkeypatch.setenv("READY_COUNTER_START", "")
    runner.main()
    assert "missing start" in capsys.readouterr().out


def test_ready_observations_are_advisory_and_keep_the_report_pair():
    path = Path(__file__).resolve().parents[2] / ".github/workflows/ci-ready.yml"
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    steps = jobs["pytest-shards"]["steps"]
    index = next(i for i, step in enumerate(steps) if step.get("id") == "parallel-tests")
    tests, upload = steps[index:index + 2]
    before, after = [s for s in steps if "ready_runner_counters.py" in s.get("run", "")]
    assert jobs["full-check"]["needs"] == "pytest-shards"
    assert any("pytest -rs -m serial" in s.get("run", "") for s in jobs["full-check"]["steps"])
    assert steps.index(before) < index
    assert index + 1 < steps.index(after)
    assert before["continue-on-error"] and after["continue-on-error"]
    assert not tests.get("continue-on-error")
    assert upload["if"] == "always()"
    assert before["run"] == after["run"] == "python -I -B tests/repository/ready_runner_counters.py"
    assert "steps." + before["id"] + ".outputs.snapshot" in after["env"]["READY_COUNTER_START"]
    assert "steps.parallel-tests.outcome == 'failure'" in after["if"]
