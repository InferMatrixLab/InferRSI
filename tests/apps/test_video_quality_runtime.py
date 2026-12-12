"""Managed CLI integration: bad scorer context is rejected before baseline performance."""

import json
import shlex
import sys
from argparse import Namespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.workflows.video_quality import prepare
from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators import vbench
from tests.benchmark.test_vbench_fixed_target import quality_fixture  # noqa: F401
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.diagnosis import diagnosis_args


@pytest.fixture
def runtime_fixture(quality_fixture, monkeypatch):  # noqa: F811
    old, baseline, candidate, cache, output = quality_fixture
    root = old.parent
    monkeypatch.setenv("INFERRSI_QUALITY_STATE_DIR", str(root / "quality-jobs"))
    profile = vbench.read(root / "profile.json")
    profile["validation_budget"] = {"measurement_seconds": 3, "preflight_seconds": 20,
        "generation_seconds": 5, "screening_seconds": 5, "vbench_seconds": 5,
        "context_seconds": 5, "cleanup_seconds": 5}
    write_json(root / "profile.json", profile)
    measurement = root / "adapter/measure.py"
    measurement.write_text("from pathlib import Path\nPath(" + repr(str(root / "measured"))
                           + ").touch()\n" + measurement.read_text())
    protocol = root / "runtime-protocol"
    result = prepare(Namespace(output=protocol, adapter=root / "adapter",
        vbench_root=root / "upstream",
        profile=root / "profile.json", metadata=None, prompt_count=2, seed_count=1, first_seed=42,
        selection_seed=19, max_loss_pct=1, scorer_python=sys.executable, scorer_runtime_root=[],
        project_runtime_contract=True))
    return (protocol, baseline, candidate, cache, output), result


def start_runtime(fixture, capsys):
    values, prepared = fixture
    protocol, baseline, *_ = values
    root = protocol.parent / "runtime-session"
    task = protocol.parent / "runtime-task.md"
    task.write_text("Synthetic managed preflight and complete validation budget.")
    args = ["session", "start", "project", "--directory", str(root), "--repo", str(baseline),
        "--include", "config.json", "--protocol", str(protocol), "--instructions", str(task),
        "--comparison", "abba", "--measure-command",
        '"{python}" "{protocol}/adapter/measure.py" "{candidate}" "{result}"',
        "--quality-command", prepared["quality_command"], "--quality-order", "after_performance",
        "--metric-key", "metric", "--metric-unit", "synthetic-ms", "--direction", "minimize",
        "--quality-key", "quality_passed", "--quality-benchmark", "vbench-fixed-target-v1",
        "--scope", "synthetic complete request", "--repetitions", "2", "--warmups", "0",
        "--min-improvement-pct", "1", "--rounds", "3", "--max-minutes", "6",
        "--evaluation-timeout-seconds", "150", "--final-reserve-seconds", "150",
        "--knowledge", "off"]
    assert main(approved_start(args)) == 0
    capsys.readouterr()
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    return root


def test_actual_scorer_context_drift_blocks_before_first_performance(runtime_fixture, capsys):
    root = start_runtime(runtime_fixture, capsys)
    protocol, baseline, candidate, *_ = runtime_fixture[0]
    profile = vbench.read(protocol.parent / "profile.json")
    from pathlib import Path

    Path(profile["provenance"]["fixture_runtime"]).write_bytes(b"changed scoring dependency")
    assert main(["session", "round", "--directory", str(root), "--candidate", str(candidate),
                 "--hypothesis", "No formal measurement before scorer qualification"]) == 2
    result = json.loads(capsys.readouterr().out)["latest_observation"]
    assert result["assessment"]["verdict"] == "INCONCLUSIVE"
    assert result["assessment"]["reason"] == "quality_preflight_rejected"
    assert not (protocol.parent / "measured").exists()
    assert not list(root.rglob("steps/score"))


def test_successful_preflight_keeps_performance_first_pruning(runtime_fixture, capsys):
    root = start_runtime(runtime_fixture, capsys)
    protocol, baseline, candidate, *_ = runtime_fixture[0]
    write_json(candidate / "config.json", {"quality": 1, "latency": 11})
    assert main(["session", "round", "--directory", str(root), "--candidate", str(candidate),
                 "--hypothesis", "Bad performance skips video generation after preflight"]) == 0
    result = json.loads(capsys.readouterr().out)["latest_observation"]
    assert result["assessment"]["verdict"] == "FAIL"
    assert result["execution"]["steps"][0]["id"] == "preflight-baseline"
    assert result["execution"]["quality_skipped"] == "performance_not_passed"
    assert (protocol.parent / "measured").exists()
    assert not (root / "quality-cache").exists()
    assert result["assessment"]["quality_passed"] is None


def test_runtime_contract_exports_matching_commands_and_complete_budget(runtime_fixture):
    values, result = runtime_fixture
    manifest = vbench.read(values[0] / "project-runtime.json")
    assert manifest["quality_command"] == shlex.split(result["quality_command"])
    assert manifest["budget"]["quality_seconds"] == 40
    assert result["validation_budget"]["estimated_quality_seconds"] == 25


def test_parent_deadline_includes_startup_and_cannot_be_extended(monkeypatch):
    from inferrsi.apps.workflows import video_quality

    monkeypatch.setattr(video_quality.time, "monotonic", lambda: 100)
    monkeypatch.setattr(video_quality.time, "time", lambda: 1000)
    args = Namespace(timeout_seconds=90, deadline_utc=1007)
    assert video_quality._operation_deadline(args, 40, 95) == 107
    assert video_quality._operation_deadline(args, 10, 95) == 105
    args.deadline_utc = 999
    with pytest.raises(ValueError, match="deadline exhausted before dispatch"):
        video_quality._operation_deadline(args, 40, 95)


def test_preflight_quality_and_independent_final_keep_distinct_jobs(runtime_fixture, capsys):
    root = start_runtime(runtime_fixture, capsys)
    protocol, baseline, candidate, *_ = runtime_fixture[0]
    write_json(candidate / "config.json", {"quality": .995, "latency": 5})
    assert main(["session", "round", "--directory", str(root), "--candidate", str(candidate),
                 "--hypothesis", "Accept useful performance after preflight and quality"]) == 0
    result = json.loads(capsys.readouterr().out)["latest_observation"]
    assert result["assessment"]["verdict"] == "PASS"
    from pathlib import Path

    jobs = Path(vbench.read(protocol / "quality.json")["execution_state_dir"])
    previous = {p: p.read_bytes() for p in jobs.rglob("jobs/*.json") if len(p.stem) == 32}
    assert len(previous) == 3  # preflight, reference quality, candidate quality.
    assert main(["session", "final", "--directory", str(root),
                 "--reason", "Independent complete validation control"]) == 0
    capsys.readouterr()
    from inferrsi.harness.manager import read_session_records

    assert read_session_records(root)[1]["final"]["assessment"]["verdict"] == "PASS"
    assert all(path.read_bytes() == data for path, data in previous.items())
    assert len([p for p in jobs.rglob("jobs/*.json") if len(p.stem) == 32]) == 6



def test_ordinary_status_reports_full_final_budget(runtime_fixture, capsys, monkeypatch):
    from inferrsi.harness.evaluator.project_runtime import required
    from inferrsi.harness.manager import _state, read_session_records

    root = start_runtime(runtime_fixture, capsys)
    _, _, candidate, *_ = runtime_fixture[0]
    write_json(candidate / "config.json", {"quality": .995, "latency": 5})
    assert main(["session", "round", "--directory", str(root), "--candidate", str(candidate),
                 "--hypothesis", "Admit a complete validation before independent final"]) == 0
    capsys.readouterr()
    plan, state, _ = read_session_records(root)
    cost = required(plan)
    for available, eligible in ((cost + 1, True), (cost - 1, False)):
        monkeypatch.setattr(_state.time, "time", lambda: state["deadline"] - available)
        status = _state._ordinary_status(root, plan, state)
        assert status["can_finalize"] is eligible
        assert status["next_action"] == ("independently_retest_selected_candidate_with_final"
                                          if eligible else "insufficient_final_validation_budget")
        assert status["validation_budget"]["final_seconds"] == cost


@pytest.mark.parametrize("budget", [None, {
    "measurement_seconds": 3, "preflight_seconds": 3, "generation_seconds": 10,
    "screening_seconds": 10, "vbench_seconds": 10, "context_seconds": 10, "cleanup_seconds": 10}])
def test_incomplete_prepare_budget_rejects_before_probe(quality_fixture, monkeypatch, budget):  # noqa: F811
    from inferrsi.benchmark import video_quality

    protocol, *_ = quality_fixture
    root = protocol.parent
    profile = vbench.read(root / "profile.json")
    if budget is not None:
        profile["validation_budget"] = budget
    write_json(root / "profile.json", profile)

    def unexpected_probe(*args, **kwargs):
        pytest.fail("Scoring probe started despite incomplete declared budget")

    monkeypatch.setattr(video_quality, "probe_context", unexpected_probe)
    with pytest.raises(ValueError, match="validation_budget|complete quality chain"):
        prepare(Namespace(output=root / "invalid-budget-protocol", adapter=root / "adapter",
            vbench_root=root / "upstream", profile=root / "profile.json", metadata=None,
            prompt_count=2, seed_count=1, first_seed=42, selection_seed=19, max_loss_pct=1,
            scorer_python=sys.executable, scorer_runtime_root=[], project_runtime_contract=True))



def test_managed_deadlines_leave_time_for_nested_cleanup(runtime_fixture, monkeypatch):
    import time

    from inferrsi.apps.workflows import quality_jobs
    from inferrsi.apps.workflows.video_quality import _cleanup_window, _work_deadline
    from inferrsi.harness.executor.trials.external import execute_trial

    protocol = runtime_fixture[0][0]
    plan = vbench.read(protocol / "quality.json")
    end = time.monotonic() + 2
    work = _work_deadline(plan, end)
    window = _cleanup_window(plan)
    assert work + window < end
    captured = {}

    def execute(*args, **options):
        captured.update(options)
        return options

    quality_jobs.launch(execute, cleanup_seconds=window)((), protocol, protocol, work, None)
    assert captured["cleanup_deadline"] == pytest.approx(work + window)
    # Exercise the actual Harness port, including a worker that exceeds compute time.
    record = execute_trial((sys.executable, "-c", "import time;time.sleep(30)"), protocol,
                           protocol.parent / "drain", time.monotonic() + .2, None,
                           include_cleanup=True, cleanup_deadline=time.monotonic() + 2)
    assert record["status"] == "timeout" and record["cleanup_verified"]



@pytest.mark.skipif(sys.platform != "linux", reason="Linux nested process groups")
def test_nested_screen_timeout_drains_before_the_outer_quality_deadline(
    quality_fixture, monkeypatch,  # noqa: F811
):
    import os
    import time
    from pathlib import Path

    from inferrsi.apps.workflows import quality_jobs
    from inferrsi.benchmark.validators import video_rules
    from inferrsi.harness.executor.trials.external import execute_trial
    from tests.benchmark.test_video_quality_generation import GENERATOR

    old, baseline, _, cache, output = quality_fixture
    root = old.parent
    monkeypatch.setenv("INFERRSI_QUALITY_STATE_DIR", str(root / "registry"))
    adapter = root / "adapter"
    (adapter / "generate.py").write_text(GENERATOR)
    write_json(adapter / "generation-session.json", {"schema_version": 1, "lifecycle": "per_side"})
    screen = root / "slow-screen.py"
    marker = root / "screen-pid"
    original = Path(__file__).parents[1] / "fixtures/video_screen.py"
    screen.write_text("import os,time\nfrom pathlib import Path\nPath(" + repr(str(marker))
                      + ").write_text(str(os.getpid()))\ntime.sleep(30)\n" + original.read_text())
    monkeypatch.setattr(video_rules, "__file__", str(screen))
    profile = vbench.read(root / "profile.json")
    profile["validation_budget"] = {"measurement_seconds": 3, "preflight_seconds": 20,
        "generation_seconds": 5, "screening_seconds": 5, "vbench_seconds": 5,
        "context_seconds": 5, "cleanup_seconds": 6}
    write_json(root / "profile.json", profile)
    protocol = root / "nested-protocol"
    prepare(Namespace(output=protocol, adapter=adapter, vbench_root=root / "upstream",
        profile=root / "profile.json", metadata=None, prompt_count=2, seed_count=1, first_seed=42,
        selection_seed=19, max_loss_pct=1, scorer_python=sys.executable, scorer_runtime_root=[],
        project_runtime_contract=True, quality_mode="gates", generation_mode="per_side",
        min_psnr_db=45, min_ssim=.995, min_sharpness_ratio=.2, max_style_distance=.25,
        output_dtype="uint8"))
    output = root / "nested-round"
    hard = time.monotonic() + 8
    absolute = time.time() + 8
    record = execute_trial((sys.executable, str(protocol / "quality.py"),
        "--candidate", str(baseline), "--baseline", str(baseline), "--cache", str(cache),
        "--result", "{result}", "--phase", "search", "--attempt", "nested-timeout",
        "--side", "baseline", "--deadline-utc", str(absolute)), root, output,
        hard, None, include_cleanup=True)
    assert marker.is_file(), "The nested screen process never started"
    assert record["status"] == "completed" and record["cleanup_verified"]
    assert vbench.read(output / "result.json")["verdict"] == "INCONCLUSIVE"
    state = quality_jobs.status(vbench.read(protocol / "quality.json"))
    assert state["can_recover"]
    assert len(state["launch_observations"]) >= 3  # probe, generator, screen.
    assert all(row["observation"] == "recorded_empty" for row in state["launch_observations"])
    with pytest.raises(ProcessLookupError):
        os.killpg(int(marker.read_text()), 0)
    assert time.monotonic() < hard
