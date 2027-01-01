"""Run the current-Agent protocol using real child processes and synthetic work."""

import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
from inferrsi.harness import evaluator, executor, manager
from inferrsi.harness.manager import _runtime, session_runtime_identity
from inferrsi.harness.manager import _state as optimization
from inferrsi.harness.manager._state import _locked
from tests.fixtures.diagnosis import diagnosis_args, diagnosis_steps
from tests.fixtures.session_process import kill_controller, target_python


@pytest.fixture
def task(tmp_path, monkeypatch):
    library = tmp_path / "library"
    task = library / "test-work"
    task.mkdir(parents=True)
    (library / "index.json").write_text(
        json.dumps({"schema_version": 1, "packages": [task.name]}), encoding="utf-8")
    (task / "TASK.md").write_text("Synthetic protocol control\n", encoding="utf-8")
    (task / "baseline.py").write_text("FACTOR = 1\n", encoding="utf-8")
    (task / "optimization.py").write_text(
        "import json\n"
        "def validate_arguments(args):\n    assert not args\n    return {}\n"
        "def arguments(candidate, output, settings):\n"
        "    return [str(candidate), str(output)]\n"
        "def assess(directory, settings, execution):\n"
        "    return json.loads((directory / 'measurement/result.json').read_text())\n",
        encoding="utf-8",
    )
    (task / "benchmark.py").write_text(
        "import json, runpy, sys\nfrom pathlib import Path\n"
        "value = runpy.run_path(sys.argv[1])['FACTOR']\n"
        "output = Path(sys.argv[2])\noutput.mkdir()\n"
        "with Path('calls.log').open('a') as stream:\n    stream.write(str(value) + '\\n')\n"
        "status = 'completed' if value > 0 else 'candidate_failure'\n"
        "result = {'status': status, 'verdict': 'PASS' if value > 0 else 'FAIL',\n"
        "          'score': value if value > 0 else None}\n"
        "(output / 'result.json').write_text(json.dumps(result))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(registry, "_library_root", lambda: library)
    return task


@pytest.fixture
def session(tmp_path, task, capsys):
    root = tmp_path / "session"
    assert main([
        "benchmarks", "session", "start", task.name, "--session", str(root),
        "--rounds", "3", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
        "--condition", "synthetic-current-agent", "--evaluation-args", "",
    ]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["next_action"] == "record_bottleneck_diagnosis"
    assert "session final" in view["instructions"]
    diagnose(root, capsys)
    return root


def diagnose(root, capsys):
    assert main(diagnosis_args(root, "benchmarks", "session")) == 0
    capsys.readouterr()


_RESEARCH_HOST_FLAGS = (
    "INFERRSI_AGENT_GUIDANCE", "INFERRSI_AGENT_TRACE", "INFERRSI_AGENT_TASK_DELEGATION",
    "INFERRSI_AGENT_ISOLATED",
)


@pytest.mark.parametrize("missing", [*_RESEARCH_HOST_FLAGS, None])
def test_manager_checks_research_host_before_creation(task, tmp_path, monkeypatch, missing):
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    for key in _RESEARCH_HOST_FLAGS:
        monkeypatch.setenv(key, "1")
    monkeypatch.delenv("INFERRSI_AGENT_DRAFT_ISOLATED", raising=False)
    root = tmp_path / "research"
    request = manager.StartBenchmarkSession(
        session=root, task=task.name, evaluation_args="", condition="synthetic-research",
        rounds=3, max_minutes=5, evaluation_timeout_seconds=15, research_subagents=True,
    )
    start = partial(manager.run_session, request, task_source=task,
                    ranking_policy_for=managed_ranking_policy,
                    assess_packaged=executor.assess_packaged_task)
    if missing:
        monkeypatch.delenv(missing)
        with pytest.raises(ValueError, match="--research-subagents"):
            start()
        assert not root.exists()
    else:
        start()
        plan, _, _ = manager.read_session_records(root)
        assert plan["research_subagents"] is True
        assert "candidate_subagents" not in plan


def test_research_subagents_require_host_at_start_and_status(task, tmp_path, capsys, monkeypatch):
    root = tmp_path / "research"
    start = ["session", "start", "benchmark", task.name, "--session", str(root),
             "--rounds", "3", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
             "--condition", "synthetic-research", "--evaluation-args", "", "--research-subagents"]
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TASK_DELEGATION", "1")
    monkeypatch.delenv("INFERRSI_AGENT_ISOLATED", raising=False)
    with pytest.raises(SystemExit) as error:
        main(start)
    assert error.value.code == 2
    assert "explicit host permission" in capsys.readouterr().err
    assert not (root / "plan.json").exists()
    monkeypatch.setenv("INFERRSI_AGENT_ISOLATED", "1")
    assert main(start) == 0
    assert json.loads((root / "plan.json").read_bytes())["research_subagents"] is True
    assert "before_wait" not in json.loads(capsys.readouterr().out)["agent_guidance"]
    assert main(diagnosis_args(root, "session")) == 0
    capsys.readouterr()
    assert main(["session", "status", "--session", str(root)]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["agent_guidance"]["before_wait"]["delegation"]["scope"] == "read_only_research"
    assert "delegation" not in view["receipt"]
    events = [json.loads(line) for line in (root / "agent_trace.jsonl").read_bytes().splitlines()]
    assert events[-1]["constraints"]["research_scope"] == "analysis_and_knowledge"
    before = (root / "state.json").read_bytes()
    monkeypatch.delenv("INFERRSI_AGENT_TASK_DELEGATION")
    assert main(["session", "status", "--session", str(root)]) == 0
    revoked = json.loads(capsys.readouterr().out)["agent_guidance"]["before_wait"]
    assert not revoked["delegation_allowed"] and "delegation" not in revoked
    assert (root / "state.json").read_bytes() == before


def test_opted_in_cli_and_dashboard_share_report(session, capsys, monkeypatch):
    from inferrsi.apps.views.agent_trace import agent_trace_report
    from inferrsi.apps.views.dashboard import dashboard_snapshot, render_dashboard

    before = (session / "state.json").read_bytes()
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    assert main(["session", "status", "--session", str(session)]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["receipt"]["state"] == "active"
    assert "agent_guidance" not in view["receipt"]
    assert "before_wait" in view["agent_guidance"]
    assert view["agent_guidance"]["before_wait"]["evaluation_window"]["sample_count"] == 0
    assert view["agent_guidance"]["skill_reference"] == "references/agent-trace.md"
    assert (session / "state.json").read_bytes() == before
    decision = ["--session", str(session), "--work-id", "audit"]
    assert main(["trace", "decision", *decision, "--task", "analysis", "--action", "local",
                 "--reason", "layout_check"]) == 0
    capsys.readouterr()
    receipt = submit(session, 2, capsys)
    assert receipt["receipt"]["completed_rounds"] == 1
    forecast = receipt["agent_guidance"]["before_wait"]["evaluation_window"]
    assert forecast["sample_count"] == 1 and forecast["remaining_seconds"] is None
    observed = receipt["receipt"]["latest_observation"]
    assert forecast["typical_seconds"] == observed["elapsed_seconds"]
    assert b"agent_guidance" not in (session / "state.json").read_bytes()
    report = agent_trace_report(session)
    assert report["guidance"] and report["decisions"][0]["reason"] == "layout_check"
    snapshot = dashboard_snapshot(session)
    assert "agent_trace" not in snapshot["data"]
    case = snapshot["case_review"]["cases"][0]
    assert case["extensions"]["agent_trace"] == report
    saved = json.loads((session / "trace/trace.json").read_bytes())["cases"][0]
    assert saved["extensions"]["agent_trace"] == report
    assert report["calls"][-1]["end"] and not report["issues"].get("unpaired_cli")
    assert "layout_check" in (session / "trace/dashboard.html").read_text(encoding="utf8")
    assert "layout_check" not in (session / "trace/feedback.json").read_text(encoding="utf8")
    html = render_dashboard(snapshot)
    assert 'data-page="activity"' in html and 'id="agent-observations"' not in html
    assert "layout_check" in html
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE")
    assert "layout_check" not in render_dashboard(snapshot)
    assert main(["session", "status", "--session", str(session)]) == 0
    legacy = json.loads(capsys.readouterr().out)
    assert "agent_guidance" not in legacy and legacy["completed_rounds"] == 1
    original = dashboard_snapshot(session)
    assert "agent_trace" not in original["data"]
    assert "agent_trace" not in original["case_review"]["cases"][0]["extensions"]
    assert "layout_check" not in render_dashboard(original)
    before_trace = (session / "agent_trace.jsonl").read_bytes()
    assert submit(session, 3, capsys)["completed_rounds"] == 2
    assert (session / "agent_trace.jsonl").read_bytes() == before_trace


def test_optional_activity_failure_preserves_case_and_feedback(session, capsys, monkeypatch):
    from inferrsi.apps.views import agent_trace, trace_review
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")

    def unavailable(root):
        raise OSError("optional journal unavailable")

    monkeypatch.setattr(agent_trace, "agent_trace_report", unavailable)
    submit(session, 2, capsys)
    case = dashboard_snapshot(session)["case_review"]["cases"][0]
    assert case["coverage"]["attempts"] == 1 and "agent_trace" not in case["extensions"]
    assert case["feedback"]["attempts"] == 1
    monkeypatch.setattr(trace_review, "MAX_BYTES", 100_000)
    monkeypatch.setattr(agent_trace, "agent_trace_report", lambda root: {"label": "a" * 110_000})
    submit(session, 3, capsys)
    saved = json.loads((session / "trace/trace.json").read_bytes())["cases"][0]
    assert saved["coverage"]["attempts"] == 2 and "agent_trace" not in saved["extensions"]


def test_reassess_inside_original_benchmark_call(session, capsys, monkeypatch):
    from inferrsi.harness.records import agent_trace

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    first = submit(session, 2, capsys)
    expected = first["receipt"]["latest_observation"]["elapsed_seconds"]
    execute = executor.execute_ordinary
    checkpoints = []

    def while_pending(root, directory, plan, deadline):
        for work in ("review", "draft"):
            args = ["--session", str(root), "--work-id", work, "--span-id", work]
            assert main(["trace", "span-start", *args, "--actor", "main"]) == 0
            capsys.readouterr()
            assert main(["trace", "span-end", *args, "--status", "ok"]) == 0
            checkpoints.append(json.loads(capsys.readouterr().out))
        return execute(root, directory, plan, deadline)

    monkeypatch.setattr(executor, "execute_ordinary", while_pending)
    second = submit(session, 3, capsys)
    assert second["receipt"]["completed_rounds"] == len(checkpoints) == 2
    for result in checkpoints:
        assert result["receipt"].keys() == {"event_id", "time"}
        hint = result["agent_guidance"]
        assert hint["attempt_id"] == second["agent_guidance"]["attempt_id"]
        assert hint["before_wait"]["evaluation_window"]["typical_seconds"] == expected
        assert hint["before_wait"]["delegation_allowed"] is False
        assert "suggestions" not in hint["before_wait"]
    events, invalid = agent_trace.read_events(session)
    assert not invalid and sum(e.get("action") == "span_end" for e in events) == 2
    assert (session / "calls.log").read_text().splitlines() == ["2", "3"]


def test_trace_links_real_benchmark_process_without_claiming_unobserved_work(
    session, capsys, monkeypatch,
):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    assert main([
        "trace", "decision", "--session", str(session), "--work-id", "draft",
        "--task", "candidate", "--action", "local", "--reason", "single_change",
    ]) == 0
    capsys.readouterr()
    submit(session, 2, capsys)
    before = (session / "state.json").read_bytes()
    assert main(["trace", "report", "--session", str(session)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["call_counts"] == {"benchmarks session round": 1}
    assert report["decision_counts"] == {"local": 1}
    assert report["issues"] == {}
    window, = report["experiments"]
    assert window["source"].endswith("execution/launch-task.json")
    assert report["overlap"]["experiment_seconds"] > 0
    assert report["overlap"]["work_overlap_seconds"] is None
    assert (session / "state.json").read_bytes() == before


def test_campaign_trace_contains_one_complete_object_per_round(session, capsys):
    steps = diagnosis_steps()
    source = session.parent / "steps.json"
    args = [*diagnosis_args(session, "session"), "--step-results", str(source)]
    state = session / "state.json"
    assert "trace_paths" not in json.loads(state.read_bytes())["diagnoses"][0]
    source.write_text(json.dumps(steps), encoding="utf-8")
    assert main(args) == 0
    first = json.loads(capsys.readouterr().out)["diagnosis"]
    assert first == json.loads(state.read_bytes())["diagnoses"][-1]
    assert first["step_results"] == steps and first["trace_paths"] == {}
    assert not list(session.rglob("*.trace.json"))

    submit(session, 2, capsys)
    path = session / "diagnosis.trace.json"
    original, = json.loads(path.read_bytes())["traceEvents"]
    submit(session, 3, capsys)
    steps[-1].update(status="recorded", result="TPOT unchanged in the control.")
    source.write_text(json.dumps(steps), encoding="utf-8")
    assert main(args) == 0
    second = json.loads(capsys.readouterr().out)["diagnosis"]
    submit(session, 4, capsys)

    assert list(session.rglob("*.trace.json")) == [path]
    bundle = json.loads(path.read_bytes())
    assert bundle["schema_version"] == 4
    groups = bundle["traceEvents"]
    assert [group["round"] for group in groups] == [1, 2, 3]
    assert groups[0] == original
    _, d1, d2 = json.loads(state.read_bytes())["diagnoses"]
    assert d1["trace_paths"] == {"1": path.name, "2": path.name}
    assert d2["trace_paths"] == {"3": path.name}
    for number, (trace, diagnosis) in enumerate(zip(groups, (first, first, second)), start=1):
        assert trace["schema_version"] == 3 and trace["round"] == number
        summary, = trace["diagnoses"]
        assert summary == {"diagnosis_id": diagnosis["id"], "bottleneck": diagnosis["bottleneck"],
                           "reference_epoch": diagnosis["reference_epoch"], "pid": 1}
        events = trace["traceEvents"]
        expected = diagnosis["step_results"]
        assert [e["name"] for e in events] == [f"R{number} / {s['step']}" for s in expected]
        assert [e["args"] for e in events] == [
            {"step": i, "step_name": s["step"], "status": s["status"], "result": s["result"],
             "diagnosis_id": diagnosis["id"], "round": number} for i, s in enumerate(expected, 1)
        ]
        assert all(e["ph"] == "i" and "dur" not in e for e in events)
        assert {e["ts"] for e in events} == {round(diagnosis["recorded_at"] * 1_000_000)}


def test_round_retries_busy_trace_after_state_commit(session, capsys, monkeypatch):
    steps = session.parent / "steps.json"
    steps.write_text(json.dumps(diagnosis_steps()), encoding="utf-8")
    assert main([*diagnosis_args(session, "session"), "--step-results", str(steps)]) == 0
    diagnosis_id = json.loads(capsys.readouterr().out)["diagnosis"]["id"]
    submit(session, 2, capsys)
    target = session / "diagnosis.trace.json"
    original = target.read_bytes()
    state_path = session / "state.json"
    previous_ids = [d["id"] for d in json.loads(state_path.read_bytes())["diagnoses"]]
    replacements = []
    replace = Path.replace

    def busy_once(source, destination):
        if destination == target:
            replacements.append(source)
            if len(replacements) == 1:
                committed = json.loads(state_path.read_bytes())
                assert committed["pending"]["diagnosis_id"] == diagnosis_id
                assert committed["pending"]["candidate_id"] == "candidate-002"
                assert target.read_bytes() == original
                raise PermissionError("trace is in use")
        return replace(source, destination)

    monkeypatch.setattr(Path, "replace", busy_once)
    submit(session, 3, capsys)
    assert len(replacements) == 2
    state = json.loads(state_path.read_bytes())
    assert [d["id"] for d in state["diagnoses"]] == previous_ids
    assert [d["id"] for d in state["diagnoses"] if "step_results" in d] == [diagnosis_id]
    groups = json.loads(target.read_bytes())["traceEvents"]
    assert [g["round"] for g in groups] == [1, 2]
    assert all([d["diagnosis_id"] for d in g["diagnoses"]] == [diagnosis_id] for g in groups)
    assert all(len(g["traceEvents"]) == 7 for g in groups)
    assert not (session / ".diagnosis.trace.pending").exists()


def submit(root, factor, capsys, usage=None):
    args = round_arguments(root, factor)
    if usage is not None:
        export = root / "usage-export.json"
        export.write_text(json.dumps(usage), encoding="utf-8")
        args += ["--usage-export", str(export)]
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def round_arguments(root, factor):
    candidate = root / "work/candidate.py"
    candidate.write_text(f"FACTOR = {factor}\n", encoding="utf-8")
    return ["benchmarks", "session", "round", "--session", str(root),
            "--candidate", str(candidate), "--hypothesis", f"Test factor {factor}"]


def test_manager_round_and_cli_status_share_the_committed_observation(session, capsys, monkeypatch):
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    command = round_arguments(session, 2)
    candidate = session / "work/candidate.py"

    def retained(*, lock_held=False):
        return {path.relative_to(session): path.read_bytes() for path in session.rglob("*")
                if path.is_file() and not (lock_held and path.name == ".session.lock")}

    def assess_while_cli_competes(root, directory, plan, execution):
        before = retained(lock_held=True)
        package_root = str(Path(manager.__file__).resolve().parents[3])
        child_path = os.pathsep.join(filter(None, [package_root, os.environ.get("PYTHONPATH")]))
        competing = subprocess.run(
            [sys.executable, "-m", "inferrsi", *command], cwd=session.parent,
            env={**os.environ, "PYTHONPATH": child_path},
            capture_output=True, text=True, timeout=30,
        )
        assert competing.returncode == 2, competing.stderr
        assert f"[Errno {errno.EAGAIN}]" in competing.stderr, competing.stderr
        assert retained(lock_held=True) == before
        return executor.assess_packaged_task(root, directory, plan, execution)

    ports = {"assess_packaged": assess_while_cli_competes,
             "ranking_policy_for": managed_ranking_policy}
    result = manager.run_session(
        manager.EvaluateSessionRound(
            session=session, candidate=candidate, hypothesis="Test factor 2",
        ),
        **ports,
    )
    observation = result["latest_observation"]
    assert observation["assessment"]["score"] == 2
    assert (session / "calls.log").read_text().splitlines() == ["2"]

    before = retained()
    instant = time.time()
    monkeypatch.setattr(optimization, "time", SimpleNamespace(time=lambda: instant))
    direct = manager.run_session(manager.SessionStatus(session=session), **ports)
    assert main(["benchmarks", "session", "status", "--session", str(session)]) == 0
    assert json.loads(capsys.readouterr().out) == direct
    plan, state, _ = manager.read_session_records(session)
    assert plan["round_limit"] == 3 and len(state["rounds"]) == 1
    assert direct["latest_observation"] == observation
    assert retained() == before


@pytest.mark.parametrize(("field", "value"), [
    ("rounds", True), ("rounds", False), ("rounds", 1.5), ("rounds", "2"),
    ("max_minutes", float("nan")), ("max_minutes", 1e308),
    ("evaluation_timeout_seconds", 10**400), ("final_reserve_seconds", -1),
])
def test_manager_rejects_invalid_budget_before_creating_session(task, tmp_path, field, value):
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    root = tmp_path / "new-session"
    budget = {"rounds": 3, "max_minutes": 5, "evaluation_timeout_seconds": 15, field: value}
    request = manager.StartBenchmarkSession(session=root, task=task.name, evaluation_args="",
                                            condition="test", **budget)
    with pytest.raises(ValueError, match="budget"):
        manager.run_session(request, task_source=task, ranking_policy_for=managed_ranking_policy,
                            assess_packaged=executor.assess_packaged_task)
    assert not root.exists()


def test_started_task_uses_frozen_protocol_without_registry(session, capsys, monkeypatch):
    plan = json.loads((session / "plan.json").read_text(encoding="utf-8"))
    assert main(["benchmarks", "session", "status", "--session", str(session)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["comparison"] == plan["comparison"] == {"protocol": "task_protocol"}
    assert status["service_lifetime"] == plan["service_lifetime"] == {"scope": "task_protocol"}

    def unavailable(*args):
        raise AssertionError("The running campaign must not rediscover its task")

    monkeypatch.setattr(registry, "task_resources", unavailable)
    monkeypatch.setattr(registry, "_library_root", unavailable)
    for factor in (2, 3, 4):
        submit(session, factor, capsys)
    assert main(["benchmarks", "session", "recover", "--session", str(session)]) == 0
    capsys.readouterr()
    assert main(["benchmarks", "session", "final", "--session", str(session)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    assert (session / "calls.log").read_text().splitlines() == ["2", "3", "4", "4"]


@pytest.mark.parametrize("static_check", [False, True])
def test_packaged_round_uses_target_dependencies(task, tmp_path, capsys, monkeypatch, static_check):
    python = target_python(tmp_path, monkeypatch)
    benchmark = task / "benchmark.py"
    benchmark.write_text(
        "from session_target_dependency import VALUE\nassert VALUE == 2\n"
        "from session_inherited_dependency import VALUE\nassert VALUE == 3\n"
        + benchmark.read_text(encoding="utf-8"), encoding="utf-8",
    )
    root = tmp_path / "session"
    args = [*start_args(task, root), "--python", str(python)]
    if static_check:
        args.append("--candidate-static-check")
    assert main(args) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    observation = submit(root, 2, capsys)["latest_observation"]
    assert observation["assessment"]["score"] == 2
    if static_check:
        assert observation["static_check"]["status"] == "clear"


@pytest.mark.parametrize("recorded,current,probe,result", [
    (("boot", "pid:[123]"), ("boot", "pid:[123]"), ProcessLookupError, "observed_empty"),
    (("other", "pid:[123]"), ("boot", "pid:[123]"), None, "unobservable"),
    ((None, "pid:[123]"), ("boot", "pid:[123]"), None, "unobservable"),
    (("boot", "pid:[123]"), (None, "pid:[123]"), None, "unobservable"),
    (("boot", "pid:[456]"), ("boot", "pid:[123]"), None, "unobservable"),
    (("boot", None), ("boot", "pid:[123]"), None, "unobservable"),
    (("boot", "pid:[123]"), ("boot", None), None, "unobservable"),
    (("boot", "pid:[123]"), ("boot", "pid:[123]"), PermissionError, "unobservable"),
    (("boot", "pid:[123]"), ("boot", "pid:[123]"), None, "live"),
])
def test_group_observation_requires_the_recorded_boot_and_namespace(
    monkeypatch, recorded, current, probe, result,
):
    from inferrsi.harness.executor import launch_records

    calls = []

    def killpg(group, signal):
        calls.append((group, signal))
        if probe:
            raise probe()

    monkeypatch.setattr(launch_records, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(launch_records, "os", SimpleNamespace(killpg=killpg))
    monkeypatch.setattr(launch_records, "linux_process_domain", lambda: current)
    assert launch_records.observe({
        "state": "launched", "spawned": True, "pid": 42, "process_group_id": 42,
        "platform": "linux", "boot_id": recorded[0], "pid_namespace": recorded[1],
    }) == result
    assert calls == ([(42, 0)] if all(recorded) and recorded == current else [])
    assert launch_records.observe({"state": "ended", "pid": None}) == "launch_unconfirmed"
    assert launch_records.observe({"state": "ended", "spawned": False}) == "not_spawned"


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux process-group observation")
def test_killed_controller_does_not_restart_live_assessor(task, tmp_path, capsys):
    marker, release = tmp_path / "assessor-started", tmp_path / "release-assessor"
    protocol = task / "optimization.py"
    header = "def assess(directory, settings, execution):\n"
    protocol.write_text(protocol.read_text(encoding="utf-8").replace(
        header, header + (
            "    import time\n    from pathlib import Path\n"
            f"    with Path({str(marker)!r}).open('a') as stream:\n"
            "        stream.write('assess\\n')\n"
            "    deadline = time.monotonic() + 30\n"
            f"    while not Path({str(release)!r}).exists() and time.monotonic() < deadline:\n"
            "        time.sleep(0.02)\n"
        )
    ), encoding="utf-8")
    root = tmp_path / "session"
    assert main(start_args(task, root)) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    args = round_arguments(root, 2)
    driver = "import sys; from inferrsi.apps.cli import main; sys.exit(main(sys.argv[1:]))"
    try:
        kill_controller(driver, args, marker)
        attempt, = (root / "rounds/round-01").iterdir()
        launch = attempt / "protocol-assess-0001.json"
        original = launch.read_bytes()
        assert json.loads(original)["state"] in ("intent", "launched")
        assert (attempt / "execution/execution.json").is_file()
        recover = ["benchmarks", "session", "recover", "--session", str(root)]
        for _ in range(2):
            assert main(recover) == 2
            view = json.loads(capsys.readouterr().out)
            assert view["cleanup_unconfirmed"]["stages"] == ["protocol-assess-0001"]
        assert list(attempt.glob("protocol-assess-*.json")) == [launch]
        assert launch.read_bytes() == original
        assert marker.read_text(encoding="utf-8").splitlines() == ["assess"]
        assert not (root / "recoveries").exists()
    finally:
        release.touch()


def test_generic_job_precedes_child_start_and_collects_child_final(tmp_path, task, capsys):
    """Software control: synthetic host receipts, real task subprocesses, no Agent launch."""
    root, job = tmp_path / "child-campaign", tmp_path / "agent-job"
    prompt = tmp_path / "task.md"
    prompt.write_text(
        f"Read the RSI entry, optimize {task.name} in {root}, and run final. "
        "Return summary.json and the selected code. Do not delegate again.", encoding="utf-8")
    assert main(["agents", "prepare", "--job", str(job), "--workspace", str(tmp_path),
                 "--prompt-file", str(prompt), "--title", "Synthetic child workflow",
                 "--max-minutes", "10"]) == 0
    capsys.readouterr()
    assert main(["agents", "dispatch", "--job", str(job)]) == 0
    dispatch = json.loads(capsys.readouterr().out)
    assert dispatch["may_create"] is True
    assert dispatch["handoff"]["prompt"] == prompt.read_text(encoding="utf-8")
    assert not root.exists()  # No campaign state/deadline exists during host creation.
    receipt = tmp_path / "synthetic-host.json"
    receipt.write_text('{"synthetic": true}', encoding="utf-8")
    assert main(["agents", "bind", "--job", str(job), "--host", "synthetic",
                 "--session-id", "child", "--receipt", str(receipt)]) == 0
    capsys.readouterr()
    # The execution conversation owns start, search and independent final.
    assert main([
        "benchmarks", "session", "start", task.name, "--session", str(root),
        "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
        "--condition", "synthetic-child", "--evaluation-args", "",
    ]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    submit(root, 2, capsys)
    assert main(["benchmarks", "session", "final", "--session", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    assert (root / "calls.log").read_text().splitlines() == ["2", "2"]
    summary = json.loads((root / "summary.json").read_text())
    selected = root / summary["selected_candidate"]["path"]
    receipt.write_text(json.dumps({
        "host": "synthetic", "host_id": None, "session_id": "child",
        "state": "completed", "native_receipt": {"synthetic": True},
    }), encoding="utf-8")
    assert main(["agents", "record", "--job", str(job), "--observation", str(receipt),
                 "--artifact", str(root / "summary.json"), "--artifact", str(selected)]) == 0
    returned = json.loads(capsys.readouterr().out)
    assert returned["state"] == "completed"
    assert returned["task_acceptance"] == "not_assessed"
    assert len(returned["artifacts"]) == 2
    assert not (job / "plan.json").exists()  # Host job and optimization stay separate.


@pytest.mark.parametrize("factors", [(2, -1, 1.5), (2, 1.5, -1)])
def test_real_loop_rejects_bad_round_keeps_best_and_retests_independently(session, capsys, factors):
    observations = []
    for factor, (input_tokens, output_tokens) in zip(factors, ((100, 20), (200, 10), (20, 10))):
        observations.append(submit(session, factor, capsys, {
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "cached_input_tokens": 10,
        }))
    rejected = factors.index(-1)
    assert observations[rejected]["latest_observation"]["assessment"]["status"] == (
        "candidate_failure")
    assert observations[-1]["best"]["score"] == 2
    assert observations[-1]["next_action"].startswith("independently_retest")
    failed_record = (session / observations[rejected]["latest_observation"]["path"]
                     / "observation.json")
    failed_bytes = failed_record.read_bytes()
    assert main(["benchmarks", "session", "final", "--session", str(session)]) == 0
    final = json.loads(capsys.readouterr().out)
    assert final["state"] == "completed"
    from inferrsi.apps.delivery import read_bundle

    assert final["delivery"]["status"] == "published"
    delivery = read_bundle(session / "delivery" / final["delivery"]["export_id"])
    assert delivery["acceptance"]["verdict"] == "PASS"
    assert delivery["outcome"]["kind"] == "improved"
    assert (session / "calls.log").read_text().splitlines() == [*map(str, factors), "2"]
    assert failed_record.read_bytes() == failed_bytes
    state = json.loads((session / "state.json").read_text())
    assert state["final"]["candidate_sha256"] == observations[0]["best"]["sha256"]
    report = json.loads((session / "summary.json").read_text())
    assert report["optimization_speedup"] == 2
    assert report["completed_rounds"] == 3
    assert report["usage"]["total_tokens"] == 360
    assert [row["cumulative_usage"]["total_tokens"] for row in report["curve"]] == [120, 330, 360]
    assert report["curve"][rejected]["assessment"]["score"] is None
    assert all(row["best_score"] == 2 for row in report["curve"])
    assert report["wall_elapsed_seconds"] > 0


@pytest.mark.parametrize("status,code", [
    ("timeout", 0), ("cancelled", 0), ("error", None), ("failed", -9),
])
def test_interrupted_execution_cannot_resume_using_a_written_candidate_rejection(
    session, capsys, monkeypatch, status, code,
):
    best = submit(session, 2, capsys)["best"]
    original = executor.execute_ordinary

    def interrupted(*args):
        record = original(*args)
        record.update(status=status, returncode=code)
        (args[1] / "execution/execution.json").write_text(json.dumps(record), encoding="utf-8")
        return record

    monkeypatch.setattr(executor, "execute_ordinary", interrupted)
    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = -1\n", encoding="utf-8")
    assert main(["benchmarks", "session", "round", "--session", str(session),
                 "--candidate", str(candidate), "--hypothesis", "Interrupted rejection"]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["best"] == best
    assert view["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert not view["can_finalize"]
    assert main(["benchmarks", "session", "recover", "--session", str(session)]) == 2
    assert json.loads(capsys.readouterr().out)["state"] == "blocked"
    with pytest.raises(SystemExit):
        main(["benchmarks", "session", "final", "--session", str(session)])
    assert (session / "calls.log").read_text().splitlines() == ["2", "-1"]


def test_final_cannot_skip_optimization_rounds(session):
    with pytest.raises(SystemExit) as error:
        main(["benchmarks", "session", "final", "--session", str(session)])
    assert error.value.code == 2
    assert not (session / "final").exists()


def test_final_report_error_preserves_execution_outcome_and_can_be_exported_later(
    session, capsys, monkeypatch,
):
    from inferrsi.apps import delivery

    for factor in (2, 3, 4):
        submit(session, factor, capsys)
    original = delivery.export_bundle

    def fail(*args, **kwargs):
        raise OSError("Synthetic publication failure")

    monkeypatch.setattr(delivery, "export_bundle", fail)
    assert main(["benchmarks", "session", "final", "--session", str(session)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "completed" and result["delivery"]["status"] == "error"
    assert main(["benchmarks", "session", "status", "--session", str(session)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    calls = (session / "calls.log").read_bytes()
    monkeypatch.setattr(delivery, "export_bundle", original)
    assert main(["export", "--input", str(session),
                 "--output", str(session / "delivery" / "retry")]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "published"
    assert (session / "calls.log").read_bytes() == calls


def test_missing_usage_remains_unknown_and_baseline_noise_is_not_a_gain(session, capsys):
    for _ in range(3):
        submit(session, 1, capsys)
    assert main(["benchmarks", "session", "final", "--session", str(session)]) == 0
    report = json.loads((session / "summary.json").read_text())
    assert report["usage"]["total_tokens"] is None
    assert report["selected_candidate"]["kind"] == "baseline"
    assert report["optimization_speedup"] == 1


def test_dashboard_binds_ordinary_round_usage_to_its_export(session, capsys):
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    recorded = submit(session, 2, capsys, {
        "input_tokens": 24, "cached_input_tokens": 12, "output_tokens": 3,
    })["latest_observation"]
    submit(session, 3, capsys)
    submit(session, 4, capsys, {"input_tokens": 0, "output_tokens": 0})
    state = (session / "state.json").read_bytes()
    first, missing, zero = dashboard_snapshot(session)["data"]["round_token_usage"]
    assert first == {
        "round": 1, "attempt_id": Path(recorded["path"]).name,
        "source": recorded["path"] + "/agent-usage.json",
        "tokens": {"input_tokens": 24, "cached_input_tokens": 12, "uncached_input_tokens": 12,
                   "output_tokens": 3, "total_tokens": 27},
    }
    assert missing["round"] == 2 and missing["tokens"] is None and missing["source"] is None
    assert zero["round"] == 3 and zero["tokens"] == {
        "input_tokens": 0, "cached_input_tokens": None, "uncached_input_tokens": None,
        "output_tokens": 0, "total_tokens": 0,
    }
    assert (session / "state.json").read_bytes() == state


@pytest.mark.parametrize("damage", ["changed_bytes", "missing_hash"])
def test_dashboard_drops_unverifiable_ordinary_usage(
    session, capsys, monkeypatch, damage,
):
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    attempt = submit(session, 2, capsys, {"input_tokens": 8, "output_tokens": 3})[
        "latest_observation"
    ]
    receipt = session / attempt["path"] / "agent-usage.json"
    read = manager.read_session_records

    def load_then_damage_receipt(root):
        plan, state, summary = read(root)
        if damage == "changed_bytes":
            receipt.write_bytes(receipt.read_bytes() + b"\n")
        else:
            del state["rounds"][0]["observations"]["usage_source"]["sha256"]
        return plan, state, summary

    monkeypatch.setattr(manager, "read_session_records", load_then_damage_receipt)
    usage, = dashboard_snapshot(session)["data"]["round_token_usage"]
    assert usage == {"round": 1, "attempt_id": Path(attempt["path"]).name,
                     "source": None, "tokens": None}


def test_round_budget_is_enforced(session, capsys):
    for factor in (2, 3, 4):
        submit(session, factor, capsys)
    with pytest.raises(SystemExit):
        submit(session, 5, capsys)
    assert len((session / "calls.log").read_text().splitlines()) == 3


def test_frozen_task_drift_is_rejected_before_execution(session):
    (session / "frozen/baseline.py").write_text("FACTOR = 100\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["benchmarks", "session", "round", "--session", str(session),
              "--candidate", str(session / "work/candidate.py"), "--hypothesis", "drift"])
    assert not (session / "calls.log").exists()


def test_os_lock_prevents_concurrent_submissions(session, capsys):
    with _locked(session), pytest.raises(SystemExit):
        submit(session, 2, capsys)
    assert not (session / "calls.log").exists()


def test_recovery_collects_completed_execution_without_running_candidate_twice(
    session, monkeypatch, capsys,
):
    original = executor.execute_ordinary

    def crash_after_execution(*args):
        original(*args)
        raise KeyboardInterrupt("coordinator interrupted after child completion")

    monkeypatch.setattr(executor, "execute_ordinary", crash_after_execution)
    with pytest.raises(KeyboardInterrupt):
        submit(session, 2, capsys)
    with pytest.raises(SystemExit):
        submit(session, 3, capsys)
    assert main(["benchmarks", "session", "recover", "--session", str(session)]) == 0
    recovered = json.loads(capsys.readouterr().out)
    assert recovered["completed_rounds"] == 1 and recovered["best"]["score"] == 2
    assert (session / "calls.log").read_text().splitlines() == ["2"]


@pytest.fixture
def held_child():
    children = []

    def start(log):
        command = [sys.executable, "-c",
                   "from pathlib import Path; import sys, time; "
                   "Path(sys.argv[1]).write_text('started\\n'); "
                   "print('ready', flush=True); time.sleep(60)", str(log)]
        child = subprocess.Popen(command, stdout=subprocess.PIPE)
        children.append(child)
        assert child.stdout.readline().strip() == b"ready"
        return child, command

    yield start
    for child in children:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=10)
        child.stdout.close()


def test_launch_intent_appears_only_after_flush_and_cannot_replace_prior_intent(
    tmp_path, monkeypatch,
):
    from inferrsi.harness.executor.launch_records import LaunchRecord

    path = tmp_path / "launch-step.json"

    def fail_before_publication(_descriptor):
        assert not path.exists()
        raise OSError("launch record flush failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_before_publication)
        with pytest.raises(OSError, match="launch record flush failed"):
            LaunchRecord(path, ["first"])
    assert not list(tmp_path.iterdir())

    LaunchRecord(path, ["first"])
    intent = path.read_bytes()
    with pytest.raises(FileExistsError):
        LaunchRecord(path, ["second"])
    assert path.read_bytes() == intent


def test_missing_executable_is_recorded_as_never_spawned(tmp_path):
    from inferrsi.harness.executor.launch_records import observe
    from inferrsi.harness.executor.trials.external import execute_trial

    execution = tmp_path / "execution"
    launch_path = execution / "launch-01.json"
    result = execute_trial(
        (str(tmp_path / "missing-executable"),), tmp_path, execution,
        time.monotonic() + 30, None, launch_path=launch_path,
    )
    assert result["status"] == "error"
    record = json.loads(launch_path.read_bytes())
    assert record["state"] == "ended"
    assert record["spawned"] is False
    assert record["pid"] is None and record["process_group_id"] is None
    assert observe(record) == "not_spawned"


def test_recovery_counts_an_interrupted_round_once_and_keeps_every_step(
    session, capsys, monkeypatch, held_child,
):
    from inferrsi.apps.delivery import read_bundle
    from inferrsi.apps.views.dashboard import dashboard_snapshot
    from inferrsi.harness.executor import launch_records

    best = submit(session, 2, capsys)["best"]
    calls = session / "step-calls.log"
    child = None

    def stop_during_second_step(root, attempt, plan, deadline):
        nonlocal child
        execution = attempt / "execution"
        execution.mkdir()
        first = launch_records.LaunchRecord(execution / "launch-first.json", ["first"])
        first.ended({"pid": 42, "process_group_id": None, "started_at": None,
                     "ended_at": None, "status": "completed", "domain_empty": True}, True)
        marker = execution / "launch-second.json"
        launch_records.LaunchRecord(marker, ["second"])
        child, _ = held_child(calls)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(executor, "execute_ordinary", stop_during_second_step)
        with pytest.raises(KeyboardInterrupt):
            submit(session, 9, capsys)
    command = ["benchmarks", "session"]
    target = ["--session", str(session)]
    assert main([*command, "recover", *target]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["completed_rounds"] == 2
    assert view["pending"] is None and view["best"] == best
    assert view["recovery_command"] == "recover --confirm-domain-empty"
    gate = view["cleanup_unconfirmed"]
    assert gate["stages"] == ["launch-second"]
    record = view["latest_observation"]
    assert record["execution"] is None and record["assessment"]["score"] is None
    assert record["assessment"]["status"] == record["selection"]["outcome"] == "interrupted"
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    receipt = session / record["recovery"]["path"]
    proof = json.loads(receipt.read_bytes())
    assert [entry["observation"] for entry in proof["launches"]] == [
        "recorded_empty", "launch_unconfirmed",
    ]
    before = (session / "state.json").read_bytes(), receipt.read_bytes()
    for action in ("status", "recover"):
        assert main([*command, action, *target]) == 2
        assert json.loads(capsys.readouterr().out)["completed_rounds"] == 2
        assert ((session / "state.json").read_bytes(), receipt.read_bytes()) == before
    attempt = session / record["path"]
    assert not (attempt / "execution/execution.json").exists()
    assert not list(attempt.rglob("*cleanup*"))
    dashboard = dashboard_snapshot(session)["data"]
    assert dashboard["candidates"][1]["state"] == "interrupted"
    assert dashboard["candidates"][1]["measured_score"] is None
    output = session / "delivery" / "interrupted"
    assert main(["export", "--input", str(session), "--output", str(output)]) == 0
    capsys.readouterr()
    delivery = read_bundle(output)
    assert delivery["rounds"][1]["execution_state"] == "interrupted"
    assert delivery["rounds"][1]["record_verified"]
    assert not delivery["acceptance"]["delivery_accepted"]
    assert child is not None and child.poll() is None
    child.terminate()
    child.wait(timeout=10)
    assert main([*command, "recover", *target, "--confirm-domain-empty"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "active" and view["completed_rounds"] == 2
    confirmation, = (session / "recoveries").glob("confirm-*.json")
    confirmation = json.loads(confirmation.read_bytes())
    assert confirmation["recovery_sha256"] == gate["recovery_sha256"]
    assert confirmation["basis"] == "manual"
    assert [entry["stage"] for entry in confirmation["confirmed_stages"]] == ["launch-second"]
    assert calls.read_text().splitlines() == ["started"]
    assert (session / "calls.log").read_text().splitlines() == ["2"]
    submit(session, 3, capsys)
    assert main([*command, "final", *target]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "completed"
    summary = json.loads((session / "summary.json").read_bytes())
    assert summary["completed_rounds"] == 3
    assert summary["curve"][1]["assessment"]["score"] is None
    assert (session / "calls.log").read_text().splitlines() == ["2", "3", "3"]


def test_recover_never_spawns_a_second_assessor_with_a_receipt(
    session, capsys, monkeypatch, held_child,
):
    from inferrsi.harness.executor import launch_records

    execute = executor.execute_ordinary
    calls = session / "assessor-calls.log"

    def stop_after_execution(*args):
        execute(*args)
        raise KeyboardInterrupt

    def stop_after_assessor_spawn(root, attempt, plan, execution, *, assess_packaged):
        launch_records.LaunchRecord.numbered(attempt, "protocol-assess", ["assess"])
        held_child(calls)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(executor, "execute_ordinary", stop_after_execution)
        with pytest.raises(KeyboardInterrupt):
            submit(session, 2, capsys)
    pending = json.loads((session / "state.json").read_bytes())["pending"]
    attempt = session / pending["path"]
    receipt = attempt / "execution/execution.json"
    before = receipt.read_bytes()
    command = ["benchmarks", "session", "recover", "--session", str(session)]
    monkeypatch.setattr(evaluator, "assess_ordinary", stop_after_assessor_spawn)
    with pytest.raises(KeyboardInterrupt):
        main(command)
    launch = attempt / "protocol-assess-0001.json"
    marker = launch.read_bytes()
    for _ in range(2):
        assert main(command) == 2
        view = json.loads(capsys.readouterr().out)
        assert view["pending"]["path"] == pending["path"]
        assert view["completed_rounds"] == 0
        assert view["cleanup_unconfirmed"]["stages"] == ["protocol-assess-0001"]
        assert launch.read_bytes() == marker
        assert not (attempt / "protocol-assess-0002.json").exists()
        assert not list(attempt.rglob("*cleanup*"))
    assert receipt.read_bytes() == before
    assert calls.read_text().splitlines() == ["started"]
    assert (session / "calls.log").read_text().splitlines() == ["2"]


def test_interrupted_final_requires_an_explicit_retry(session, capsys, monkeypatch):
    from inferrsi.apps.delivery import read_bundle

    for factor in (2, 3, 4):
        submit(session, factor, capsys)

    def stop(*args):
        raise KeyboardInterrupt

    command = ["benchmarks", "session"]
    target = ["--session", str(session)]
    with monkeypatch.context() as patch:
        patch.setattr(executor, "execute_ordinary", stop)
        with pytest.raises(KeyboardInterrupt):
            main([*command, "final", *target])
    assert main([*command, "recover", *target]) == 2
    state = json.loads((session / "state.json").read_bytes())
    assert state["final"] is None and len(state["rounds"]) == 3
    attempt, = state["final_attempts"]
    assert attempt["assessment"]["status"] == "interrupted"
    assert attempt["execution"] is None
    assert (session / attempt["recovery"]["path"]).is_file()
    assert not (session / "delivery").exists()
    capsys.readouterr()
    assert main([*command, "recover", *target, "--confirm-domain-empty"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["can_finalize"] and view["next_action"].endswith("with_final")
    assert (session / "calls.log").read_text().splitlines() == ["2", "3", "4"]
    assert main([*command, "final", *target]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "completed"
    assert view["delivery"]["status"] == "published", view["delivery"]
    delivery = read_bundle(Path(view["delivery"]["output"]))
    interrupted, = delivery["final_attempts"]
    assert interrupted["status"] == "interrupted"
    assert interrupted["recovery_ref"] == f"source:{attempt['recovery']['path']}"
    assert delivery["completion"]["status"] == "completed"
    state = json.loads((session / "state.json").read_bytes())
    assert state["final_attempts"] == [attempt] and state["final"]["path"] != attempt["path"]
    assert (session / "calls.log").read_text().splitlines() == ["2", "3", "4", "4"]


def _session_hashes(root):
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).digest()
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("operation", ["status", "recover"])
@pytest.mark.parametrize("has_receipt", [False, True])
def test_frozen_drift_settles_a_pending_attempt(
    session, monkeypatch, capsys, operation, has_receipt,
):
    execute = executor.execute_ordinary

    def stop(*args):
        if has_receipt:
            execute(*args)
        raise KeyboardInterrupt

    def should_not_assess(*args, **kwargs):
        pytest.fail("Frozen drift cannot start an assessment")

    monkeypatch.setattr(executor, "execute_ordinary", stop)
    monkeypatch.setattr(evaluator, "assess_ordinary", should_not_assess)
    with pytest.raises(KeyboardInterrupt):
        submit(session, 2, capsys)
    (session / "frozen/TASK.md").write_text("Changed task\n", encoding="utf-8")
    if operation == "status":
        assert json.loads((session / "state.json").read_bytes())["pending"] is not None
        before = _session_hashes(session)
        for enabled in ("0", "1"):
            monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", enabled)
            with pytest.raises(SystemExit) as error:
                main(["session", "status", "--session", str(session)])
            assert error.value.code == 2
            assert "Frozen task resources changed" in capsys.readouterr().err
            assert _session_hashes(session) == before
    assert main(["benchmarks", "session", operation, "--session", str(session)]) == 2
    view = json.loads(capsys.readouterr().out)
    assert "agent_guidance" not in view
    assert view["state"] == "blocked" and view["pending"] is None
    assert not view["can_finalize"] and view["summary"] is None
    assert "Frozen task resources changed" in view["integrity_error"]
    state = json.loads((session / "state.json").read_bytes())
    record, = state["rounds"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert record["assessment"]["score"] is None
    assert (session / record["path"] / "execution/execution.json").exists() == has_receipt


@pytest.mark.parametrize("operation", ["status", "recover"])
@pytest.mark.parametrize("recorded_gate", [False, True])
def test_frozen_drift_retains_unconfirmed_launch(
    session, monkeypatch, capsys, operation, recorded_gate,
):
    from inferrsi.harness.executor.launch_records import LaunchRecord

    def stop_during_assessment(root, attempt, plan, execution, *, assess_packaged):
        LaunchRecord.numbered(attempt, "protocol-assess", ["assess"])
        raise KeyboardInterrupt

    def unexpected_restart(*args, **kwargs):
        pytest.fail("Invalid frozen inputs cannot start an execution or assessment")

    with monkeypatch.context() as patch:
        patch.setattr(evaluator, "assess_ordinary", stop_during_assessment)
        with pytest.raises(KeyboardInterrupt):
            submit(session, 2, capsys)
    monkeypatch.setattr(executor, "execute_ordinary", unexpected_restart)
    monkeypatch.setattr(evaluator, "assess_ordinary", unexpected_restart)

    state_path = session / "state.json"
    pending = json.loads(state_path.read_bytes())["pending"]
    command = ["benchmarks", "session"]
    target = ["--session", str(session)]
    if recorded_gate:
        assert main([*command, "recover", *target]) == 2
        before = json.loads(capsys.readouterr().out)
        assert before["pending"] == pending

    (session / "frozen/TASK.md").write_text("Changed task\n", encoding="utf-8")
    assert main([*command, operation, *target]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["pending"] is None
    assert "Frozen task resources changed" in view["integrity_error"]
    assert not view["can_finalize"] and view["summary"] is None
    assert "recovery_command" not in view
    gate = view["cleanup_unconfirmed"]
    assert gate["attempt"] == pending["path"]
    assert gate["stages"] == ["protocol-assess-0001"]
    if recorded_gate:
        assert gate == before["cleanup_unconfirmed"]
    receipt = (session / gate["path"]).read_bytes()
    assert hashlib.sha256(receipt).hexdigest() == gate["recovery_sha256"]
    assert json.loads(receipt)["execution_receipt_present"]

    settled = state_path.read_bytes()
    state = json.loads(settled)
    assert state["cleanup_unconfirmed"] == gate
    record, = state["rounds"]
    assert record["assessment"]["verdict"] == "INCONCLUSIVE"
    assert main([*command, "recover", *target, "--confirm-domain-empty"]) == 2
    assert json.loads(capsys.readouterr().out) == view
    assert state_path.read_bytes() == settled
    assert (session / gate["path"]).read_bytes() == receipt
    assert (session / "calls.log").read_text().splitlines() == ["2"]


@pytest.mark.parametrize("operation,args", [
    ("arguments", "candidate, output, settings"), ("assess", "directory, settings, execution"),
])
@pytest.mark.parametrize("code", ["", "7"])
def test_child_system_exit_settles_as_a_protocol_failure(
    task, tmp_path, capsys, operation, args, code,
):
    path = task / "optimization.py"
    header = f"def {operation}({args}):\n"
    path.write_text(path.read_text(encoding="utf-8").replace(
        header, f"{header}    raise SystemExit({code})\n"), encoding="utf-8")
    root = tmp_path / "session"
    assert main(start_args(task, root)) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    assert main(round_arguments(root, 2)) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["pending"] is None
    assert "cleanup_unconfirmed" not in view
    assessment = view["latest_observation"]["assessment"]
    assert assessment["verdict"] == "INCONCLUSIVE"
    assert assessment["reason"].startswith("SystemExit:")
    assert (root / "calls.log").is_file() == (operation == "assess")
    command = ["benchmarks", "session", "recover", "--session", str(root)]
    assert main(command) == 2
    capsys.readouterr()
    with pytest.raises(SystemExit) as error:
        main([*command, "--confirm-domain-empty"])
    assert error.value.code == 2


@pytest.mark.parametrize("mode,rounds,can_finalize", [
    ("exact", 3, True), ("exact", 1, False), ("up_to", 1, True), ("up_to", 0, False),
])
def test_reserve_status_agrees_with_final_eligibility(task, tmp_path, capsys, monkeypatch,
                                                     mode, rounds, can_finalize):
    from inferrsi.apps.cli import _session_request
    from inferrsi.apps.cli.arguments import parser
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    root = tmp_path / "session"
    args = parser().parse_args(start_args(task, root))
    args.round_mode = mode
    manager.run_session(
        _session_request(args), ranking_policy_for=managed_ranking_policy, task_source=task,
        assess_packaged=executor.assess_packaged_task,
    )
    diagnose(root, capsys)
    for index in range(rounds):
        submit(root, index + 2, capsys)
    deadline = json.loads((root / "state.json").read_bytes())["deadline"]
    monkeypatch.setattr(optimization, "time", SimpleNamespace(time=lambda: deadline - 1))
    status = optimization.status(root)
    assert status["remaining_search_seconds"] == 0
    assert status["can_finalize"] is can_finalize
    assert status["next_action"] == (
        "independently_retest_selected_candidate_with_final" if can_finalize
        else "search_budget_exhausted_incomplete_session"
    )


def test_executor_exception_without_receipt_blocks_without_claiming_cleanup(
    session, monkeypatch, capsys,
):
    def unavailable(*args):
        raise OSError("executor unavailable")

    monkeypatch.setattr(executor, "execute_ordinary", unavailable)
    code = main(["benchmarks", "session", "round", "--session", str(session),
                 "--candidate", str(session / "work/candidate.py"), "--hypothesis", "probe"])
    view = json.loads(capsys.readouterr().out)
    assert code == 2 and view["state"] == "blocked" and view["pending"] is None
    assert view["latest_observation"]["execution"]["cleanup_verified"] is None
    assert view["latest_observation"]["assessment"]["verdict"] == "INCONCLUSIVE"
    assert not (session / "calls.log").exists()


def test_executor_exception_after_receipt_collects_without_relaunch(session, monkeypatch, capsys):
    original = executor.execute_ordinary

    def failed_after_execution(*args):
        original(*args)
        raise OSError("coordinator failed after child completion")

    monkeypatch.setattr(executor, "execute_ordinary", failed_after_execution)
    view = submit(session, 2, capsys)
    assert view["pending"] is None and view["best"]["score"] == 2
    assert (session / "calls.log").read_text().splitlines() == ["2"]


def test_assessor_exception_preserves_type_and_settles_failed_attempt(session, monkeypatch, capsys):
    def broken_assessor(*args, **kwargs):
        raise TypeError("invalid task assessment")

    monkeypatch.setattr(evaluator, "assess_ordinary", broken_assessor)
    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    assert main(["benchmarks", "session", "round", "--session", str(session),
                 "--candidate", str(candidate), "--hypothesis", "Assessor error control"]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["pending"] is None
    assert view["completed_rounds"] == 1 and view["best"]["kind"] == "baseline"
    record = view["latest_observation"]
    assessment = record["assessment"]
    assert assessment["reason"] == "TypeError: invalid task assessment"
    assert assessment["verdict"] == "INCONCLUSIVE" and assessment["score"] is None
    retained = json.loads((session / record["path"] / "observation.json").read_text())
    assert retained["assessment"] == assessment
    assert (session / "calls.log").read_text().splitlines() == ["2"]


def start_args(task, root):
    return ["benchmarks", "session", "start", task.name, "--session", str(root),
            "--rounds", "3", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
            "--condition", "synthetic-current-agent", "--evaluation-args", ""]


def test_child_assessor_exception_keeps_its_reason_through_a_real_round(task, tmp_path, capsys):
    # #412 R3: the frozen protocol's assess runs in the protocol child. Its exception must
    # settle the attempt with the same "<Type>: <message>" as the in-process call did.
    path = task / "optimization.py"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "def assess(directory, settings, execution):\n",
        "def assess(directory, settings, execution):\n"
        "    raise TypeError('invalid task assessment')\n"), encoding="utf-8")
    root = tmp_path / "session"
    assert main(start_args(task, root)) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "Child assessor error"]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["pending"] is None
    assessment = view["latest_observation"]["assessment"]
    assert assessment["reason"] == "TypeError: invalid task assessment"
    assert assessment["verdict"] == "INCONCLUSIVE" and assessment["score"] is None
    retained = json.loads((root / view["latest_observation"]["path"] / "observation.json")
                          .read_text())
    assert retained["assessment"] == assessment
    assert (root / "calls.log").read_text().splitlines() == ["2"]


def test_child_arguments_exception_keeps_the_coordinator_record_through_a_real_round(
    task, tmp_path, capsys,
):
    # #412 R3: a frozen protocol's `arguments` failure leaves the same coordinator record
    # as the in-process call did: the protocol's own type and message, and the attempt
    # settles through the existing coordinator path. The benchmark never starts.
    path = task / "optimization.py"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "def arguments(candidate, output, settings):\n",
        "def arguments(candidate, output, settings):\n"
        "    raise TypeError('bad arguments')\n"), encoding="utf-8")
    root = tmp_path / "session"
    assert main(start_args(task, root)) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    assert main(["benchmarks", "session", "round", "--session", str(root),
                 "--candidate", str(candidate), "--hypothesis", "Child arguments error"]) == 2
    view = json.loads(capsys.readouterr().out)
    directory = root / view["latest_observation"]["path"]
    assert json.loads((directory / "coordinator-error.json").read_text()) == {
        "type": "TypeError", "error": "bad arguments"}
    assessment = view["latest_observation"]["assessment"]
    assert assessment["reason"] == "ValueError: bad arguments"
    assert assessment["verdict"] == "INCONCLUSIVE" and assessment["score"] is None
    assert not (root / "calls.log").exists()


def test_child_argument_error_keeps_its_cli_message_at_start(task, tmp_path, capsys):
    path = task / "optimization.py"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "def validate_arguments(args):\n",
        "def validate_arguments(args):\n    raise ValueError('pairs must be positive')\n"),
        encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        main(start_args(task, tmp_path / "session"))
    assert stop.value.code == 2
    error = capsys.readouterr().err
    assert "error: pairs must be positive" in error and "protocol_exception" not in error
    assert not (tmp_path / "session").exists()


def test_task_runner_does_not_expose_harness_as_top_level_modules(task, tmp_path):
    from inferrsi.apps.workflows.benchmark_operations import run_task

    output = tmp_path / "imports.json"
    (task / "benchmark.py").write_text(
        "import importlib.util, json, sys\nfrom pathlib import Path\n"
        "assert importlib.util.find_spec('project') is None\n"
        "assert importlib.util.find_spec('candidates') is None\n"
        "assert importlib.util.find_spec('optimization').origin == "
        "str(Path(__file__).with_name('optimization.py'))\n"
        "Path(sys.argv[1]).write_text(json.dumps({'isolated': True}))\n", encoding="utf-8")
    assert run_task(task.name, [str(output)]) == 0
    assert json.loads(output.read_text())["isolated"]


def test_scoped_read_records_bytes_independently_of_the_experiment_limit(
    task, request, capsys, legacy_records,
):
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    query = "Qwen-Image-2.1 denoise NPU eager"
    scenario = "diffusion.image_generation"
    ref = "package:vllm_omni.ascend.diffusion.qwen_image_21_eager_t2i"
    (task / "task.json").write_text(json.dumps({
        "knowledge_delivery": {"query": query, "scenario": scenario,
                               "ref": ref, "context_bytes": 1},
    }))
    root = request.getfixturevalue("session")
    for scope in ([], ["--scenario", "diffusion.t2i"]):
        assert main(["find", query, "--session", str(root), *scope]) == 0
        found = json.loads(capsys.readouterr().out)
        hits = {item["material_ref"]: item for item in found["items"]}
        assert main(hits["package:inferrsi.ascend.skills.ascend_graph_mode"]["read_args"]) == 0
        assert json.loads(capsys.readouterr().out)["content"]
        assert main(hits[ref]["read_args"]) == 0
        card = json.loads(capsys.readouterr().out)
        receipt = json.loads((root / card["reference"]["path"]).read_bytes())
        size = hits[ref]["next_read_content_bytes"]
        assert receipt["context_budget"] is None and not receipt["context_omissions"]
        assert len(card["content"].encode("utf-8")) == receipt["context_bytes_used"] == size > 0
        search = json.loads((root / found["reference"]["path"]).read_bytes())
        assert "context_bytes" not in receipt["request"]
        assert "context_bytes" not in search["request"]
        visible = dashboard_snapshot(root)["data"]["managed_retrievals"]
        observed = next(row for row in visible if row["path"] == found["reference"]["path"])
        card_hit = next(item for item in observed["items"] if item["ref"] == ref)
        assert card_hit["delivered"] and card_hit["reads"] == [
            {"path": card["reference"]["path"], "resource": "record.json"},
        ]


def test_component_view_is_limited_to_live_status(session, capsys, monkeypatch):
    command = ["session", "status", "--session", str(session)]
    state = session / "state.json"
    before = _session_hashes(session)
    monkeypatch.setattr(optimization, "time", SimpleNamespace(time=lambda now=time.time(): now))
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE", raising=False)
    assert main(command) == 0
    default = capsys.readouterr().out
    original = json.loads(default)
    assert "agent_guidance" not in original
    for value in ("0", "yes", "2"):
        monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", value)
        assert main(command) == 0
        assert capsys.readouterr().out == default
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert main(command) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["receipt"] == original
    assert view["agent_guidance"]["knowledge"]["actions"] == ["knowledge.directory"]
    assert _session_hashes(session) == before
    assert main(["benchmarks", *command]) == 0
    assert "agent_guidance" not in json.loads(capsys.readouterr().out)
    assert _session_hashes(session) == before
    assert not list(session.glob("directory-*"))
    monkeypatch.setattr(optimization, "time", time)

    execute = executor.execute_ordinary
    pending = []

    def observe_before_execution(*args):
        with monkeypatch.context() as scope:
            scope.setattr(optimization, "time", SimpleNamespace(time=lambda now=time.time(): now))
            for enabled in ("0", "1"):
                scope.setenv("INFERRSI_AGENT_GUIDANCE", enabled)
                pending.append((main(command), capsys.readouterr().out))
        return execute(*args)

    monkeypatch.setattr(executor, "execute_ordinary", observe_before_execution)
    assert main(round_arguments(session, 2)[1:]) == 0
    result = json.loads(capsys.readouterr().out)
    without_hints, with_hints = pending
    assert without_hints == with_hints
    code, output = with_hints
    assert code == 0
    busy = json.loads(output)
    assert busy["pending"] is not None and "agent_guidance" not in busy
    assert result["completed_rounds"] == 1 and "agent_guidance" not in result
    receipt = [*command, "--round-receipt", "1"]
    assert main(receipt) == 0
    enabled = capsys.readouterr().out
    monkeypatch.delenv("INFERRSI_AGENT_GUIDANCE")
    assert main(receipt) == 0
    assert capsys.readouterr().out == enabled
    assert b"agent_guidance" not in state.read_bytes()


def test_agent_searches_files_and_cites_only_the_selected_material(session, capsys, monkeypatch):
    from inferrsi.harness.records.knowledge_capture import verify_capture

    command = ["knowledge", "directory", "--session", str(session)]
    with pytest.raises(SystemExit):
        main(command)
    capsys.readouterr()
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert main(command) == 0
    catalog = json.loads(capsys.readouterr().out)
    root = session / catalog["id"]
    assert root == Path(catalog["path"])
    assert catalog["files"] > 1 and catalog["reference"]["kind"] == "knowledge_directory"
    candidate = round_arguments(session, 2)
    state = session / "state.json"
    before = state.read_bytes()
    for args in (candidate[1:], candidate):
        with pytest.raises(SystemExit) as error:
            main([*args, "--knowledge-ref", catalog["reference"]["path"]])
        assert error.value.code == 2
        assert "Cite a delivered context" in capsys.readouterr().err
        assert state.read_bytes() == before and not (session / "calls.log").exists()
    inventory = json.loads((session / catalog["reference"]["path"]).read_bytes())
    path = root / next(row["file"] for row in inventory["items"]
                       if row["resource"].endswith("qwen-ascend-rejected-directions.md"))
    assert path.read_text(encoding="utf-8") and not (path.stat().st_mode & 0o222)
    assert not list(root.rglob("*.py"))
    citation = path.relative_to(session).as_posix()
    for invalid in (catalog["id"] + "/../plan.json", "other/" + path.name):
        with pytest.raises(SystemExit):
            main([*command, "--cite", invalid])
        capsys.readouterr()
    assert main([*command, "--cite", citation]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["reference"]["kind"] == "delivered_context"
    ref = result["reference"]["path"]
    capture, check = verify_capture((session / ref).read_bytes())
    assert check == "verified"
    assert capture["request"]["search_ref"] == catalog["reference"]["path"]
    entry, = capture["contexts"]
    assert entry["resources"][0]["content"].encode() == path.read_bytes()
    assert main([*candidate, "--knowledge-ref", ref]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["completed_rounds"] == 1
    assert receipt["latest_observation"]["knowledge_refs"] == [ref]
    path.chmod(0o600)
    path.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit):
        main([*command, "--cite", citation])
    assert "changed or is unavailable" in capsys.readouterr().err
    diagnose(session, capsys)
    with pytest.raises(SystemExit):
        main([*command, "--cite", citation])
    assert "current diagnosis" in capsys.readouterr().err


@pytest.fixture
def recovery_corpus(monkeypatch):
    """Use a small checkout without package records for the repeated fault injections."""
    from inferrsi.knowledge.atomic import catalog, catalog_selection

    source = Path(__file__).resolve().parents[1] / "fixtures/indexer/ranking-corpus"
    monkeypatch.setattr(catalog_selection, "installed_skill_root", lambda: source)
    monkeypatch.setattr(catalog, "open_catalog_selection",
                        partial(catalog.open_catalog_selection, skill_root=source))
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    return source


@pytest.mark.parametrize("trace", ["0", "1"])
def test_catalog_connects_directory_citation_to_candidate_round(
    session, capsys, recovery_corpus, monkeypatch, trace,
):
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    assert main(["plugin", "capabilities", "--json"]) == 0
    actions = {row["id"]: row for row in json.loads(capsys.readouterr().out)["cli_actions"]}

    def invoke(name, **values):
        action = actions[name]
        inputs, _, optional = action["inputs"].partition(" [")
        tokens = inputs.split()
        option = optional.removesuffix("]").split()
        if option and option[-1] in values:
            tokens.extend(option)
        values["DIR"] = str(session)
        args = [*action["command"].split(), *(values.get(t, t) for t in tokens)]
        assert main(args) == 0
        return json.loads(capsys.readouterr().out)

    directory = invoke("knowledge.directory")
    selected = next(p for p in Path(directory["path"]).rglob("*.md")
                    if "source alpha" in p.read_text(encoding="utf-8"))
    cited = invoke("knowledge.directory", **{"ID/FILE": selected.relative_to(session).as_posix()})
    ref = cited["reference"]["path"]
    assert cited["reference"]["kind"] == "delivered_context"
    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    result = invoke("candidate.evaluate", PATH=str(candidate), TEXT="Test factor 2", RECEIPT=ref)
    if trace == "1":
        assert "before_wait" in result["agent_guidance"]
        result = result["receipt"]
        assert main(["trace", "report", "--session", str(session)]) == 0
        assert json.loads(capsys.readouterr().out)["call_counts"] == {
            "knowledge directory": 1, "knowledge cite": 1, "session round": 1,
        }
    else:
        assert not (session / "agent_trace.jsonl").exists()
    assert result["latest_observation"]["knowledge_refs"] == [ref]


@pytest.mark.parametrize("window", ["capture", "before_state", "after_state"])
def test_interrupted_directory_registration(session, capsys, monkeypatch, recovery_corpus, window):
    state = session / "state.json"
    before = state.read_bytes()
    replace = Path.replace

    def interrupt_capture(*args, **kwargs):
        assert not list(session.glob("directory-*"))
        raise KeyboardInterrupt

    def interrupt_state(path, target):
        if target != state:
            return replace(path, target)
        assert len(list((session / "knowledge").glob("directory-*.json"))) == 1
        assert not list(session.glob("directory-*"))
        if window == "before_state":
            raise OSError("Registration refused")
        replace(path, target)
        raise KeyboardInterrupt

    command = ["knowledge", "directory", "--session", str(session)]
    with monkeypatch.context() as fault:
        if window == "capture":
            fault.setattr(optimization.knowledge_capture, "store_capture", interrupt_capture)
        else:
            fault.setattr(Path, "replace", interrupt_state)
        with pytest.raises(SystemExit if window == "before_state" else KeyboardInterrupt):
            main(command)
    if window == "before_state":
        assert "Registration refused" in capsys.readouterr().err
    assert not list(session.glob(".directory*"))
    if window != "after_state":
        assert not list(session.glob("directory-*"))
        assert not list((session / "knowledge").glob("directory-*.json"))
        assert state.read_bytes() == before
        assert main(command) == 0
        capsys.readouterr()
    _assert_registered_directory(session)


def _assert_registered_directory(session):
    ref, = json.loads((session / "state.json").read_bytes())["contexts"]
    capture, = (session / "knowledge").glob("directory-*.json")
    assert capture == session / ref["path"]
    record = optimization.knowledge_capture.read_retained(session, ref)
    folder, = session.glob("directory-*")
    assert folder.name == record["context_id"] == capture.stem
    assert len([f for f in folder.rglob("*") if f.is_file()]) == len(record["items"]) > 0


def _exit_during_directory(session, recovery_corpus, window, *options):
    command = ["knowledge", "directory", *options, "--session", str(session)]
    program = """
import os, sys
from functools import partial
from pathlib import Path
from inferrsi.apps.cli import main
from inferrsi.knowledge.atomic import catalog, catalog_selection

source = Path(sys.argv[2])
catalog_selection.installed_skill_root = lambda: source
catalog.open_catalog_selection = partial(catalog.open_catalog_selection, skill_root=source)
replace = Path.replace
rename = Path.rename
def crash(path, target):
    if sys.argv[1] != "published" and target == Path(sys.argv[-1]) / "state.json":
        if sys.argv[1] == "after_state":
            replace(path, target)
        os._exit(72)
    return replace(path, target)

def publish(path, target):
    result = rename(path, target)
    if sys.argv[1] == "published" and target.name.startswith("directory-"):
        os._exit(73)
    return result

Path.replace = crash
Path.rename = publish
main(sys.argv[3:])
"""
    result = subprocess.run(
        [sys.executable, "-c", program, window, str(recovery_corpus), *command],
        env={**os.environ, "PYTHONPATH": str(Path(manager.__file__).resolve().parents[3])},
        capture_output=True, timeout=60,
    )
    assert result.returncode == (73 if window == "published" else 72), result.stderr
    return command


@pytest.mark.parametrize("committed", [False, True])
def test_directory_recovers_after_process_exit(session, capsys, recovery_corpus, committed):
    command = _exit_during_directory(session, recovery_corpus,
                                     "after_state" if committed else "before_state")
    before = _session_hashes(session)
    assert main(["session", "status", "--session", str(session)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status.get("receipt", status)["completed_rounds"] == 0
    assert _session_hashes(session) == before
    assert not list(session.glob("directory-*"))
    capture, = (session / "knowledge").glob("directory-*.json")
    marker = session / ".directory.pending"
    original = marker.read_bytes()
    marker.write_text(json.dumps({**json.loads(original), "sha256": "0" * 64}))
    with pytest.raises(SystemExit):
        main(command)
    expected = "differs" if committed else "changed"
    assert expected in capsys.readouterr().err
    assert capture.exists() and (session / ("." + capture.stem)).is_dir()
    marker.write_bytes(original)
    assert main(command) == 0
    restored = json.loads(capsys.readouterr().out)
    assert (restored["id"] == capture.stem) is committed
    assert not list(session.glob(".directory*"))
    _assert_registered_directory(session)


@pytest.mark.parametrize("damage", ["intact", "missing", "modified", "linked"])
def test_directory_rechecks_published_files_on_retry(session, capsys, recovery_corpus, damage):
    command = _exit_during_directory(session, recovery_corpus, "published")
    marker = session / ".directory.pending"
    capture = session / json.loads(marker.read_bytes())["path"]
    record = json.loads(capture.read_bytes())
    folder = session / record["context_id"]
    assert len(record["items"]) > 1
    path = folder / record["items"][-1]["file"]
    original = path.read_bytes()
    if damage != "intact":
        evidence = {p: p.read_bytes() for p in (marker, capture, session / "state.json")}
        path.chmod(0o600)
        if damage == "missing":
            path.unlink()
        elif damage == "modified":
            path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        else:
            link = session.parent / "other"
            link.hardlink_to(path)
        with pytest.raises(SystemExit) as error:
            main(command)
        assert error.value.code == 2
        assert not capsys.readouterr().out
        assert all(p.read_bytes() == before for p, before in evidence.items())
        if damage == "linked":
            link.unlink()
        path.write_bytes(original)
        path.chmod(0o444)
    assert main(command) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["id"] == folder.name and restored["files"] == len(record["items"])
    assert not marker.exists()
    _assert_registered_directory(session)
    citation = path.relative_to(session).as_posix()
    assert main([*command, "--cite", citation]) == 0
    assert json.loads(capsys.readouterr().out)["file"] == citation


def test_directory_names_fit_deep_windows_sessions(monkeypatch):
    from inferrsi.harness.indexer import directory

    monkeypatch.setattr(directory, "os", SimpleNamespace(name="nt"))
    root = Path("x" * 180)
    identifier = "directory-" + "a" * 32
    names = set()
    for category in ("systems", "cases"):
        source = f"{category}/ascend/{'long-name-' * 5}metrics.md"
        short = directory._portable(root, source, identifier)
        assert short.endswith(".md")
        assert len(str(root / ("." + identifier) / short)) < 260
        names.add(short)
    assert len(names) == 2


def test_no_browsing_when_knowledge_disabled(task, tmp_path, capsys, monkeypatch):
    root = tmp_path / "off"
    assert main(["benchmarks", "session", "start", task.name, "--session", str(root),
                 "--rounds", "2", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                 "--condition", "closed", "--evaluation-args", "", "--knowledge", "off"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    before = _session_hashes(root)
    for options in ([], ["--cite", "other/source.md"]):
        with pytest.raises(SystemExit) as error:
            main(["knowledge", "directory", "--session", str(root), *options])
        assert error.value.code == 2
        assert "disabled by the frozen condition" in capsys.readouterr().err
        assert _session_hashes(root) == before
    assert not list(root.glob("directory-*"))
    assert main(["session", "status", "--session", str(root)]) == 0
    assert "agent_guidance" not in json.loads(capsys.readouterr().out)
    assert main(round_arguments(root, 2)[1:]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert "agent_guidance" not in result


def test_directory_retains_omission_reasons_without_skipped_content(session, capsys, monkeypatch):
    import hashlib

    from inferrsi.harness.indexer import directory
    from inferrsi.knowledge.atomic import catalog

    def entry(ref, path, text):
        return {"ref": ref, "revision": "v1", "resources": [{"path": path, "content": text}]}

    variant = hashlib.sha256(b"three").hexdigest()[:16]
    contexts = [
        entry("first", "docs/a.md", "one"), entry("alias", "docs/A.md", "one"),
        entry("second", "docs/A.md", "two"), entry("repeat", "docs/A.md", "two"),
        entry("existing", f"variants/{variant}/docs/A.md", "other"),
        entry("conflict", "docs/A.md", "three"),
        entry("empty", "docs/empty.txt", ""), entry("large", "docs/large.md", "too long"),
        entry("unsafe", "../private.md", "omit"), entry("binary", "docs/raw.txt", "YWJj"),
    ]
    contexts[-1]["resources"][0]["content_encoding"] = "base64"
    contexts[0]["omissions"] = [{"path": "docs/extra.txt", "reason": "context_limit"}]
    contexts[2]["omissions"] = [{"path": ["acceptance", "evidence"], "reason": "over_budget"}]
    result = {"contexts": contexts, "omissions": [
        {"ref": "absent", "reason": "unreadable", "detail": "internal detail"},
    ]}
    fake = SimpleNamespace(
        snapshot=lambda **kw: {"snapshot_id": "test", "cards": contexts},
        complete=lambda *args, **kw: result,
    )
    monkeypatch.setattr(catalog, "open_catalog_selection", lambda **kw: fake)
    monkeypatch.setattr(directory, "_MAX_FILE", 5)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert main(["knowledge", "directory", "--session", str(session)]) == 0
    view = json.loads(capsys.readouterr().out)
    capture = optimization.knowledge_capture.read_retained(session, view["reference"])
    assert view["files"] == 3
    assert {item["ref"] for item in capture["items"]} == {"first", "second", "existing"}
    skipped = capture["omissions"]
    assert view["omitted"] == len(skipped) == 10
    assert {item["ref"]: item["reason"] for item in skipped} == {
        "absent": "unreadable", "first": "context_limit", "alias": "duplicate_resource",
        "second": "over_budget",
        "repeat": "duplicate_resource", "empty": "empty_content", "large": "file_too_large",
        "conflict": "path_collision", "unsafe": "unsupported_path",
        "binary": "unsupported_encoding",
    }
    assert next(item for item in skipped if item["ref"] == "first")["path"] == "docs/extra.txt"
    assert {"ref": "second", "reason": "over_budget"} in skipped
    assert {"ref": "alias", "path": "docs/A.md", "reason": "duplicate_resource"} in skipped
    assert {"ref": "conflict", "path": "docs/A.md", "reason": "path_collision"} in skipped
    assert {"ref": "unsafe", "reason": "unsupported_path"} in skipped
    for private in ("private.md", "internal detail", "too long", "YWJj"):
        assert private not in json.dumps(capture)


@pytest.mark.parametrize(("first", "conflict"), [
    ("docs/a.md", "docs/a.md/guide.txt"),
    ("docs/a.md/guide.txt", "docs/a.md"),
    ("docs/A.md", "docs/a.md/guide.txt"),
    ("docs/A.md/guide.txt", "docs/a.md"),
])
def test_directory_file_and_parent_collision(session, capsys, monkeypatch, first, conflict):
    from inferrsi.knowledge.atomic import catalog

    contexts = [
        {"ref": ref, "revision": "v1", "resources": [{"path": path, "content": ref}]}
        for ref, path in (("first", first), ("skipped", conflict), ("other", "docs/a.md.txt"))
    ]
    fake = SimpleNamespace(
        snapshot=lambda **kw: {"snapshot_id": "test", "cards": contexts},
        complete=lambda *args, **kw: {"contexts": contexts, "omissions": []},
    )
    monkeypatch.setattr(catalog, "open_catalog_selection", lambda **kw: fake)
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    command = ["knowledge", "directory", "--session", str(session)]
    assert main(command) == 0
    view = json.loads(capsys.readouterr().out)
    capture = optimization.knowledge_capture.read_retained(session, view["reference"])
    assert view["files"] == 2 and view["omitted"] == 1
    assert capture["omissions"] == [
        {"ref": "skipped", "path": conflict, "reason": "path_collision"},
    ]
    assert (Path(view["path"]) / first).read_bytes() == b"first"
    assert (Path(view["path"]) / "docs/a.md.txt").read_bytes() == b"other"
    with pytest.raises(SystemExit):
        main([*command, "--cite", f"{view['id']}/{conflict}"])
    assert "Cite an exact file" in capsys.readouterr().err
    assert main([*command, "--cite", f"{view['id']}/{first}"]) == 0
    assert json.loads(capsys.readouterr().out)["reference"]["kind"] == "delivered_context"


@pytest.fixture
def delivered_file(session, capsys, recovery_corpus):
    assert main(["knowledge", "directory", "--session", str(session)]) == 0
    view = json.loads(capsys.readouterr().out)
    item = optimization.knowledge_capture.read_retained(session, view["reference"])["items"][0]
    return f"{view['id']}/{item['file']}"


@pytest.mark.parametrize(("window", "citation"), [
    (None, False), ("before_state", False), ("after_state", False),
    ("before_state", True), ("after_state", True),
])
def test_pending_round_rejects_directory_and_citation_without_writes(
    session, capsys, monkeypatch, delivered_file, recovery_corpus, window, citation,
):
    if window:
        options = ["--cite", delivered_file] if citation else []
        _exit_during_directory(session, recovery_corpus, window, *options)

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "execute_ordinary", stop)
    with pytest.raises(KeyboardInterrupt):
        submit(session, 2, capsys)
    assert json.loads((session / "state.json").read_bytes())["pending"] is not None
    before = _session_hashes(session)
    for options in ([], ["--cite", delivered_file]):
        with pytest.raises(SystemExit) as error:
            main(["knowledge", "directory", "--session", str(session), *options])
        assert error.value.code == 2
        assert "unresolved attempt" in capsys.readouterr().err
        assert _session_hashes(session) == before


@pytest.mark.parametrize("committed", [False, True])
def test_citation_recovers_after_process_exit(
    session, capsys, recovery_corpus, delivered_file, committed,
):
    command = _exit_during_directory(session, recovery_corpus,
                                     "after_state" if committed else "before_state",
                                     "--cite", delivered_file)
    marker = session / ".directory.pending"
    interrupted = json.loads(marker.read_bytes())
    assert interrupted["kind"] == "delivered_context"
    before = _session_hashes(session)
    assert main(["session", "status", "--session", str(session)]) == 0
    capsys.readouterr()
    assert _session_hashes(session) == before

    assert main(command) == 0
    restored = json.loads(capsys.readouterr().out)
    assert restored["file"] == delivered_file and not marker.exists()
    ref = restored["reference"]
    assert (ref == interrupted) is committed
    assert (session / interrupted["path"]).exists() is committed
    directory, citation = json.loads((session / "state.json").read_bytes())["contexts"]
    assert citation["path"] == ref["path"] and citation["search_ref"] == directory["path"]
    assert main([*round_arguments(session, 2)[1:], "--knowledge-ref", ref["path"]]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["latest_observation"]["knowledge_refs"] == [ref["path"]]


@pytest.mark.parametrize("local, managed", [
    pytest.param([], [], id="short"),
    pytest.param(["knowledge"], ["knowledge"], id="namespaced"),
    pytest.param(["plugin", "invoke", "standalone_local"],
                 ["plugin", "invoke", "session_bound"], id="plugin"),
])
def test_knowledge_trace_requires_explicit_session(session, capsys, monkeypatch, local, managed):
    from inferrsi.apps.views.agent_trace import agent_trace_report

    monkeypatch.chdir(session)
    monkeypatch.setenv("INFERRSI_AUTO_TRACE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.setenv("INFERRSI_TRACE_WORK_ID", "check")
    assert main(["trace", "decision", "--session", str(session), "--work-id", "check",
                 "--task", "knowledge", "--action", "local", "--reason", "audit"]) == 0
    capsys.readouterr()

    def find_and_read(*scope):
        prefix = managed if scope else local
        assert main([*prefix, "find", "cache per-step masks ran out of device memory",
                     "--no-external", "--limit", "1", "--json", *scope]) == 0
        hit, = json.loads(capsys.readouterr().out)["items"]
        read = hit["read_args"]
        assert ("--session" in read) == bool(scope)
        assert main([*prefix, *read]) == 0
        assert json.loads(capsys.readouterr().out)["content"]

    before = _session_hashes(session)
    find_and_read()
    assert _session_hashes(session) == before
    find_and_read("--session", str(session))
    after = _session_hashes(session)
    find_and_read()
    assert _session_hashes(session) == after
    report = agent_trace_report(session)
    assert report["call_counts"] == {"find": 1, "read": 1}
    assert all(c["work_id"] == "check" and c["status"] == "ok" for c in report["calls"])
    saved = json.loads((session / "trace/trace.json").read_bytes())["cases"][0]
    assert saved["extensions"]["agent_trace"] == report


def test_knowledge_delivery_is_retained_and_bound_to_round(session, capsys):
    from inferrsi.apps.workflows.campaign import verify_capture
    from inferrsi.knowledge.knowledge_find import installed_skill_root
    from inferrsi.knowledge.knowledge_operations import KnowledgeReader

    assert main([
        "find", "cache per-step masks ran out of device memory", "--session", str(session),
        "--limit", "1",
    ]) == 0
    found = json.loads(capsys.readouterr().out)
    hit, = found["items"]
    assert "content" not in hit
    wrong_pin = list(hit["read_args"])
    wrong_pin[wrong_pin.index("--revision") + 1] = "sha256:" + "0" * 64
    with pytest.raises(SystemExit):
        main(wrong_pin)
    assert "hit and revision" in capsys.readouterr().err
    assert main(hit["read_args"]) == 0
    delivered = json.loads(capsys.readouterr().out)
    assert set(delivered["reference"]) == {"path", "sha256", "kind"}
    path = session / delivered["reference"]["path"]
    capture, state = verify_capture(path.read_bytes())
    assert state == "verified"
    assert capture["selection"]["method"] == "find-lexical-v1"
    assert capture["retrieval"]["calls"] == ["read"]
    assert capture["request"]["search_ref"] == found["reference"]["path"]
    item, = capture["items"]
    assert item["ref"] == "checkout:case.qwen-ascend-rejected-directions"
    context, = capture["contexts"]
    assert context["revision"] == item["revision"]
    assert context["content_bytes"] > 0 and capture["context_budget"] is None
    assert {resource["path"] for resource in context["resources"]} == {
        "qwen-ascend-rejected-directions.md",
    }
    reader = KnowledgeReader(skill_root=installed_skill_root())
    for resource in context["resources"]:
        assert resource["content"].encode("utf-8") == reader.resource(
            item["ref"], resource["path"], revision=item["revision"]
        )
    result = submit(session, 2, capsys)
    observation = result["latest_observation"]
    assert main(["benchmarks", "session", "status", "--session", str(session),
                 "--round-receipt", "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["completed_rounds"] == 1 and receipt["latest_observation"] == {
        key: observation[key] for key in ("path", "observation_sha256")
    }
    assert observation["contexts"] == [
        {**found["reference"], "round": 1, "diagnosis_id": observation["diagnosis_id"]},
        {**delivered["reference"], "round": 1, "diagnosis_id": observation["diagnosis_id"],
         "search_ref": found["reference"]["path"]},
    ]

    from inferrsi.apps.views.dashboard import dashboard_snapshot

    data = dashboard_snapshot(session)["data"]
    retrieval, = data["managed_retrievals"]
    assert retrieval["round"] == 1 and "external" not in retrieval
    assert data["candidates"][0]["knowledge_uses"] == []
    assert main(hit["read_args"]) == 0
    reused = json.loads(capsys.readouterr().out)
    latest = json.loads((session / "state.json").read_bytes())["contexts"][-1]
    assert latest == {
        **reused["reference"], "round": 2, "diagnosis_id": observation["diagnosis_id"],
        "search_ref": found["reference"]["path"],
    }
    diagnose(session, capsys)
    with pytest.raises(SystemExit):
        main(hit["read_args"])
    assert "current diagnosis and condition" in capsys.readouterr().err


def test_local_knowledge_remains_available_after_candidate_limit(tmp_path, task, capsys):
    root = tmp_path / "session"
    assert main([
        "benchmarks", "session", "start", task.name, "--session", str(root),
        "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
        "--condition", "synthetic-current-agent", "--evaluation-args", "",
    ]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    find = ["find", "cache per-step masks ran out of device memory", "--session", str(root),
            "--limit", "1"]
    assert main(find) == 0
    before = json.loads(capsys.readouterr().out)

    submit(root, 2, capsys)
    with pytest.raises(SystemExit):
        main(round_arguments(root, 3))
    assert "Round budget consumed" in capsys.readouterr().err

    assert main(find) == 0
    after = json.loads(capsys.readouterr().out)
    assert [{key: hit[key] for key in ("ref", "revision")} for hit in after["items"]] == [
        {key: hit[key] for key in ("ref", "revision")} for hit in before["items"]
    ]
    assert len(after["items"]) == 1
    for search in (before, after):
        hit, = search["items"]
        assert main(hit["read_args"]) == 0
        read = json.loads(capsys.readouterr().out)
        latest = json.loads((root / "state.json").read_bytes())["contexts"][-1]
        assert latest["path"] == read["reference"]["path"] and latest["round"] is None
        assert latest["search_ref"] == search["reference"]["path"]
    retained = json.loads((root / "state.json").read_bytes())["contexts"]
    search_ref = next(ref for ref in retained if ref["path"] == after["reference"]["path"])
    assert search_ref["round"] is None


def test_round_cites_the_cuda_skill_read_and_rejects_the_search(session, capsys):
    from tests.apps.test_campaign_task_selection import BASELINE_CUE

    assert main(["find", BASELINE_CUE, "--session", str(session),
                 "--backend", "cuda", "--limit", "2"]) == 0
    found = json.loads(capsys.readouterr().out)
    hit = found["items"][0]
    assert hit["material_ref"] == "package:inferrsi.common.skills.inference_benchmark_design"
    search = found["reference"]
    assert search["kind"] == "knowledge_search"
    assert (found["hits"], found["context_bytes_used"]) == (2, 0)

    args = round_arguments(session, 2)
    with pytest.raises(SystemExit) as error:
        main([*args, "--knowledge-ref", search["path"]])
    assert error.value.code == 2
    assert "Cite a delivered context" in capsys.readouterr().err
    _, state, _ = optimization.read_session_records(session)
    assert not state["rounds"] and state["pending"] is None

    paths, body = [], bytearray()
    read_args = hit["read_args"]
    while read_args is not None:
        assert main(read_args) == 0
        opened = json.loads(capsys.readouterr().out)
        assert opened["content_resource"] == hit["body_resource"]
        assert opened["revision"] == hit["revision"]
        assert opened["reference"]["kind"] == "delivered_context"
        paths.append(opened["reference"]["path"])
        body.extend(opened["content"].encode("utf-8"))
        read_args = opened.get("next_read_args")
    assert len(body) == 13_166

    citation = f"{paths[0]}#{hit['material_ref']}"
    assert main([*args, "--knowledge-ref", citation]) == 0
    assert json.loads(capsys.readouterr().out)["completed_rounds"] == 1
    _, state, _ = optimization.read_session_records(session)
    completed, = state["rounds"]
    assert completed["knowledge_refs"] == [citation]


def test_round_rejects_new_empty_context_in_both_reference_forms(session, capsys):
    archive = session.parent / "archive"
    campaign_id = json.loads((session / "campaign.json").read_bytes())["campaign_id"]
    assert main(["evidence", "init", "--directory", str(archive), "--id", campaign_id]) == 0
    capsys.readouterr()
    ref = "package:inferrsi.common.skills.inference_benchmark_design"
    assert main(["collect", "--archive", str(archive), "--capture-id", "empty",
                 "--id", ref, "--context-bytes", "1"]) == 0
    empty = json.loads(capsys.readouterr().out)["reference"]
    assert empty["kind"] == "empty_context"
    receipt = session / empty["path"]
    receipt.parent.mkdir(exist_ok=True)
    capture = json.loads((archive / empty["path"]).read_bytes())
    assert capture["context_bytes_used"] == 0 and capture["items"][0]["ref"] == ref

    plan, state = optimization._load(session)
    binding = optimization._knowledge_request(plan, state, action="read").binding
    # Give the fixture the managed round's binding so admission reaches the citation gate.
    capture["diagnosis_binding"] = binding
    capture["request"]["ranking_policy"] = plan["ranking_policy"]
    raw = (json.dumps(capture, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    receipt.write_bytes(raw)
    state_file = session / "state.json"
    state["contexts"].append({**empty, "sha256": hashlib.sha256(raw).hexdigest(),
                              "diagnosis_id": binding["diagnosis_id"]})
    before = json.dumps(state).encode("utf-8")
    state_file.write_bytes(before)
    args = round_arguments(session, 2)
    for citation in (empty["path"], f"{empty['path']}#{ref}"):
        with pytest.raises(SystemExit) as error:
            main([*args, "--knowledge-ref", citation])
        assert error.value.code == 2
        assert "Cite a delivered context" in capsys.readouterr().err
    assert state_file.read_bytes() == before and receipt.read_bytes() == raw


def test_legacy_retrieval_is_linked_only_by_matching_submission_snapshots(session, capsys):
    from inferrsi.apps.views.dashboard import dashboard_snapshot
    from tests.fixtures.knowledge_retrieval import install_legacy_capture

    plan, state = optimization._load(session)
    binding = optimization._knowledge_request(plan, state, action="read").binding
    path, digest = install_legacy_capture(session, "managed-omitted", "legacy", diagnosis=binding)
    raw = path.read_bytes()
    capture = json.loads(raw)
    assert capture["context_bytes_used"] == 0 and not capture["contexts"]
    state_path = session / "state.json"
    reference = {"path": path.relative_to(session).as_posix(), "sha256": digest,
                 "kind": "delivered_context", "diagnosis_id": binding["diagnosis_id"]}
    state["contexts"].append(reference)
    state_path.write_text(json.dumps(state), encoding="utf-8")
    assert dashboard_snapshot(session)["data"]["managed_retrievals"] == []

    refs = [reference["path"], reference["path"] + "#" + capture["items"][0]["ref"]]
    args = round_arguments(session, 2)
    for ref in refs:
        with pytest.raises(SystemExit) as error:
            main([*args, "--knowledge-ref", ref])
        assert error.value.code == 2
        assert "delivered resources" in capsys.readouterr().err
    _, state, summary = optimization.read_session_records(session)
    assert state["contexts"] == [reference] and not state["rounds"]
    assert summary["knowledge_deliveries"] == [{**reference, "kind": "empty_context"}]

    submit(session, 2, capsys)
    state = json.loads(state_path.read_bytes())
    submitted, = state["rounds"]
    state["pending"] = {**submitted, "candidate_id": "candidate-002", "knowledge_refs": refs}
    state_path.write_text(json.dumps(state), encoding="utf-8")
    data = dashboard_snapshot(session)["data"]
    query, = data["managed_retrievals"]
    assert query["round"] is None and query["submitted_rounds"] == [1, 2]
    item, = query["items"]
    assert item["ref"] == capture["items"][0]["ref"] and not item["delivered"]
    assert data["candidates"][0]["knowledge_uses"] == []
    assert data["pending_candidate"]["knowledge_uses"] == []

    state["pending"]["contexts"] = [{**reference, "sha256": "0" * 64}]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    assert dashboard_snapshot(session)["data"]["managed_retrievals"][0]["submitted_rounds"] == [1]
    assert path.read_bytes() == raw


def test_nonempty_legacy_capture_is_audit_only_in_both_reference_forms(session, capsys):
    from inferrsi.apps.workflows.campaign import verify_capture
    from tests.fixtures.knowledge_retrieval import install_legacy_capture

    plan, state = optimization.read_session_records(session)[:2]
    binding = optimization._knowledge_request(plan, state, action="read").binding
    path, digest = install_legacy_capture(
        session, "managed-query", "legacy-delivered", diagnosis=binding,
        ranking_policy=plan["ranking_policy"],
    )
    state_file = session / "state.json"
    relative = path.relative_to(session).as_posix()
    raw = path.read_bytes()
    capture, status = verify_capture(raw)
    assert status == "verified"
    context, = capture["contexts"]
    state["contexts"].append({"path": relative, "sha256": digest, "kind": "delivered_context",
                              "diagnosis_id": binding["diagnosis_id"]})
    state_file.write_text(json.dumps(state), encoding="utf-8")
    before = state_file.read_bytes()
    args = round_arguments(session, 2)
    for ref in (relative, f"{relative}#{context['ref']}"):
        with pytest.raises(SystemExit) as error:
            main([*args, "--knowledge-ref", ref])
        assert error.value.code == 2
        assert "legacy captures are audit-only" in capsys.readouterr().err
    assert path.read_bytes() == raw and state_file.read_bytes() == before


def test_round_declarations_follow_the_candidate_through_assessment(session, capsys, monkeypatch):
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    execute = executor.execute_ordinary
    expected = {"hypothesis": "Reuse the table", "strategy": "Share across layers",
                "alternatives": ["Cache across requests", "Precompute at [redacted-path]"],
                "selection_reason": "Layers use the same positions"}

    def observe_pending(root, directory, plan, deadline):
        pending = dashboard_snapshot(root)["data"]["pending_candidate"]
        assert pending["managed_submission"] == expected
        return execute(root, directory, plan, deadline)

    monkeypatch.setattr(executor, "execute_ordinary", observe_pending)
    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    args = ["benchmarks", "session", "round", "--session", str(session),
            "--candidate", str(candidate), "--hypothesis", expected["hypothesis"],
            "--strategy", expected["strategy"]]
    for flag in ("--alternative", "--selection-reason"):
        with pytest.raises(SystemExit):
            main([*args, flag, " "])
    assert main([*args, "--alternative", "Cache across requests",
                 "--alternative", "Precompute at /private/path",
                 "--selection-reason", expected["selection_reason"]]) == 0
    capsys.readouterr()
    data = dashboard_snapshot(session)["data"]
    assert data["pending_candidate"] is None
    assert data["candidates"][0]["managed_submission"] == expected
    state_path = session / "state.json"
    state = json.loads(state_path.read_bytes())
    state["rounds"][0]["alternatives"] = ["Unsubmitted option"]
    state_path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="Round submission"):
        dashboard_snapshot(session)


@pytest.mark.parametrize("mutation", [
    "absolute", "outside", "symlink", "ancestor_symlink", "oversized", "hash_mismatch",
])
def test_managed_knowledge_rejects_unverified_capture(
    session, capsys, monkeypatch, mutation,
):
    from inferrsi.apps.views.dashboard import dashboard_snapshot
    from inferrsi.apps.views.retrieval_projection import managed_knowledge
    from inferrsi.harness.records import evidence
    from inferrsi.harness.records.knowledge_capture import MAX_CONTEXT_CAPTURE_BYTES

    assert main([
        "find", "cache per-step masks ran out of device memory", "--session", str(session),
        "--limit", "1",
    ]) == 0
    capsys.readouterr()
    state_path = session / "state.json"
    state = json.loads(state_path.read_bytes())
    reference, = state["contexts"]
    path = session / reference["path"]
    raw = path.read_bytes()
    expected = "unsafe_path"
    if mutation in ("absolute", "outside", "symlink"):
        outside = session.parent / "other-capture.json"
        outside.write_bytes(raw)
        if mutation == "absolute":
            reference["path"] = outside.as_posix()
        elif mutation == "outside":
            reference["path"] = "../other-capture.json"
        else:
            path.unlink()
            try:
                path.symlink_to(outside)
            except OSError:
                pytest.skip("test requires permission to create symlinks")
    elif mutation == "ancestor_symlink":
        alias = session / "alias"
        try:
            alias.symlink_to(path.parent, target_is_directory=True)
        except OSError:
            pytest.skip("test requires permission to create symlinks")
        reference["path"] = f"alias/{path.name}"
    elif mutation == "oversized":
        raw += b" " * MAX_CONTEXT_CAPTURE_BYTES
        path.write_bytes(raw)
        reference["sha256"] = hashlib.sha256(raw).hexdigest()
        expected = "too_large"
    else:
        path.write_bytes(raw + b" ")
        expected = "Delivered knowledge context changed"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    reads = []
    read_regular = evidence.read_regular

    def track_read(path, limit):
        data = read_regular(path, limit)
        reads.append(len(data))
        return data

    monkeypatch.setattr(evidence, "read_regular", track_read)
    assert managed_knowledge(session, [reference]) == ([], {})
    with pytest.raises(ValueError, match=expected):
        dashboard_snapshot(session)
    if expected == "unsafe_path":
        assert not reads
    elif expected == "too_large":
        assert reads == [MAX_CONTEXT_CAPTURE_BYTES + 1] * 2


@pytest.mark.parametrize("options,reason", [
    (["--external-source", "cannbot"], "--cannbot-platform is required"),
    (["--external-source", "mindie-agent", "--cannbot-platform", "a3"],
     "only applies to CANNBot"),
    (["--external-source", "cannbot-knowledge", "--cannbot-platform", "a3"],
     "Approve cannbot-knowledge"),
])
def test_session_rejects_unbound_external_source(task, tmp_path, capsys, monkeypatch,
                                                options, reason):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "no-grant"
    with pytest.raises(SystemExit) as failed:
        main(["session", "start", "benchmark", *start_args(task, root)[3:], *options])
    assert failed.value.code == 2
    assert reason in capsys.readouterr().err
    assert not root.exists()


def test_cannbot_query_and_read_trace_to_candidate(tmp_path, task, capsys, monkeypatch):
    from inferrsi.apps.integrations.cannbot import project
    from inferrsi.apps.integrations.project_binding import checkout_identity
    from inferrsi.apps.views.codex_knowledge import decode
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    revision, digest = "a" * 40, "b" * 64
    locator = "ops/ascendc/apis/synthetic"
    uncited = "ops/ascendc/apis/uncited"
    card_text = "synthetic external body"
    raw_query = "cache per-step masks ran out of device memory in /tmp/profile.json"
    search_query = "cache per-step masks ran out of device memory in [redacted-path]"
    phase = {"state": "ok", "items": [locator, uncited]}
    approved = tmp_path / "approved"
    (approved / ".git").mkdir(parents=True)
    unrelated = tmp_path / "unrelated"
    (unrelated / ".git").mkdir(parents=True)
    monkeypatch.chdir(approved)

    upstream = tmp_path / "cannbot"
    (upstream / "knowledge").mkdir(parents=True)
    script = upstream / project._SCRIPT
    script.parent.mkdir(parents=True)
    script.touch()
    grant = {"upstream": str(upstream), "backend": "ascend"}

    def load_grant(root):
        assert root == approved.resolve()
        return grant

    def describe(root, **kwargs):
        assert root == approved.resolve()
        return {"state": "ok", "revision": revision}

    def search(query, *, platform, limit, root, **kwargs):
        assert (query, platform, limit) == (search_query, "a3", 2)
        assert root == approved.resolve()
        if phase["state"] != "ok":
            raise project.ChannelFailure("private worker diagnostics", state=phase["state"])
        return {
            "revision": revision,
            "items": [
                {"locator": ref, "card_sha256": digest, "score": 7, "summary": card_text}
                for ref in phase["items"]
            ],
        }

    def read(ref, *, expected_revision, expected_sha256, page, timeout, root, expected_checkout,
             expected_grant_sha256):
        assert ref in (locator, uncited)
        assert root == approved.resolve()
        assert expected_checkout == checkout_identity(approved.resolve())
        assert expected_grant_sha256 == project.grant_digest(grant)
        assert (expected_revision, expected_sha256, page) == (
            revision, digest, 2 if ref == locator else 1,
        )
        return {"state": "ok", "locator": ref, "revision": revision, "card_sha256": digest,
                "page": page, "pages": 2, "text": card_text}

    monkeypatch.setattr(project, "load_grant", load_grant)
    monkeypatch.setattr(project, "describe", describe)
    monkeypatch.setattr(project, "search", search)
    monkeypatch.setattr(project, "read", read)
    root = tmp_path / "with-cannbot"
    operation = ["benchmarks", "session"]
    session_args = ["--session", str(root)]
    start_args = ["session", "start", "benchmark", task.name, *session_args, "--rounds", "3",
                  "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                  "--condition", "synthetic-combined", "--evaluation-args", "",
                  "--external-source", "cannbot-knowledge", "--cannbot-platform", "a3"]
    with pytest.raises(SystemExit):
        main([*start_args, "--knowledge", "off"])
    assert "requires --knowledge on" in capsys.readouterr().err
    assert not root.exists()
    assert main(start_args) == 0
    started = json.loads(capsys.readouterr().out)
    assert started["external_knowledge"] == {
        "channel": "cannbot-knowledge", "backend": "ascend", "platform": "a3",
    }
    assert "external_knowledge_project" not in started
    monkeypatch.chdir(unrelated)

    query_args = ["find", raw_query, *session_args, "--limit", "2"]
    with pytest.raises(SystemExit):
        main(query_args)
    assert "Record measured bottleneck evidence" in capsys.readouterr().err
    diagnose(root, capsys)
    diagnosis, = dashboard_snapshot(root)["data"]["managed_diagnoses"]
    assert diagnosis == {
        "rounds": [], "bottleneck": "Reference operation",
        "measurement_summary": "Synthetic workload: reference operation took 4 ms.",
    }
    assert main(query_args) == 0
    returned = capsys.readouterr().out
    answer = json.loads(returned)
    event, complete, recorded = decode(("find", query_args), 0, returned)
    assert complete and recorded["capture"][0] == answer["reference"]["path"]
    assert event["query"] == answer["query"] == search_query
    assert any(item["ref"] == "cannbot-knowledge:" + locator for item in event["materials"])
    assert not decode(("find", [*query_args, "--no-external"]), 0, returned)[1]
    assert not decode(("find", query_args), 0, json.dumps({**answer, "query": "other"}))[1]
    search_path = answer["external"]["reference"]["path"]
    assert main(answer["items"][0]["read_args"]) == 0
    local_read = json.loads(capsys.readouterr().out)
    local_path, local_item = local_read["reference"]["path"], local_read["ref"]
    before = dashboard_snapshot(root)["data"]
    assert before["managed_diagnoses"] == [{**diagnosis, "rounds": [1]}]
    query, = before["managed_retrievals"]
    assert query["query"] == search_query and query["round"] == 1
    assert any(x["ref"] == local_item and x["delivered"] for x in query["items"])
    assert query["external"]["state"] == "ok"
    assert query["external"]["count"] == 2
    assert query["external"]["reads"] == []
    assert not before["candidates"]

    ext_hit = next(hit for hit in answer["external"]["items"] if hit["locator"] == locator)
    assert ext_hit["read_args"] == [
        "read", *session_args, "--search-ref", search_path,
        "--locator", locator,
    ]
    read_args = ext_hit["read_args"][:-1]
    with pytest.raises(SystemExit):
        main([*read_args, "ops/ascendc/not-from-search"])
    assert "from the recorded external Find" in capsys.readouterr().err
    capsys.readouterr()
    assert main([*read_args, uncited]) == 0
    capsys.readouterr()
    marker = approved / ".git"
    saved_marker = approved / "saved-git"
    marker.rename(saved_marker)
    marker.mkdir()
    with pytest.raises(SystemExit):
        main([*read_args, locator, "--page", "2"])
    assert "not_enabled" in capsys.readouterr().err
    marker.rmdir()
    saved_marker.rename(marker)

    assert main([*read_args, locator, "--page", "2"]) == 0
    delivery = json.loads(capsys.readouterr().out)
    assert delivery["context"]["text"] == card_text
    assert delivery["receipt"]["page"] == 2
    receipt_path = delivery["reference"]["path"]

    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n")
    round_args = [*operation, "round", *session_args, "--candidate", str(candidate),
                  "--hypothesis", "Apply selected knowledge"]
    with pytest.raises(SystemExit):
        main([*round_args, "--knowledge-ref", search_path])
    assert "read receipt from this session" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*round_args, "--knowledge-ref", local_path + "#unknown"])
    assert "delivered resources" in capsys.readouterr().err
    execute = executor.execute_ordinary

    def observe_pending(root, directory, plan, deadline):
        pending_view = dashboard_snapshot(root)["data"]
        assert pending_view["managed_diagnoses"] == [{**diagnosis, "rounds": [1]}]
        current = pending_view["pending_candidate"]
        assert current["candidate_id"] == "candidate-001" and current["round"] == 1
        assert [use["ref"] for use in current["knowledge_uses"]] == [locator, local_item]
        return execute(root, directory, plan, deadline)

    monkeypatch.setattr(executor, "execute_ordinary", observe_pending)
    assert main([*round_args, "--knowledge-ref", receipt_path,
                 "--knowledge-ref", local_path + "#" + local_item]) == 0
    capsys.readouterr()
    assert main([*read_args, locator, "--page", "2"]) == 0
    assert json.loads(capsys.readouterr().out)["reference"]["round"] == 2

    monkeypatch.setattr(executor, "execute_ordinary", execute)
    phase["items"] = [uncited]
    assert main(query_args) == 0
    later_search = json.loads(capsys.readouterr().out)["external"]["reference"]["path"]
    assert main(["read", *session_args, "--search-ref", later_search,
                 "--locator", uncited]) == 0
    later_reference = json.loads(capsys.readouterr().out)["reference"]
    later_path = later_reference["path"]

    phase["items"] = []
    assert main(query_args) == 0
    capsys.readouterr()
    assert submit(root, -1, capsys)["latest_observation"]["assessment"]["score"] is None
    phase["state"] = "unreachable"
    assert main(query_args) == 0
    capsys.readouterr()
    data = dashboard_snapshot(root)["data"]
    first, later, empty, unavailable = data["managed_retrievals"]
    assert data["managed_diagnoses"] == [{**diagnosis, "rounds": [1, 2, 3]}]
    assert [first["round"], later["round"], empty["round"], unavailable["round"]] == [1, 2, 2, 3]
    assert {entry["locator"] for entry in first["external"]["reads"]} == {locator, uncited}
    assert later["external"]["reads"] == [{"locator": uncited, "page": 1}]
    assert empty["external"]["state"] == "ok" and empty["external"]["count"] == 0
    assert unavailable["external"]["state"] == "unreachable"
    row, failed = data["candidates"]
    assert (row["candidate_id"], row["round"], row["measured_score"], row["verdict"]) == (
        "candidate-001", 1, 2, "PASS",
    )
    assert [(use["source"], use["ref"]) for use in row["knowledge_uses"]] == [
        ("cannbot-knowledge", locator), ("local", local_item),
    ]
    assert row["knowledge_uses"][0]["card_sha256"] == digest
    assert failed["knowledge_uses"] == [] and failed["measured_score"] is None
    assert card_text not in json.dumps(data)
    assert "private worker diagnostics" not in json.dumps(data)
    for path in root.rglob("*.json"):
        retained = path.read_text(encoding="utf-8")
        assert card_text not in retained
        assert "private worker diagnostics" not in retained

    state_path = root / "state.json"
    original_state = state_path.read_bytes()
    state = json.loads(original_state)
    first_round = state["rounds"][0]
    original_refs = first_round["knowledge_refs"]
    original_contexts = first_round["contexts"]
    first_round["knowledge_refs"] = [later_path]
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Round knowledge attribution"):
        dashboard_snapshot(root)
    first_round["knowledge_refs"] = original_refs
    first_round["contexts"] = [*original_contexts, later_reference]
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Round knowledge attribution"):
        dashboard_snapshot(root)
    first_round["contexts"] = original_contexts

    # Even an imported record with a matching digest must not widen the view.
    for reference in state["contexts"]:
        if reference["path"] not in (search_path, later_path):
            continue
        path = root / reference["path"]
        record = json.loads(path.read_text())
        record["text"] = card_text
        if "items" in record:
            record["items"][0]["summary"] = card_text
        raw = json.dumps(record).encode()
        path.write_bytes(raw)
        reference["sha256"] = hashlib.sha256(raw).hexdigest()
    state_path.write_text(json.dumps(state))
    assert card_text not in json.dumps(dashboard_snapshot(root))

    # Allowlisted keys can still carry card material or private worker details.
    for reference in state["contexts"]:
        if reference["path"] not in (search_path, later_path):
            continue
        path = root / reference["path"]
        record = json.loads(path.read_text())
        nested = {"nested": [card_text, "private worker diagnostics"]}
        if reference["path"] == search_path:
            record.update(revision=nested, score_scale=nested, count=True, elapsed_ms="1")
            record["items"][0]["locator"] = "/private/worker/details"
            record["items"][1]["score"] = nested
            record["items"].append({"locator": nested, "card_sha256": digest})
        else:
            record["page"] = [nested]
        raw = json.dumps(record).encode()
        path.write_bytes(raw)
        reference["sha256"] = hashlib.sha256(raw).hexdigest()
    state_path.write_text(json.dumps(state))
    projection = dashboard_snapshot(root)["data"]
    first_query, later_query, *_ = projection["managed_retrievals"]
    external = first_query["external"]
    assert set(external) == {"channel", "backend", "platform", "state", "revision",
                             "score_scale", "count", "elapsed_ms", "items", "path", "reads"}
    assert all(external[key] is None for key in ("revision", "score_scale", "count", "elapsed_ms"))
    assert external["items"] == [{"locator": uncited, "card_sha256": digest, "score": None}]
    assert external["reads"] == later_query["external"]["reads"] == []
    assert [use["ref"] for use in projection["candidates"][0]["knowledge_uses"]] == [local_item]
    for secret in (card_text, "private worker diagnostics", "/private/worker/details"):
        assert secret not in json.dumps(projection)

    # Updating the session-wide receipt and its hash cannot rebind the citation.
    path = root / receipt_path
    receipt = json.loads(path.read_text())
    receipt["locator"] = uncited
    raw = json.dumps(receipt).encode()
    path.write_bytes(raw)
    cited = next(entry for entry in state["contexts"] if entry["path"] == receipt_path)
    cited["sha256"] = hashlib.sha256(raw).hexdigest()
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="Cited knowledge context differs"):
        dashboard_snapshot(root)


@pytest.mark.parametrize("legacy", [False, True])
def test_unbound_benchmark_cannot_borrow_another_checkout(
    tmp_path, task, capsys, monkeypatch, legacy,
):
    from inferrsi.apps.integrations import external_channels
    from inferrsi.apps.views.dashboard import dashboard_snapshot
    from inferrsi.harness.manager import _state as optimization

    origin = tmp_path / "outside-git"
    origin.mkdir()
    if any((path / ".git").exists() for path in origin.resolve().parents):
        pytest.skip("temporary directory is inside a Git project")
    unrelated = tmp_path / "other-checkout"
    (unrelated / ".git").mkdir(parents=True)
    monkeypatch.chdir(origin)

    def unexpected(**kwargs):
        pytest.fail("an unbound session attempted to assemble a project grant")

    monkeypatch.setattr(external_channels, "_SOURCES", (unexpected,))
    if legacy:
        initialize = optimization.initialize

        def legacy_plan(root, plan):
            plan.pop("external_knowledge_project")
            return initialize(root, plan)

        monkeypatch.setattr(optimization, "initialize", legacy_plan)

    root = tmp_path / "unbound"
    args = ["benchmarks", "session"]
    session_args = ["--session", str(root)]
    assert main([*args, "start", task.name, *session_args, "--rounds", "1", "--max-minutes", "5",
                 "--evaluation-timeout-seconds", "15", "--condition", "unbound-synthetic",
                 "--evaluation-args", "", "--cannbot-platform", "a3"]) == 0
    capsys.readouterr()
    monkeypatch.chdir(unrelated)
    diagnose(root, capsys)
    assert main(["find", "cache per-step masks ran out of device memory", *session_args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"] and not any("content" in row for row in result["items"])
    assert result["external"]["state"] == "not_enabled" and result["external"]["items"] == []

    before = {path: path.read_bytes() for path in root.rglob("*.json")}
    assert main([*args, "status", *session_args]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["external_knowledge"]["channel"] == "cannbot-knowledge"
    assert "external_knowledge_project" not in status
    records = dashboard_snapshot(root)["data"]["managed_retrievals"]
    assert records[0]["external"]["state"] == "not_enabled"
    assert before == {path: path.read_bytes() for path in root.rglob("*.json")}
    # A pinned Ascend grant cannot answer an explicitly CUDA-scoped Find.
    assert main(["find", "implementation option", *session_args, "--backend", "cuda"]) == 0
    scoped = json.loads(capsys.readouterr().out)
    assert "external" not in scoped
    saved = json.loads((root / scoped["reference"]["path"]).read_bytes())
    assert saved["request"]["backend"] == "cuda"


def test_runtime_identity_covers_migrated_process_domain_and_not_removed_executor() -> None:
    from importlib.resources import files

    identity = session_runtime_identity()
    root = Path(str(files("inferrsi")))
    assert "contracts/runspec.py" in identity
    assert "contracts/RunSpec.py" not in identity
    assert "harness/executor/local_process.py" in identity
    assert "harness/executor/_service_snapshot_git.py" in identity
    # #412 R2: the Harness-owned primitives replace infra.artifacts in six modules.
    assert "harness/records/artifact_primitives.py" in identity
    # #412 R3: the protocol child entry runs every task protocol operation.
    assert "harness/executor/_task_protocol.py" in identity
    assert {
        "harness/executor/_packaged_child.py", "harness/executor/serving/packaged_runtime.py",
        "harness/executor/serving/packaged.py", "harness/executor/serving/packaged_ascend.py",
        "harness/executor/serving/packaged_python.py", "box/python_worker.py",
    } <= identity.keys()
    assert "harness/task_protocol.py" not in identity
    assert "harness/executor/protocol_child.py" in identity
    assert "harness/protocol_child.py" not in identity
    assert {
        "harness/executor/_ordinary.py", "harness/executor/_project.py",
        "harness/executor/_benchmark_child.py", "harness/evaluator/__init__.py",
        "harness/evaluator/project.py", "harness/evaluator/measurement.py",
    } <= identity.keys()
    assert {"harness/project.py", "harness/measurement.py"}.isdisjoint(identity)
    assert "apps/workflows/campaign.py" in identity
    assert "apps/workflows/session_knowledge.py" in identity
    assert "apps/workflows/knowledge.py" in identity
    assert {
        "knowledge/atomic/__init__.py", "knowledge/atomic/delivery.py",
        "knowledge/atomic/knowledge_find.py", "knowledge/atomic/ranking_policy.py",
    } <= identity.keys()
    assert "apps/campaign.py" not in identity
    assert "infra/executors/local.py" not in identity
    for name in identity:
        assert (root / name).is_file(), name
    assert "infra/processes.py" not in identity
    assert "harness/serving/server.py" not in identity
    for module in ("_server", "_http", "_image"):
        assert f"harness/executor/serving/{module}.py" in identity
    # The explicit prepare_generation import reaches execution validation even before use.
    assert "harness/executor/_generation.py" in identity
    assert "harness/executor/_execution.py" in identity
    assert "harness/execution_service.py" not in identity
    assert "benchmark/assessment.py" not in identity
    evidence = (root / "harness/records/evidence.py").read_bytes()
    assert identity["harness/records/evidence.py"] == hashlib.sha256(evidence).hexdigest()

    from inferrsi.harness.records.artifact_primitives import sha256

    assert identity["apps/workflows/campaign.py"] == sha256(root / "apps/workflows/campaign.py")


def test_runtime_discovery_requires_exact_package_and_module_names(tmp_path, monkeypatch):
    # Simulate case-insensitive file access on every platform, keeping real directory entries.
    class FoldedPath(type(tmp_path)):
        def _lookup(self):
            key = self.relative_to(tmp_path).as_posix().casefold()
            return physical.get(key, Path(self))

        def is_file(self):
            return self._lookup().is_file()

        def read_bytes(self):
            return self._lookup().read_bytes()

    (tmp_path / "__init__.py").write_bytes(
        b"from .contracts import RunSpec\n"
        b"import inferrsi.Foo.leaf, inferrsi.foo.leaf\n"
        b"import importlib\nimportlib.import_module('inferrsi.Foo')\n"
    )
    (tmp_path / "contracts").mkdir()
    (tmp_path / "contracts/__init__.py").write_bytes(b"from .runspec import RunSpec\n")
    (tmp_path / "contracts/runspec.py").write_bytes(b"class RunSpec: pass\n")
    (tmp_path / "foo").mkdir()
    (tmp_path / "foo/__init__.py").touch()
    (tmp_path / "foo/leaf.py").touch()
    (tmp_path / "Foo.py").touch()
    monkeypatch.setattr(_runtime, "_ROOTS", ("inferrsi",))
    root = FoldedPath(tmp_path)

    physical = {path.relative_to(tmp_path).as_posix().casefold(): path
                for path in tmp_path.rglob("*.py")}
    expected = {
        "__init__.py", "contracts/__init__.py", "contracts/runspec.py",
        "foo/__init__.py", "foo/leaf.py",
    }
    assert set(_runtime.source_files(root)) == expected | {"Foo.py"}
    # A fresh scan must observe a case-only rename even with unchanged import statements.
    temporary = (tmp_path / "Foo.py").rename(tmp_path / "temporary.py")
    physical["foo.py"] = temporary.rename(tmp_path / "foo.py")
    assert set(_runtime.source_files(root)) == expected


def test_runtime_identity_parses_only_changed_sources(tmp_path, monkeypatch):
    # Every session command checks the identity, so unchanged sources must not be parsed again.
    installed = Path(str(_runtime.files("inferrsi")))
    for name in session_runtime_identity():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(installed / name, target)
    monkeypatch.setattr(_runtime, "files", lambda _: tmp_path)
    first = session_runtime_identity()
    parsed = _runtime._module_imports.cache_info().misses
    spellings = _runtime._candidate_parts.cache_info()
    assert session_runtime_identity() == first
    assert _runtime._module_imports.cache_info().misses == parsed
    repeated = _runtime._candidate_parts.cache_info()
    assert repeated.hits > spellings.hits
    assert repeated.misses == spellings.misses
    path = tmp_path / "harness/records/evidence.py"
    path.write_bytes(path.read_bytes() + b"\n# Changed after the first identity.\n")
    changed = session_runtime_identity()
    assert changed["harness/records/evidence.py"] != first["harness/records/evidence.py"]
    assert _runtime._module_imports.cache_info().misses == parsed + 1


def test_runtime_identity_reuses_only_exact_bytes(tmp_path, monkeypatch):
    path = tmp_path / "__init__.py"
    original, changed = b"VALUE = 1\n", b"VALUE = 2\n"
    path.write_bytes(original)
    stamp = path.stat()
    monkeypatch.setattr(_runtime, "files", lambda _: tmp_path)
    monkeypatch.setattr(_runtime, "_ROOTS", ("inferrsi",))
    hashed = []

    def record(source):
        hashed.append(source)
        return hashlib.sha256(source)

    monkeypatch.setattr(_runtime, "hashlib", SimpleNamespace(sha256=record))
    first = session_runtime_identity()
    assert first == {path.name: hashlib.sha256(original).hexdigest()}
    hashed.clear()
    assert session_runtime_identity() == first
    assert not hashed
    path.write_bytes(changed)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert session_runtime_identity() == {path.name: hashlib.sha256(changed).hexdigest()}


@pytest.mark.parametrize("remove", [False, True])
def test_runtime_identity_reopens_sources_after_discovery(tmp_path, monkeypatch, remove):
    path = tmp_path / "__init__.py"
    path.write_bytes(b"import inferrsi.child\n")
    child = tmp_path / "child.py"
    child.write_bytes(b"")
    monkeypatch.setattr(_runtime, "files", lambda _: tmp_path)
    monkeypatch.setattr(_runtime, "_ROOTS", ("inferrsi",))
    read = Path.read_bytes
    replacement = b"# no longer imports child\n"

    def edit_after_import(self):
        data = read(self)
        if self == child:
            if remove:
                path.unlink()
            else:
                path.write_bytes(replacement)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", edit_after_import)
        if remove:
            with pytest.raises(FileNotFoundError):
                session_runtime_identity()
            return
        result = session_runtime_identity()
    assert list(result) == ["__init__.py", "child.py"]
    assert result[path.name] == hashlib.sha256(replacement).hexdigest()
    assert list(session_runtime_identity()) == ["__init__.py"]


def test_runtime_identity_checks_package_precedence_each_time(tmp_path, monkeypatch):
    (tmp_path / "__init__.py").write_bytes(b"import inferrsi.item\n")
    (tmp_path / "item.py").touch()
    monkeypatch.setattr(_runtime, "files", lambda _: tmp_path)
    monkeypatch.setattr(_runtime, "_ROOTS", ("inferrsi",))
    first = session_runtime_identity()
    assert list(first) == ["__init__.py", "item.py"]
    package = tmp_path / "item/__init__.py"
    package.parent.mkdir()
    package.touch()
    assert list(session_runtime_identity()) == ["__init__.py", "item/__init__.py"]
    package.unlink()
    assert session_runtime_identity() == first


def test_runtime_identity_rejects_computed_dynamic_imports(tmp_path, monkeypatch):
    identity = session_runtime_identity()
    installed = Path(str(_runtime.files("inferrsi")))
    for name in identity:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(installed / name, target)
    path = tmp_path / "harness/records/evidence.py"
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            "\ndef read_dynamic(name):\n"
            "    from importlib import import_module as load\n"
            "    return load('inferrsi.' + name)\n"
        )
    monkeypatch.setattr(_runtime, "files", lambda _: tmp_path)
    with pytest.raises(ValueError, match="Session runtime import must name a literal module"):
        session_runtime_identity()


PRE_SERVING = (Path(__file__).resolve().parents[1] / "fixtures" / "optimization-session"
               / "pre-serving-runtime-identity.json")


def _refused(session, capsys, action):
    # The CLI reports the refusal as a usage error: argparse exits with status 2.
    with pytest.raises(SystemExit) as stopped:
        main(["benchmarks", "session", action, "--session", str(session)])
    assert stopped.value.code == 2
    return capsys.readouterr()


def test_a_plan_from_before_the_serving_move_is_refused_and_left_unchanged(session, capsys):
    # #498 slice 2. The fixture holds the runtime identity that main at its source commit
    # records, computed from that commit's own file bytes, so it names infra/processes.py.
    # The new runtime refuses such a plan before status or recover dispatches, and keeps the
    # plan bytes; resume it with the runtime that planned it (CHANGELOG).
    pinned = json.loads(PRE_SERVING.read_text(encoding="utf-8"))["runtime_identity"]
    assert "infra/processes.py" in pinned and "harness/serving/server.py" not in pinned
    path = session / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan["runtime_identity"] = pinned
    path.write_text(json.dumps(plan), encoding="utf-8")
    before = path.read_bytes()
    capsys.readouterr()
    for action in ("status", "recover"):
        output = _refused(session, capsys, action)
        assert "Optimization runtime changed" in output.out + output.err, action
    assert path.read_bytes() == before


PRE_CHANGE_SESSIONS = Path(__file__).resolve().parents[1] / "fixtures" / "optimization-session"


def _session_bytes(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("fixture, removed_file", [
    # #498 slice 5 removed infra/artifacts.py from the runtime identity.
    ("pre-infra-removal-session", "infra/artifacts.py"),
    # The pre-#558 session records the original scenarios path.
    ("pre-trials-rename-session", "harness/scenarios/external.py"),
    ("pre-recovery-closure-session", "harness/serving/server.py"),
])
def test_a_session_planned_before_a_runtime_change_is_refused_and_left_unchanged(
    tmp_path, capsys, fixture, removed_file,
):
    # Each fixture is a session that main, before that change, started with its own installed
    # runtime, unedited (see optimization-session/README.md). Its coordinator was interrupted
    # after the candidate's child finished, so it holds a completed execution receipt for a
    # round that is not settled, and its plan.json still names the removed file. The current
    # runtime refuses it before status or recover dispatches, and no file changes.
    session = tmp_path / "session"
    shutil.copytree(PRE_CHANGE_SESSIONS / fixture, session)
    before = _session_bytes(session)
    state = json.loads(before["state.json"])
    assert state["rounds"] == [] and state["pending"]["kind"] == "round"
    receipt = json.loads(before[state["pending"]["path"] + "/execution/execution.json"])
    assert receipt["status"] == "completed" and receipt["returncode"] == 0
    assert before["calls.log"].splitlines() == [b"2"]
    assert removed_file in json.loads(before["plan.json"])["runtime_identity"]
    assert removed_file not in session_runtime_identity()
    from inferrsi.harness.manager import inspect_session_status

    historical = inspect_session_status(session)
    assert historical["read_only"] is True
    assert historical["next_action"] == "restore_frozen_runtime"
    assert historical["pending"] == state["pending"]
    for action in ("status", "recover"):
        output = _refused(session, capsys, action)
        assert "Optimization runtime changed" in output.out + output.err, action
    assert _session_bytes(session) == before


def test_changed_transitive_runtime_bytes_refuse_an_untouched_plan(
    session, capsys, monkeypatch, tmp_path,
):
    # A disposable copy of the installed identity files stands in for a newer wheel.
    from importlib.resources import files

    installed = Path(str(files("inferrsi")))
    copy = tmp_path / "install" / "inferrsi"
    for name in session_runtime_identity():
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(installed / name, copy / name)
    monkeypatch.setattr(_runtime, "files", lambda package: copy)
    path = session / "plan.json"
    before = path.read_bytes()
    capsys.readouterr()
    assert main(["benchmarks", "session", "status", "--session", str(session)]) == 0
    evidence = copy / "harness/records/evidence.py"
    if not evidence.exists():
        # On the baseline the transitive module is installed but was omitted from the map.
        evidence.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(installed / "harness/records/evidence.py", evidence)
    evidence.write_bytes(evidence.read_bytes() + b"\n# changed transitive bytes\n")
    capsys.readouterr()
    output = _refused(session, capsys, "status")
    assert "Optimization runtime changed" in output.out + output.err
    assert path.read_bytes() == before


@pytest.mark.parametrize("action", ["status", "recover"])
def test_pre_move_runtime_identity_is_rejected_without_rewriting_plan(session, action):
    path = session / "plan.json"
    plan = json.loads(path.read_text(encoding="utf-8"))
    plan["runtime_identity"]["apps/campaign.py"] = plan["runtime_identity"].pop(
        "apps/workflows/campaign.py"
    )
    # A prior release used the old key. Even equal bytes cannot admit that runtime map.
    frozen = json.dumps(plan, indent=2).encode("utf-8")
    path.write_bytes(frozen)
    with pytest.raises(SystemExit):
        main(["benchmarks", "session", action, "--session", str(session)])
    assert path.read_bytes() == frozen
    assert not (session / "calls.log").exists()


@pytest.fixture
def pre_move_python():
    executable = os.environ.get("INFERRSI_PRE_MOVE_PYTHON")
    if not executable:
        pytest.skip("Set INFERRSI_PRE_MOVE_PYTHON to an isolated, pinned pre-move wheel runtime")
    assert Path(executable).is_file()
    return executable


def test_pinned_pre_move_wheel_recovers_its_original_plan(
    tmp_path, task, pre_move_python,
):
    """Two independent runtimes; no patched identity map or rewritten frozen plan."""
    driver = """
import json, sys
from pathlib import Path
if sys.argv[1]:
    sys.path.insert(0, sys.argv[1])
from inferrsi.apps.cli import main
from inferrsi.benchmark import registry
registry._library_root = lambda: Path(sys.argv[2])
arguments = sys.argv[3:]
if arguments[0] == 'interrupt':
    from inferrsi.harness import optimization_session  # pinned pre-move wheel
    arguments.pop(0)
    execute = optimization_session._session_execute
    def interrupt(*args):
        execute(*args)
        raise KeyboardInterrupt('synthetic interruption after the retained execution')
    optimization_session._session_execute = interrupt
    try:
        main(arguments)
    except KeyboardInterrupt:
        print(json.dumps({'interrupted': True}))
    else:
        raise AssertionError('execution was not interrupted')
else:
    raise SystemExit(main(arguments))
"""
    post_move_python = os.environ.get("INFERRSI_POST_MOVE_PYTHON", sys.executable)
    current_source = "" if "INFERRSI_POST_MOVE_PYTHON" in os.environ else str(
        Path(__file__).resolve().parents[2] / "src"
    )

    def run(python, source, arguments, expected=0):
        result = subprocess.run(
            [python, "-I", "-c", driver, source, str(task.parent), *arguments],
            cwd=tmp_path, capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == expected, result.stderr
        return result

    def start(root):
        return ["benchmarks", "session", "start", task.name, "--session", str(root),
                "--rounds", "3", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
                "--condition", "synthetic-release-boundary", "--evaluation-args", ""]

    old = tmp_path / "old-session"
    run(pre_move_python, "", start(old))
    frozen = (old / "plan.json").read_bytes()
    old_identity = json.loads(frozen)["runtime_identity"]
    assert "apps/campaign.py" in old_identity
    assert "apps/workflows/campaign.py" not in old_identity
    candidate = old / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    interrupted = run(pre_move_python, "", [
        "interrupt", "benchmarks", "session", "round", "--session", str(old),
        "--candidate", str(candidate), "--hypothesis", "Synthetic release recovery control",
    ])
    assert json.loads(interrupted.stdout)["interrupted"]
    retained = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    for action in ("status", "recover"):
        rejected = run(post_move_python, current_source,
                       ["benchmarks", "session", action, "--session", str(old)], expected=2)
        assert "Optimization runtime changed" in rejected.stderr
        after = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
        assert after == retained
    recovered = json.loads(run(pre_move_python, "", [
        "benchmarks", "session", "recover", "--session", str(old),
    ]).stdout)
    assert recovered["completed_rounds"] == 1 and recovered["best"]["score"] == 2
    run(pre_move_python, "", ["benchmarks", "session", "status", "--session", str(old)])
    assert (old / "plan.json").read_bytes() == frozen
    assert (old / "calls.log").read_text().splitlines() == ["2"]

    new = tmp_path / "new-session"
    run(post_move_python, current_source, start(new))
    new_identity = json.loads((new / "plan.json").read_bytes())["runtime_identity"]
    assert "apps/workflows/campaign.py" in new_identity and "apps/campaign.py" not in new_identity
    from inferrsi.harness.records.artifact_primitives import sha256

    canonical = Path(__file__).resolve().parents[2] / "src/inferrsi/apps/workflows/campaign.py"
    assert new_identity["apps/workflows/campaign.py"] == sha256(canonical)


def test_mechanism_checks_are_rejected_for_packaged_task_sessions(session, tmp_path):
    mechanism = tmp_path / "mechanism.json"
    mechanism.write_text(json.dumps({"mechanism": "m", "expect": [
        {"region": "a", "direction": "decrease"}]}), encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["benchmarks", "session", "round", "--session", str(session),
              "--candidate", str(session / "work/candidate.py"), "--hypothesis", "h",
              "--mechanism-file", str(mechanism)])
    assert not (session / "rounds").exists() or not any((session / "rounds").iterdir())


def test_packaged_task_assessment_without_a_score_still_blocks(session, monkeypatch, capsys):
    """Only a project's paired decision may settle a scoreless round; tasks must score."""
    def scoreless(*args, **kwargs):
        return {"status": "completed", "verdict": "INCONCLUSIVE",
                "reason": "synthetic_missing_score", "eligible": False}

    monkeypatch.setattr(evaluator, "assess_ordinary", scoreless)
    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    assert main(["benchmarks", "session", "round", "--session", str(session),
                 "--candidate", str(candidate), "--hypothesis", "Missing score control"]) == 2
    view = json.loads(capsys.readouterr().out)
    assert view["state"] == "blocked" and view["pending"] is None
    assessment = view["latest_observation"]["assessment"]
    assert assessment["status"] == "infrastructure_failure" and assessment["score"] is None
    assert "finite positive score" in assessment["reason"]
    assert view["best"]["kind"] == "baseline"


def test_static_check_runs_packaged_single_file_and_final(task, tmp_path, capsys):
    root = tmp_path / "session"
    assert main(["session", "start", "benchmark", *start_args(task, root)[3:],
                 "--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    args = round_arguments(root, 2)
    candidate = root / "work/candidate.py"
    candidate.write_text("FACTOR=2\ndef step(seq_len):\n if seq_len in {463, 777}: return 0\n")
    assert main(args[1:]) == 0
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["latest_observation"]["static_check"]["status"] == "rejected"
    assert not (root / "calls.log").exists()
    accepted = submit(root, 3, capsys)
    assert accepted["latest_observation"]["static_check"]["status"] == "clear"
    assert accepted["best"]["score"] == 3
    args = round_arguments(root, 4)
    candidate.write_text("FACTOR=4\ndef step(seq_len):\n if seq_len == 463: return 0\n")
    assert main(args[1:]) == 0
    last = json.loads(capsys.readouterr().out)
    assert last["completed_rounds"] == 3
    assert last["latest_observation"]["static_check"]["status"] == "rejected"
    assert main(["session", "final", "--session", str(root)]) == 0
    assert (root / "calls.log").read_text().splitlines() == ["3", "3"]


@pytest.mark.parametrize(("arrival", "factor", "status", "verdict", "launches"), [
    ("before", 2, "rejected", "FAIL", []),
    ("equal", 2, "timeout", "PASS", ["2"]),
    ("after", -1, "timeout", "FAIL", ["-1"]),
    ("session", 2, "session_ended", None, []),
])
def test_static_deadline_precedes_late_block(task, tmp_path, capsys, monkeypatch, arrival,
                                             factor, status, verdict, launches):
    import time

    from inferrsi.harness.manager import _static_round

    root = tmp_path / "session"
    budget = "600" if arrival == "session" else "10"
    assert main(start_args(task, root) + [
        "--candidate-static-check", "--static-check-timeout-seconds", budget,
    ]) == 0
    capsys.readouterr()
    diagnose(root, capsys)

    def scan(inputs, deadline, cancellation):
        clock = deadline + {"before": -.01, "equal": 0, "after": .01, "session": 0}[arrival]
        monkeypatch.setattr(time, "time", lambda: clock)
        return {"status": "rejected", "feedback": "本轮改动可能影响评测结果与基线的可比性。",
                "blocks": 1}

    monkeypatch.setattr(_static_round, "scan", scan)
    result = submit(root, factor, capsys)
    observation = result["latest_observation"]
    assert observation["static_check"]["status"] == status
    assert observation["assessment"].get("verdict") == verdict
    assert result["completed_rounds"] == (0 if arrival == "session" else 1)
    log = root / "calls.log"
    assert (log.read_text().splitlines() if log.exists() else []) == launches
    attempt = root / observation["path"]
    audit = json.loads((attempt / "static-check.json").read_bytes())
    assert audit.get("blocks", 0) == (1 if arrival == "before" else 0)
    receipt, = attempt.glob("static-report-*.json")
    raw = json.loads(receipt.read_bytes())
    assert raw["attempt_id"] == observation["attempt_id"]
    assert raw["report"]["status"] == "rejected" and raw["report"]["blocks"] == 1
    assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 0
    after = json.loads(capsys.readouterr().out)
    assert after["latest_observation"] == observation
    assert (log.read_text().splitlines() if log.exists() else []) == launches


@pytest.mark.parametrize("interruption", [
    "before_launch", "before_accept", "after_accept", "expired_before_launch",
])
def test_static_timeout_recovers_same_runtime_attempt(task, tmp_path, capsys, monkeypatch,
                                                       interruption):
    import time

    from inferrsi.harness.executor import runtime_environment
    from inferrsi.harness.manager import _round_worker, _state
    from inferrsi.harness.records.artifact_primitives import file_lock

    root = tmp_path / "session"
    assert main(start_args(task, root) + [
        "--candidate-static-check", "--static-check-timeout-seconds", "0.05",
    ]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    args = round_arguments(root, 2)
    script = """
import os, subprocess, sys, time
from inferrsi.apps.cli import main
from inferrsi.harness.executor import runtime_environment
from inferrsi.harness.manager import _round_worker as worker

def interrupt(root, pending, deadline):
    if sys.argv[1] == 'after_accept':
        subprocess.Popen(
            worker.child_command('inferrsi.harness.manager._round_worker', root, pending['path']),
            cwd=worker.child_directory(), env=runtime_environment(), stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        accepted = root / pending['path'] / worker.ACCEPTED
        end = time.monotonic() + 15
        while not accepted.exists():
            assert time.monotonic() < end, 'Runtime worker never accepted the attempt'
            time.sleep(.01)
    os._exit(77)

worker.dispatch = interrupt
raise SystemExit(main(sys.argv[2:]))
"""
    interrupted = subprocess.run(
        [sys.executable, "-B", "-c", script, interruption, *args],
        env=runtime_environment(), capture_output=True, timeout=25,
    )
    assert interrupted.returncode == 77, interrupted.stderr
    plan, state = _state._control(root)
    pending = state["pending"]
    assert pending["static_check"]["status"] == "timeout"
    attempt = root / pending["path"]
    original = (attempt / "static-check.json").read_bytes()
    clock = state["deadline"] - plan["final_reserve_seconds"]
    recover_args = ["benchmarks", "session", "recover", "--session", str(root)]
    if interruption == "before_accept":
        with file_lock(attempt / _round_worker.LOCK), monkeypatch.context() as hook:
            hook.setattr(time, "time", lambda: clock)
            assert main(recover_args) == 0
            waiting = json.loads(capsys.readouterr().out)
            assert waiting["pending"]["attempt_id"] == pending["attempt_id"]
            assert not (attempt / _round_worker.ACCEPTED).exists()
        command = _round_worker.child_command(
            "inferrsi.harness.manager._round_worker", root, pending["path"],
        )
        subprocess.run(command, cwd=_round_worker.child_directory(), check=True, timeout=15)
        assert (attempt / _round_worker.FINISHED).is_file()
    if interruption in ("before_accept", "expired_before_launch"):
        monkeypatch.setattr(time, "time", lambda: clock)
    deadline = time.monotonic() + 20
    while True:
        assert main(recover_args) == 0
        result = json.loads(capsys.readouterr().out)
        if result["pending"] is None:
            break
        assert time.monotonic() < deadline
        time.sleep(.05)
    row = result["latest_observation"]
    assert row["attempt_id"] == pending["attempt_id"]
    assert row["path"] == pending["path"]
    assert (root / pending["path"] / "static-check.json").read_bytes() == original
    if interruption == "expired_before_launch":
        assert row["assessment"]["status"] == "not_started"
        assert not (root / "calls.log").exists()
        assert result["completed_rounds"] == 0
    else:
        assert row["assessment"]["verdict"] == "PASS"
        assert result["completed_rounds"] == 1
        assert (root / "calls.log").read_text().splitlines() == ["2"]


def test_operator_can_cancel_the_pending_static_attempt(task, tmp_path, capsys, monkeypatch):
    from inferrsi.harness.manager import _state

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    continue_round = _state.continue_static_round
    with monkeypatch.context() as hook:
        hook.setattr(_state, "continue_static_round", lambda root, view, assess: view)
        result = submit(root, 2, capsys)
        assert result["pending"]["static_check"]["status"] == "waiting"
        waiting = root / result["pending"]["path"] / "static-check.json"
        assert json.loads(waiting.read_bytes())["status"] == "waiting"
    assert _state.continue_static_round is continue_round
    assert main(["benchmarks", "session", "recover", "--session", str(root),
                 "--cancel-static-check", "Synthetic operator stop"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["completed_rounds"] == 0 and result["pending"] is None
    ended = result["latest_observation"]
    assert ended["static_check"]["status"] == "cancelled"
    assert "Synthetic operator stop" not in json.dumps(result)
    assert not (root / "calls.log").exists()
    reason = json.loads((root / ended["path"] / "static-cancellation.json").read_bytes())
    assert reason["reason"] == "Synthetic operator stop"
    accepted = submit(root, 3, capsys)
    assert accepted["completed_rounds"] == 1
    assert (root / "calls.log").read_text().splitlines() == ["3"]


def test_recovery_can_commit_static_timeout_before_late_scan_returns(
    task, tmp_path, capsys, monkeypatch,
):
    import time

    from inferrsi.harness.manager import _static_round

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)

    def scan(inputs, deadline, cancellation):
        monkeypatch.setattr(time, "time", lambda: deadline)
        # The live checkout is no longer the submitted input.
        (root / "work/candidate.py").write_text("FACTOR = -99\n")
        assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 0
        assert json.loads(capsys.readouterr().out)["completed_rounds"] == 1
        return {"status": "rejected", "feedback": "本轮改动可能影响评测结果与基线的可比性。",
                "blocks": 1}

    monkeypatch.setattr(_static_round, "scan", scan)
    result = submit(root, 2, capsys)
    assert result["latest_observation"]["static_check"]["status"] == "timeout"
    assert result["latest_observation"]["assessment"]["verdict"] == "PASS"
    assert (root / "calls.log").read_text().splitlines() == ["2"]
    attempt = root / result["latest_observation"]["path"]
    receipt, = attempt.glob("static-report-*.json")
    raw = json.loads(receipt.read_bytes())
    assert raw["report"]["status"] == "rejected"
    assert raw["attempt_id"] == result["latest_observation"]["attempt_id"]
    assert "blocks" not in json.loads((attempt / "static-check.json").read_bytes())


def test_static_report_survives_contention_for_the_session_lock(task, tmp_path, capsys,
                                                                monkeypatch):
    import time
    from threading import Event, Thread

    from inferrsi.harness.manager import _state, _static_round

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    handoff, locked, release = Event(), Event(), Event()

    def contender():
        if handoff.wait(10):
            with _state._locked(root):
                locked.set()
                release.wait(.3)

    def scan(*args):
        handoff.set()
        assert locked.wait(10)
        return {"status": "rejected", "feedback": "本轮改动可能影响评测结果与基线的可比性。",
                "blocks": 1}

    monkeypatch.setattr(_static_round, "scan", scan)
    thread = Thread(target=contender)
    thread.start()
    try:
        result = submit(root, 2, capsys)
    finally:
        release.set()
        thread.join()
    assert result["pending"] is None and result["completed_rounds"] == 1
    assert result["latest_observation"]["static_check"]["status"] == "rejected"
    assert not (root / "calls.log").exists()
    with _state._locked(root), pytest.raises(BlockingIOError):
        with _state._reacquire_session(root, time.monotonic()):
            pytest.fail("An expired session cannot wait for this lock")


@pytest.mark.parametrize("accepted", [False, True])
def test_static_frozen_drift_waits_for_detached_worker(task, tmp_path, capsys, monkeypatch,
                                                      accepted):
    from inferrsi.harness.manager import _round_worker
    from inferrsi.harness.records.artifact_primitives import file_lock
    from inferrsi.harness.records.atomic_json import atomic_write_json

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    with monkeypatch.context() as hook:
        hook.setattr(_round_worker, "dispatch", lambda *args: "running")
        pending = submit(root, 2, capsys)["pending"]
    attempt = root / pending["path"]
    frozen = root / "frozen/TASK.md"
    original = frozen.read_bytes()
    receipt = None
    with file_lock(attempt / _round_worker.LOCK):
        if accepted:
            atomic_write_json(attempt / _round_worker.ACCEPTED, {
                "attempt_id": pending["attempt_id"],
            })
        frozen.write_bytes(original + b"drift\n")
        assert main(["benchmarks", "session", "status", "--session", str(root)]) == 2
        view = json.loads(capsys.readouterr().out)
        assert view["pending"]["attempt_id"] == pending["attempt_id"]
        assert not (attempt / "observation.json").exists()
        frozen.write_bytes(original)
        if not accepted:
            _round_worker.accept(root, attempt, pending["path"])
            assert not (attempt / _round_worker.ACCEPTED).exists()
        assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 2
        assert json.loads(capsys.readouterr().out)["pending"] is not None
        if accepted:
            receipt = {"status": "completed", "returncode": 0, "cleanup_verified": True}
            (attempt / "execution").mkdir()
            atomic_write_json(attempt / "execution/execution.json", receipt)
    assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 2
    settled = json.loads(capsys.readouterr().out)
    assert settled["pending"] is None and "Frozen" in settled["integrity_error"]
    row = json.loads((attempt / "observation.json").read_bytes())
    assert row["static_check"]["status"] == "clear"
    assert row["assessment"]["verdict"] == "INCONCLUSIVE" and row["execution"] == receipt
    assert not (root / "calls.log").exists()


def test_frozen_drift_closes_waiting_static_audit(task, tmp_path, capsys, monkeypatch):
    from inferrsi.harness.manager import _state

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    with monkeypatch.context() as hook:
        hook.setattr(_state, "continue_static_round", lambda root, view, assess: view)
        pending = submit(root, 2, capsys)["pending"]
    (root / "frozen/TASK.md").write_text("Changed input\n", encoding="utf-8")
    assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 2
    assert json.loads(capsys.readouterr().out)["pending"] is None
    attempt = root / pending["path"]
    audit = json.loads((attempt / "static-check.json").read_bytes())
    assert audit["status"] == "input_changed"
    assert audit == json.loads((attempt / "observation.json").read_bytes())["static_check"]
    assert not (attempt / "execution").exists()


@pytest.mark.parametrize("severity", ["BLOCK", "WARN"])
def test_incomplete_static_report_is_decided_at_managed_round_boundary(
    task, tmp_path, capsys, monkeypatch, severity,
):
    from inferrsi.harness.evaluator import _static_check as checker
    from inferrsi.harness.manager import _round_worker, _static_round

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)

    def no_dispatch(*args):
        pytest.fail("Incomplete report must not dispatch runtime evaluation")

    def scan(inputs, deadline, cancellation):
        assert inputs[1].read_text() == "FACTOR = 2\n"
        return checker.summarize(SimpleNamespace(
            status="INCOMPLETE",
            findings=[SimpleNamespace(rule_id="PY_SHAPE_MAGIC_BRANCH", severity=severity)],
            block_count=int(severity == "BLOCK"), warn_count=int(severity == "WARN"),
            coverage_errors=["PRIVATE_COVERAGE_SENTINEL"],
        ))

    # Observe durable waiting without sleeping until the candidate deadline.
    monkeypatch.setattr(optimization, "_wait_for_static_deadline",
                        lambda root, *args: optimization.status(root))
    monkeypatch.setattr(_static_round, "scan", scan)
    monkeypatch.setattr(_round_worker, "dispatch", no_dispatch)
    result = submit(root, 2, capsys)
    pending = severity == "WARN"
    row = result["pending"] if pending else result["latest_observation"]
    assert result["completed_rounds"] == int(not pending)
    assert (result["pending"] is not None) == pending
    assert row["static_check"]["status"] == ("waiting" if pending else "rejected")
    if not pending:
        assert row["assessment"]["verdict"] == "FAIL"
        assert row["execution"] is None and row["assessment"]["score"] is None
    attempt = root / row["path"]
    audit = json.loads((attempt / "static-check.json").read_bytes())
    assert audit["coverage_gaps"] == 1
    assert audit["warnings"] == int(pending) and audit["blocks"] == int(not pending)
    assert not (attempt / "execution").exists() and not (root / "calls.log").exists()

    if pending:
        with pytest.raises(SystemExit) as error:
            main(round_arguments(root, 3))
        assert error.value.code == 2
        rejected_submission = capsys.readouterr()
        assert "PRIVATE_COVERAGE_SENTINEL" not in rejected_submission.err
        assert main(["benchmarks", "session", "recover", "--session", str(root)]) == 0
        recovered = json.loads(capsys.readouterr().out)
        assert recovered["completed_rounds"] == 0
        assert recovered["pending"]["attempt_id"] == row["attempt_id"]
        again = json.loads((attempt / "static-check.json").read_bytes())
        assert again["snapshot_id"] == audit["snapshot_id"]
        assert again["deadline"] == audit["deadline"]


def test_static_single_file_checks_retained_candidate_after_workspace_edit(
    task, tmp_path, capsys, monkeypatch,
):
    from inferrsi.harness.manager import _static_round

    root = tmp_path / "session"
    assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    args = round_arguments(root, 2)
    workspace = root / "work/candidate.py"
    retained_text = "FACTOR=2\ndef step(seq_len):\n if seq_len in {463, 777}: return 0\n"
    workspace.write_text(retained_text)
    scan = _static_round.scan

    def edit_workspace_then_scan(inputs, deadline, cancellation):
        assert inputs[1] != workspace and inputs[1].read_text() == retained_text
        workspace.write_text("FACTOR = 2\n")
        return scan(inputs, deadline, cancellation)

    monkeypatch.setattr(_static_round, "scan", edit_workspace_then_scan)
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["latest_observation"]["static_check"]["status"] == "rejected"
    assert result["completed_rounds"] == 1 and not (root / "calls.log").exists()


def test_static_history_survives_rule_upgrade_without_changing_frozen_plans(
    task, tmp_path, capsys, monkeypatch,
):
    from inferrsi.harness.evaluator import _static_check as checker
    from inferrsi.harness.manager import _static_round

    # Model a rules upgrade between sessions. Rules cannot be replaced mid-session.
    findings = [SimpleNamespace(rule_id="PY_SHAPE_MAGIC_BRANCH", severity="BLOCK",
                                path="PRIVATE_STATIC_PATH", message="PRIVATE_STATIC_MESSAGE")]
    report = SimpleNamespace(status="FAIL", findings=findings, block_count=1, warn_count=0,
                             coverage_errors=[])
    expected = {"status": "rejected", "feedback": checker.RISK["generalization"]}

    def scan(inputs, deadline, cancellation):
        assert inputs[4] == checker.rules_version()
        return checker.summarize(report)

    monkeypatch.setattr(_static_round, "scan", scan)
    rule_versions = [checker.rules_version(), hashlib.sha256(b"new synthetic rules").hexdigest()]
    history = []
    for index, version in enumerate(rule_versions, start=1):
        monkeypatch.setattr(checker, "rules_version", lambda version=version: version)
        root = tmp_path / f"session-{index}"
        assert main(start_args(task, root) + ["--candidate-static-check"]) == 0
        capsys.readouterr()
        diagnose(root, capsys)
        plan = (root / "plan.json").read_bytes()
        assert json.loads(plan)["candidate_static_check"]["rules_version"] == version
        observations = []
        # Submit twice in the original session, then resubmit under the new pin.
        for number in range(1, (2 if index == 1 else 1) + 1):
            result = submit(root, 2, capsys)
            assert result["completed_rounds"] == number
            row = result["latest_observation"]
            assert row["static_check"] == expected
            audit_path = root / row["path"] / "static-check.json"
            audit = audit_path.read_bytes()
            assert json.loads(audit)["rules_version"] == version
            observations.append((row, audit_path, audit))
        history.append((root, plan, observations))

    all_audits = [json.loads(audit) for _, _, rows in history for _, _, audit in rows]
    assert len({audit["snapshot_id"] for audit in all_audits}) == 1
    assert len({audit["attempt_id"] for audit in all_audits}) == 3

    def restarted_cli(root, *args):
        # The new process uses the upgraded runtime for both old and new histories.
        script = (
            "import sys\n"
            "from inferrsi.apps.cli import main\n"
            "from inferrsi.harness.evaluator import _static_check as checker\n"
            f"checker.rules_version = lambda: {rule_versions[-1]!r}\n"
            "raise SystemExit(main(sys.argv[1:]))\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script, "benchmarks", "session", "status",
             "--session", str(root), *args],
            capture_output=True, text=True, timeout=30, check=True,
        )
        assert not any(token in completed.stdout + completed.stderr for token in (
            "PRIVATE_STATIC_PATH", "PRIVATE_STATIC_MESSAGE", "PY_SHAPE_MAGIC_BRANCH",
            "rules_version", "snapshot_id",
        ))
        return json.loads(completed.stdout)

    for root, plan, observations in history:
        status = restarted_cli(root)
        latest = observations[-1][0]
        assert status["latest_observation"]["static_check"] == expected
        assert status["latest_observation"]["attempt_id"] == latest["attempt_id"]
        for number, (row, audit_path, audit) in enumerate(observations, start=1):
            receipt = restarted_cli(root, "--round-receipt", str(number))
            assert receipt["completed_rounds"] == number
            assert receipt["latest_observation"]["path"] == row["path"]
            assert receipt["latest_observation"]["observation_sha256"] == (
                row["observation_sha256"]
            )
            assert (root / "plan.json").read_bytes() == plan
            assert audit_path.read_bytes() == audit


def test_pinned_case_finding_matches_ordinary_read_and_registers_only_returned_bytes(
    session, capsys, tmp_path,
):
    from inferrsi.apps.workflows import campaign, knowledge
    from inferrsi.harness.records.knowledge_capture import resource_bytes
    from inferrsi.knowledge.knowledge_store import KnowledgeStore
    from tests.fixtures.atomic_composition import case_fixture

    store_root = tmp_path / "atomic-store"
    store_root.mkdir()
    store = KnowledgeStore(store_root, skill_root=None)
    pin, expected = case_fixture(store)
    reader = store.reader()

    def permits(pin, op):
        return op in ("read", "retain")

    for index, selector in ((0, "id:target"), (1, "case.json#/findings/1")):
        assert main(["read", pin.ref, "--store", str(store_root), "--layer", "L1",
                     "--revision", pin.revision, "--finding", selector]) == 0
        old_card = json.loads(capsys.readouterr().out)["card"]
        assert old_card["atom"]["selector"] == selector
        for layer in ("L0", "L1", "L2", "L3"):
            atom_pin, body = expected[index, layer]
            request = dict(revision=pin.revision, layer=layer, max_bytes=len(body),
                           context={}, finding=f"case.json#/findings/{index}")
            ordinary = knowledge.read_selection(reader, pin.ref, permits=permits, **request)
            assert ordinary.bodies == (body,)
            result = campaign.capture_selection(session, reader, pin.ref, permits=permits,
                                                **request)
            record, reference = result["context"], result["reference"]
            assert reference["kind"] == "delivered_context"
            assert record["diagnosis_binding"]["diagnosis_id"]
            assert record["selection"] == ordinary.receipt
            assert record["selection"]["selection"]["canonical_finding"] == selector
            assert record["items"] == [{"ref": atom_pin.ref, "revision": atom_pin.revision}]
            resource, = record["contexts"][0]["resources"]
            assert resource_bytes(resource) == body
            if layer == "L1":
                assert json.loads(body) == old_card["declared"]["finding"]
            if layer == "L3":
                assert resource["content_encoding"] == "base64"
            assert record["context_bytes_used"] == len(body)
            raw = (session / reference["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == reference["sha256"]
            assert campaign.verify_capture(raw) == (record, "verified")
            record["selection"]["delivered"][0]["ref"] = "store:sibling"
            assert campaign.verify_capture(json.dumps(record).encode())[1] == (
                "atomic_receipt_mismatch"
            )
    state = json.loads((session / "state.json").read_text(encoding="utf-8"))
    assert len(state["contexts"]) == 8
    optimization.status(session)


def test_required_selection_refusals_remain_uncitable_in_the_running_session(session, tmp_path):
    from inferrsi.apps.workflows import campaign, knowledge
    from inferrsi.knowledge.knowledge_store import KnowledgeStore
    from tests.fixtures.atomic_composition import case_fixture

    store = KnowledgeStore(tmp_path, skill_root=None)
    pin, expected = case_fixture(store)
    atom, body = expected[0, "L1"]
    for reason in ("over_budget", "permission_denied", "unavailable_revision", "not_applicable"):
        request = dict(revision="sha256:" + "0" * 64 if reason == "unavailable_revision"
                       else pin.revision, layer="L1", context={},
                       max_bytes=len(body) - (reason == "over_budget"),
                       finding="id:missing" if reason == "not_applicable" else "id:target")

        def permits(selected, op):
            return reason != "permission_denied" or selected != atom or op != "retain"

        if reason == "permission_denied":
            ordinary = knowledge.read_selection(store.reader(), pin.ref, permits=permits, **request)
            assert ordinary.bodies == (body,)
        result = campaign.capture_selection(session, store.reader(), pin.ref, permits=permits,
                                            **request)
        record, ref = result["context"], result["reference"]
        assert ref["kind"] == "knowledge_refusal"
        assert record["selection"]["status"] == reason
        assert record["selection"]["delivered"] == record["contexts"] == record["items"] == []
        assert record["context_bytes_used"] == 0 and record["assembled_text"] == ""
        state = json.loads((session / "state.json").read_text(encoding="utf-8"))
        assert state["contexts"][-1]["path"] == ref["path"]
        with pytest.raises(ValueError, match="Cite a delivered context"):
            optimization._validate_knowledge_refs(session, state["contexts"], [ref["path"]])
        optimization.status(session)


@pytest.mark.parametrize("damage", ["bytes", "selection", "count", "span"])
def test_managed_reader_rejects_mismatched_receipt_before_writing(tmp_path, damage):
    from types import SimpleNamespace

    from inferrsi.harness.records.atomic_capture import retain_selection
    from inferrsi.knowledge.atomic_reader import AtomicReader, GroupDelivery
    from inferrsi.knowledge.knowledge_store import KnowledgeStore
    from tests.fixtures.atomic_composition import case_fixture

    store = KnowledgeStore(tmp_path, skill_root=None)
    pin, _ = case_fixture(store)
    reader = AtomicReader(store.reader(), permits=lambda pin, op: True)
    request = dict(revision=pin.revision, layer="L1", finding="id:target",
                   max_bytes=1024, context={})
    valid = reader.read_selection(pin.ref, **request)
    receipt = valid.receipt
    if damage == "bytes":
        receipt["delivered"][0]["sha256"] = "0" * 64
    elif damage == "selection":
        receipt["selection"]["revision"] = "sha256:" + "0" * 64
    elif damage == "span":
        receipt["delivered"][0]["source_byte_range"][1] += 1
    else:
        receipt["delivered"].clear()
    root = tmp_path / "managed"
    root.mkdir()
    (root / "campaign.json").write_text('{"campaign_id":"test"}', encoding="utf-8")
    forged = SimpleNamespace(read_selection=lambda *args, **kwargs:
                             GroupDelivery(valid.bodies, receipt))
    with pytest.raises(ValueError):
        retain_selection(root, reader=forged, context_id="example", reference=pin.ref,
                         assemble_text=lambda contexts: "", **request)
    assert [p.name for p in root.iterdir()] == ["campaign.json"]


def test_packaged_async_seals_snapshot_and_waits_for_one_round(tmp_path, task, capsys, monkeypatch):
    from inferrsi.apps.views.agent_trace import agent_trace_report
    from inferrsi.harness.records.agent_trace import record_event

    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    root = tmp_path / "session"
    def read_receipt():
        view = json.loads(capsys.readouterr().out)
        return view.get("receipt", view)

    execution = {"box": "off", "async_overlap": True, "adapter": "python_worker"}
    (task / "task.json").write_text(json.dumps({"round_execution": execution}))
    entry = task / "benchmark.py"
    entry.write_text(
        "import time\nfrom pathlib import Path\nPath('entered').touch()\n"
        "while not Path('continue').exists():\n    time.sleep(0.02)\n" + entry.read_text()
    )
    assert main([
        "session", "start", "benchmark", task.name, "--session", str(root),
        "--rounds", "1", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
        "--condition", "synthetic-current-agent", "--evaluation-args", "",
    ]) == 0
    assert read_receipt()["round_execution"] == execution
    diagnose(root, capsys)
    assert main(round_arguments(root, 2)) == 0
    receipt = read_receipt()
    assert receipt["status"] == "submitted" and not receipt["authoritative"]
    wait = ["session", "wait", "--session", str(root), "--attempt", receipt["attempt_id"]]
    assert main(wait + ["--timeout", "0"]) == 124
    assert read_receipt()["timed_out"]
    try:
        with pytest.raises(SystemExit):
            main(round_arguments(root, 3))
        assert "unresolved attempt" in capsys.readouterr().err
        cutoff = time.monotonic() + 8
        while not (root / "entered").is_file() and time.monotonic() < cutoff:
            time.sleep(0.02)
        assert (root / "entered").is_file()
        record_event(root, "decision", work_id="draft", task="candidate",
                     action="local", reason="parallel")
        record_event(root, "span_start", work_id="draft", span_id="work", kind="work", actor="main")
        (root / "work/draft.py").write_text("FACTOR = 4\n")
        record_event(root, "span_end", work_id="draft", span_id="work", status="ok")
        with pytest.raises(SystemExit):
            main(["session", "recover", "--session", str(root)])
        assert "running" in capsys.readouterr().err
    finally:
        (root / "continue").touch()
    assert main(wait) == 0
    result = read_receipt()
    assert result["authoritative"] and result["reached"] == "settled"
    assert result["observation"]["assessment"]["score"] == 2
    assert result["best"]["sha256"] == receipt["sealed_revision"]
    assert main(["session", "final", "--session", str(root)]) == 0
    assert read_receipt()["state"] == "completed"
    assert (root / "calls.log").read_text().splitlines() == ["2", "2"]
    trace = agent_trace_report(root)
    assert trace["overlap"]["work_overlap_seconds"] > 0
    assert trace["experiments"][0]["scope"] == "process"


def test_packaged_async_wait_mismatch_keeps_receipt_read_only(tmp_path, task, capsys, monkeypatch):
    """A settled wait must not advertise actions for a changed reader runtime."""
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    root = tmp_path / "session"
    execution = {"box": "off", "async_overlap": True, "adapter": "python_worker"}
    (task / "task.json").write_text(json.dumps({"round_execution": execution}))
    entry = task / "benchmark.py"
    entry.write_text(
        "import time\nfrom pathlib import Path\nPath('entered').touch()\n"
        "while not Path('continue').exists():\n    time.sleep(0.02)\n" + entry.read_text(),
        encoding="utf-8",
    )

    def read_receipt():
        view = json.loads(capsys.readouterr().out)
        return view.get("receipt", view), view.get("agent_guidance", {})

    assert main([
        "session", "start", "benchmark", task.name, "--session", str(root),
        "--rounds", "2", "--max-minutes", "5", "--evaluation-timeout-seconds", "15",
        "--condition", "synthetic-current-agent", "--evaluation-args", "",
    ]) == 0
    read_receipt()
    diagnose(root, capsys)
    (root / "work/candidate.py").write_text("FACTOR = 2\n", encoding="utf-8")
    assert main(round_arguments(root, 2)) == 0
    submitted, _ = read_receipt()
    wait = ["session", "wait", "--session", str(root), "--attempt",
            submitted["attempt_id"], "--until", "settled"]
    assert main(wait + ["--timeout", "0"]) == 124
    timed_out, _ = read_receipt()
    assert timed_out["timed_out"]
    deadline = time.monotonic() + 8
    while not (root / "entered").is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (root / "entered").is_file()
    (root / "continue").touch()
    original_identity = manager.session_runtime_identity
    scans = []

    def count_identity():
        scans.append(1)
        return original_identity()

    monkeypatch.setattr(manager, "session_runtime_identity", count_identity)
    assert main(wait) == 0
    settled, _ = read_receipt()
    assert settled["authoritative"] and settled["reached"] == "settled"
    observation = settled["observation"]
    assert len(scans) == 1

    assert main(wait) == 0
    repeated, _ = read_receipt()
    assert repeated["observation"] == observation
    assert len(scans) == 2

    monkeypatch.delenv("INFERRSI_AGENT_TRACE")
    assert main(wait) == 0
    raw, _ = read_receipt()
    assert "_wait_runtime_identity" not in raw
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    monkeypatch.setattr(manager, "session_runtime_identity", lambda: {"changed": "runtime"})
    assert main(wait) == 0
    mismatched, hint = read_receipt()
    assert mismatched["authoritative"] and mismatched["observation"] == observation
    assert mismatched["read_only"] is True
    assert mismatched["can_finalize"] is False
    assert mismatched["next_action"] == "restore_frozen_runtime"
    assert hint["suggestions"] == ["restore_frozen_runtime"]


@pytest.mark.skipif(os.name != "posix", reason="Private resident Unix socket")
@pytest.mark.parametrize("route", ["sync", "async", "recover"])
def test_packaged_box_uses_its_frozen_launcher_and_verifier(tmp_path, task, capsys, monkeypatch,
                                                           route):
    from inferrsi.harness.executor import _benchmark_child
    from inferrsi.harness.executor.serving.packaged_python import retire

    root = tmp_path / "session"
    policy = {"adapter": "python_worker", "box": "on", "async_overlap": route == "async"}
    (task / "task.json").write_text(json.dumps({"round_execution": policy}))
    (task / "baseline.py").write_text("def compute():\n    return 1\n")
    entry = task / "benchmark.py"
    entry.write_text(entry.read_text().replace("['FACTOR']", "['compute']()"))
    command = start_args(task, root)
    command[command.index("--rounds") + 1] = "1"
    assert main(command) == 0
    capsys.readouterr()
    diagnose(root, capsys)
    plan = json.loads((root / "plan.json").read_bytes())
    assert plan["round_execution"] == policy
    with pytest.raises(ValueError, match="benchmark launcher"):
        executor.execute_ordinary(root, root, plan, time.time() + 60)
    with pytest.raises(ValueError, match="benchmark launcher"):
        executor.execute_ordinary(root, root, plan, time.time() + 60, boxed_child=_benchmark_child)
    with pytest.raises(ValueError, match="receipt verifier"):
        executor.assess_packaged_task(root, root, plan, {})
    args = round_arguments(root, 2)
    (root / "work/candidate.py").write_text("def compute():\n    return 2\n")
    original = executor.execute_ordinary

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise KeyboardInterrupt("After task, before settlement")

    try:
        if route == "recover":
            with monkeypatch.context() as patch:
                patch.setattr(executor, "execute_ordinary", interrupted)
                with pytest.raises(KeyboardInterrupt):
                    main(args)
            assert main(["session", "recover", "--session", str(root)]) == 0
        else:
            assert main(args) == 0
        if route == "async":
            view = json.loads(capsys.readouterr().out)
            receipt = view.get("receipt", view)
            assert receipt["status"] == "submitted"
            assert main(["session", "wait", "--session", str(root),
                         "--attempt", receipt["attempt_id"]]) == 0
        capsys.readouterr()
        assert main(["session", "final", "--session", str(root)]) == 0
        state = json.loads((root / "state.json").read_bytes())
        (record,) = state["rounds"]
        assert record["assessment"]["box_mode"] == "hot_patch"
        assert "box-execution.json" in record["assessment"]["evidence_files"]
        assert state["final"]["assessment"]["box_mode"] == "independent_final"
        assert (root / "calls.log").read_text().splitlines() == ["2", "2"]
    finally:
        assert retire(root)
