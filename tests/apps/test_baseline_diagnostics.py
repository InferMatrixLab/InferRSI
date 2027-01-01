"""A real managed command must deliver evidence before the first candidate exists."""

import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.records import agent_trace
from tests.apps.test_optimization_session import start_args
from tests.apps.test_optimization_session import task as task
from tests.apps.test_project_optimization import project as project
from tests.apps.test_project_optimization import start_arguments
from tests.fixtures.campaign_intake import approved_start
from tests.fixtures.search_profiler import fake_msprof as fake_msprof


def _command(capsys, args):
    assert main(args) == 0
    return json.loads(capsys.readouterr().out)


def _check_baseline(view, root, fake_msprof, metric, epoch):
    receipt = view.get("receipt", view)
    assert receipt["completed_rounds"] == 0
    if epoch is None:
        assert receipt["latest_observation"] is None
    else:
        assert receipt["latest_observation"]["kind"] == "baseline"
    assert receipt["diagnosis"] is None
    assert receipt["next_action"] == "record_bottleneck_diagnosis"
    profile = receipt["profiling"]
    assert profile["binding"]["before_round"] == 1
    assert fake_msprof.with_suffix(".log").read_text().splitlines() == [profile["capture_id"]]
    report = view["agent_guidance"]["performance_diagnostics"]
    assert report["source_sha256"] == receipt["best"]["sha256"]
    assert report["reference_epoch"] == epoch
    assert report["metric"] == metric
    assert report["focus"] == {
        "capture_id": profile["capture_id"], "coverage": profile["coverage"],
        "name": "MatMul", "calls": 2, "total_us": 20.0,
    }
    assert report["reason"] == "evidence_gap"
    assert report["savings_upper_bound"] is None
    assert "call sites" in report["next_check"]
    assert "dependencies" in report["next_check"]
    assert "fus" not in json.dumps(report).lower()
    assert not json.loads((root / "state.json").read_text()).get("diagnoses")


@pytest.mark.parametrize("trace", ["0", "1"])
def test_packaged_baseline_at_start(task, fake_msprof, tmp_path, capsys, monkeypatch, trace):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    root = tmp_path / "session"
    view = _command(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:],
                             "--profiling", "auto"])
    _check_baseline(view, root, fake_msprof, "speedup", None)
    if trace == "0":
        assert "receipt" not in view and view["state"] == "active"
    else:
        assert set(view) == {"receipt", "agent_guidance"}
    assert (root / agent_trace.FILENAME).is_file() is (trace == "1")


@pytest.mark.parametrize("trace", ["0", "1"])
def test_trace_cannot_enable_guidance(task, tmp_path, capsys, monkeypatch, trace):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "0")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", trace)
    root = tmp_path / "session"
    view = _command(capsys, ["session", "start", "benchmark", *start_args(task, root)[3:]])
    assert "receipt" not in view and "agent_guidance" not in view
    assert view["state"] == "active"
    assert not (root / agent_trace.FILENAME).exists()


@pytest.mark.parametrize("sequential", [False, True])
def test_project_waits_for_the_baseline(project, fake_msprof, capsys, monkeypatch, sequential):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    root = project[-1]
    extra = ["--profiling", "auto"]
    if sequential:
        guard = root.with_name("guard.json")
        guard.write_text(json.dumps({"max_rounds_without_refresh": 2}), encoding="utf-8")
        extra.extend(["--reference-guard", str(guard)])
    args = start_arguments(project, comparison=None if sequential else "abba", extra=extra)
    view = _command(capsys, approved_start(args, overrides={"protocol.profiling": "yes"}))
    if sequential:
        assert view["receipt"]["state"] == "needs_baseline"
        assert "performance_diagnostics" not in view["agent_guidance"]
        view = _command(capsys, ["session", "baseline", "--session", str(root)])
    else:
        assert view["receipt"]["best"]["score"] is None
    _check_baseline(view, root, fake_msprof, "metric", 0 if sequential else None)


@pytest.fixture
def baseline():
    from inferrsi.harness.profiler import search
    from inferrsi.harness.records.artifact_primitives import digest

    source = "a" * 64
    plan = {"schema_version": 4, "task_source": "project", "baseline_sha256": source,
            "selection": {"metric": "latency", "direction": "minimize"}}
    best = {"kind": "baseline", "sha256": source, "reference_epoch": 0}
    binding = search.binding({"plan_digest": digest(plan), "reference_epoch": 0, "best": best},
                             before_round=1)
    profile = {"capture_id": digest(binding), "trigger": "baseline", "binding": binding,
               "formal_evidence": False, "available": True, "coverage": "dispatch_to_first_token",
               "operators": [{"name": "Projection", "calls": 1, "total_us": 23.0}]}
    return plan, {"best": best, "reference_epoch": 0, "state": "active",
                  "remaining_search_seconds": 4,
                  "completed_rounds": 0, "round_limit": 2, "profiling": profile,
                  "next_action": "record_bottleneck_diagnosis"}


@pytest.mark.parametrize("key,value", [
    ("plan_digest", "f" * 64), ("source_sha256", "e" * 64),
    ("reference_epoch", 1), ("before_round", 2),
])
def test_mismatched_capture_cannot_supply_a_focus(baseline, key, value):
    from inferrsi.apps.cli.guidance import with_baseline
    from inferrsi.harness.records.artifact_primitives import digest

    plan, receipt = baseline
    profile = receipt["profiling"]
    valid = with_baseline("baseline", receipt, plan, None)["performance_diagnostics"]
    assert valid["focus"]["name"] == "Projection"
    assert "overlaps" in valid["next_check"]
    profile["binding"][key] = value
    profile["capture_id"] = digest(profile["binding"])
    stale = with_baseline("baseline", receipt, plan, None)["performance_diagnostics"]
    assert stale["reason"] == "stale_reference"
    assert stale["focus"] is None
    assert stale["savings_upper_bound"] is None


@pytest.mark.parametrize("present", [False, True])
def test_missing_or_unavailable_profile_requests_stage_evidence(baseline, present):
    from inferrsi.apps.cli.guidance import with_baseline

    plan, receipt = baseline
    profile = receipt.pop("profiling")
    if present:
        profile.pop("operators")
        receipt["profiling"] = dict(profile, available=False)
    view = with_baseline("baseline", receipt, plan, None)["performance_diagnostics"]
    assert view["reason"] == "evidence_gap"
    assert view["direction"] == "minimize"
    assert view["focus"] is None and "stage times" in view["next_check"]


@pytest.mark.parametrize("change", [
    {"remaining_search_seconds": 0}, {"pending": {"kind": "round"}}, {"completed_rounds": 1},
    {"progress": {}}, {"state": "needs_baseline"}, {"read_only": True},
])
def test_unavailable_baseline_preserves_the_original_hint(baseline, change):
    from inferrsi.apps.cli.guidance import with_baseline

    plan, receipt = baseline
    original = {"suggestions": ["old"]}
    assert with_baseline("baseline", {**receipt, **change}, plan, original) is original


def test_diagnostic_failure_or_other_surface_is_inert(baseline, monkeypatch, tmp_path):
    from inferrsi.apps.cli.guidance import present, with_baseline
    from inferrsi.optimization import performance

    plan, receipt = baseline
    for action in ("status", "wait", "round", "final"):
        assert with_baseline(action, receipt, plan, None) is None
    for change in ({"condition": "plain"}, {"schema_version": 1}, {"task_source": "other"}):
        assert with_baseline("baseline", receipt, {**plan, **change}, None) is None

    def unavailable(_report):
        raise RuntimeError("Optional diagnostic failed")

    before = json.dumps(receipt)
    monkeypatch.setattr(performance, "diagnose", unavailable)
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert present(tmp_path, receipt, action="baseline") is receipt
    original = {"suggestions": ["old"]}
    assert with_baseline("baseline", receipt, plan, original) is original
    assert json.dumps(receipt) == before
