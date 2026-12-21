import json

import pytest

from tools.evidence.task_profile import project, read_profile


def span(name, start, end, group="Experiment", parent=None, kind="other", **extra):
    return {"id": name, "component": name, "label": name, "group": group, "parent": parent,
            "kind": kind, "round": "R1", "start_ms": start, "end_ms": end, **extra}


def profile(*spans, duration=100):
    return {"task_id": "task", "label": "Task", "source": "simulated", "duration_ms": duration,
            "spans": list(spans)}


def test_parallel_siblings_and_nested_request_conserve_wall_time():
    doc = profile(
        span("session", 10, 70, "Harness"),
        span("plan", 20, 45, "Agent", "session"),
        span("lookup", 30, 50, "Knowledge", "session"),
        span("measure", 50, 60, parent="session", kind="performance"),
        span("http", 52, 59, parent="measure", kind="request"),
        span("wrap", 80, 90, "Agent", round="R2"),
    )
    total, first, second = project(doc)["windows"]
    assert [w["round"] for w in (total, first, second)] == [None, "R1", "R2"]
    assert first["allocation_ms"] == {
        "Harness": 20, "Agent": 10, "Knowledge": 5, "overlap": 15, "Experiment": 10,
    }
    assert second["allocation_ms"] == {"Agent": 10}
    assert total["allocation_ms"] == {**first["allocation_ms"], "Agent": 20, "unknown": 30}
    for window in (total, first, second):
        assert sum(window["allocation_ms"].values()) == window["end_ms"] - window["start_ms"]
    lanes = {s["component"]: (s["active_ms"], s["self_ms"]) for s in total["lanes"]}
    assert lanes["session"] == (60, 20)
    assert lanes["measure"] == (10, 3) and lanes["http"] == (7, 7)
    assert total["groups_ms"]["Experiment"] == 10
    assert total["phase_self_ms"]["performance"] == 3 and total["phase_self_ms"]["request"] == 7
    assert first["requests"]["all"] == first["requests"]["performance"]
    assert first["requests"]["all"]["count"] == 1
    assert second["requests"]["all"]["p99"] is None


def test_nearest_rank_counts_every_call_but_coalesces_component_time():
    doc = profile(
        span("benchmark", 0, 110, kind="performance"),
        *(span(str(i), 0, i, parent="benchmark", kind="request", component="http")
          for i in range(110, 0, -1)),
        span("warm", 110, 230, kind="warmup", round="R2"),
        span("cold", 110, 230, parent="warm", kind="request", component="http", round="R2"),
        duration=230,
    )
    total, first, second = project(doc)["windows"]
    assert total["requests"]["performance"] == first["requests"]["all"] == {
        "count": 110, "p50": 55, "p95": 105, "p99": 109, "max": 110,
    }
    assert total["requests"]["all"]["p50"] == 56
    assert second["requests"]["warmup"]["max"] == 120
    lane = next(lane for lane in first["lanes"] if lane["component"] == "http")
    assert lane["count"] == 110 and lane["active_ms"] == lane["self_ms"] == 110


@pytest.mark.parametrize("change", [
    {"round": "R2"}, {"parent": "missing"}, {"id": "root"}, {"end_ms": 81}, {"start_ms": 9},
    {"start_ms": -1}, {"start_ms": 40}, {"end_ms": float("nan")}, {"end_ms": float("inf")},
    {"start_ms": True}, {"group": "unknown"}, {"kind": "secret"}, {"component": []},
    {"label": "line\nbreak"}, {"round": None}, {"parent": False},
])
def test_invalid_child_rejected(change):
    with pytest.raises(ValueError):
        project(profile(span("root", 10, 80), {**span("child", 20, 40, parent="root"), **change}))


def test_missing_timestamp_and_equal_bounds_cycle_rejected():
    incomplete = span("attempt", 0, 1)
    del incomplete["end_ms"]
    with pytest.raises(ValueError):
        project(profile(incomplete))
    with pytest.raises(ValueError):
        project(profile(span("x", 0, 1, parent="y"), span("y", 0, 1, parent="x")))


@pytest.mark.parametrize("source", ["measured", "simulated"])
def test_private_fields_and_evolver_flags_do_not_survive_import(tmp_path, source):
    doc = profile(span("agent", 0, 5, "Agent", prompt="private-sentinel"))
    doc.update(source=source, host="private-sentinel", eligible_for_evolver=True)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = read_profile(path)
    assert result["source"] == source and result["allowed_use"] == "review_only"
    assert result["eligible_for_evolver"] is False
    assert "private-sentinel" not in json.dumps(result)


def test_request_cannot_be_nested_in_request():
    with pytest.raises(ValueError, match="request"):
        project(profile(span("a", 0, 12, kind="request"),
                        span("b", 1, 8, kind="request", parent="a")))


def test_stage_boundary_rolls_nested_work_into_experiment_only_in_stage_view():
    doc = profile(
        span("executor", 0, 90, "Harness"),
        span("benchmark", 10, 80, parent="executor", kind="performance"),
        span("request", 15, 65, parent="benchmark", kind="request"),
        span("find", 25, 55, "Knowledge", parent="request"),
    )
    out = project(doc)
    window = out["windows"][0]
    assert window["stage_ms"] == {"Experiment": 70, "Harness": 20, "unknown": 10}
    assert window["allocation_ms"] == {
        "Experiment": 40, "Knowledge": 30, "Harness": 20, "unknown": 10,
    }
    assert "_stage_root" not in json.dumps(out)


def test_simulation_keeps_rounds_and_tail_separate_from_measured_inputs():
    from tests.fixtures.task_profile_demo import simulated_profile

    result = project(simulated_profile())
    assert result["source"] == "simulated" and not result["eligible_for_evolver"]
    task, baseline, first, second, third, final = result["windows"]
    for window in result["windows"]:
        wall = window["end_ms"] - window["start_ms"]
        assert sum(window["stage_ms"].values()) == wall
        assert sum(window["allocation_ms"].values()) == wall
    assert task["stage_ms"]["overlap"] > 0 and task["stage_ms"]["unknown"] > 0
    assert baseline["requests"]["all"]["count"] == 20
    assert final["requests"]["all"]["count"] == 40
    assert task["requests"]["all"]["count"] == 120
    assert second["requests"]["performance"]["max"] > max(
        w["requests"]["performance"]["max"] for w in (first, third)
    )
