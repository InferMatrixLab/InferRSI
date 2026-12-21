import json

import pytest

from inferrsi.apps.views.task_profile import MAX_OPERATIONS, append_operation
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


def test_session_history_round_trip_is_relative_and_never_counts_requests():
    t0 = 2**54 + 11  # Subtract integer timestamps before converting to milliseconds.
    first = append_operation(None, action="start", start_ns=t0, end_ns=t0 + 1)
    history = json.loads(json.dumps(first["history"]))
    second = append_operation(history, action="round", start_ns=t0 + 1_000_001,
                              end_ns=t0 + 3_000_001)
    assert history == first["history"] and len(history["operations"]) == 1
    assert second["history"]["gap"] is None
    result = project(second)
    assert result["duration_ms"] == 3.000001
    assert result["task_id"] == "session-commands" and result["source"] == "measured"
    assert "history" not in result and str(t0) not in json.dumps(result)
    for doc in (second, result):
        assert doc["allowed_use"] == "review_only" and doc["eligible_for_evolver"] is False
    assert [s["component"] for s in result["spans"]] == ["start", "round"]
    assert result["spans"][0]["end_ms"] == 0.000001
    assert all(s["parent"] is None and s["group"] == "Other" and s["kind"] == "other"
               for s in result["spans"])
    window = result["windows"][0]
    assert window["allocation_ms"] == pytest.approx({"Other": 2.000001, "unknown": 1})
    assert window["requests"]["all"]["count"] == 0


@pytest.mark.parametrize("change", [
    {"action": "unsafe private-sentinel"}, {"action": []}, {"start_ns": -1},
    {"start_ns": False}, {"end_ns": 1.5}, {"end_ns": 2**63}, {"start_ns": 2},
])
def test_new_command_rejects_bad_intervals_and_history_is_never_echoed(change):
    invalid = {"action": "find", "start_ns": 1, "end_ns": 2, **change}
    with pytest.raises(ValueError, match="Invalid CLI action"):
        append_operation(None, **invalid)
    current = append_operation({"operations": [invalid], "gap": None},
                               action="read", start_ns=3, end_ns=4)
    assert current["history"]["gap"] == "invalid_history"
    assert len(current["spans"]) == 1 and "private-sentinel" not in json.dumps(current)


@pytest.mark.parametrize("bad", [
    {"operations": [], "gap": None},
    {"operations": [{"action": "find", "start_ns": 1, "end_ns": 2}], "gap": "private-sentinel"},
    {"operations": [{"action": "find", "start_ns": 1, "end_ns": 2, "label": "private-sentinel"}],
     "gap": None},
    {"operations": [], "gap": [], "source": "private-sentinel"},
])
def test_command_history_rejects_text_extensions(bad):
    current = append_operation(bad, action="assist", start_ns=3, end_ns=4)
    assert current["history"]["gap"] == "invalid_history"
    assert "private-sentinel" not in json.dumps(current)


@pytest.mark.parametrize(("start", "end"), [(1, 2), (15, 25), (2**62, 2**62 + 1)])
def test_command_clock_discontinuity_keeps_only_new_interval(start, end):
    first = append_operation(None, action="baseline", start_ns=10, end_ns=20)
    current = append_operation(first["history"], action="diagnose", start_ns=start, end_ns=end)
    assert current["history"]["gap"] == "clock_discontinuity"
    assert project(current)["duration_ms"] == (end - start) / 1e6
    assert len(current["spans"]) == 1 and current["spans"][0]["start_ms"] == 0


def test_bound_command_history_preserves_a_gap_and_rebases_the_window():
    rows = [{"action": "round", "start_ns": i, "end_ns": i + 1}
            for i in range(MAX_OPERATIONS)]
    current = append_operation({"operations": rows, "gap": None}, action="final",
                               start_ns=MAX_OPERATIONS, end_ns=MAX_OPERATIONS + 1)
    assert len(current["spans"]) == MAX_OPERATIONS
    assert current["history"]["operations"][0] == rows[1]
    assert current["history"]["gap"] == "history_limit"
    assert project(current)["duration_ms"] == MAX_OPERATIONS / 1e6
