"""Only the Harness selects profiling boundaries and interprets diagnostic evidence."""

import json
import sqlite3
import time

import pytest

from inferrsi.harness.manager import _search_profile as manager
from inferrsi.harness.profiler import search, search_evidence
from inferrsi.harness.records.artifact_primitives import digest


def test_adaptive_decisions_follow_retained_progress_and_stall_resets():
    policy = search.freeze("auto")["search_profiling"]
    history = []
    assert search.decide(policy, history) == "baseline"

    def settle(score, previous, *, captured=False):
        history.append({"score": score, "best_score_before": previous, "captured": captured,
                        "outcome": "adopted" if score > previous else "not_better_than_best"})
        return search.decide(policy, history)

    assert settle(1.25, 1, captured=True) == "advance"
    assert settle(1.26, 1.25, captured=True) is None
    assert search.decide(policy, history, requested=True) == "requested"
    assert settle(1.5, 1.26) == "advance"
    assert settle(1.3, 1.5, captured=True) is None
    assert settle(1.2, 1.5) is None
    assert settle(1.1, 1.5) == "stalled"
    assert settle(1.0, 1.5, captured=True) is None
    assert settle(1.0, 1.5, captured=True) is None
    assert settle(1.0, 1.5) is None
    assert search.decide({**policy, "mode": "off"}, [], requested=True) is None
    assert search.decide({**policy, "mode": "first"}, history, requested=True) is None
    assert search.decide({**policy, "mode": "each"}, history) == "each"


@pytest.mark.parametrize("direction", [1, -1])
def test_gain_uses_refreshed_initial_score_across_inconclusive_rounds(direction):
    policy = search.freeze("auto")["search_profiling"]
    rows = []

    def add(before, after, *, captured, inconclusive=False):
        rows.append({"initial_score": 13, "best_score_before": 13 + direction * before,
                     "score": 13 + direction * after, "captured": captured,
                     "outcome": "not_eligible" if inconclusive else "adopted",
                     "inconclusive": inconclusive})
        return search.decide(policy, rows)

    assert add(2, 2, captured=True, inconclusive=True) is None
    assert add(2, 4, captured=False) == "advance"
    assert add(4, 4, captured=True, inconclusive=True) is None
    assert add(4, 6, captured=False) is None
    assert add(6, 8, captured=False) == "advance"


@pytest.mark.parametrize("initial", [10, 0, -2])
def test_late_initial_score_does_not_overwrite_a_capture_or_replay_baseline(initial):
    policy = search.freeze("auto")["search_profiling"]
    anchor = initial + 2
    rows = [{"initial_score": None, "best_score_before": anchor, "captured": True,
             "inconclusive": True}]
    assert search.decide(policy, rows) is None
    rows.append({"initial_score": initial, "best_score_before": anchor, "captured": False,
                 "score": initial + 2.5, "outcome": "adopted"})
    assert search.decide(policy, rows) == "advance"
    rows.append({"initial_score": initial, "best_score_before": initial + 2.5, "captured": False,
                 "score": initial + 3, "outcome": "adopted"})
    assert search.decide(policy, rows) is None
    rows[-1]["score"] = initial + 4
    assert search.decide(policy, rows) == "advance"


def test_only_available_captures_reset_the_stall_interval():
    policy = search.freeze("auto")["search_profiling"]
    rows = []
    for index in range(1, 10):
        # R4 and R5 are inconclusive after the first stall. The collector was unavailable
        # at R4 and on a separate request at R6. Neither consumes a new stall interval.
        rows.append({"outcome": "not_eligible", "inconclusive": index in (4, 5),
                     "score": None, "best_score_before": 10, "captured": index == 1})
        assert search.decide(policy, rows) == ("stalled" if index in (3, 8) else None)
    rows[6]["captured"] = True
    assert search.decide(policy, rows[:-1]) is None
    assert search.decide(policy, rows) == "stalled"
    rows[3]["captured"] = True
    assert search.decide(policy, rows[:4]) is None
    assert search.decide(policy, rows[:4], requested=True) == "requested"


def test_verify_issued_and_pending_boundaries_without_trusting_future_receipts():
    plan = {**search.freeze("each"), "baseline_sha256": "a" * 64, "round_limit": 3}
    state = {"rounds": [], "plan_digest": digest(plan), "best": {"sha256": "a" * 64}}

    def receipt(trigger):
        key = search.binding(state)
        return {"binding": key, "trigger": trigger, "capture_id": digest(key),
                "formal_evidence": False, "available": False, "reason": "msprof_unavailable"}

    first = receipt("baseline")
    state["rounds"].append({
        "kind": "round", "assessment": {"verdict": "INCONCLUSIVE"},
        "selection": {"outcome": "interrupted", "score": None, "best_score_before": 10},
        "best_after": state["best"],
    })
    state["search_profiles"] = [first]
    assert search.verified_schedule(plan, state)
    for invalid in (None, {}, {"kind": "refresh"}, {"kind": "baseline"}):
        assert not search.verified_schedule(plan, {**state, "rounds": [invalid]})
    state["pending"] = {"kind": "round"}
    assert not search.verified_schedule(plan, state)
    second = receipt("each")
    state["search_profiles"].append(second)
    assert search.verified_schedule(plan, state)
    for number in (True, 1, 3):
        pending = {"kind": "round", "round_number": number}
        assert not search.verified_schedule(plan, {**state, "pending": pending})
    for field, value in (("source_sha256", "b" * 64), ("plan_digest", "c" * 64),
                         ("schema_version", True), ("reference_epoch", 0), ("before_round", 3)):
        wrong = {**second["binding"], field: value}
        rebound = {**second, "binding": wrong, "capture_id": digest(wrong)}
        assert not search.verified_schedule(plan, {**state, "search_profiles": [first, rebound]})
    for bad in (None, {**second, "binding": None}, {**second, "operators": []},
                {**second, "trigger": "baseline"}, {**second, "capture_id": "x"},
                {k: v for k, v in second.items() if k != "available"}):
        assert not search.verified_schedule(plan, {**state, "search_profiles": [first, bad]})
    assert not search.verified_schedule(plan, {**state, "search_profiles": [first, second, second]})
    assert not search.verified_schedule({**plan, "round_limit": 4}, state)
    unknown = {**plan["search_profiling"], "version": 3}
    assert not search.verified_schedule({**plan, "search_profiling": unknown}, state)
    assert search.verified_schedule(plan, {**state, "pending": {"kind": "final"}})


def test_profile_uses_existing_vendor_decoder_and_sanitizes_feedback(tmp_path):
    trace = [
        {"ph": "M", "name": "process_name", "pid": 12, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "name": "MatMul", "pid": 12, "tid": 2, "ts": 10, "dur": 5},
        {"ph": "X", "name": "HCCL_Reduce", "pid": 12, "tid": 2, "ts": 18, "dur": 3},
    ]
    (tmp_path / "msprof_device.json").write_text(json.dumps(trace))
    receipt = search_evidence.summarize(tmp_path, "msprof")
    assert receipt["decoder"] == "msprof-search-v2" and receipt["omitted_operator_names"] == 0
    assert receipt["operators"] == [
        {"name": "MatMul", "calls": 1, "total_us": 5},
        {"name": "HCCL_Reduce", "calls": 1, "total_us": 3},
    ]
    (tmp_path / "msprof_device.json").unlink()
    path = tmp_path / "op_summary.csv"
    path.write_text("Op Name,Task Duration(us)\n/private/input,9\n")
    csv = search_evidence.summarize(tmp_path, "msprof")
    assert csv["decoder"] == "msprof-op-summary-csv-v1" and "omitted_operator_names" not in csv
    assert csv["operators"][0]["name"] == "other"
    path.write_text("Op Name,Task Duration(us)\nOp,nan\n")
    with pytest.raises(ValueError, match="timing"):
        search_evidence.summarize(tmp_path, "msprof")


def test_msprof_self_time_is_local_to_each_member(tmp_path):
    outer = {"ph": "X", "cat": "kernel", "name": "Outer", "pid": 1, "tid": 2, "ts": 0, "dur": 100}
    inner = dict(outer, name="Inner", ts=30, dur=20)
    first = tmp_path / "msprof_a.json"
    first.write_text(json.dumps([outer, inner]))
    assert search_evidence.summarize(tmp_path, "msprof")["operators"] == [
        {"name": "Outer", "calls": 1, "total_us": 80},
        {"name": "Inner", "calls": 1, "total_us": 20},
    ]
    first.write_text(json.dumps([outer]))
    (tmp_path / "msprof_b.json").write_text(json.dumps([inner]))
    (tmp_path / "msprof_c.json").write_text(json.dumps([outer]))
    assert search_evidence.summarize(tmp_path, "msprof")["operators"] == [
        {"name": "Outer", "calls": 2, "total_us": 200},
        {"name": "Inner", "calls": 1, "total_us": 20},
    ]


def test_msprof_rounds_fractional_contributions_once_across_lanes_and_files(tmp_path):
    event = {"ph": "X", "cat": "kernel", "name": "A", "pid": 1, "ts": 0}
    events = [dict(event, tid=i, dur=d) for i, d in enumerate((1.0, 2**-53, 2**-53))]
    for parts in ([events], [[e] for e in events], [[e] for e in reversed(events)]):
        for i, part in enumerate(parts):
            (tmp_path / f"msprof_{i}.json").write_text(json.dumps(part))
        assert search_evidence.summarize(tmp_path, "msprof")["operators"] == [
            {"name": "A", "calls": 3, "total_us": 1.0 + 2**-52},
        ]


def test_msprof_rejects_excessive_json_nesting_as_unavailable(tmp_path):
    (tmp_path / "msprof_bad.json").write_text("[" * 20_000 + "]" * 20_000)
    with pytest.raises(ValueError):
        search_evidence.summarize(tmp_path, "msprof")


def test_msprof_limits_distinct_sanitized_names_across_members(tmp_path, monkeypatch):
    monkeypatch.setattr(search_evidence, "_MAX_NAMES", 2)
    event = {"ph": "X", "cat": "kernel", "name": "A", "pid": 1, "tid": 2, "ts": 0, "dur": 1}
    (tmp_path / "msprof_a.json").write_text(json.dumps([event, dict(event, name="a/b", ts=1)]))
    second = tmp_path / "msprof_b.json"
    second.write_text(json.dumps([dict(event, name="other"), dict(event, name="b c", ts=1)]))
    assert search_evidence.summarize(tmp_path, "msprof")["operators"] == [
        {"name": "other", "calls": 3, "total_us": 3},
        {"name": "A", "calls": 1, "total_us": 1},
    ]
    second.write_text(json.dumps([dict(event, name="B")]))
    with pytest.raises(ValueError, match="Too many"):
        search_evidence.summarize(tmp_path, "msprof")


def test_search_capture_reader_preserves_legacy_and_checks_new_receipts(tmp_path):
    path = tmp_path / "capture.json"
    legacy = {"available": True, "backend": "msprof", "decoder": "msprof-tar-v1",
              "raw_sha256": "a" * 64, "operators": [
                  {"name": "Zed", "calls": 1, "total_us": 1},
                  {"name": "Alpha", "calls": 1, "total_us": 1},
              ]}
    original = json.dumps(legacy).encode()
    path.write_bytes(original)
    assert search_evidence.read_capture(path) == legacy and path.read_bytes() == original
    rows = [{"name": f"Op{i:02}", "calls": 1, "total_us": 1} for i in range(16)]
    current = dict(legacy, decoder="msprof-search-v2", operators=rows)
    full = dict(current, omitted_operator_names=65_536 - 16)
    path.write_text(json.dumps(full))
    assert search_evidence.read_capture(path) == full
    for bad in (
        current, dict(legacy, omitted_operator_names=0),
        *(dict(current, omitted_operator_names=x) for x in (True, 1.0, -1, 65_521, None, "1")),
        dict(full, operators=rows[:15]), dict(full, operators=rows[::-1]),
        dict(full, operators=rows[:1] * 16), dict(full, extra="untrusted"),
        dict(full, operators=[dict(rows[0], calls=True), *rows[1:]]),
        dict(full, operators=[dict(rows[0], name="a/b"), *rows[1:]]),
    ):
        path.write_text(json.dumps(bad))
        assert search_evidence.read_capture(path) == {
            "available": False, "reason": "invalid_diagnostic_output",
        }


@pytest.mark.parametrize("unknown", ["nested", "box-intent", "box-release"])
def test_outer_timeout_cannot_clear_unconfirmed_nested_or_device_work(tmp_path, unknown):
    from inferrsi.harness.executor.launch_records import LaunchRecord
    from inferrsi.harness.executor.search_profile import _require_cleanup

    launch = LaunchRecord(tmp_path / "launch-profile.json", ["diagnostic"])
    launch.ended({"pid": None, "process_group_id": None, "started_at": None, "ended_at": None,
                  "status": "timeout", "domain_empty": None}, spawned=False)
    execution = {"status": "timeout", "cleanup_verified": True}
    _require_cleanup(tmp_path, execution, {}, "hash")
    if unknown == "nested":
        (tmp_path / "execution").mkdir()
        LaunchRecord(tmp_path / "execution/launch-nested-0001.json", ["worker"])
    elif unknown == "box-intent":
        (tmp_path / "box-inflight.json").write_text("{}")
    else:
        (tmp_path / "box-execution.json").write_text(json.dumps({
            "mode": "diagnostic", "candidate_sha256": "hash", "cleanup_verified": False,
        }))
    with pytest.raises(ValueError, match="Unconfirmed diagnostic"):
        _require_cleanup(tmp_path, execution, {}, "hash")


def test_missing_collector_is_explicit_and_launch_free(tmp_path, monkeypatch):
    from inferrsi.harness.executor.search_profile import replay

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    result = replay(tmp_path, tmp_path, {"evaluation_prefix": []}, None, None, time.monotonic() + 1)
    assert result == {"available": False, "reason": "msprof_unavailable"}
    assert not list(tmp_path.iterdir())


def test_cuda_export_uses_nsys_decoder(tmp_path):
    with sqlite3.connect(tmp_path / "report.sqlite") as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            INSERT INTO StringIds VALUES (1,'gemm');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL
                (start INTEGER,end INTEGER,globalPid INTEGER,streamId INTEGER,deviceId INTEGER,
                 shortName INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000,5500,123,2,0,1);
        """)
    item = search_evidence.summarize(tmp_path, "nsys")
    assert item["decoder"] == "nsys-sqlite-v2" and "omitted_operator_names" not in item
    assert item["operators"] == [{"name": "gemm", "calls": 1, "total_us": 4.5}]


def test_profile_never_uses_final_reserve_or_runs_on_pending_or_terminal(tmp_path):
    plan = {**search.freeze("each"), "final_reserve_seconds": 120, "round_limit": 2,
            "evaluation_prefix": ["unused"], "evaluation_timeout_seconds": 600,
            "baseline_sha256": "a" * 64}
    state = {"state": "active", "rounds": [], "best": {"path": "source", "sha256": "a" * 64},
             "plan_digest": "b" * 64, "deadline": time.time() + 30}
    (tmp_path / "source").write_text("retained")
    for update in (
        {"state": "completed"}, {"pending": {"kind": "round"}}, {"rounds": [{}, {}]},
        {"cleanup_unconfirmed": {"stage": "l1_probe"}}, {"reference_block_reason": "stale"},
    ):
        with pytest.raises(ValueError, match="eligible"):
            manager.capture(tmp_path, plan, {**state, **update}, requested=True)
    item = manager.request(tmp_path, plan, state, completed=0)["profiling"]
    assert not item["available"] and item["reason"] == "budget_exhausted"
    assert manager.request(tmp_path, plan, state, completed=0)["profiling"] == item
    with pytest.raises(ValueError, match="settled rounds"):
        manager.request(tmp_path, plan, state, completed=1)
    with pytest.raises(ValueError, match="receipt changed"):
        manager.check(tmp_path, plan, {**state, "plan_digest": "c" * 64})
    # A second source at this slot must fail before a new receipt is written.
    other = {**state, "best": {**state["best"], "sha256": "d" * 64}}
    with pytest.raises(ValueError, match="receipt changed"):
        manager.request(tmp_path, plan, other, completed=0)
    assert not search.directory(tmp_path, search.binding(other)).exists()
    path = search.directory(tmp_path, item["binding"]) / "receipt.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="receipt changed"):
        manager.check(tmp_path, plan, state)
    (path.parent.parent / "inflight.json").touch()
    with pytest.raises(ValueError, match="cleanup unconfirmed"):
        manager.check(tmp_path, plan, state)
