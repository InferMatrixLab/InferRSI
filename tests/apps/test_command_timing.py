"""Managed command timing survives disabled, lost or failed view publication."""

import json
import re

import pytest

from inferrsi.apps import cli
from inferrsi.apps.storage.artifacts import file_lock
from inferrsi.apps.views import trace_review
from inferrsi.apps.views.dashboard import dashboard_snapshot
from inferrsi.apps.views.task_profile import MAX_OPERATIONS
from inferrsi.apps.workflows import command_timing as timing
from tests.apps.test_optimization_session import start_args
from tests.apps.test_optimization_session import task as task
from tests.apps.test_session_trace_artifacts import _cli, _review, _snapshot
from tests.fixtures.diagnosis import diagnosis_args
from tools.evidence.trace_view import _session_case


@pytest.fixture
def root(tmp_path, task, capsys, monkeypatch):
    monkeypatch.setenv("INFERRSI_AUTO_TRACE", "0")
    session = tmp_path / "session"
    _cli(capsys, start_args(task, session))
    return session


def _native(root):
    case, = dashboard_snapshot(root)["case_review"]["cases"]
    return case


def _operations(root):
    return [row for segment in timing.read(root)[0]
            for row in segment["history"]["operations"]]


def test_disabled_refresh_records_once_and_manual_views_do_not_write(root, capsys, monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    monkeypatch.setenv("INFERRSI_AGENT_TRACE", "1")
    result, err = _cli(capsys, diagnosis_args(root, "session"))
    assert result["diagnosis"] and "dashboard.html" not in err
    assert [row["action"] for row in _operations(root)] == ["start", "diagnose"]
    before = _snapshot(root)
    case = _native(root)
    assert _session_case(root) == case
    assert [s["component"] for s in case["profile"]["spans"]] == ["start", "diagnose"]
    output = root.parent / "manual.html"
    _cli(capsys, ["dashboard", "--input", str(root), "--output", str(output)])
    embedded = re.search(r'id="trace-data"[^>]*>(.*?)</script>', output.read_text(), re.S)
    assert json.loads(embedded[1])["cases"] == [case]
    assert before == _snapshot(root) and not (root / "trace").exists()
    monkeypatch.delenv("INFERRSI_AGENT_TRACE")
    _cli(capsys, ["session", "status", "--session", str(root)])
    with pytest.raises(SystemExit):
        cli.main(["session", "diagnose", "--session", str(root), "--bottleneck", "No evidence"])
    assert before[timing.FILENAME] == _snapshot(root)[timing.FILENAME]


def test_removing_generated_files_keeps_the_entire_profile(root, capsys, monkeypatch):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    _cli(capsys, diagnosis_args(root, "session"))
    _review(root)
    case = _native(root)
    (root / "trace").rename(root.parent / "old-view")
    assert _native(root) == _session_case(root) == case
    trace_review.refresh(root, "diagnose")
    _review(root)
    assert _native(root) == case and len(_operations(root)) == 2


@pytest.mark.parametrize("middle", [3, 6])
def test_equal_elapsed_time_keeps_distinct_gaps_in_both_formats(root, monkeypatch, middle):
    (root / timing.FILENAME).unlink()
    second = 10**9
    origin = 2**54 + 11
    for action, start in (("start", 0), ("round", middle), ("final", 8)):
        timing.record(root, action, origin + start * second, origin + (start + 2) * second)
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    trace_review.refresh(root, "final")
    _review(root)
    profile = _native(root)["profile"]
    assert [(s["start_ms"], s["end_ms"]) for s in profile["spans"]] == [
        (0, 2000), (middle * 1000, middle * 1000 + 2000), (8000, 10000),
    ]
    assert profile["windows"][0]["allocation_ms"] == {"Other": 6000, "unknown": 4000}
    assert _operations(root)[0]["start_ns"] == origin


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_history_migrates_once_without_assuming_a_shared_clock(root, version):
    file = root / timing.FILENAME
    file.unlink()
    trace = root / "trace/trace.json"
    trace.parent.mkdir()
    rows = [{"action": "start", "start_ns": 10, "end_ns": 11},
            {"action": "round", "start_ns": 17, "end_ns": 23}]
    legacy = {"generator": trace_review.PRODUCER, "schema_version": version,
              "campaign_id": root.name, "history": {"operations": rows, "gap": "history_limit"},
              "verdict": "private-sentinel"}
    trace.write_text(json.dumps(legacy))
    assert _native(root) == _session_case(root)
    assert not file.exists()
    timing.record(root, "read", 40, 50)
    legacy["history"]["operations"][0]["end_ns"] = 12
    trace.write_text(json.dumps(legacy))
    timing.record(root, "final", 60, 70)
    assert [row["end_ns"] for row in _operations(root)] == [50, 70]
    _, unverified = timing.read(root)
    assert unverified["source"] == f"trace_v{version}"
    assert unverified["history"]["gap"] == "history_limit"
    assert [row["end_ns"] for row in unverified["history"]["operations"]] == [11, 23]
    assert "private-sentinel" not in file.read_text()
    case = _native(root)
    metadata = case["extensions"]["command_timing"]
    assert metadata == {"unverified_legacy": 2, "previous": [], "truncated": False}
    assert case["profile"]["duration_ms"] == 0.00003
    assert _session_case(root) == case


@pytest.mark.parametrize("damage", ["foreign", "invalid", "unknown_action", "symlink", "oversize"])
def test_invalid_receipt_never_recovers_from_valid_legacy_view(root, capsys, monkeypatch, damage):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    trace_review.refresh(root, "start")
    view = root / "trace/trace.json"
    legacy = json.loads(view.read_bytes())
    legacy.pop("timing_source")
    view.write_text(json.dumps(legacy))
    receipt = root / timing.FILENAME
    if damage == "symlink":
        target = receipt.rename(root.parent / "copy.json")
        receipt.symlink_to(target)
    elif damage == "oversize":
        receipt.write_bytes(b" " * 300_000)
    elif damage == "invalid":
        receipt.write_text("null")
    else:
        doc = json.loads(receipt.read_bytes())
        if damage == "foreign":
            doc["session"]["started_at"] += 1
        else:
            doc["segments"][0]["history"]["operations"][0]["action"] = "private-sentinel"
        receipt.write_text(json.dumps(doc))
    previous = receipt.read_bytes()
    result, err = _cli(capsys, diagnosis_args(root, "session"))
    assert result["diagnosis"] and "command timing not recorded" in err
    assert receipt.read_bytes() == previous and json.loads(view.read_bytes()) == legacy
    assert "private-sentinel" not in err
    case = _native(root)
    assert case["profile"] is None and case["coverage"]["profile"] == "unavailable"
    assert case["extensions"]["command_timing"] == {"state": "invalid"}
    assert len(case["search_path"]["diagnoses"]) == 1


def test_clock_breaks_preserve_separate_windows_and_keep_ids_private(root, monkeypatch):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    old = _operations(root)[0]
    start = old["end_ns"] + 100
    monkeypatch.setattr(timing, "_clock_domain", lambda: "linux:" + "d" * 32 + ":1")
    timing.record(root, "diagnose", start, start + 20)
    timing.record(root, "round", start + 10, start + 30)
    trace_review.refresh(root, "round")
    _review(root)
    case = _native(root)
    previous = case["extensions"]["command_timing"]["previous"]
    assert [p["spans"][0]["component"] for p in previous] == ["start", "diagnose"]
    assert case["profile"]["spans"][0]["component"] == "round"
    assert case["profile"]["duration_ms"] == 0.00002
    for path in (root / "trace").glob("*.*"):
        assert "d" * 32 not in path.read_text()


def test_limit_retains_newest_operations_across_independent_clocks(root, monkeypatch):
    monkeypatch.setattr(timing, "_clock_domain", lambda: "linux:" + "b" * 32 + ":1")
    for i in range(MAX_OPERATIONS + 1):
        timing.record(root, "round", i, i + 1)
    segment, = timing.read(root)[0]
    assert segment["history"]["gap"] == "history_limit"
    assert _native(root)["extensions"]["command_timing"]["truncated"]
    assert [row["start_ns"] for row in _operations(root)] == list(range(1, MAX_OPERATIONS + 1))
    assert len(_native(root)["profile"]["spans"]) == MAX_OPERATIONS


@pytest.mark.parametrize("failure", ["receipt", "lock", "render"])
def test_failure_boundary_keeps_the_committed_command(root, monkeypatch, capsys, failure):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    trace_review.refresh(root, "start")
    before = _snapshot(root / "trace")
    previous = (root / timing.FILENAME).read_bytes()

    def fail(*args, **kwargs):
        raise OSError("private-sentinel")

    if failure == "render":
        monkeypatch.setattr(trace_review, "render_trace", fail)
    elif failure == "receipt":
        monkeypatch.setattr(timing, "staged", fail)
    if failure == "lock":
        with file_lock(root / timing.LOCK):
            result, err = _cli(capsys, diagnosis_args(root, "session"))
    else:
        result, err = _cli(capsys, diagnosis_args(root, "session"))
    assert result["diagnosis"] and before == _snapshot(root / "trace")
    assert len(_native(root)["search_path"]["diagnoses"]) == 1
    assert "private-sentinel" not in err
    if failure == "render":
        assert "trace update skipped" in err
        assert [r["action"] for r in _operations(root)] == ["start", "diagnose"]
    else:
        assert "command timing not recorded" in err
        assert (root / timing.FILENAME).read_bytes() == previous


def test_viewer_switches_independent_clocks_without_joining_them(root, monkeypatch, browser):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    monkeypatch.setattr(timing, "_clock_domain", lambda: "linux:" + "a" * 32 + ":1")
    start = _operations(root)[0]["end_ns"] + 100
    timing.record(root, "round", start, start + 500_000_000)
    trace_review.refresh(root, "round")
    page = browser.new_page()
    try:
        page.goto((root / "trace/dashboard.html").as_uri())
        page.locator('nav [data-page="profile"]').click()
        picker = page.locator("#commandClock")
        assert picker.input_value() == "1"
        assert "段间耗时未知" in page.locator(".pselect").inner_text()
        assert "round" in page.locator(".prow").all_inner_texts()[0]
        picker.select_option("0")
        assert "start" in page.locator(".prow").all_inner_texts()[0]
        assert page.locator("[data-span]").count() == 1
    finally:
        page.close()


@pytest.mark.parametrize("change", [
    {"generator": "foreign"}, {"campaign_id": "foreign"}, {"schema_version": True},
    {"timing_source": "receipt"}, {"history": {"operations": [], "gap": "private-sentinel"}},
])
def test_bad_old_view_cannot_supply_history_or_prevent_new_capture(root, change):
    (root / timing.FILENAME).unlink()
    old = {"generator": trace_review.PRODUCER, "campaign_id": root.name, "schema_version": 2,
           "history": {"operations": [{"action": "round", "start_ns": 1, "end_ns": 2}],
                       "gap": None}, **change}
    view = root / "trace/trace.json"
    view.parent.mkdir()
    view.write_text(json.dumps(old))
    assert _native(root)["profile"] is None
    timing.record(root, "diagnose", 4, 6)
    segment, = timing.read(root)[0]
    assert segment["history"] == {
        "operations": [{"action": "diagnose", "start_ns": 4, "end_ns": 6}],
        "gap": "invalid_history",
    }
    assert json.loads(view.read_bytes()) == old


def test_same_name_session_receipt_cannot_be_reused(root, tmp_path, task, capsys):
    other = tmp_path / "other" / root.name
    other.parent.mkdir()
    _cli(capsys, start_args(task, other))
    (other / timing.FILENAME).write_bytes((root / timing.FILENAME).read_bytes())
    assert _native(other)["extensions"]["command_timing"]["state"] == "invalid"


def test_final_view_lock_retry_does_not_record_a_second_interval(root, monkeypatch):
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    attempts = []
    publish = trace_review._publish

    def retry(session):
        attempts.append(session)
        if len(attempts) == 1:
            raise BlockingIOError
        return publish(session)

    monkeypatch.setattr(trace_review, "_publish", retry)
    start = _operations(root)[0]["end_ns"] + 1
    cli._publish_trace(root, "final", start, start + 30)
    assert attempts == [root, root]
    assert [row["action"] for row in _operations(root)] == ["start", "final"]
    _review(root)


def test_same_name_legacy_view_never_supplies_measured_session_timing(
    root, tmp_path, task, capsys, monkeypatch,
):
    other = tmp_path / "other" / root.name
    other.parent.mkdir()
    _cli(capsys, start_args(task, other))
    (other / timing.FILENAME).unlink()
    monkeypatch.delenv("INFERRSI_AUTO_TRACE")
    trace_review.refresh(root, "start")
    original = json.loads((root / "trace/trace.json").read_bytes())
    original.pop("timing_source")
    (other / "trace").mkdir()
    (other / "trace/.owner").write_text(trace_review.PRODUCER)
    (other / "trace/trace.json").write_text(json.dumps(original))

    for case in (_native(other), _session_case(other)):
        assert case["profile"] is None and case["coverage"]["profile"] == "unavailable"
        assert case["extensions"]["command_timing"]["unverified_legacy"] == 1
    assert not (other / timing.FILENAME).exists()

    _cli(capsys, diagnosis_args(other, "session"))
    _review(other)
    receipt = json.loads((other / timing.FILENAME).read_bytes())
    assert receipt["unverified_legacy"]["history"] == original["history"]
    review = json.loads((other / "trace/trace.json").read_bytes())
    assert [op["action"] for op in review["history"]["operations"]] == ["diagnose"]
    case, = review["cases"]
    assert [s["component"] for s in case["profile"]["spans"]] == ["diagnose"]
    details = case["extensions"]["command_timing"]
    assert details["unverified_legacy"] == 1 and not details["previous"]
    assert str(original["history"]["operations"][0]["start_ns"]) not in json.dumps(review)


def test_unverified_history_expires_before_current_measurements(root):
    (root / timing.FILENAME).unlink()
    rows = [{"action": "round", "start_ns": i, "end_ns": i + 1} for i in range(MAX_OPERATIONS)]
    view = root / "trace/trace.json"
    view.parent.mkdir()
    view.write_text(json.dumps({
        "generator": trace_review.PRODUCER, "campaign_id": root.name, "schema_version": 2,
        "history": {"operations": rows, "gap": None},
    }))
    timing.record(root, "diagnose", 0, 10)
    segments, legacy = timing.read(root)
    assert legacy["history"] == {"operations": rows[1:], "gap": "history_limit"}
    assert segments[0]["history"] == {
        "operations": [{"action": "diagnose", "start_ns": 0, "end_ns": 10}], "gap": None,
    }
