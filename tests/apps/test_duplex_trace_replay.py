"""Replay synthetic MiniCPM-o v3 packet timing through the unchanged task scorer."""

import json
from copy import deepcopy

import pytest

from tests.apps.test_comparison_findings import _finding, _snapshot
from tests.apps.test_optimization_session import task as task
from tests.benchmark import test_minicpmo_duplex as duplex


def _first_packet(events):
    return next(event for event in events if event["type"] == "response.output_audio.delta")


def _capture(path, measured, patch=""):
    duplex.capture(path, patch=patch)
    record = json.loads(path.read_bytes())
    record["sessions"][1:] = measured  # Keep the fixture's excluded warmup.
    duplex.put(path, record)


def test_only_first_packet_time_changes_the_median_rtf_gate(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(duplex.PATCH), encoding="utf-8")
    baseline = duplex.session(1956, 251)
    _first_packet(baseline)["ns"] += 106_000  # The fixture takes whole milliseconds.
    _capture(tmp_path / "baseline.json", [baseline] * 3)

    # Start with the later packet so the transcript follows both possible arrival times.
    late = duplex.session(1320, 190)
    early = deepcopy(late)
    _first_packet(early)["ns"] -= 20_000_000
    run = tmp_path / "run.json"
    for delayed in range(4):
        _capture(run, [late] * delayed + [early] * (3 - delayed), duplex.PATCH)
        samples = duplex.PROTOCOL["inspect_run"](run, duplex.PATCH.encode())["requests"]
        assert [s["rtf"] for s in samples] == [0.95] * delayed + [1.05] * (3 - delayed)
        for sample in samples:
            assert sample["sustained_audio_ms"] == 200
            assert sample["ttfp_ms"] + sample["rtf"] * sample["sustained_audio_ms"] == 1510

        result = duplex.PROTOCOL["evaluate"](tmp_path, candidate)
        majority = delayed >= 2
        assert result["baseline_ms"] == 1956.106
        assert result["candidate_ms"] == (1320 if majority else 1300)
        assert result["speedup"] > 1
        assert result["candidate_rtf"] == (0.95 if majority else 1.05)
        assert result["rtf_target_met"] is majority
        assert result["verdict"] == ("PASS" if majority else "FAIL")

        # The exported assessments contain medians only. A partial report can
        # retain those observations without inventing packet times or a peer.
        doc = _snapshot("inferrsi", duplex=True)
        trial = doc["trials"][0]
        doc["trials"].pop()
        trial["eligible"] = majority
        trial["metrics_comparable"] = majority
        trial["final"]["assessment"] = {**result, "status": "completed"}
        trial["final"]["speedup"] = result["speedup"]
        trial["benchmark_metrics"]["final_speedup"] = result["speedup"]
        finding = _finding(doc)
        side, = finding["sides"]
        assert side["duplex"]["candidate_ms"] == result["candidate_ms"]
        assert side["duplex"]["candidate_rtf"] == result["candidate_rtf"]
        assert side["duplex"]["rtf_target_met"] is majority
        assert side["final"]["verdict"] == result["verdict"]
        assert "packet_timestamps" in finding["unavailable_in_summary"]
        assert all(metric["delta"] is None for metric in finding["metrics"])


def test_managed_trace_preserves_the_gate_under_a_generic_rejection(
    tmp_path, capsys, task, monkeypatch,
):
    from inferrsi.apps.cli import main
    from inferrsi.apps.views.case_trace import from_search
    from inferrsi.apps.views.comparison_findings import managed_round_findings
    from tests.apps.test_optimization_session import round_arguments, start_args
    from tests.fixtures.diagnosis import diagnosis_args

    monkeypatch.delenv("INFERRSI_AUTO_TRACE", raising=False)
    session = tmp_path / "managed"
    # A synthetic candidate with a positive score still fails the task gate.
    protocol = task / "optimization.py"
    code, marker, _ = protocol.read_text().partition("def assess(")
    assert marker
    protocol.write_text(
        code + "def assess(directory, settings, execution):\n"
        "    return dict(status='completed', verdict='FAIL', eligible=False, "
        "reason='rtf_target_missed', score=1.5, baseline_score=1.0)\n",
        encoding="utf-8",
    )
    assert main(start_args(task, session)) == 0
    assert main(diagnosis_args(session, "session")) == 0
    assert main(round_arguments(session, 2)) == 0
    capsys.readouterr()
    raw = (session / "trace/trace.json").read_bytes()
    result = managed_round_findings(raw)
    only, = result["rounds"]
    assert only["selection_reason"] == "not_eligible"
    assert only["assessment_reason"] == "rtf_target_missed"
    assert only["adopted"] is False
    assert only["task_score"] == 1.5 and only["verdict"] == "FAIL"
    assert result["rtf_miss_refs"] == [only["decision_ref"]]
    assert "Test factor" not in json.dumps(result)
    doc = json.loads(raw)
    for key, replacement in (("attempt_id", "other"), ("verdict", "PASS"), ("metrics", [])):
        changed = deepcopy(doc)
        changed["cases"][0]["attempts"][0][key] = replacement
        with pytest.raises(ValueError, match="Conflicting"):
            managed_round_findings(json.dumps(changed).encode())

    # Re-render for each mutation. The generic viewer permits a display ID
    # synthesized from the round and candidate, which is not a real binding.
    for missing in (None, "", "   "):
        changed = deepcopy(doc)
        case = changed["cases"][0]
        step = case["search_path"]["iterations"][0]
        step["attempt_id"] = step["decision"]["attempt_id"] = missing
        case["attempts"] = from_search(case["search_path"])["attempts"]
        with pytest.raises(ValueError, match="Conflicting"):
            managed_round_findings(json.dumps(changed).encode())
