"""Comparison reports retain evidence, unknown values and escaped Agent narrative."""

import hashlib
import json
from pathlib import Path

import pytest

from inferrsi.apps.views.comparison_report import write_comparison_report
from inferrsi.benchmark.comparison import (
    DEFAULT_POLICY,
    attempt_accounting,
    final_performance,
    summarize,
)
from inferrsi.benchmark.summary import POLICY, comparison


def report():
    trials = []
    for condition, speedup in (("on", 2), ("off", 1.5)):
        trials.append({
            "id": "task-1-" + condition, "task": "task", "repeat": 1,
            "condition": condition, "status": "completed", "eligible": True, "gaps": [],
            "metrics": {"speedup": speedup, "wall_seconds": 10, "tokens": None},
            "usage": {"tokens": {"value": None, "coverage": "unknown"}},
            "trace": [{"round": 1, "strategy": "request-invariant reuse",
                       "hypothesis": "Retain conditioning", "knowledge_refs": ["context-1"],
                       "speedup": speedup, "best_speedup": speedup, "quality": "PASS",
                       "adopted": True},
                      {"round": 2, "strategy": "rejected fusion", "speedup": None,
                       "best_speedup": speedup, "quality": "FAIL", "adopted": False}],
            "final": {"speedup": speedup, "verdict": "PASS", "independent": True},
            "knowledge_deliveries": ["context-1"] if condition == "on" else [],
            "evidence": "trials/task-1-" + condition + "/delivery",
        })
    return {"schema_version": 1, "focus": "knowledge", "tasks": ["task"], "repeats": 1,
            "policy": DEFAULT_POLICY, "trials": trials,
            "assessment": summarize(trials, ["task"], 1, DEFAULT_POLICY)}



def test_trace_reports_selection_state_and_keeps_references_as_provenance(tmp_path):
    value = report()
    trace = value["trials"][0]["trace"]
    trace[0].update(knowledge_selection="selected", knowledge_refs=["context-1"])
    trace[1].update(knowledge_selection="abstained", knowledge_refs=[])
    trace.append({"round": 3, "strategy": "legacy", "hypothesis": "auto-attached",
                  "knowledge_refs": ["legacy-ref"], "speedup": None, "best_speedup": 2,
                  "quality": "PASS", "adopted": False})
    paths = write_comparison_report(value, tmp_path / "report")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "Knowledge selection" in html and "Knowledge references (provenance)" in html
    assert "Knowledge selection" in markdown and "Knowledge references" in markdown
    assert "provenance" in markdown
    assert "<td>selected</td>" in html and "<td>abstained</td>" in html
    assert "<td>unknown</td>" in html and "<td>legacy-ref</td>" in html
    assert "| selected |" in markdown and "| abstained |" in markdown
    assert "| unknown |" in markdown and "| legacy-ref |" in markdown

def test_json_markdown_and_offline_html_describe_one_snapshot(tmp_path):
    value = report()
    value["trials"][0]["final"] = {
        "speedup": 2, "binding": {"verified": True}, "delivery_accepted": True,
        "selected_candidate": {"candidate_id": "candidate-001", "path": "rounds/candidate.py"},
        "assessment": {"status": "completed", "verdict": "PASS",
                       "case_metrics": [{"id": "compact", "baseline_median_ms": 10.5,
                                         "candidate_median_ms": 5.25, "speedup": 2,
                                         "samples_ms": {"baseline": [10, 11],
                                                        "candidate": [5, 5.5]}}],
                       "evidence_files": {"measurement/result.json": "raw-evidence-digest"}},
    }
    paths = write_comparison_report(value, tmp_path / "report")
    assert set(paths) == {"json", "markdown", "html"}
    raw = Path(paths["json"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert json.loads(raw) == value
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    for document in (markdown, html):
        assert digest in document
        assert "Final performance" not in document
        assert "Joint pairs" not in document
        assert "Efficiency improved" in document
        assert "rejected fusion" in document
        assert "Independent final" in document
        assert "unknown" in document
        assert "context-1" in document
        assert "Baseline median" in document
        assert "compact" in document
        assert "candidate-001" in document
        assert "Cached input" in document
        assert "raw-evidence-digest" not in document
        assert "samples_ms" not in document
        assert "descriptive" not in document or "statistical significance" in document
    assert "<svg" in html
    assert "diamond = independent final" in html
    assert "<script" not in html
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "https://" not in html
    assert "Actual model consumption is unverified" in html
    assert "<details><summary>Usage and evidence</summary>" in html
    assert "<td>compact</td><td>10.5</td><td>5.25</td><td>2.000×</td><td>2</td>" in html
    assert "<pre>" not in html


def test_duplex_final_separates_ttfp_rtf_and_transport_overlap(tmp_path):
    value = report()
    value["trials"][0]["final"] = {
        "speedup": 1.5,
        "assessment": {"metric": "median_ttfp_ms", "status": "completed", "verdict": "FAIL",
                       "baseline_ms": 1800.5, "candidate_ms": 1200.25,
                       "baseline_rtf": 1.25, "candidate_rtf": 1.01,
                       "rtf_target_met": False, "overlap_passed": True},
    }
    paths = write_comparison_report(value, tmp_path)
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    for document in (markdown, html):
        assert document.count("Baseline median TTFP") == 1
        assert "Candidate median TTFP" in document
        assert "Candidate median RTF" in document and "Candidate RTF below 1" in document
        assert "Duplex overlap passed" in document
    assert "| 1800.5 | 1200.25 | 1.25 | 1.01 | no | yes |" in markdown
    assert "<td>1.25</td><td>1.01</td><td>no</td><td>yes</td>" in html


@pytest.mark.parametrize(("treatment", "minimum", "label"), [
    (1.0000000000000002, 1, "Higher"),
    (1.0, 1, "Within tolerance"),
    (0.8, 1, "Lower"),
    (2.0, 2, "Insufficient evidence"),
])
def test_report_preserves_final_precision_and_the_frozen_minimum(
        tmp_path, treatment, minimum, label):
    value = report()
    value["policy"] = {**DEFAULT_POLICY, "minimum_pairs": minimum}
    for trial, speed in zip(value["trials"], (treatment, 1)):
        trial["metrics"]["speedup"] = speed
        trial["metrics_comparable"] = True
        trial["benchmark_metrics"] = {"metrics_schema_version": 1, "final_speedup": speed}
    value["assessment"] = summarize(value["trials"], value["tasks"], 1, value["policy"])
    metrics = comparison(value["trials"], value["tasks"], 1, POLICY)
    value["final_performance"] = final_performance(metrics, value["policy"])
    paths = write_comparison_report(value, tmp_path)
    raw = Path(paths["json"]).read_bytes()
    assert json.loads(raw)["final_performance"] == value["final_performance"]
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert f"| task | {treatment}× | 1/1 | {label} |" in markdown
    assert f"<td>task</td><td>{treatment}×</td><td>1/1</td><td>{label}</td>" in html
    for document in (markdown, html):
        assert hashlib.sha256(raw).hexdigest() in document
        assert f"minimum of {minimum}" in document
        assert document.index("Final performance") < document.index("Efficiency on selected")
        assert "Joint pairs with value" in document
        assert ("minimum_pairs_not_met" in document.replace("\\_", "_")) == (minimum == 2)


def test_missing_final_shows_coverage_and_escaped_reasons_without_an_observed_direction(tmp_path):
    value = report()
    value["repeats"] = 2
    for trial in value["trials"]:
        trial["metrics_comparable"] = True
        trial["benchmark_metrics"] = {"metrics_schema_version": 1,
                                      "final_speedup": trial["metrics"]["speedup"]}
    value["assessment"] = summarize(value["trials"], value["tasks"], 2, value["policy"])
    metrics = comparison(value["trials"], value["tasks"], 2, POLICY)
    performance = final_performance(metrics, value["policy"])
    performance["tasks"][0]["missing_reasons"].append("<unverified> | missing")
    value["final_performance"] = performance
    paths = write_comparison_report(value, tmp_path)
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "| task | unknown | 1/2 | Insufficient evidence |" in markdown
    assert "<td>task</td><td>unknown</td><td>1/2</td><td>Insufficient evidence</td>" in html
    assert r"&lt;unverified&gt; \| missing" in markdown
    assert "&lt;unverified&gt; | missing" in html
    for document in (markdown, html):
        assert "repeat 2 on" in document and "repeat 2 off" in document
        assert "<unverified>" not in document


def test_report_shows_campaign_overlap_and_renders_legacy_pair(tmp_path):
    value = report()
    on, off = value["trials"]
    on["campaign_window"] = {"started_at": 104, "ended_at": 110}
    off["campaign_window"] = {"started_at": 100, "ended_at": 106.125}
    value["assessment"] = summarize(value["trials"], value["tasks"], 1, DEFAULT_POLICY)

    paths = write_comparison_report(value, tmp_path)
    pair, = json.loads(Path(paths["json"]).read_bytes())["assessment"]["pairs"]
    assert pair["campaign_overlap"] == {"status": "overlap", "seconds": 2.125}
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "| task | 1 | Overlap | 2.125 |" in markdown
    assert "<td>task</td><td>1</td><td>Overlap</td><td>2.125</td>" in html
    for document in (markdown, html):
        assert document.index("Campaign window overlap") < document.index("Attempts and wall time")

    del value["assessment"]["pairs"][0]["campaign_overlap"]
    paths = write_comparison_report(value, tmp_path)
    assert "| task | 1 | Unknown | unknown |" in Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "<td>task</td><td>1</td><td>Unknown</td><td>unknown</td>" in Path(
        paths["html"],
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("overlap", ["malformed", {"status": ["overlap"], "seconds": 2}])
def test_report_renders_malformed_campaign_overlap_as_unknown(tmp_path, overlap):
    value = report()
    value["assessment"]["pairs"][0]["campaign_overlap"] = overlap

    paths = write_comparison_report(value, tmp_path)
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "| task | 1 | Unknown | unknown |" in markdown
    assert "<td>task</td><td>1</td><td>Unknown</td><td>unknown</td>" in html


def test_imported_narrative_is_text_in_html_and_markdown(tmp_path):
    value = report()
    malicious = '<script>alert(1)</script> | [click](javascript:alert(2))\n# Heading'
    value["trials"][0]["trace"][0]["strategy"] = malicious
    value["trials"][0]["id"] = '"><img src=x onerror=alert(1)>'
    paths = write_comparison_report(value, tmp_path)
    from pathlib import Path

    html = Path(paths["html"]).read_text(encoding="utf-8")
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert "<script>" not in html
    assert "<img" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;img" in html
    assert "<script>" not in markdown
    assert r"\[click\]\(javascript:alert\(2\)\)" in markdown
    assert r"\|" in markdown
    assert r"\# Heading" in markdown
    assert "<br>" in markdown


def test_incomplete_report_retains_failure_and_planned_count(tmp_path):
    value = report()
    value["trials"][1].update(status="blocked", eligible=False, final=None,
                               gaps=["final timed out"])
    value["assessment"] = summarize(value["trials"], ["task"], 1, DEFAULT_POLICY)
    paths = write_comparison_report(value, tmp_path)
    from pathlib import Path

    html = Path(paths["html"]).read_text(encoding="utf-8")
    assert "Insufficient evidence" in html
    assert "final timed out" in html
    assert "Blocked · excluded from comparison" in html
    assert "Completed trials" in html
    assert "Eligible pairs" in html
    assert "No independent final recorded." in html


def test_regeneration_only_replaces_derived_files(tmp_path):
    sentinel = tmp_path / "original-evidence.json"
    sentinel.write_bytes(b"immutable source")
    value = report()
    write_comparison_report(value, tmp_path)
    value["trials"][0]["gaps"].append("late observation")
    write_comparison_report(value, tmp_path)
    assert sentinel.read_bytes() == b"immutable source"
    assert not list(tmp_path.glob(".comparison-*"))
    assert "late observation" in (tmp_path / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("update", [{"schema_version": True}, {"schema_version": 2},
                                    {"focus": "other"}])
def test_report_rejects_unsupported_schema_before_writing(tmp_path, update):
    value = report()
    value.update(update)
    with pytest.raises(ValueError):
        write_comparison_report(value, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_nonfinite_snapshot_does_not_publish_partial_reports(tmp_path):
    value = report()
    value["trials"][0]["metrics"]["speedup"] = float("nan")
    with pytest.raises(ValueError):
        write_comparison_report(value, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def _attempt(number, status, started_at=None, ended_at=None, missing=None, **values):
    window = (None if started_at is None and ended_at is None
              else {"started_at": started_at, "ended_at": ended_at})
    return {"attempt": number, "status": status, "eligible": status == "completed",
            "gaps": [] if status == "completed" else ["final missing"],
            "wall_seconds": None, "campaign_window": None, "attempt_window": window,
            "attempt_window_missing": missing, "tokens": None, "native_session": None,
            "reverification": None, **values}


def test_attempts_section_shows_failed_attempts_and_unknown_tokens(tmp_path):
    from pathlib import Path

    value = report()
    attempts = [_attempt(1, "blocked", started_at=100.0, ended_at=130.0, wall_seconds=30.0,
                         tokens=None),
                _attempt(2, "completed", started_at=200.0, ended_at=210.0, wall_seconds=10.0,
                         tokens=50)]
    value["trials"][0].update(attempts=attempts, attempt_accounting=attempt_accounting(attempts))
    paths = write_comparison_report(value, tmp_path)
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html = Path(paths["html"]).read_text(encoding="utf-8")
    for document in (markdown, html):
        assert "Attempts and wall time" in document
        assert "1: blocked; 2: completed" in document
        assert "final missing" in document
        assert "unknown tokens stay unknown" in document
        assert "not attempt boundaries" in document
    row = next(line for line in markdown.splitlines() if "1: blocked; 2: completed" in line)
    assert row == ("| task | on | 1 | 2 | 1 | 1: blocked; 2: completed | 10.00 | 110.00 "
                   "| 50 | unknown | partial | tokens: attempt 1: "
                   "complete\\_session\\_usage\\_unavailable |")
    # Older snapshots without accounting still render, with unknown attempt fields.
    legacy = next(line for line in markdown.splitlines() if line.startswith("| task | off | 1 |"))
    assert legacy == ("| task | off | 1 | unknown | unknown | unknown | unknown | unknown "
                      "| unknown | unknown | unknown | unknown |")


@pytest.mark.parametrize("observed", [0, 37])
def test_attempt_accounting_counts_each_observation_once(observed):
    covered = _attempt(1, "completed", tokens=15, observed_tokens=15)
    partial = _attempt(2, "failed", tokens=None, observed_tokens=observed)
    missing = _attempt(3, "blocked", tokens=None)
    result = attempt_accounting([covered, partial, missing])
    assert result["tokens"] is None and result["token_coverage"] == "partial"
    assert result["observed_tokens"] == 15 + observed
    assert result["missing_reasons"]["tokens"] == [
        "attempt 2: complete_session_usage_unavailable",
        "attempt 3: complete_session_usage_unavailable",
    ]


def test_attempts_section_separates_recorded_status_from_current_evidence(tmp_path):
    from pathlib import Path

    value = report()
    attempts = [
        _attempt(1, "failed", missing="native_job_evidence_not_verifiable", reverification={
            "verified": False, "status": "blocked", "eligible": False,
            "added_gaps": ["Native job evidence could not be verified (FileNotFoundError)"]}),
        _attempt(2, "completed", started_at=200.0, ended_at=215.0, wall_seconds=10.0,
                 tokens=50, reverification={"verified": True, "status": "completed",
                                            "eligible": True, "added_gaps": []})]
    value["trials"][0].update(attempts=attempts, attempt_accounting=attempt_accounting(attempts))
    html = Path(write_comparison_report(value, tmp_path)["html"]).read_text(encoding="utf-8")
    assert "1: failed (current evidence not re-verified); 2: completed" in html
    assert "total wall: attempt 1: native_job_evidence_not_verifiable" in html
    assert "unknown: native_job_evidence_not_verifiable" in html
    assert "re-read status: blocked" in html and "matches collection" in html
    assert "re-read eligible: no" in html
    assert "<td>15.00</td>" in html


def test_attempt_accounting_keeps_unknown_bounds_and_partial_tokens():
    unknown_start = attempt_accounting([
        _attempt(1, "failed", missing="native_session_window_not_exported", tokens=10),
        _attempt(2, "completed", started_at=60.0, ended_at=70.0, wall_seconds=10.0, tokens=5)])
    assert unknown_start["total_wall_seconds"] is None
    assert unknown_start["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: native_session_window_not_exported"]
    assert unknown_start["success_wall_seconds"] == 10.0
    assert unknown_start["tokens"] == 15 and unknown_start["token_coverage"] == "complete"
    partial = attempt_accounting([
        _attempt(1, "blocked", started_at=0.0, ended_at=2.0, tokens=None),
        _attempt(2, "completed", started_at=5.0, ended_at=9.0, wall_seconds=4.0, tokens=7)])
    assert partial["tokens"] is None and partial["observed_tokens"] == 7
    assert partial["token_coverage"] == "partial"
    assert partial["total_wall_seconds"] == 9.0 and partial["failed_attempts"] == 1
    failed_last = attempt_accounting([_attempt(1, "blocked", started_at=0.0, ended_at=3.0)])
    assert failed_last["success_wall_seconds"] is None
    assert failed_last["total_wall_seconds"] == 3.0
    assert failed_last["token_coverage"] == "unknown"
    reversed_window = attempt_accounting([
        _attempt(1, "failed", started_at=5.0, ended_at=6.0),
        _attempt(2, "completed", started_at=1.0, ended_at=4.0, wall_seconds=1.0)])
    assert reversed_window["total_wall_seconds"] is None
    assert reversed_window["missing_reasons"]["total_wall_seconds"] == [
        "last_attempt_end_precedes_first_start"]
    # A campaign window is never an attempt boundary; both missing ends are reported.
    campaign_only = attempt_accounting([
        _attempt(1, "failed", campaign_window={"started_at": 1.0, "ended_at": 2.0}),
        _attempt(2, "running", missing="native_execution_not_terminated")])
    assert campaign_only["total_wall_seconds"] is None
    assert campaign_only["missing_reasons"]["total_wall_seconds"] == [
        "attempt 1: attempt_window_unknown", "attempt 2: native_execution_not_terminated"]
    # A recorded completion whose evidence no longer re-reads keeps no successful wall,
    # but it is still not a historical failure.
    unverified = attempt_accounting([_attempt(
        1, "completed", started_at=0.0, ended_at=5.0, wall_seconds=4.0,
        reverification={"verified": False, "status": "blocked", "eligible": False,
                        "added_gaps": ["lost"]})])
    assert unverified["success_wall_seconds"] is None
    assert unverified["missing_reasons"]["success_wall_seconds"] == [
        "selected_attempt_not_reverified_as_completed"]
    assert unverified["failed_attempts"] == 0
    assert unverified["statuses"][0] == {"attempt": 1, "status": "completed",
                                         "eligible": True, "reverified": False}
    # A re-read that stays completed but gains gaps also withholds the wall.
    gained = attempt_accounting([_attempt(
        1, "completed", started_at=0.0, ended_at=5.0, wall_seconds=4.0,
        reverification={"verified": False, "status": "completed", "eligible": False,
                        "added_gaps": ["shared session"]})])
    assert gained["success_wall_seconds"] is None and gained["failed_attempts"] == 0
    assert gained["missing_reasons"]["success_wall_seconds"] == [
        "selected_attempt_current_evidence_not_verified"]
    # Recorded failures stay failures when their evidence no longer re-reads, including
    # a completed attempt that was recorded without an eligible result.
    lost = {"verified": False, "status": "blocked", "eligible": False, "added_gaps": ["lost"]}
    history = attempt_accounting([
        _attempt(1, "failed", reverification=lost),
        _attempt(2, "completed", eligible=False, reverification=lost),
        _attempt(3, "completed", wall_seconds=4.0, reverification={
            "verified": True, "status": "completed", "eligible": True, "added_gaps": []})])
    assert history["failed_attempts"] == 2 and history["success_wall_seconds"] == 4.0
    with pytest.raises(ValueError):
        attempt_accounting([_attempt(2, "completed")])
    with pytest.raises(ValueError):
        attempt_accounting([])


def test_comparison_dashboard_only_projects_review_fields(tmp_path):
    private = "</script><script>private-sentinel()</script>"
    value = report()
    for trial in value["trials"]:
        trial["attempts"] = [_attempt(1, "completed", native_session={"session_id": private})]
        trial["attempts"][0]["campaign_ownership"] = private
        trial["attempts"][0]["reverification"] = {
            "status": "completed", "eligible": True, "verified": True, "added_gaps": [private],
        }
        trial["observed_settings"] = {"model": private}
        trial["trace"][0].update(strategy=private, hypothesis=private, quality=True,
                                 knowledge_refs=[private], available_contexts=[private])
        trial["trace"][1].update(adopted=False, quality=False, best_speedup=2)
        trial["final"] = {"speedup": None, "selected_candidate": {
            "kind": "candidate", "candidate_id": private, "path": private},
            "assessment": {"reason": private, "status": "completed", "quality_passed": True,
                           "verdict": "FAIL", "target_met": False, "score": 2}}
    paths = write_comparison_report(value, tmp_path / "out", case_trace=True)
    assert private in Path(paths["json"]).read_text(encoding="utf-8")
    for key in ("trace", "dashboard"):
        assert "private-sentinel" not in Path(paths[key]).read_text(encoding="utf-8")
    case = json.loads(Path(paths["trace"]).read_bytes())["cases"][0]
    assert case["extensions"]["comparison"]["attempts"][0]["campaign_ownership"] is None
    accepted, other, final = case["attempts"]
    assert accepted["extensions"]["quality_passed"] is True and accepted["verdict"] is None
    assert other["extensions"]["quality_passed"] is False and not other["metrics"]
    assert other["decision"] is None and other["extensions"]["adopted"] is False
    assert final["verdict"] == "FAIL" and final["candidate_id"] is None
    assert final["extensions"]["quality_passed"] is True
    assert final["extensions"]["target_met"] is False
    assert not final["metrics"] and case["coverage"]["measured_attempts"] == 1


def test_comparison_dashboard_refuses_to_overwrite_existing_files(tmp_path):
    value = report()
    for trial in value["trials"]:
        trial["attempts"] = [_attempt(1, "completed")]
    existing = tmp_path / "dashboard.html"
    existing.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="new comparison report directory"):
        write_comparison_report(value, tmp_path, case_trace=True)
    assert list(tmp_path.iterdir()) == [existing] and existing.read_bytes() == b"unrelated"
