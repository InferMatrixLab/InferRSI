"""The trace review leads both native layouts without changing evidence or polling contracts."""

import json
import re

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views import dashboard, optimization_chart, trace_review
from inferrsi.harness.records.campaign_records import create_campaign

from .test_dashboard_live import dashboard_server as dashboard_server
from .test_dashboard_live import request


@pytest.mark.parametrize("profile_first", [False, True])
def test_directory_cli_leads_with_trace_and_keeps_native_details(tmp_path, capsys, profile_first):
    create_campaign(tmp_path, "demo", synthetic=True, profile_first=profile_first)
    assert main(["dashboard", "--input", str(tmp_path)]) == 0
    output = tmp_path / "dashboard.html"
    assert json.loads(capsys.readouterr().out)["dashboard"] == str(output.resolve())
    html = output.read_text(encoding="utf-8")
    assert '<meta name="generator" content="InferRSI dashboard">' in html[:1024]
    snapshot = dashboard.dashboard_snapshot(tmp_path)
    review = snapshot["case_review"]
    assert review["kind"] == "trace_review" and review["schema_version"] == 2
    panel = trace_review.primary_panel(review)
    assert panel and html.index("<body>") < html.index(panel) < html.index('id="native-evidence"')
    assert "window.InferRSIExperiments" in html
    assert ('id="review-links"' if profile_first else 'id="candidate-section"') in html
    assert "connect-src 'self'" not in html
    match = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', html)
    assert match and json.loads(match[1]) == {**snapshot["data"], "live": False}


@pytest.mark.parametrize("layout", ["service_optimization", "sequential_optimization"])
def test_primary_receives_processed_service_data(tmp_path, monkeypatch, layout):
    from inferrsi.apps.views import case_trace

    def review(source, data):
        assert source == tmp_path.resolve()
        assert data[layout] == {"attempts": []} and data["candidates"] == []
        assert "experiments" in data and "translations" in data
        return {"kind": "trace_review", "schema_version": 2, "cases": []}

    monkeypatch.setattr(dashboard, "load_dashboard", lambda _: {layout: {"attempts": []}})
    monkeypatch.setattr(optimization_chart, "render_service", lambda _: "<svg></svg>")
    monkeypatch.setattr(case_trace, "native_review", review)
    snapshot = dashboard.dashboard_snapshot(tmp_path)
    assert snapshot["case_review"]["schema_version"] == 2
    assert snapshot["chart"] == "<svg></svg>" and "case_review" not in snapshot["data"]


@pytest.mark.parametrize("profile_first", [False, True])
def test_live_refresh_uses_one_conditional_snapshot(dashboard_server, tmp_path, profile_first):
    if profile_first:
        (tmp_path / "campaign.json").write_text(json.dumps({
            "campaign_id": "synthetic-live", "review_layout": "profile_first", "synthetic": True,
        }), encoding="utf-8")
    status, _, page = request(dashboard_server, "/")
    assert status == 200 and b"connect-src 'self'" in page
    assert page.count(b"fetch('/api/state'") == 1
    assert page.count(b"new CustomEvent('inferrsi:case-review'") == 1
    headers = {"X-InferRSI-Compact": "1"}
    status, response, body = request(dashboard_server, "/api/state", headers)
    snapshot = json.loads(body)
    assert status == 200 and snapshot["case_review"]["kind"] == "trace_review"
    assert "case_review" not in snapshot["data"]
    conditional = {**headers, "If-None-Match": response["ETag"]}
    assert request(dashboard_server, "/api/state", conditional)[0] == 304
    candidate = tmp_path / "candidates" / "new" / "candidate.json"
    candidate.parent.mkdir(parents=True)
    candidate.write_text(json.dumps({"candidate_id": "new", "title": "New trial"}))
    status, updated, body = request(dashboard_server, "/api/state", conditional)
    assert status == 200 and updated["ETag"] != response["ETag"]
    current = json.loads(body)
    attempt, = current["case_review"]["cases"][0]["attempts"]
    assert attempt["candidate_id"] == current["data"]["candidates"][0]["candidate_id"] == "new"


@pytest.fixture
def logged_view(tmp_path):
    from tests.apps.test_optimization_story import campaign, log_document, write_log

    doc = log_document(campaign(tmp_path))
    doc["iterations"][0]["observations"] = ["private-sentinel"]
    doc["summary"]["lessons"] = ["private-sentinel"]
    write_log(tmp_path, doc)
    return dashboard.dashboard_snapshot(tmp_path)


def test_manual_review_binds_results_without_copying_native_details(logged_view):
    case, = logged_view["case_review"]["cases"]
    path = case["search_path"]
    assert "private-sentinel" in json.dumps(logged_view["data"]["story"])
    assert "private-sentinel" not in json.dumps(case)
    assert "Capture repeated decode launches." not in json.dumps(case)
    assert "measured" not in path["iterations"][0]["candidates"][0]
    assert "uses" not in path["search_space"]["dimensions"][0]["options"][0]
    assert path["retrievals"][0]["items"][1]["rejected_reason"] == "Not the bottleneck"
    assert case["coverage"]["measured_attempts"] == 2
    first, second = case["attempts"]
    assert first["decision"] == "adopted" and first["extensions"]["run_id"] == "run-a"
    assert first["verdict"] == "PASS" and second["quality_verdict"] == "failed"
    assert any(m["name"] == "improvement_pct" and m["value"] == 4 for m in first["metrics"])


@pytest.mark.parametrize("conflict", ["retry", "shared-run", "missing-run", "wrong-round"])
def test_unbound_evaluations_keep_their_measurements_separate(tmp_path, logged_view, conflict):
    from inferrsi.apps.views.case_trace import native_review

    data = logged_view["data"]
    a, b = data["candidates"]
    if conflict == "retry":
        data["candidates"].append({**a, "run_id": "retry", "candidate_median": 98,
                                   "improvement_pct": -2, "verdict": "FAIL"})
    elif conflict == "shared-run":
        b["run_id"] = a["run_id"]
    elif conflict == "missing-run":
        a["run_id"] = None
    else:
        a["round"] += 1

    case, = native_review(tmp_path, data)["cases"]
    rows = case["attempts"]
    proposals = {r["candidate_id"]: r for r in rows if r["phase"] == "search"}
    unbound = {"a", "b"} if conflict == "shared-run" else {"a"}
    expected = [c for c in data["candidates"] if c["candidate_id"] in unbound]
    assert case["coverage"]["attempts"] == len(rows) == 2 + len(expected)
    assert len({r["attempt_id"] for r in rows}) == len(rows)
    assert case["coverage"]["measured_attempts"] == len(data["candidates"])
    assert proposals["a"]["decision"] == "adopted"
    if "b" not in unbound:
        assert proposals["b"]["extensions"]["run_id"] == "run-b"
    for name in unbound:
        proposal = proposals[name]
        assert proposal["metrics"] == [] and "run_id" not in proposal["extensions"]
        assert all(proposal[k] is None for k in ("verdict", "quality_verdict", "status"))

    separate = [r for r in rows if r["phase"] == "evaluation"]
    for row, source in zip(separate, expected, strict=True):
        if conflict != "wrong-round":
            assert row["decision"] is None and row["extensions"]["binding"] == "ambiguous"
        assert row["option_ids"] == [] and row["knowledge_refs"] == []
        assert row["candidate_id"] == source["candidate_id"] and row["round"] == source["round"]
        assert row["extensions"]["run_id"] == source["run_id"]
        assert row["verdict"] == source["verdict"] and row["quality_verdict"] == source["quality"]
        assert row["status"] == source["state"]
        assert {m["name"]: m["value"] for m in row["metrics"]} == {
            k: source[k] for k in ("baseline_median", "candidate_median", "improvement_pct")
        }


def test_bad_capture_or_ambiguous_proposal_never_hides_the_recorded_runs(tmp_path, logged_view):
    from inferrsi.apps.views.case_trace import native_review

    view = logged_view["data"]
    story = view["story"]
    story["retrievals"][0]["items"][0]["ref"] = ["invalid"]
    case, = native_review(tmp_path, view)["cases"]
    capture, = case["search_path"]["retrievals"]
    assert capture["state"] == "ambiguous" and not capture["items"]
    choices = story["iterations"][0]["candidates"]
    choices.append(dict(choices[0]))
    fallback, = native_review(tmp_path, view)["cases"]
    assert fallback["search_path"] is None and fallback["coverage"]["measured_attempts"] == 2


def test_damaged_managed_session_cannot_borrow_a_manual_log(tmp_path, logged_view, monkeypatch):
    from inferrsi.apps.views import case_trace, managed_search_path

    def unavailable(_):
        raise ValueError("unavailable")

    monkeypatch.setattr(managed_search_path, "managed_path", unavailable)
    data = {**logged_view["data"], "service_optimization": {"attempts": []}}
    case, = case_trace.native_review(tmp_path, data)["cases"]
    assert case["search_path"] is None and len(case["attempts"]) == 2


def test_unlogged_candidates_remain_visible_without_inventing_steps(tmp_path, logged_view):
    from inferrsi.apps.views.case_trace import native_review

    data = logged_view["data"]
    data["story"]["iterations"] = []
    case, = native_review(tmp_path, data)["cases"]
    assert case["search_path"]["iterations"] == []
    assert case["coverage"]["attempts"] == case["coverage"]["measured_attempts"] == 2
    assert all(r["phase"] == "evaluation" and not r["option_ids"] for r in case["attempts"])
