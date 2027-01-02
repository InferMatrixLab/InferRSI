"""Offline navigation, request filtering and parallel Chrome Trace tracks."""

import json

import pytest

from inferrsi.apps.views.case_trace import from_profile
from tests.fixtures.task_profile_demo import simulated_profile
from tools.evidence.task_profile import project
from tools.evidence.trace_view import ROOT, build, export

pytest.importorskip("playwright.sync_api")


def test_qwen3_search_and_review_distinguish_adoption_from_acceptance(browser, tmp_path):
    out = tmp_path / "paired"
    export(build(ROOT), out)
    page = browser.new_page()
    try:
        page.goto((out / "index.html").as_uri() + "#qwen3_32b_a2")

        def check_scope(selector):
            note = page.locator(selector)
            assert note.is_visible()
            text = note.inner_text()
            assert "Local evaluations returned FAIL for pairs 1–16 and PASS for pairs 17–18" in text
            assert "Independent acceptance remains INCONCLUSIVE" in text
            assert "Adopted means retained for further testing only" in text

        check_scope("#view .intro")
        page.locator('nav [data-page="review"]').click()
        for mode in ("attempts", "controls"):
            page.locator(f'[data-mode="{mode}"]').click()
            rows = page.locator(".rounds button")
            assert rows.count() == 18
            for i in range(18):
                rows.nth(i).click()
                check_scope("#detail")
    finally:
        page.close()


def test_source_catalog_counts_only_registered_evidence(browser, tmp_path):
    inventory = json.loads((ROOT / "tools/evidence/evidence_inventory.json").read_bytes())
    data = build(ROOT)
    data["sources"].append({"path": "trace/notes", "kind": "note", "files": 1})
    out = tmp_path / "catalog"
    export(data, out)
    page = browser.new_page()
    try:
        page.goto((out / "index.html").as_uri())
        page.locator('nav [data-page="sources"]').click()
        assert page.locator("#catalog tbody tr").count() == len(data["sources"])
        count = page.locator(".metric", has_text="证据清单").locator("b")
        assert count.inner_text() == str(len(inventory["bundles"]))
    finally:
        page.close()


def test_task_profile_keeps_parallel_reads_and_request_links(browser, tmp_path):
    profile = simulated_profile()
    reads = [s for s in profile["spans"] if s["component"] == "Read" and s["round"] == "R2"]
    for span in reads:
        span["lane"] = "worker"
    profile["label"] = "</script><img src=x> timing fixture"
    data = build(ROOT)
    data["cases"].append(from_profile(project(profile)))
    output = tmp_path / "review"
    export(data, output)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto((output / "index.html").as_uri())
        assert page.locator("img").count() == 0
        page.locator('[data-basis="owner"]').click()
        page.locator('[data-window="3"]').first.click()
        page.locator('[data-group="Knowledge"]').click()
        for span in reads:
            page.locator(f'[data-span="{span["id"]}"]').click()
            assert span["label"] in page.locator("#spanDetails").inner_text()
            page.locator("#closeSpan").click()
        page.locator('nav [data-page="requests"]').click()
        page.locator('[data-phase="performance"]').click()
        assert page.locator(".rchart button").count() == 12
        with page.expect_download() as dl:
            page.locator("#perfetto").click()
        events = json.loads(dl.value.path().read_bytes())["traceEvents"]
        intervals = {e["args"]["id"]: e for e in events if e["ph"] == "X"}
        assert len(intervals) == len(profile["spans"])
        assert len({intervals[s["id"]]["tid"] for s in reads}) == 2
        req = next(s for s in profile["spans"] if s["kind"] == "request")
        assert intervals[req["id"]]["args"]["request_id"] == req["request_id"]
        assert intervals[req["id"]]["args"]["arm"] == req["arm"]
        assert not errors
    finally:
        page.close()


def test_search_graph_tracks_recorded_edges_without_timing(browser, tmp_path):
    from tests.fixtures.search_path_demo import build_demo

    root = build_demo(tmp_path / "campaign")
    data = build(ROOT, record="20261203T135346Z-bb5499bd8788", searches=[root])
    output = tmp_path / "review"
    export(data, output)
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto((output / "index.html").as_uri())
        assert page.locator("nav .on").inner_text() == "搜索路径"
        assert not page.locator('nav [data-page="profile"]').is_visible()
        assert "M1" in page.locator("#searchInfo").inner_text()
        assert page.locator("#relations .hot[data-evidence=candidate]").count() == 2
        assert page.locator("#relations .hot").first.evaluate(
            "e => getComputedStyle(e).stroke !== 'none'"
        )
        page.locator("button.snode", has_text="KV 分层存储").click()
        assert "仅命中" in page.locator("#searchInfo").inner_text()
        assert page.locator("#relations .hot").count() == 1
        page.locator("button.snode.pruned").click()
        assert page.locator("#relations .hot[data-evidence=candidate]").count() == 0
        page.locator("#caseChoice").select_option(index=1)
        assert "0 条检索记录" in page.locator(".notice").inner_text()
        assert page.locator("#relations [data-evidence=hit]").count() == 0
        page.locator('button[data-hop="25"]').first.click()
        assert "R27" in page.locator("#searchInfo").inner_text()
        assert "R32_cand12" in page.locator("#searchInfo").inner_text()
        page.locator("#searchInfo [data-attempt]").click()
        assert "R32_cand12" in page.locator("#detail").inner_text()
        assert "未达到性能目标" in page.locator("#detail").inner_text()
        page.locator('nav [data-page="search"]').click()
        assert "R27" in page.locator("#searchInfo").inner_text()
        assert not errors
    finally:
        page.close()


def test_search_link_opens_proposal_without_assigning_either_retry(browser, tmp_path):
    from inferrsi.apps.views.dashboard import write_dashboard
    from tests.apps.test_optimization_story import (
        campaign,
        log_document,
        make_run,
        write_json,
        write_log,
    )

    write_log(tmp_path, log_document(campaign(tmp_path)))
    make_run(tmp_path, "run-retry", 7.5)
    write_json(tmp_path / "candidates/retry/candidate.json", {
        "candidate_id": "a", "round": 1, "run_id": "run-retry", "title": "Retry A",
    })
    page = browser.new_page()
    try:
        page.goto(write_dashboard(tmp_path).as_uri())
        primary = page.locator("#primary-trace")
        link = primary.locator('#searchInfo [data-attempt="round-1:a"]')
        assert link.count() == 1
        link.click()
        detail = primary.locator("#detail")
        assert "round-1:a" in detail.inner_text()
        assert detail.locator("table").count() == 0
        assert primary.locator(".metric", has_text="采纳").locator("b").inner_text() == "1"
        for run_id, value in (("run-a", "104"), ("run-retry", "107.5")):
            row = primary.locator(".attempts tr[data-index]", has_text=run_id)
            assert row.count() == 1
            row.click()
            assert "独立评测" in detail.inner_text()
            assert value in detail.locator("tr", has_text="candidate_median").inner_text()
        primary.locator('nav [data-page="search"]').click()
        link.click()
        assert "round-1:a" in detail.inner_text()
        assert detail.locator("table").count() == 0
    finally:
        page.close()


@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("profile_first", [False, True])
def test_native_entry_search_and_evidence_navigation(browser, tmp_path, live, profile_first):
    import threading
    from contextlib import ExitStack

    from playwright.sync_api import expect

    from inferrsi.apps.views.dashboard import write_dashboard
    from inferrsi.apps.views.dashboard_live import DashboardServer
    from inferrsi.harness.records.optimization_log import read_latest_log, record_log
    from tests.fixtures.search_path_demo import build_demo

    root = build_demo(tmp_path / "campaign")
    if profile_first:
        manifest = root / "campaign.json"
        metadata = json.loads(manifest.read_bytes())
        manifest.write_text(json.dumps({**metadata, "review_layout": "profile_first"}))
    with ExitStack() as cleanup:
        if live:
            server = cleanup.enter_context(DashboardServer(root, None, 0))
            worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            worker.start()
            cleanup.callback(worker.join, timeout=5)
            cleanup.callback(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/"
        else:
            url = write_dashboard(root).as_uri()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        cleanup.callback(page.close)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        primary = page.locator("#primary-trace")
        expect(primary.locator("nav .on")).to_have_text("搜索路径")
        expect(primary.locator("h1")).to_be_in_viewport()
        primary.locator('nav [data-page="review"]').click()
        primary.locator('nav [data-page="search"]').click()
        if live:
            # The same state poll should update the open panel without reloading.
            page.evaluate("window.keepDocument = true")
            log, _, _ = read_latest_log(root)
            log["goal"]["statement"] = "Updated search objective"
            new_log = tmp_path / "next.json"
            new_log.write_text(json.dumps(log), encoding="utf-8")
            record_log(root, new_log)
            expect(primary.locator(".headline .intro")).to_have_text(
                "Updated search objective", timeout=10000,
            )
            assert page.evaluate("window.keepDocument") is True
        primary.locator("button.snode", has_text="KV 分层存储").click()
        expect(primary.locator("#searchInfo")).to_contain_text("仅命中")
        primary.locator('a[href="#native-evidence"]').click()
        expect(page.locator("#native-evidence")).to_be_in_viewport()
        assert page.url.endswith("#native-evidence")
        details = "#review-links" if profile_first else "#candidate-section"
        expect(page.locator(details)).to_be_visible()
        assert not errors


def test_switching_cases_purges_unrelated_profile_requests_and_search(browser, tmp_path):
    from playwright.sync_api import expect

    from tests.fixtures.search_path_demo import build_demo

    search = build_demo(tmp_path / "campaign")
    data = build(ROOT, searches=[search])
    timed = simulated_profile()
    timed["label"] = "Timing-only fixture"
    timed_index = len(data["cases"])
    data["cases"].append(from_profile(project(timed)))
    out = tmp_path / "cases"
    export(data, out)
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto((out / "index.html").as_uri())
        select = page.locator("#caseChoice")
        requests = page.locator('nav [data-page="requests"]')
        profile = page.locator('nav [data-page="profile"]')
        search_tab = page.locator('nav [data-page="search"]')
        expect(search_tab).to_be_visible()
        expect(profile).to_be_hidden()
        select.select_option(index=timed_index)
        expect(search_tab).to_be_hidden()
        expect(page.locator("#searchGraph")).to_have_count(0)
        expect(page.locator("#view")).to_contain_text(timed["label"])
        requests.click()
        expect(page.locator(".rchart button")).to_have_count(120)
        page.locator('[data-phase="performance"]').click()
        select.select_option(index=0)
        expect(profile).to_be_hidden()
        expect(requests).to_be_hidden()
        expect(page.locator("#view")).not_to_contain_text(timed["label"])
        expect(page.locator("#view [data-span]")).to_have_count(0)
        expect(page.locator("#searchInfo")).to_contain_text("M1")
        select.select_option(index=timed_index)
        requests.click()
        expect(page.locator(".rchart button")).to_have_count(120)
        assert not errors
    finally:
        page.close()


def test_http_baseline_opens_with_its_own_clock_and_single_control(browser, tmp_path):
    out = tmp_path / "http"
    export(build(ROOT), out)
    page = browser.new_page()
    try:
        page.goto((out / "index.html").as_uri())
        assert "Qwen-Image 2.1 Turbo" in page.locator("#caseChoice option:checked").inner_text()
        assert page.locator("nav .on").inner_text() == "任务 Profile"
        assert "0.997652" in page.locator(".stats").first.inner_text()
        assert page.locator('nav [data-page="search"]').is_hidden()
        page.locator('nav [data-page="requests"]').click()
        assert page.locator(".rchart button").count() == 9
        page.locator('[data-phase="performance"]').click()
        assert page.locator(".rchart button").count() == 6
        page.locator('nav [data-page="review"]').click()
        result = page.locator("#detail .line.small")
        assert "精度" in result.inner_text() and result.locator(".badge").inner_text() == "PASS"
        assert "未评估优化收益" in page.locator(".stats").inner_text()
    finally:
        page.close()


def test_comparison_switches_between_retry_final_and_pending(browser, tmp_path):
    from pathlib import Path

    from inferrsi.apps.views.comparison_report import write_comparison_report
    from tests.benchmark.test_comparison_report import _attempt, report

    snapshot = report()
    retry, pending = snapshot["trials"]
    retry.update(
        attempts=[
            _attempt(1, "failed", campaign_ownership="campaign_mismatch", reverification={
                "verified": False, "eligible": False, "status": "blocked", "added_gaps": [],
            }),
            _attempt(2, "completed", campaign_ownership="attempt"),
        ],
        final={"speedup": 1.75, "assessment": {"verdict": "PASS", "status": "completed"}},
    )
    pending.update(attempts=[_attempt(1, "pending")], trace=[], final=None,
                   status="pending", eligible=False)
    paths = write_comparison_report(snapshot, tmp_path / "out", case_trace=True)
    page = browser.new_page(offline=True)
    try:
        page.goto(Path(paths["dashboard"]).as_uri())
        history = page.locator(".comparison-history tbody tr")
        assert history.count() == 2
        assert "failed" in history.first.inner_text() and "blocked" in history.first.inner_text()
        assert "返回记录不匹配" in history.first.inner_text()
        assert "尝试一致" in history.last.inner_text()
        page.locator('.rounds button[aria-label*="独立终验"]').click()
        assert "独立终验 · 尝试 2" in page.locator("#detail").inner_text()
        assert "/trials/0/final/speedup" in page.locator("#detail").inner_text()
        page.locator("#caseChoice").select_option(index=1)
        assert history.count() == 1 and "pending" in history.first.inner_text()
        assert not page.locator("#detail").count()
        assert "1.75" not in page.locator("#view").inner_text()
    finally:
        page.close()
