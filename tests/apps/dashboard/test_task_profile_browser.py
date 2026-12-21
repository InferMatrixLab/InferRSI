"""Offline navigation, request filtering and parallel Chrome Trace tracks."""

import json

import pytest

from tests.fixtures.task_profile_demo import simulated_profile
from tools.evidence.task_profile import project
from tools.evidence.trace_view import ROOT, build, export

pytest.importorskip("playwright.sync_api")


def test_task_profile_keeps_parallel_reads_and_request_links(browser, tmp_path):
    profile = simulated_profile()
    reads = [s for s in profile["spans"] if s["component"] == "Read" and s["round"] == "R2"]
    for span in reads:
        span["lane"] = "worker"
    profile["label"] = "</script><img src=x> timing fixture"
    data = build(ROOT)
    data["profiles"] = [project(profile)]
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
        page.locator("#pathChoice").select_option(index=1)
        assert "0 条检索记录" in page.locator(".notice").inner_text()
        assert page.locator("#relations [data-evidence=hit]").count() == 0
        page.locator('button[data-hop="25"]').first.click()
        assert "R27" in page.locator("#searchInfo").inner_text()
        assert "R32_cand12" in page.locator("#searchInfo").inner_text()
        assert not errors
    finally:
        page.close()
