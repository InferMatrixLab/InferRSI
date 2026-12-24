"""Exercise the same retrieval projection in both layouts and refresh modes."""

import json
import threading

import pytest

from inferrsi.apps.cli import main
from inferrsi.apps.views.dashboard import dashboard_snapshot, render_dashboard
from inferrsi.apps.views.dashboard_live import DashboardServer
from inferrsi.apps.workflows.campaign import capture_context
from tests.apps.test_optimization_story import (
    COLLECT_REFS,
    FakeReader,
    context,
    log_document,
    write_log,
)
from tests.apps.test_optimization_story import campaign as make_campaign
from tests.apps.test_retrieval_projection import FIXTURE

playwright = pytest.importorskip("playwright.sync_api")


@pytest.mark.parametrize("profile_first", [False, True])
def test_empty_collect_summary_is_visible_in_knowledge_navigation(
    browser, tmp_path, capsys, profile_first,
):
    make_campaign(tmp_path)
    ids = [option for ref in COLLECT_REFS for option in ("--id", ref)]
    assert main(["collect", *ids, "--context-bytes", "1",
                 "--archive", str(tmp_path), "--capture-id", "bounded"]) == 0
    capture = json.loads(capsys.readouterr().out)
    document = log_document(capture["reference"]["sha256"])
    document["knowledge"][0]["context_id"] = "bounded"
    document["iterations"][0]["context_ids"] = ["bounded"]
    write_log(tmp_path, document)
    snapshot = dashboard_snapshot(tmp_path)
    if profile_first:
        snapshot["data"]["review_layout"] = "profile_first"
    path = tmp_path / "dashboard.html"
    path.write_text(render_dashboard(snapshot), encoding="utf-8")
    page = browser.new_page()
    try:
        page.goto(path.as_uri() + "#knowledge-navigation")
        if profile_first:
            page.locator("#language").click()
        root = page.locator("#knowledge-navigation")
        root.get_by_role("button", name="bounded", exact=True).click()
        capture_view = root.locator('[data-kt-key="navigation:bounded"]').locator("..")
        playwright.expect(capture_view.get_by_text(
            "2 items returned · 0 contexts delivered · 0 UTF-8 bytes", exact=True,
        )).to_be_visible()
        retry = capture["context_delivery"]["retry"]
        playwright.expect(capture_view.get_by_text(
            f"Retry one item with a {retry['required_bytes']}-byte budget"
            f" · {retry['ref']} @ {retry['revision']}", exact=True,
        )).to_be_visible()
        if profile_first:
            page.locator("#language").click()
        else:
            page.get_by_role("button", name="中文", exact=True).click()
        playwright.expect(capture_view.get_by_text(
            "返回 2 条 · 交付 0 组上下文 · 0 UTF-8 字节", exact=True,
        )).to_be_visible()
    finally:
        page.close()


def test_round_filter_shows_attempt_tokens_and_unknown_values(browser, tmp_path):
    make_campaign(tmp_path)
    snapshot = dashboard_snapshot(tmp_path)
    snapshot["data"]["round_token_usage"] = [
        {"round": 1, "attempt_id": "attempt-1", "source": "rounds/r1/agent-usage.json",
         "tokens": {"input_tokens": 0, "cached_input_tokens": 0, "uncached_input_tokens": 0,
                    "output_tokens": 0, "total_tokens": 0}},
        {"round": 2, "attempt_id": "attempt-2", "source": None, "tokens": None},
    ]
    html = tmp_path / "dashboard.html"
    html.write_text(render_dashboard(snapshot), encoding="utf-8")
    page = browser.new_page()
    try:
        page.goto(html.as_uri())
        page.get_by_role("link", name="Knowledge trace", exact=True).click()
        usage = page.locator('[data-kt-key="round-usage"]')
        # Let the native toggle record the open panel before the filter replaces it.
        usage.evaluate("""details => details.addEventListener('toggle', () => {
            details.dataset.toggleObserved = 'true';
        }, {once: true})""")
        usage.locator("summary").click()
        playwright.expect(usage).to_have_attribute("data-toggle-observed", "true")
        rows = usage.get_by_role("row")
        playwright.expect(rows).to_have_count(3)
        playwright.expect(rows.nth(1).get_by_role("cell", name="0", exact=True)).to_have_count(5)
        playwright.expect(rows.nth(1)).to_contain_text("rounds/r1/agent-usage.json")
        page.get_by_role("combobox", name="Knowledge round").select_option("2")
        playwright.expect(rows).to_have_count(2)
        playwright.expect(rows.nth(1)).to_contain_text("attempt-2")
        unknown = rows.nth(1).get_by_role("cell", name="Unknown", exact=True)
        playwright.expect(unknown).to_have_count(5)
    finally:
        page.close()


@pytest.mark.parametrize("profile_first", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_redacted_context_tail_and_original_hash_note(browser, tmp_path, profile_first, live):
    make_campaign(tmp_path)
    body = "Mount /dev/shm before launch. Then run the step.\n"
    path, digest = capture_context(
        tmp_path, context_id="redacted", reader=FakeReader([context("package:graphs", body)]),
        context_bytes=4096)
    original = path.read_bytes()
    doc = log_document(digest)
    doc["knowledge"][0]["context_id"] = "redacted"
    doc["iterations"][0]["context_ids"] = ["redacted"]
    write_log(tmp_path, doc)
    if profile_first:
        manifest = tmp_path / "campaign.json"
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()),
                                        "review_layout": "profile_first"}))
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    server = worker = None
    try:
        if live:
            server = DashboardServer(tmp_path, None, 0)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            page.goto(f"http://127.0.0.1:{server.server_port}")
            status = page.locator("#connection" if profile_first else "#live-status")
            playwright.expect(status).to_contain_text("Connected", timeout=15000)
        else:
            html = tmp_path / "dashboard.html"
            html.write_text(render_dashboard(dashboard_snapshot(tmp_path)))
            page.goto(html.as_uri())
        if profile_first:
            page.locator("#language").click()
            page.locator('details[data-key="rounds"] > summary').click()
            page.locator("#rounds > details > summary").first.click()
            page.get_by_text("Round details", exact=True).first.click()
            page.get_by_text("Retrieval · redacted", exact=True).click()
            review = page.locator("#rounds")
        else:
            navigation = page.locator("#knowledge-navigation")
            navigation.locator(":scope > details > summary").click()
            navigation.get_by_role("button", name="redacted", exact=True).click()
            navigation.get_by_role("button", name="R1 · a · run-a", exact=True).click()
            review = page.locator("#run-review")
        summary = review.locator("summary").filter(has_text="Full assembled context").first
        summary.click()
        fold = summary.locator("..")
        playwright.expect(fold.locator("pre").first).to_be_visible()
        playwright.expect(fold).to_contain_text(
            "Mount [redacted-path] before launch. Then run the step.")
        playwright.expect(fold).to_contain_text("not_context_resource")
        playwright.expect(fold).to_contain_text("hashes identify the original capture bytes")
        assert not errors
        assert path.read_bytes() == original
    finally:
        page.close()
        if server:
            server.shutdown()
            worker.join(timeout=5)
            server.server_close()


@pytest.mark.parametrize("profile_first", [False, True])
@pytest.mark.parametrize("live", [False, True])
def test_navigation_keyboard_versions_and_refresh(browser, tmp_path, profile_first, live):
    FIXTURE["build"](tmp_path)
    if profile_first:
        path = tmp_path / "campaign.json"
        doc = json.loads(path.read_text())
        path.write_text(json.dumps({**doc, "review_layout": "profile_first"}))
    server = worker = None
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors, requests = [], []
    initial_polls = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda r: requests.append(r.url))
    try:
        if live:
            page.route("**/api/state", lambda route: initial_polls.append(route), times=1)
            server = DashboardServer(tmp_path, None, 0)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            page.goto(f"http://127.0.0.1:{server.server_port}")
        else:
            path = tmp_path / "dashboard.html"
            path.write_text(render_dashboard(dashboard_snapshot(tmp_path)))
            page.goto(path.as_uri())
        if profile_first:
            page.locator("#language").click()
        root = page.locator("#knowledge-navigation")
        summary = root.locator(":scope > details > summary")
        summary.focus()
        if live:
            # Refresh between focus and Enter, so keyboard continuity is checked
            # deterministically rather than depending on the first poll's timing.
            assert len(initial_polls) == 1
            initial_polls[0].continue_()
            status = page.locator("#connection" if profile_first else "#live-status")
            playwright.expect(status).to_contain_text("Connected", timeout=15000)
            playwright.expect(summary).to_be_focused()
        page.keyboard.press("Enter")
        root.get_by_role("button", name="capture", exact=True).click()
        capture = root.locator('details[data-kt-key="navigation:capture"]')
        playwright.expect(capture).to_have_attribute("open", "")
        assert "campaign capture-context → collect → find" in capture.inner_text()
        assert "5" in capture.get_by_role("table").first.inner_text()
        assert "2" in capture.get_by_role("table").first.inner_text()
        rows = capture.get_by_role("table").nth(1)
        assert rows.get_by_text("Context budget", exact=True).count() == 3
        capture.get_by_role("button", name="R1 · repeat · retry", exact=True).focus()
        page.keyboard.press("Enter")
        target = page.locator("[data-experiment-id]:focus") if profile_first else page.locator(
            "#run-review")
        assert target.count() == 1
        detail = target.locator("..") if profile_first else target
        assert "retry" in detail.inner_text()
        if not profile_first:
            catalog = detail.locator(".retrieval").filter(
                has=page.get_by_role("heading", name="catalog", exact=True))
            assert "context budget Not requested" in catalog.inner_text()
            assert "Assembly not requested" in catalog.inner_text()
            assert "undefined" not in catalog.inner_text()
            assembled = detail.locator(".retrieval").filter(
                has=page.get_by_role("heading", name="capture", exact=True))
            assert "context budget 54 bytes" in assembled.inner_text()
            assert "54 bytes of context" in assembled.inner_text()
        detail.get_by_role("button", name="Open retrieval · capture", exact=True).click()
        assert root.get_by_role("button", name="capture", exact=True).get_attribute(
            "aria-pressed") == "true"
        archive = root.locator('details[data-kt-key="search/archive/round-1.json"]')
        archive.locator(":scope > summary").click()
        assert "declarations and archive-reviewed associations are separate" in archive.inner_text()
        assert "Archive-reviewed association" in archive.inner_text()
        assert "counts are not added" in archive.inner_text()
        if live:
            record = tmp_path / "search/archive/round-1.json"
            doc = json.loads(record.read_text())
            doc["coverage"], doc["counts"] = "partial", None
            # Partial coverage leaves versions and both rates unknown; observed counts stay.
            adoption = doc["adoption"]
            adoption["unique_hit_revisions"] = None
            for part in ("search_hits", "direct_reads"):
                adoption[part] = {**adoption[part], "state": "unknown"}
            declaration = dict(doc["declarations"][0])
            declarations = archive.locator(
                'details[data-kt-key="search/archive/round-1.json:declarations"]')
            declarations.locator(":scope > summary").click()
            artifact_title = "Changes and result artifacts"
            capture_artifacts = capture.get_by_text(artifact_title, exact=True).first
            archive_artifacts = archive.get_by_text(artifact_title, exact=True).first
            capture_artifacts.click()
            archive_artifacts.click()
            for field, value in (("source", None), ("context_id", []), ("context_id", {})):
                focused_artifacts = archive_artifacts if value == [] else capture_artifacts
                focused_artifacts.focus()
                doc["declarations"][0] = {**declaration, field: value}
                record.write_text(json.dumps(doc))
                playwright.expect(declarations.locator("pre")).to_contain_text(
                    f'"{field}": {json.dumps(value)}', timeout=15000)
                playwright.expect(archive.locator(":scope > summary")).to_contain_text("Partial")
                playwright.expect(archive).to_contain_text("source_mismatch")
                playwright.expect(focused_artifacts).to_be_focused()
                assert capture_artifacts.locator("..").evaluate("n=>n.open")
                assert archive_artifacts.locator("..").evaluate("n=>n.open")
                assert archive.evaluate("n=>n.open")
                assert declarations.evaluate("n=>n.open")
                assert root.get_by_role("button", name="capture", exact=True).get_attribute(
                    "aria-pressed") == "true"
                assert "Not recorded" in archive.get_by_role("table").first.inner_text()
            doc["declarations"][0] = declaration
            record.write_text(json.dumps(doc))
            playwright.expect(archive).not_to_contain_text("source_mismatch", timeout=15000)
            playwright.expect(declarations.locator("pre")).to_contain_text('"caller_declaration"')
        root.get_by_label("Knowledge round").select_option("2")
        assert root.get_by_role("button", name="capture", exact=True).count() == 0
        root.get_by_role("button", name="collect", exact=True).click()
        collect = root.locator('details[data-kt-key="navigation:collect"]')
        assert "collect → find" in collect.inner_text()
        assert "find-lexical-v1" in collect.inner_text()
        assert "use not recorded in this field" in collect.inner_text()
        assert not errors
        if not live:
            assert all(url.startswith("file:") for url in requests)
    finally:
        page.close()
        if server:
            server.shutdown()
            worker.join(timeout=5)
            server.server_close()


@pytest.mark.parametrize("profile_first", [False, True])
def test_chinese_table_fallback_and_narrow_screen(browser, tmp_path, profile_first):
    FIXTURE["build"](tmp_path)
    snapshot = dashboard_snapshot(tmp_path)
    if profile_first:
        snapshot["data"]["review_layout"] = "profile_first"
    path = tmp_path / "dashboard.html"
    path.write_text(render_dashboard(snapshot))
    page = browser.new_page(viewport={"width": 390, "height": 844})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    try:
        page.goto(path.as_uri())
        if not profile_first:
            page.locator("#language-zh").click()
        root = page.locator("#knowledge-navigation")
        root.locator(":scope > details > summary").click()
        root.get_by_role("button", name="catalog", exact=True).click()
        capture = root.locator('details[data-kt-key="navigation:catalog"]')
        assert "knowledge search" in capture.inner_text()
        assert "未请求" in capture.inner_text()
        assert capture.get_by_role("table").first.is_visible()
        page.set_viewport_size({"width": 320, "height": 840})
        assert page.evaluate("document.documentElement.scrollWidth") == 320
        table_region = capture.get_by_role("table").first.locator("..")
        assert table_region.get_attribute("aria-label")
        assert table_region.get_attribute("tabindex") == "0"
        assert not errors
    finally:
        page.close()


@pytest.mark.parametrize("profile_first", [False, True])
def test_knowledge_shortcut_shows_legacy_ranking_cue_and_returned_titles(
    browser, tmp_path, profile_first,
):
    FIXTURE["build"](tmp_path)
    snapshot = dashboard_snapshot(tmp_path)
    if profile_first:
        snapshot["data"]["review_layout"] = "profile_first"
    capture = next(c for c in snapshot["data"]["knowledge_trace"]["retrievals"]
                   if c["context_id"] == "legacy")
    path = tmp_path / "dashboard.html"
    path.write_text(render_dashboard(snapshot), encoding="utf-8")
    page = browser.new_page()
    try:
        page.goto(path.as_uri() + "#knowledge-navigation")
        root = page.locator("#knowledge-navigation")
        panel = root.locator(":scope > details")
        playwright.expect(panel).to_have_attribute("open", "")
        playwright.expect(panel.locator(":scope > summary")).to_be_focused()
        panel.locator(":scope > summary").click()
        link = page.locator("#knowledge-link")
        link.focus()
        page.keyboard.press("Enter")
        playwright.expect(panel).to_have_attribute("open", "")
        playwright.expect(panel.locator(":scope > summary")).to_be_focused()
        card = root.locator("article").filter(has=page.get_by_role("button", name="legacy"))
        assert capture["selection"]["cue"] in card.inner_text()
        card.get_by_role("button", name="legacy").press("Enter")
        detail = root.locator('[data-kt-key="navigation:legacy"]')
        playwright.expect(detail.locator(":scope > summary")).to_be_focused()
        results = detail.get_by_role("table").nth(1)
        for item in capture["items"]:
            assert item["title"] in results.inner_text()
    finally:
        page.close()
