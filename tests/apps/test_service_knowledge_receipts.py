"""Service Find discovers hits and a scoped Read records the bytes it returns."""

from inferrsi.harness.manager import read_session_records
from inferrsi.harness.records import service_io
from tests.apps.test_service_knowledge_snapshot import LINK, find, read
from tests.apps.test_service_knowledge_snapshot import installed_source as installed_source
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.service_reuse import rejected


def test_service_read_keeps_empty_receipt_and_counts_only_body_delivery(campaign, installed_source):
    (installed_source["primary"].parent / LINK).write_bytes(b"")
    root = campaign["root"]
    found = find(campaign)
    hit, = found["items"]

    empty = read(campaign, [*hit["read_args"], "--resource", LINK])
    body = read(campaign, hit["read_args"])
    assert empty["content"] == ""
    body_bytes = body["content"].encode("utf-8")
    assert body_bytes and installed_source["body"].startswith(body_bytes)

    for result, kind, size in ((empty, "empty_context", 0),
                               (body, "delivered_context", len(body_bytes))):
        ref = result["reference"]
        assert ref["kind"] == kind
        receipt = service_io.read(root / ref["path"])
        assert receipt["prepared_not_consumed"] is True
        assert receipt["context_bytes_used"] == size

    _, _, summary = read_session_records(root)
    assert [(item["path"], item["kind"]) for item in summary["knowledge_deliveries"]] == [
        (found["reference"]["path"], "knowledge_search"),
        (empty["reference"]["path"], "empty_context"),
        (body["reference"]["path"], "delivered_context"),
    ]


def test_service_find_and_collect_reject_context_packing(campaign):
    found = find(campaign)
    hit, = found["items"]
    root = campaign["root"]
    state = (root / "state.json").read_bytes()
    for budget in ("1", "65536"):
        assert rejected(["find", found["query"], "--session", str(root),
                         "--context-bytes", budget]) == 2
        assert "--context-bytes" in campaign["capsys"].readouterr().err

    assert rejected(["collect", "--archive", str(root), "--capture-id", "bounded",
                     "--id", hit["material_ref"], "--context-bytes", "1"]) == 2
    assert "manual record writes are disabled" in campaign["capsys"].readouterr().err
    assert (root / "state.json").read_bytes() == state
    assert not (root / "knowledge" / "bounded.json").exists()
