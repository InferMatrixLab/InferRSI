"""Service-reuse round citations."""


import copy
import json

from inferrsi.apps.cli import main
from inferrsi.harness.records import knowledge_capture, service_io
from tests.fixtures.service_reuse import begin, call, commit, diagnose, rejected, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.service_reuse import no_fingerprints as no_fingerprints

QUESTION = "前缀缓存"


def deliver(campaign):
    root = str(campaign["root"])
    assert main(["find", QUESTION, "--session", root, "--limit", "1", "--json"]) == 0
    found = json.loads(campaign["capsys"].readouterr().out)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(campaign["capsys"].readouterr().out)
    reference = opened["reference"]["path"]
    retained = service_io.read(campaign["root"] / reference)
    item = next(context["ref"] for context in knowledge_capture.delivered_contexts(retained))
    return found["reference"]["path"], reference, item


def round_args(campaign, *refs, **config):
    commit(campaign["repo"], **config)
    args = ["--candidate", str(campaign["repo"]), "--hypothesis", "Cited candidate"]
    for ref in refs:
        args += ["--knowledge-ref", ref]
    return args


def attempts(campaign):
    return [item for item in service_io.read(campaign["root"] / "state.json")["attempts"]
            if item["kind"] == "round"]


def test_round_cites_a_read_receipt_and_status_reports_it(campaign):
    begin(campaign)
    _, receipt, _ = deliver(campaign)
    result = call(campaign, "round", *round_args(campaign, receipt, a=90))
    attempt = result["latest_observation"]
    assert attempt["assessment"]["verdict"] == "PASS"
    assert attempt["knowledge_refs"] == [receipt]
    status = call(campaign, "status")
    assert status["rounds"][0]["knowledge_refs"] == [receipt]
    request = json.loads((campaign["root"] / attempt["path"] / "request.json").read_text())
    assert not any("knowledge" in key for key in request)


def test_round_without_a_citation_keeps_its_record_unchanged(campaign):
    begin(campaign)
    call(campaign, "round", *round_args(campaign, a=90))
    assert "knowledge_refs" not in attempts(campaign)[0]
    assert "knowledge_refs" not in call(campaign, "status")["rounds"][0]


def test_round_rejects_other_citations_before_any_dispatch(campaign):
    begin(campaign)
    found, receipt, item = deliver(campaign)
    root = campaign["root"]
    base = ["session", "round", "--session", str(root), *round_args(campaign, a=90)]
    cases = [
        ([found], "Cite a delivered context or CANNBot read receipt from this session"),
        (["knowledge/read-" + "0" * 32 + ".json"], "Cite a delivered context or CANNBot read"),
        ([receipt + "#package:missing"], "Service-reuse rounds cite a Read receipt without"),
        ([receipt + "#" + item], "Service-reuse rounds cite a Read receipt without"),
        ([receipt, receipt], "Cite unique delivered knowledge references"),
    ]
    before = (root / "state.json").read_bytes()
    for refs, message in cases:
        flags = [part for ref in refs for part in ("--knowledge-ref", ref)]
        assert rejected([*base, *flags]) == 2
        assert message in campaign["capsys"].readouterr().err
    assert rejected([*base, "--alternative", "Another option"]) == 2
    assert "Round decision declarations require" in campaign["capsys"].readouterr().err
    assert (root / "state.json").read_bytes() == before
    assert not (root / "rounds").exists()


def test_round_rejects_a_receipt_read_before_a_reference_refresh(campaign):
    begin(campaign)
    _, stale, _ = deliver(campaign)
    conditions = copy.deepcopy(settings()["conditions"])
    conditions.update(id="c1", runtime="changed-stdlib")
    path = campaign["root"].parent / "conditions.json"
    path.write_text(json.dumps(conditions))
    call(campaign, "refresh-references", "--conditions", path, "--reason", "Changed runtime")
    diagnose(campaign)
    root = campaign["root"]
    args = round_args(campaign, stale, a=90)
    before = (root / "state.json").read_bytes()
    assert rejected(["session", "round", "--session", str(root), *args]) == 2
    assert "delivered under the current references" in campaign["capsys"].readouterr().err
    assert (root / "state.json").read_bytes() == before
    _, fresh, _ = deliver(campaign)
    attempt = call(campaign, "round", *round_args(campaign, fresh, a=91))["latest_observation"]
    assert attempt["knowledge_refs"] == [fresh]


def test_each_retry_keeps_its_own_citations(campaign):
    begin(campaign)
    _, first_receipt, _ = deliver(campaign)
    _, retry_receipt, _ = deliver(campaign)
    first = call(campaign, "round", *round_args(campaign, first_receipt, missing_metric=True),
                 expected=2)["latest_observation"]
    assert first["assessment"]["verdict"] == "INCONCLUSIVE"
    retry = call(
        campaign, "round",
        *round_args(campaign, retry_receipt, version="rejected", a=110),
        "--retry-of", first["attempt_id"], "--repair-reason", "Investigated the fixture",
    )["latest_observation"]
    assert retry["attempt_id"] != first["attempt_id"]
    assert [item["knowledge_refs"] for item in attempts(campaign)] == [
        [first_receipt], [retry_receipt],
    ]
    call(campaign, "recover")
    assert [item["knowledge_refs"] for item in attempts(campaign)] == [
        [first_receipt], [retry_receipt],
    ]
    summary = service_io.read(campaign["root"] / "summary.json")
    assert [item["knowledge_refs"] for item in summary["attempts"] if item["kind"] == "round"] == [
        [first_receipt], [retry_receipt],
    ]


def test_cited_round_survives_export_and_dashboard(campaign, tmp_path):
    from inferrsi.apps.delivery import export_bundle, read_bundle
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    begin(campaign)
    _, receipt, _ = deliver(campaign)
    attempt = call(campaign, "round", *round_args(campaign, receipt, a=90))["latest_observation"]
    call(campaign, "final", "--reason", "Cited round accepted")
    root = campaign["root"]
    assert dashboard_snapshot(root)["data"]
    export_bundle(root, tmp_path / "bundle", export_id="cited-round")
    assert read_bundle(tmp_path / "bundle")
    summary = service_io.read(root / "summary.json")
    cited, = [item for item in summary["attempts"] if item["attempt_id"] == attempt["attempt_id"]]
    assert cited["knowledge_refs"] == [receipt]
