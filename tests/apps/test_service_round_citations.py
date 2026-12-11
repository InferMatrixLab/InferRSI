"""A service-reuse round cites only local Read receipts of its session and epoch."""

import json

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.manager import _state as optimization
from inferrsi.harness.records import service_io
from tests.fixtures.service_reuse import begin, call, commit, diagnose, rejected, settings
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.service_reuse import no_fingerprints as no_fingerprints

QUESTION = "前缀缓存"


def read_hit(campaign, question=QUESTION):
    """Find one hit in this session, read it, and return the delivery receipt path."""
    assert main(["find", question, "--session", str(campaign["root"]),
                 "--limit", "1", "--json"]) == 0
    found = json.loads(campaign["capsys"].readouterr().out)
    service_io.no_fingerprints(found)
    hit, = found["items"]
    assert main(hit["read_args"]) == 0
    opened = json.loads(campaign["capsys"].readouterr().out)
    assert opened["content"]
    service_io.no_fingerprints(opened)
    return opened["reference"]["path"]


def round_arguments(campaign, *extra):
    return ["session", "round", "--session", str(campaign["root"]),
            "--candidate", str(campaign["repo"]),
            "--hypothesis", "Cite the retained Read", *extra]


def retained_state(campaign):
    return json.loads((campaign["root"] / "state.json").read_bytes())


def attempt_by_id(campaign, attempt_id):
    return next(item for item in retained_state(campaign)["attempts"]
                if item["attempt_id"] == attempt_id)


def test_service_round_records_a_same_session_current_epoch_read(campaign):
    begin(campaign)
    receipt = read_hit(campaign)
    commit(campaign["repo"], version="candidate", a=80, b=80)
    result = call(campaign, "round", "--candidate", campaign["repo"],
                  "--hypothesis", "Cite the retained Read", "--knowledge-ref", receipt)
    attempt = result["latest_observation"]
    assert attempt["knowledge_refs"] == [receipt]
    root = campaign["root"]
    recorded = attempt_by_id(campaign, attempt["attempt_id"])
    assert recorded["knowledge_refs"] == [receipt]
    observation = json.loads((root / attempt["path"] / "observation.json").read_bytes())
    assert observation["knowledge_refs"] == [receipt]
    status = call(campaign, "status")
    assert status["rounds"][-1]["knowledge_refs"] == [receipt]
    assert status["latest_observation"]["knowledge_refs"] == [receipt]


def test_service_round_refuses_a_find_receipt_before_launch(campaign):
    begin(campaign)
    assert main(["find", QUESTION, "--session", str(campaign["root"]), "--limit", "1"]) == 0
    found = json.loads(campaign["capsys"].readouterr().out)
    commit(campaign["repo"], version="candidate", a=80, b=80)
    before = (campaign["root"] / "state.json").read_bytes()
    assert rejected(round_arguments(campaign, "--knowledge-ref",
                                    found["reference"]["path"])) == 2
    assert "not a Find or external result" in campaign["capsys"].readouterr().err
    assert (campaign["root"] / "state.json").read_bytes() == before
    assert retained_state(campaign)["pending"] is None
    assert not (campaign["root"] / "rounds").exists()


def test_service_round_refuses_a_read_from_another_session(campaign):
    begin(campaign)
    other_root = campaign["root"].parent / "other-session"
    start = list(campaign["start"])
    start[start.index("--session") + 1] = str(other_root)
    other = {"root": other_root, "start": start, "capsys": campaign["capsys"]}
    begin(other)
    foreign = read_hit(other)
    commit(campaign["repo"], version="candidate", a=80, b=80)
    before = (campaign["root"] / "state.json").read_bytes()
    assert rejected(round_arguments(campaign, "--knowledge-ref", foreign)) == 2
    assert "retained by this service-reuse session" in campaign["capsys"].readouterr().err
    assert (campaign["root"] / "state.json").read_bytes() == before
    assert not (campaign["root"] / "rounds").exists()


def test_service_round_refuses_a_stale_read_after_reference_refresh(campaign, tmp_path):
    begin(campaign)
    stale = read_hit(campaign)
    conditions = tmp_path / "conditions.json"
    conditions.write_text(json.dumps({**settings()["conditions"], "id": "c1",
                                      "runtime": "changed"}))
    call(campaign, "refresh-references", "--conditions", conditions,
         "--reason", "Changed test runtime")
    diagnose(campaign)
    commit(campaign["repo"], version="c1-accepted", a=92, b=90)
    assert rejected(round_arguments(campaign, "--knowledge-ref", stale)) == 2
    assert "current reference epoch" in campaign["capsys"].readouterr().err
    assert not (campaign["root"] / "rounds").exists()
    fresh = read_hit(campaign)
    result = call(campaign, "round", "--candidate", campaign["repo"],
                  "--hypothesis", "Cite the current-epoch Read", "--knowledge-ref", fresh)
    assert result["latest_observation"]["knowledge_refs"] == [fresh]
    assert retained_state(campaign)["reference_epoch"] == 1


def test_service_retry_records_its_own_citation(campaign):
    begin(campaign)
    first_receipt = read_hit(campaign)
    second_receipt = read_hit(campaign)
    assert first_receipt != second_receipt
    commit(campaign["repo"], version="missing", missing_metric=True)
    first = call(campaign, "round", "--candidate", campaign["repo"],
                 "--hypothesis", "First attempt citation",
                 "--knowledge-ref", first_receipt, expected=2)["latest_observation"]
    assert first["knowledge_refs"] == [first_receipt]
    commit(campaign["repo"], version="rejected", a=110)
    retried = call(campaign, "round", "--candidate", campaign["repo"],
                   "--hypothesis", "Retry citation",
                   "--retry-of", first["attempt_id"],
                   "--repair-reason", "Investigated and repaired fixture",
                   "--knowledge-ref", second_receipt)["latest_observation"]
    assert retried["knowledge_refs"] == [second_receipt]
    assert retried["round_number"] == first["round_number"]
    assert attempt_by_id(campaign, first["attempt_id"])["knowledge_refs"] == [first_receipt]
    assert attempt_by_id(campaign, retried["attempt_id"])["knowledge_refs"] == [second_receipt]
    assert call(campaign, "status")["rounds"][-1]["knowledge_refs"] == [second_receipt]


@pytest.mark.parametrize("flag", [("--alternative", "Other option"),
                                  ("--selection-reason", "Chosen for the fixture")])
def test_service_round_keeps_other_declarations_refused(campaign, flag):
    begin(campaign)
    commit(campaign["repo"], version="candidate", a=80, b=80)
    assert rejected(round_arguments(campaign, *flag)) == 2
    assert "require a benchmark or AB/BA campaign" in campaign["capsys"].readouterr().err
    assert not (campaign["root"] / "rounds").exists()


def test_service_session_keeps_knowledge_read_refused(campaign):
    begin(campaign)
    code = rejected(["benchmarks", "session", "knowledge-read",
                     "--session", str(campaign["root"]),
                     "--search-ref", "knowledge/find-000.json", "--locator", "external:hit"])
    assert code == 2
    assert "External round knowledge requires a benchmark or AB/BA campaign" in (
        campaign["capsys"].readouterr().err
    )


def test_round_help_names_both_citation_modes(capsys):
    with pytest.raises(SystemExit) as result:
        main(["session", "round", "--help"])
    assert result.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "A one-shot benchmark or AB/BA round accepts a path, path#item-ref or CANNBot" in text
    assert (
        "A round with a per-attempt service instance accepts only a local Read receipt "
        "from this session and the current reference epoch" in text
    )


def synthetic_session(tmp_path):
    root = tmp_path / "campaign"
    (root / "knowledge").mkdir(parents=True)
    (root / "knowledge/read-1.json").write_text(json.dumps({
        "kind": "service_knowledge_context",
        "context_id": "read-1",
        "request": {"search_ref": "knowledge/find-1.json"},
        "retrieval": {"entrypoint": "read"},
        "contexts": [{
            "ref": "package:inferrsi.example",
            "revision": "r1",
            "resources": [{"path": "SKILL.md", "role": "core", "content": "body"}],
        }],
    }), encoding="utf-8")
    state = {
        "reference_epoch": 0,
        "contexts": [
            {"path": "knowledge/find-1.json", "kind": "knowledge_search", "round": 1},
            {"path": "knowledge/read-1.json", "kind": "delivered_context", "round": 1,
             "search_ref": "knowledge/find-1.json", "reference_epoch": 0},
        ],
    }
    return root, state


def test_validate_service_round_refs_checks_receipt_identity(tmp_path):
    root, state = synthetic_session(tmp_path)
    valid = ["knowledge/read-1.json", "knowledge/read-1.json#package:inferrsi.example"]
    assert optimization._validate_service_round_refs(root, state, valid) == valid
    with pytest.raises(ValueError, match="retained by this service-reuse session"):
        optimization._validate_service_round_refs(root, state, ["knowledge/read-9.json"])
    with pytest.raises(ValueError, match="not a Find or external result"):
        optimization._validate_service_round_refs(root, state, ["knowledge/find-1.json"])
    with pytest.raises(ValueError, match="unique"):
        optimization._validate_service_round_refs(root, state, valid[:1] * 2)
    with pytest.raises(ValueError, match="delivered by this Read receipt"):
        optimization._validate_service_round_refs(
            root, state, ["knowledge/read-1.json#package:other"])
    stale = {**state, "reference_epoch": 1}
    with pytest.raises(ValueError, match="current reference epoch"):
        optimization._validate_service_round_refs(root, stale, ["knowledge/read-1.json"])
    unregistered = {**state, "contexts": [state["contexts"][1]]}
    with pytest.raises(ValueError, match="registered Find"):
        optimization._validate_service_round_refs(
            root, unregistered, ["knowledge/read-1.json"])
    (root / "knowledge/read-1.json").write_text(json.dumps({
        "kind": "service_knowledge_context",
        "context_id": "read-1",
        "request": {"search_ref": "knowledge/find-1.json"},
        "retrieval": {"entrypoint": "read"},
        "contexts": [{"ref": "package:inferrsi.example", "revision": "r1",
                      "resources": [{"path": "SKILL.md", "role": "core", "content": ""}]}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="delivered resources"):
        optimization._validate_service_round_refs(root, state, ["knowledge/read-1.json"])
