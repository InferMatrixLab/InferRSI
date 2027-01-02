"""A round records whether its submitter declared a knowledge selection."""

import json
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from tests.apps.test_optimization_session import diagnose, round_arguments
from tests.apps.test_optimization_session import session as session  # noqa: F401
from tests.apps.test_optimization_session import task as task  # noqa: F401


def delivered(session, capsys, monkeypatch):
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    assert main(["knowledge", "directory", "--session", str(session)]) == 0
    catalog = json.loads(capsys.readouterr().out)
    root = Path(catalog["path"])
    inventory = json.loads((session / catalog["reference"]["path"]).read_bytes())
    row = next(item for item in inventory["items"] if item["resource"].endswith(".md"))
    citation = (root / row["file"]).relative_to(session).as_posix()
    assert main(["knowledge", "directory", "--session", str(session), "--cite", citation]) == 0
    return json.loads(capsys.readouterr().out)["reference"]["path"]


def record(session, capsys):
    state = json.loads((session / "state.json").read_bytes())
    return state["rounds"][-1]


def test_explicit_selection_abstention_and_missing_declaration_are_distinct(
        session, capsys, monkeypatch):
    ref = delivered(session, capsys, monkeypatch)

    assert main([*round_arguments(session, 2), "--knowledge-ref", ref]) == 0
    capsys.readouterr()
    selected = record(session, capsys)
    assert selected["knowledge_selection"] == "selected"
    assert selected["knowledge_refs"] == [ref]

    diagnose(session, capsys)
    assert main([*round_arguments(session, 3), "--no-knowledge-ref"]) == 0
    capsys.readouterr()
    abstained = record(session, capsys)
    assert abstained["knowledge_selection"] == "abstained"
    assert abstained["knowledge_refs"] == []

    diagnose(session, capsys)
    assert main(round_arguments(session, 4)) == 0
    capsys.readouterr()
    unknown = record(session, capsys)
    assert "knowledge_selection" not in unknown
    assert unknown["knowledge_refs"] is None


def test_both_selection_flags_are_rejected_without_spending_a_round(
        session, capsys, monkeypatch):
    ref = delivered(session, capsys, monkeypatch)
    before = (session / "state.json").read_bytes()
    with pytest.raises(SystemExit) as error:
        main([*round_arguments(session, 2), "--knowledge-ref", ref, "--no-knowledge-ref"])
    assert error.value.code == 2
    assert "not both" in capsys.readouterr().err
    assert (session / "state.json").read_bytes() == before


def test_abstention_needs_no_delivered_receipt(session, capsys):
    assert main([*round_arguments(session, 2), "--no-knowledge-ref"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["completed_rounds"] == 1
    assert record(session, capsys)["knowledge_selection"] == "abstained"


def test_round_receipt_reports_the_selection_state(session, capsys, monkeypatch):
    ref = delivered(session, capsys, monkeypatch)
    assert main([*round_arguments(session, 2), "--knowledge-ref", ref]) == 0
    capsys.readouterr()
    assert main(["session", "status", "--session", str(session),
                 "--round-receipt", "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["knowledge_selection"] == "selected"
    assert receipt["knowledge_uses"] == []


def test_round_receipt_marks_a_pre_fix_round_unknown(session, capsys, monkeypatch):
    import hashlib

    ref = delivered(session, capsys, monkeypatch)
    assert main([*round_arguments(session, 2), "--knowledge-ref", ref]) == 0
    capsys.readouterr()
    path = session / "state.json"
    state = json.loads(path.read_bytes())
    record = state["rounds"][0]
    observation = session / record["path"] / "observation.json"
    document = json.loads(observation.read_bytes())
    assert document.pop("knowledge_selection") == "selected"
    raw = json.dumps(document, ensure_ascii=False).encode("utf-8")
    observation.write_bytes(raw)
    record.pop("knowledge_selection")
    record["observation_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(state), encoding="utf-8")
    assert main(["session", "status", "--session", str(session),
                 "--round-receipt", "1"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["knowledge_selection"] == "unknown"
    assert receipt["knowledge_uses"] == []


def test_typed_empty_selection_is_an_abstention(session, capsys):
    from inferrsi.harness import executor, manager
    from inferrsi.knowledge.ranking_policy import managed_ranking_policy

    candidate = session / "work/candidate.py"
    candidate.write_text("FACTOR = 2\n", encoding="utf-8")
    manager.run_session(
        manager.EvaluateSessionRound(session=session, candidate=candidate,
                                     hypothesis="Test factor 2", knowledge_ref=[]),
        ranking_policy_for=managed_ranking_policy, assess_packaged=executor.assess_packaged_task,
    )
    state = json.loads((session / "state.json").read_bytes())
    assert state["rounds"][-1]["knowledge_selection"] == "abstained"
    assert state["rounds"][-1]["knowledge_refs"] == []


def strip_selection(session):
    """Make a round look like a pre-fix record that never declared a selection."""
    import hashlib

    path = session / "state.json"
    state = json.loads(path.read_bytes())
    record = state["rounds"][-1]
    observation = session / record["path"] / "observation.json"
    document = json.loads(observation.read_bytes())
    document.pop("knowledge_selection")
    raw = json.dumps(document, ensure_ascii=False).encode("utf-8")
    observation.write_bytes(raw)
    record.pop("knowledge_selection")
    record["observation_sha256"] = hashlib.sha256(raw).hexdigest()
    path.write_text(json.dumps(state), encoding="utf-8")


def test_views_separate_selected_abstained_and_unknown(session, capsys):
    from inferrsi.apps.views.managed_search_path import managed_path
    from tests.apps.test_campaign_task_selection import BASELINE_CUE

    assert main(["find", BASELINE_CUE, "--session", str(session), "--backend", "cuda",
                 "--limit", "2"]) == 0
    hit = json.loads(capsys.readouterr().out)["items"][0]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    citation = opened["reference"]["path"] + "#" + hit["material_ref"]

    assert main([*round_arguments(session, 2), "--knowledge-ref", citation]) == 0
    capsys.readouterr()
    review = managed_path(session)
    assert review["iterations"][0]["knowledge_selection"] == "selected"
    assert review["retrievals"][-1]["items"][0]["declared_used"] is True

    diagnose(session, capsys)
    assert main([*round_arguments(session, 3), "--no-knowledge-ref"]) == 0
    capsys.readouterr()
    assert managed_path(session)["iterations"][1]["knowledge_selection"] == "abstained"

    strip_selection(session)
    review = managed_path(session)
    assert review["iterations"][1]["knowledge_selection"] == "unknown"
    assert review["iterations"][1]["knowledge_refs"] == []
    # The earlier selected round still declares its own citation.
    assert review["iterations"][0]["knowledge_refs"] == [hit["material_ref"]]


def test_an_earlier_delivery_can_be_selected_in_a_later_round(session, capsys):
    from tests.apps.test_campaign_task_selection import BASELINE_CUE

    assert main(["find", BASELINE_CUE, "--session", str(session), "--backend", "cuda",
                 "--limit", "2"]) == 0
    hit = json.loads(capsys.readouterr().out)["items"][0]
    assert main(hit["read_args"]) == 0
    opened = json.loads(capsys.readouterr().out)
    citation = opened["reference"]["path"] + "#" + hit["material_ref"]
    assert main([*round_arguments(session, 2), "--no-knowledge-ref"]) == 0
    capsys.readouterr()
    diagnose(session, capsys)
    assert main([*round_arguments(session, 3), "--knowledge-ref", citation]) == 0
    capsys.readouterr()
    state = json.loads((session / "state.json").read_bytes())
    assert [row["knowledge_selection"] for row in state["rounds"]] == ["abstained", "selected"]
    assert state["rounds"][1]["knowledge_refs"] == [citation]


def test_export_and_live_views_agree_on_the_selection_state(session, capsys, monkeypatch):
    from inferrsi.apps.delivery import project
    from inferrsi.apps.views.managed_search_path import managed_path

    ref = delivered(session, capsys, monkeypatch)
    assert main([*round_arguments(session, 2), "--knowledge-ref", ref]) == 0
    capsys.readouterr()
    diagnose(session, capsys)
    assert main([*round_arguments(session, 3), "--no-knowledge-ref"]) == 0
    capsys.readouterr()
    strip_selection(session)
    live = [row["knowledge_selection"] for row in managed_path(session)["iterations"]]
    assert live == ["selected", "unknown"]
    _, result, _ = project(session, export_id="selection-state")
    exported = [row["knowledge_attribution"] for row in result["rounds"]]
    assert exported == ["agent_declared", "unknown"]


def test_dashboard_shows_three_states_without_managed_queries(session, capsys, monkeypatch):
    from inferrsi.apps.views.dashboard import dashboard_snapshot

    ref = delivered(session, capsys, monkeypatch)
    assert main(round_arguments(session, 2)) == 0
    capsys.readouterr()
    diagnose(session, capsys)
    assert main([*round_arguments(session, 3), "--knowledge-ref", ref]) == 0
    capsys.readouterr()
    diagnose(session, capsys)
    assert main([*round_arguments(session, 4), "--no-knowledge-ref"]) == 0
    capsys.readouterr()
    data = dashboard_snapshot(session)["data"]
    assert data["managed_retrievals"] == []
    assert [row["knowledge_selection"] for row in data["candidates"]] == [
        "unknown", "selected", "abstained"]
    assert all(row["knowledge_uses"] == [] for row in data["candidates"])
