"""Compatibility of optional status hints with the original CLI receipts."""

import json

import pytest

from inferrsi.apps.cli.guidance import guidance, present

_PLAN = {"task_source": "project", "knowledge_allowed": True, "diagnosis_required": True}
_ACTIVE = {"state": "active", "pending": None, "diagnosis": {"id": "one"},
           "next_action": "edit_candidate_and_submit_round", "completed_rounds": 1,
           "round_limit": 3, "remaining_search_seconds": 60, "evaluation_mode": "service_reuse"}


def test_never_guess_profile_comparability(tmp_path, monkeypatch):
    from inferrsi.harness import records
    from inferrsi.harness.analyzer import profile_diagnostics

    (tmp_path / "profile-evidence").mkdir()
    view = {**_ACTIVE, "latest_observation": {"profiling": {"capture_id": "first"}}}
    monkeypatch.setattr(records, "load_profile_receipt", lambda root, key: key)
    assert "summarize_profile" in guidance(tmp_path, view, _PLAN)["suggestions"]
    manifest = tmp_path / "profile-evidence/comparison.json"
    manifest.write_text("{}", encoding="utf-8")
    assert "compare_profiles" not in guidance(tmp_path, view, _PLAN)["suggestions"]

    manifest.write_text(json.dumps({"candidate": [{"capture_id": "first"}]}))

    def replay(*args, **kwargs):
        return {"evidence": {"status": status}}

    monkeypatch.setattr(profile_diagnostics, "compare_manifest", replay)
    status = "unavailable"
    assert "compare_profiles" not in guidance(tmp_path, view, _PLAN)["suggestions"]
    status = "available"
    assert "compare_profiles" in guidance(tmp_path, view, _PLAN)["suggestions"]
    manifest.write_text(json.dumps({"candidate": [{"capture_id": "stale"}]}))
    assert "compare_profiles" not in guidance(tmp_path, view, _PLAN)["suggestions"]
    view["pending"] = {"kind": "round"}
    assert guidance(tmp_path, view, _PLAN) is None


@pytest.mark.parametrize("busy", [
    {"pending": {"kind": "round"}}, {"progress": {"stage": "measured"}},
    {"cleanup_unconfirmed": True}, {"read_only": True}, {"state": "blocked"},
    {"state": "completed"}, {"remaining_search_seconds": 0}, {"completed_rounds": 3},
])
def test_unavailable_search_never_offers_components(tmp_path, busy):
    receipt = {**_ACTIVE, "evaluation_mode": "abba", **busy}
    assert guidance(tmp_path, receipt, _PLAN) is None


def test_status_distinguishes_evidence_and_knowledge_scope(tmp_path):
    view = {**_ACTIVE, "latest_observation": {"assessment": {"quality_passed": False}}}
    hint = guidance(tmp_path, view, _PLAN)
    assert "knowledge" not in hint  # Service reuse keeps its existing retrieval protocol.
    assert hint["suggestions"] == ["investigate_quality_before_speed"]
    assert hint["device_availability"] == "unknown"
    general = {**view, "evaluation_mode": "abba"}
    assert "knowledge" not in guidance(tmp_path, general, {**_PLAN, "knowledge_allowed": False})
    assert guidance(tmp_path, general, _PLAN)["knowledge"]["actions"] == ["knowledge.directory"]
    initial = {**general, "diagnosis": None, "next_action": "record_bottleneck_diagnosis"}
    assert "knowledge" not in guidance(tmp_path, initial, _PLAN)
    assert "record_measured_bottleneck" in guidance(tmp_path, initial, _PLAN)["suggestions"]
    exhausted = {**general, "can_finalize": True, "completed_rounds": 3}
    assert guidance(tmp_path, exhausted, _PLAN)["suggestions"] == ["consider_independent_final"]


def test_missing_or_invalid_optional_input_preserves_receipt(tmp_path, monkeypatch):
    receipt = {**_ACTIVE, "evaluation_mode": "abba"}
    before = json.dumps(receipt)
    assert present(tmp_path, receipt) is receipt
    plan = tmp_path / "plan.json"
    plan.write_text("{", encoding="utf-8")
    assert present(tmp_path, receipt) is receipt
    plan.write_text(json.dumps(_PLAN), encoding="utf-8")
    result = present(tmp_path, receipt)
    assert result["receipt"] is receipt
    assert result["agent_guidance"]["schema_version"] == 1

    def unavailable(*args):
        raise OSError("unreadable evidence")

    monkeypatch.setattr("inferrsi.apps.cli.guidance._profiles", unavailable)
    assert present(tmp_path, receipt) is receipt
    assert json.dumps(receipt) == before
