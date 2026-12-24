"""Compatibility of optional status hints with the original CLI receipts."""

import hashlib
import json

import pytest

from inferrsi.apps.cli.guidance import guidance, present

_PLAN = {"task_source": "project", "knowledge_allowed": True, "diagnosis_required": True}
_ACTIVE = {"state": "active", "pending": None, "diagnosis": {"id": "one"},
           "next_action": "edit_candidate_and_submit_round", "completed_rounds": 1,
           "round_limit": 3, "remaining_search_seconds": 60, "evaluation_mode": "service_reuse"}


@pytest.fixture
def profile_view(tmp_path):
    from inferrsi.harness.records import ProfileReceipt, retain_profile

    source = tmp_path / "capture"
    raw = b'{"traceEvents":[{"ph":"X","name":"kernel","pid":1,"tid":1,"ts":100,"dur":20}]}'
    source.write_bytes(raw)
    retain_profile(tmp_path, source, ProfileReceipt(
        capture_id="first", attempt_id="attempt", service_id="service", revision="revision",
        metric="kernel_duration", unit="us", capture_started_at="2026-11-28T11:00:00Z",
        capture_ended_at="2026-11-28T11:01:00Z", artifact_ready_at="2026-11-28T11:02:00Z",
        raw_sha256=hashlib.sha256(raw).hexdigest(), decoder_version="chrome-trace-json-v1",
    ))
    return {**_ACTIVE, "latest_observation": {"profiling": {"capture_id": "first"}}}


def test_summarize_requires_replayable_raw_capture(tmp_path, profile_view):
    from inferrsi.harness.records import load_profile_receipt

    (tmp_path / "plan.json").write_text(json.dumps(_PLAN))
    assert "summarize_profile" in present(tmp_path, profile_view)["agent_guidance"]["suggestions"]
    raw, = (tmp_path / "profile-evidence").glob("*.raw")
    raw.unlink()
    assert load_profile_receipt(tmp_path, "first").capture_id == "first"
    assert present(tmp_path, profile_view) is profile_view


def test_discovered_profile_compare_replays_the_suggested_pair(tmp_path, monkeypatch, capsys):
    from inferrsi.apps.cli import main
    from tests.harness.test_profiler import _captures, _frozen_plan, _paired_manifest

    plan = _frozen_plan(tmp_path)
    digest = plan["manifest_sha256"]
    base = _captures(tmp_path, "base", 30)
    candidate = _captures(tmp_path, "candidate", 20)
    view = {**_ACTIVE, "latest_observation": {"profiling": {"capture_id": candidate[0].capture_id}}}
    directory = tmp_path / "profile-evidence"
    plan["manifest"].rename(directory / "diagnostic-bindings.json")
    assert "summarize_profile" in guidance(tmp_path, view, _PLAN)["suggestions"]
    manifest = directory / "comparison.json"
    manifest.write_text("{}", encoding="utf-8")
    assert "compare_profiles" not in guidance(tmp_path, view, _PLAN)["suggestions"]

    manifest.write_text(json.dumps(_paired_manifest(base, candidate)))
    monkeypatch.setenv("INFERRSI_AGENT_GUIDANCE", "1")
    source = "env:INFERRSI_PROFILE_BINDINGS_SHA256"
    for invalid_digest in (None, "0" * 64):
        if invalid_digest is None:
            monkeypatch.delenv("INFERRSI_PROFILE_BINDINGS_SHA256", raising=False)
        else:
            monkeypatch.setenv("INFERRSI_PROFILE_BINDINGS_SHA256", invalid_digest)
        fallback = guidance(tmp_path, view, _PLAN)
        assert "compare_profiles" not in fallback["suggestions"]
        assert source not in fallback["sources"]
    monkeypatch.setenv("INFERRSI_PROFILE_BINDINGS_SHA256", digest)
    hint = guidance(tmp_path, view, _PLAN)
    assert "compare_profiles" in hint["suggestions"]
    assert source in hint["sources"]
    assert digest not in json.dumps(hint)
    assert main(["plugin", "capabilities", "--json"]) == 0
    actions = json.loads(capsys.readouterr().out)["cli_actions"]
    action, = (row for row in actions if row["id"] == "profile.compare")
    values = {"DIR": str(tmp_path), "FILE": str(manifest), "SHA256": digest}
    command = action["command"].split()
    args = [*command, *(values.get(token, token) for token in action["inputs"].split())]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["evidence"]["status"] == "available"
    assert "independent_workload_record" in action["requires"]
    assert args[-2:] == ["--bindings-sha256", digest]
    for invalid in (args[:-2], [*args[:-1], "0" * 64]):
        assert main(invalid) == 0
        assert json.loads(capsys.readouterr().out)["evidence"]["status"] == "unavailable"
    view["latest_observation"]["profiling"]["capture_id"] = base[0].capture_id
    assert "compare_profiles" not in guidance(tmp_path, view, _PLAN)["suggestions"]
    view["latest_observation"]["profiling"]["capture_id"] = candidate[0].capture_id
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
    assert "knowledge" not in hint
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


@pytest.mark.parametrize("marker", [
    {"schema_version": 3}, {"schema_version": 5},
    {"service_lifetime": {"scope": "attempt"}}, {"evaluation_mode": "service_reuse"},
])
def test_service_plan_never_advertises_directory_without_a_receipt_mode(tmp_path, marker):
    plan = {**_PLAN, **marker}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    receipt = {key: value for key, value in _ACTIVE.items() if key != "evaluation_mode"}
    assert present(tmp_path, receipt) is receipt

    receipt["latest_observation"] = {"assessment": {"quality_passed": False}}
    hint = present(tmp_path, receipt)["agent_guidance"]
    assert hint["suggestions"] == ["investigate_quality_before_speed"]
    assert "knowledge" not in hint
