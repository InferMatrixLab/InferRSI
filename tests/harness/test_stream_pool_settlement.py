"""Synthetic contract data, not a hardware result. Native sessions use the CPU-only fixture."""

import copy
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from inferrsi.harness.manager.stream_pool import settlement
from inferrsi.harness.manager.stream_pool.settlement import collect_settlement, collect_settlements
from inferrsi.harness.records import service_io
from inferrsi.harness.records.stream_pool import observation
from inferrsi.harness.records.stream_pool.projection import classify
from tests.fixtures.service_reuse import begin, call, submit
from tests.fixtures.service_reuse import campaign as campaign
from tests.fixtures.service_reuse import no_fingerprints as no_fingerprints


@pytest.fixture
def committed(campaign):
    begin(campaign)
    submit(campaign, a=90)
    return campaign["root"]


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _state(root):
    return json.loads((root / "state.json").read_bytes())


def _store(root, state, index=-1):
    attempt = state["attempts"][index]
    _write(root / "state.json", state)
    _write(root / attempt["path"] / "observation.json", attempt)


def _tree(root):
    return {
        p.relative_to(root): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None)
        for p in root.rglob("*")
    }


def _binding(root):
    state = _state(root)
    a = state["attempts"][-1]
    return dict(
        pool_id="pool", slot_id="A", slot_generation=1, operation_id="op",
        session_id=f"{root.stat().st_dev}:{root.stat().st_ino}", attempt_id=a["attempt_id"],
        revision=a["revision"], source_revision="source-v1", reference_epoch=0,
        protocol_id=state["protocol_id"], run_id=a["execution"]["binding"]["run_id"],
    )


def test_quiescent_session_has_a_stable_index_and_no_transient_writes(committed, monkeypatch):
    root = committed
    before = _tree(root)

    def forbidden(*args, **kwargs):
        pytest.fail("A reader must not enter command, dispatch or recovery paths")

    for name in ("_locked", "_reacquire_session", "_service_execute", "recover",
                 "_dispatch_downstream_after_precheck"):
        monkeypatch.setattr(settlement._state, name, forbidden)
    monkeypatch.setattr(settlement._service_search, "cleanup_status", forbidden)
    first = collect_settlement(root)
    assert first == collect_settlement(root)
    assert first["status"] == "observed"
    original = _state(root)
    baseline, candidate = first["records"]
    assert not baseline["current_eligible"]
    assert candidate["assessment"] == original["attempts"][-1]["assessment"]
    assert candidate["current_eligible"] and candidate["in_acceptance_list"]
    assert candidate["selected"] and candidate["current_best"]
    assert candidate["cleanup"]["domain_empty"] is True
    assert candidate["execution"]["measurements"]["samples"]["a"] == [90, 90]
    assert candidate["sampling"]["repetitions"] == 2
    assert [s["id"] for s in first["scenarios"]] == ["a", "b"]
    assert len(candidate["execution"]["checkpoint"]["measurement_results"]) == 2
    assert not candidate["gaps"]
    assert first["rounds"][0]["comparable"] and not first["rounds"][0]["search_only"]
    assert {g["field"] for g in first["pool_gaps"]} == {"S0", "S2", "same_window_canary"}
    service_io.no_fingerprints(first)
    # The process-local hook cannot be unregistered. Isolate it from unrelated pytest writes.
    script = """
import json, os, sys
from pathlib import Path
from inferrsi.harness.manager.stream_pool.settlement import collect_settlement

root = Path(sys.argv[1])
events = []
def audit(event, args):
    if event in ("subprocess.Popen", "os.system"):
        events.append(event)
        return
    if event == "open" and not args[2] & (
        os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    ):
        return
    if event in ("open", "os.remove", "os.mkdir", "os.rename", "os.rmdir", "os.link",
                 "os.symlink", "os.chmod", "os.truncate", "os.utime"):
        for path in args[:2] if event in ("os.rename", "os.link", "os.symlink") else args[:1]:
            if (isinstance(path, (str, bytes))
                    and Path(os.fsdecode(path)).resolve().is_relative_to(root)):
                events.append(event)

sys.addaudithook(audit)
result = collect_settlement(root)
assert events == [], events
control = root / "transient-control"
control.write_bytes(b"x")
control.unlink()
assert "open" in events and "os.remove" in events, events
print(json.dumps(result))
"""
    child = subprocess.run(
        [sys.executable, "-B", "-c", script, str(root)], cwd=Path(__file__).parents[2] / "src",
        capture_output=True, text=True, check=True, timeout=60,
    )
    assert json.loads(child.stdout) == first
    assert before == _tree(root)


def test_binding_uses_exact_attempt_source_and_epoch(committed, tmp_path):
    root = committed
    other = tmp_path / "other"
    shutil.copytree(root, other)
    b = _binding(root)
    single = collect_settlement(root, b)
    assert single["status"] == "observed"
    assert single["binding"] == b
    assert len(single["records"]) == 1 and single["records"][0]["current_eligible"]
    assert collect_settlement(other, b)["status"] == "quarantined"
    for key, wrong in (
        ("slot_generation", True), ("slot_generation", 1.0), ("slot_generation", "1"),
        ("slot_generation", 0), ("reference_epoch", False), ("reference_epoch", 1),
        ("revision", "other"), ("run_id", "another"), ("protocol_id", "wrong"),
    ):
        result = collect_settlement(root, {**b, key: wrong})
        assert result["status"] == "quarantined" and not result["records"], key
    uncommitted = {**b, "attempt_id": "not-committed"}
    _write(root / "progress.json", {"attempt_id": "not-committed", "status": "settled"})
    assert collect_settlement(root, uncommitted)["status"] == "pending"
    assert collect_settlements([(root, b)] * 2)["sessions"] == [single]
    for field in ("operation_id", "revision", "source_revision", "run_id"):
        conflict = {**b, field: "another"}
        for pair in ((b, conflict), (conflict, b)):
            (result,) = collect_settlements([(root, req) for req in pair])["sessions"]
            assert result["status"] == "quarantined" and not result["records"]
            assert result["gaps"][0]["reason_kind"] == "conflict"
            assert result["conflict_key"]["attempt_id"] == b["attempt_id"]


def test_reservations_cannot_relabel_a_native_attempt(committed, tmp_path):
    original = _binding(committed)
    other = tmp_path / "other"
    shutil.copytree(committed, other)
    for root, changes in (
        (committed, {"slot_generation": 2, "operation_id": "new"}),
        (committed, {"slot_id": "B", "operation_id": "new", "source_revision": "another"}),
        (other, {"session_id": observation.root_id(other), "operation_id": "new"}),
        (other, {"session_id": observation.root_id(other), "slot_id": "B"}),
    ):
        pair = [(committed, original), (root, {**original, **changes})]
        for ordered in (pair, pair[::-1]):
            conflicts = collect_settlements(ordered)["sessions"]
            assert len(conflicts) == 2
            for i, result in enumerate(conflicts):
                assert result["status"] == "quarantined" and not result["records"]
                assert result["gaps"][0]["reason_kind"] == "conflict"
                assert result["request_indices"] == [i]
    state = _state(committed)
    state["attempts"][-1]["source_revision"] = "conflicting"
    _store(committed, state)
    assert collect_settlement(committed, original)["gaps"][0]["field"] == "source_revision"


def test_invalid_round_membership_never_inherits_current_acceptance(committed):
    original = _state(committed)
    for slot, attempt in (
        ({"terminal": False}, {}), ({"terminal": 1}, {}),
        ({"attempt_ids": ["unknown"]}, {}), ({"attempt_ids": []}, {}),
        ({"attempt_ids": original["rounds"][0]["attempt_ids"] * 2}, {}),
        ({"reference_epoch": 1}, {}), ({"reference_epoch": False}, {}),
        ({"number": 7}, {}), ({}, {"round_number": 7}), ({}, {"round_number": True}),
        ({}, {"selected": "false"}),
    ):
        state = copy.deepcopy(original)
        state["rounds"][0].update(slot)
        state["attempts"][-1].update(attempt)
        _store(committed, state)
        result = collect_settlement(committed)
        assert result["gaps"] or result["records"][-1]["gaps"], (slot, attempt)
        assert not any(r["current_eligible"] for r in result["records"]), (slot, attempt)
    state = copy.deepcopy(original)
    del state["rounds"][0]["attempt_ids"]
    _store(committed, state)
    result = collect_settlement(committed)
    assert result["rounds"][0]["attempt_ids"] is None and result["gaps"]
    assert not result["records"][-1]["current_eligible"]


def test_eligibility_is_literal_and_both_copies_are_checked(committed):
    root = committed
    state = _state(root)
    a = state["attempts"][-1]
    for value in (True, False, None, "true", 1, 1.0, 0, ...):
        if value is ...:
            a["assessment"].pop("eligible")
        else:
            a["assessment"]["eligible"] = value
        _store(root, state)
        result = collect_settlement(root)
        if type(value) is bool or value is ...:
            item = result["records"][-1]
            assert item["current_eligible"] is (value is True)
            if value is ...:
                assert item["assessment"]["eligible"] is None
                assert "assessment.eligible" in {g["field"] for g in item["gaps"]}
            else:
                assert item["assessment"] == a["assessment"]
        else:
            assert result["status"] == "quarantined", value
    for control, observed in ((True, 1), (1, True)):
        a["assessment"]["eligible"] = control
        _write(root / "state.json", state)
        a["assessment"]["eligible"] = observed
        _write(root / a["path"] / "observation.json", a)
        result = collect_settlement(root)
        assert result["gaps"][0]["field"] == "assessment.eligible"
        assert result["gaps"][0]["reason_kind"] == "mismatch"
        assert not result["records"]


def test_integer_identities_and_acceptance_are_independent(committed):
    root = committed
    state = _state(root)
    state["accepted_attempt_ids"] = []
    _write(root / "state.json", state)
    item = collect_settlement(root)["records"][-1]
    assert item["assessment"]["eligible"] and not item["current_eligible"]
    for field, valid, invalid in (
        ("reference_epoch", 0, False), ("reference_epoch", 0, 0.0),
        ("reference_epoch", 0, -1), ("slot_generation", 1, True),
        ("slot_generation", 1, "1"), ("slot_generation", 1, 0),
    ):
        row = state["attempts"][-1]
        for stored, retained in ((valid, invalid), (invalid, valid), (invalid, invalid)):
            row[field] = stored
            _write(root / "state.json", state)
            row[field] = retained
            _write(root / row["path"] / "observation.json", row)
            assert collect_settlement(root)["status"] == "quarantined"
        row[field] = valid


def test_evidence_damage_does_not_rewrite_native_eligibility(committed):
    root = committed
    state = _state(root)
    row = state["attempts"][-1]
    path = root / row["path"]
    for suffix, field in (
        ("execution/measure-001/result.json", "measure-001"),
        ("execution/precheck/result.json", "precheck"),
        ("execution/quality/result.json", "settlement"),
        ("execution/stop/result.json", "cleanup"),
        ("service/owner.json", "cleanup"),
    ):
        receipt = path / suffix
        original = receipt.read_bytes()
        receipt.unlink()
        item = collect_settlement(root)["records"][-1]
        assert item["assessment"]["eligible"] is True
        assert not item["current_eligible"]
        assert field in {g["field"] for g in item["gaps"]}
        receipt.write_bytes(original)
    stop = path / "execution/stop/result.json"
    original = stop.read_bytes()
    receipt = json.loads(original)
    receipt["binding"]["run_id"] = "wrong-run"
    _write(stop, receipt)
    item = collect_settlement(root)["records"][-1]
    assert not item["current_eligible"]
    assert "stop_receipt_mismatch" in {g["reason"] for g in item["gaps"]}
    stop.write_bytes(original)
    row["execution"]["measurements"].pop("samples")
    _store(root, state)
    item = collect_settlement(root)["records"][-1]
    assert not item["current_eligible"]
    assert "measurements.samples" in {g["field"] for g in item["gaps"]}


def test_rejection_reason_cannot_bypass_native_verification(committed):
    state = _state(committed)
    row = state["attempts"][-1]
    row["assessment"]["reason"] = "functional_check_rejected"
    _store(committed, state)
    item = collect_settlement(committed)["records"][-1]
    assert not item["current_eligible"]
    assert "inconsistent_pass" in {g["reason"] for g in item["gaps"]}
    precheck = row["execution"]["steps"][0]["result"]
    precheck["passed"] = False
    path = committed / row["path"] / "execution"
    _write(path / "precheck/result.json", precheck)
    (path / "quality/result.json").unlink()
    _store(committed, state)
    item = collect_settlement(committed)["records"][-1]
    assert item["assessment"]["verdict"] == "PASS" and not item["current_eligible"]
    assert {"precheck", "quality"} <= {g["field"] for g in item["gaps"]}


@pytest.mark.parametrize("source", ["step", "result"])
@pytest.mark.parametrize("status", ["failed", "running"])
def test_incomplete_service_cannot_qualify_with_an_empty_domain(committed, source, status):
    state = _state(committed)
    row = state["attempts"][-1]
    step = next(s for s in row["execution"]["steps"] if s["id"] == "service")
    assert step["status"] == "completed"
    if source == "result":
        step["result"] = {"status": "completed"}
        _store(committed, state)
    assert collect_settlement(committed)["records"][-1]["current_eligible"]
    (step if source == "step" else step["result"])["status"] = status
    _store(committed, state)
    item = collect_settlement(committed)["records"][-1]
    assert item["assessment"] == row["assessment"] and item["assessment"]["verdict"] == "PASS"
    assert item["cleanup"]["domain_empty"] is True and item["current_eligible"] is False
    expected = observation.gap("service", "mismatch", "service_not_completed", row["path"])
    assert expected in item["gaps"]


@pytest.mark.parametrize("failure", ["step", "result"])
def test_failed_stop_cannot_certify_cleanup(committed, failure):
    state = _state(committed)
    row = state["attempts"][-1]
    stop = next(s for s in row["execution"]["steps"] if s["id"] == "stop")
    path = f"{row['path']}/execution/stop/result.json"
    assert stop["result"]["cleanup_complete"] is True
    if failure == "step":
        stop["status"] = "failed"
    else:
        stop["result"]["status"] = "failed"
        _write(committed / path, stop["result"])
    _store(committed, state)
    item = collect_settlement(committed)["records"][-1]
    assert item["assessment"] == row["assessment"] and item["assessment"]["eligible"] is True
    assert item["current_eligible"] is False
    assert ("cleanup", "stop_not_completed", path) in {
        (g["field"], g["reason"], g["source"]) for g in item["gaps"]
    }


def test_each_critical_step_must_match_its_retained_receipt(committed):
    original = _state(committed)
    for name in ("ready", "warmup-001", "measure-002", "quality"):
        state = copy.deepcopy(original)
        steps = state["attempts"][-1]["execution"]["steps"]
        step = next(s for s in steps if s["id"] == name)
        step["result"] = {"status": "candidate_failure"}
        _store(committed, state)
        item = collect_settlement(committed)["records"][-1]
        assert item["assessment"]["eligible"] and not item["current_eligible"]
        assert (name, "step_receipt_mismatch") in {
            (gap["field"], gap["reason"]) for gap in item["gaps"]
        }
    original["attempts"][-1]["execution"]["checkpoint"]["binding"]["run_id"] = "another"
    _store(committed, original)
    item = collect_settlement(committed)["records"][-1]
    assert not item["current_eligible"] and "checkpoint.binding" in {
        g["field"] for g in item["gaps"]
    }
    checkpoint = original["attempts"][-1]["execution"]["checkpoint"]
    checkpoint["binding"] = original["attempts"][-1]["execution"]["binding"]
    del checkpoint["measurement_results"]
    _store(committed, original)
    item = collect_settlement(committed)["records"][-1]
    assert item["execution"]["checkpoint"]["measurement_results"] is None
    assert not item["current_eligible"] and "checkpoint.measurement_results" in {
        g["field"] for g in item["gaps"]
    }


def test_missing_fields_are_nullable_and_explained(committed):
    original = _state(committed)
    for key in ("selected", "round_number", "execution.status", "execution.cleanup_verified",
                "execution.external_cleanup_verified"):
        state = copy.deepcopy(original)
        row = state["attempts"][-1]
        name = key.split(".")[-1]
        del (row["execution"] if "." in key else row)[name]
        _store(committed, state)
        item = collect_settlement(committed)["records"][-1]
        assert (item["execution"] if "." in key else item)[name] is None
        assert not item["current_eligible"]
        assert (key, "missing") in {(g["field"], g["reason_kind"]) for g in item["gaps"]}
    for section, name, invalid in (
        ("execution", "status", 1), ("execution", "qualification", False),
        ("assessment", "quality_passed", 1), ("assessment", "status", True),
    ):
        state = copy.deepcopy(original)
        state["attempts"][-1][section][name] = invalid
        _store(committed, state)
        item = collect_settlement(committed)["records"][-1]
        assert not item["current_eligible"]
        assert (f"{section}.{name}", "invalid") in {
            (g["field"], g["reason_kind"]) for g in item["gaps"]
        }


def test_rejected_precheck_still_requires_its_own_receipt(campaign):
    begin(campaign)
    submit(campaign, functional_failure=True)
    root = campaign["root"]
    before = collect_settlement(root)["records"][-1]
    assert before["assessment"]["verdict"] == "FAIL" and not before["gaps"]
    path = f"{before['path']}/execution/precheck/result.json"
    assert json.loads((root / path).read_bytes())["passed"] is False
    (root / path).unlink()
    after = collect_settlement(root)["records"][-1]
    assert after["assessment"] == before["assessment"] and not after["current_eligible"]
    assert after["gaps"] == [observation.gap("precheck", "missing", "missing_receipt", path)]


def test_skipped_service_has_no_owner_obligation_and_keeps_inspections(campaign):
    begin(campaign)
    submit(campaign, functional_failure=True)
    root = campaign["root"]
    state = _state(root)
    row = state["attempts"][-1]
    item = collect_settlement(root)["records"][-1]
    assert item["assessment"]["reason"] == "functional_check_rejected"
    assert item["cleanup"]["service"] == "not_performed" and not item["gaps"]
    proof = {"attempt_id": row["attempt_id"], "cleanup_complete": True, "services": [],
             "observed_at": 1, "reason": "No launch"}
    event = {"kind": "cleanup_inspection", "stage": "runtime",
             "attempt_id": row["attempt_id"], "path": "inspection.json"}
    _write(root / event["path"], proof)
    state["recovery_events"].append(event)
    row["execution"]["steps"] = row["execution"]["steps"][:1]
    _store(root, state)
    result = collect_settlement(root)["records"][-1]
    assert result["cleanup"]["inspections"] == [
        {k: v for k, v in event.items() if k != "kind"}
    ]


def test_snapshot_budget_is_cumulative_and_local_to_each_root(committed, tmp_path, monkeypatch):
    peer = tmp_path / "excess"
    shutil.copytree(committed, peer)
    budget = sum(path.stat().st_size for path in committed.rglob("*.json"))
    monkeypatch.setattr(observation, "MAX_JSON_BYTES", budget)
    _write(peer / "extra.JSON", {})
    bad, good = collect_settlements([(peer, None), (committed, None)])["sessions"]
    assert bad["gaps"][0]["reason"] == "snapshot_byte_limit" and not bad["records"]
    assert good["status"] == "observed"
    monkeypatch.setattr(observation, "MAX_ENTRIES", 1)
    assert collect_settlement(committed)["gaps"][0]["reason"] == "too_many_entries"


def test_unavailable_native_context_preserves_the_assessment(committed):
    state = _state(committed)
    path = "contexts/missing.json"
    ref = {"kind": "empty_context", "path": path}
    state["contexts"].append(ref)
    _write(committed / "state.json", state)
    independent = collect_settlement(committed)
    assert independent["gaps"] and independent["records"][-1]["current_eligible"]
    assert not independent["records"][-1]["gaps"]
    state["attempts"][-1]["contexts"].append(ref)
    _store(committed, state)
    result = collect_settlement(committed)
    attempt = result["records"][-1]
    assert attempt["assessment"]["eligible"] and not attempt["current_eligible"]
    assert attempt["gaps"] == result["gaps"] == [
        {"field": "contexts", "source": path, "reason_kind": "unverified",
         "reason": "unavailable_context"}
    ]
    state["contexts"].clear()
    _write(committed / "state.json", state)
    missing = collect_settlement(committed)["records"][-1]
    assert missing["gaps"] == attempt["gaps"] and not missing["current_eligible"]


def test_bound_unrun_attempt_is_not_a_pending_measurement(committed):
    state = _state(committed)
    binding = _binding(committed)
    del binding["run_id"]
    binding["attempt_id"] = "never-launched"
    row = {
        **state["attempts"][-1], "attempt_id": binding["attempt_id"], "path": "rounds/unrun",
        "execution": None, "assessment": {"status": "not_started", "reason": "deadline"},
    }
    state["unrun_attempts"] = [row]
    (committed / row["path"]).mkdir()
    _write(committed / row["path"] / "observation.json", row)
    _write(committed / "state.json", state)
    result = collect_settlement(committed, binding)
    (attempt,) = result["records"]
    assert attempt["category"] == "unrun" and not attempt["current_eligible"]
    assert "execution" not in attempt
    assert attempt["cleanup"]["service"] == "not_performed"


def test_damaged_root_isolated_from_valid_peer_and_noncommitted_files(committed, tmp_path):
    root = committed
    damaged = tmp_path / "damaged"
    shutil.copytree(root, damaged)
    (damaged / "state.json").write_bytes(b"{")
    bad, good = collect_settlements([(damaged, None), (root, None)])["sessions"]
    assert bad["status"] == "quarantined" and bad["gaps"][0]["reason"] == "invalid_json"
    assert good["status"] == "observed"
    state = _state(root)
    state["attempts"].append(state["attempts"][-1])
    _write(damaged / "state.json", state)
    assert collect_settlement(damaged)["gaps"][0]["reason"] == "duplicate_native_attempt"
    state = _state(root)
    state["attempts"][-1]["revision"] = "wrong"
    _write(damaged / "state.json", state)
    assert collect_settlement(damaged)["gaps"][0]["reason_kind"] == "mismatch"
    state["attempts"][-1]["path"] = "../escaped"
    _write(damaged / "state.json", state)
    assert collect_settlement(damaged)["gaps"][0]["reason_kind"] == "unsafe"
    _write(damaged / "state.json", {**state, "stage_id": "next"})
    assert collect_settlement(damaged)["gaps"][0]["reason_kind"] == "unsupported"
    (damaged / "state.json").write_bytes(b"x" * (service_io.JSON_SIZE_LIMIT + 1))
    assert collect_settlement(damaged)["gaps"][0]["reason"] == "oversized_json"
    if os.name == "posix":
        (damaged / "state.json").unlink()
        (damaged / "state.json").symlink_to(root / "state.json")
        assert collect_settlement(damaged)["gaps"][0]["reason_kind"] == "unsafe"


@pytest.fixture
def cleaned_peer(committed, tmp_path):
    peer = shutil.copytree(committed, tmp_path / "ambiguous")
    (peer / "zygote").mkdir(exist_ok=True)
    _write(peer / "zygote/campaign-owner.json", {"state": "cleaned", "campaign_id": "cpu"})
    _write(peer / "zygote/cleanup-receipt.json", {
        "campaign_id": "cpu", "cleanup_complete": True, "hbm_verified": True,
        "hbm_baseline_kind": "pre_campaign",
    })
    assert collect_settlement(peer)["records"][-1]["current_eligible"]
    return peer


@pytest.mark.parametrize(("path", "key", "conflict"), [
    ("state.json", "pending", {"attempt_id": "busy"}),
    ("zygote/campaign-owner.json", "state", "active"),
    ("zygote/cleanup-receipt.json", "cleanup_complete", False),
])
def test_ambiguous_activity_never_publishes_a_snapshot(
    committed, cleaned_peer, path, key, conflict,
):
    peer = cleaned_peer
    target = peer / path
    members = target.read_text(encoding="utf-8").strip()[1:-1]
    duplicate = f'"{key}":{json.dumps(conflict)}'
    for pair in ((duplicate, members), (members, duplicate)):
        target.write_text("{" + ",".join(pair) + "}", encoding="utf-8")
        bad, good = collect_settlements([(peer, None), (committed, None)])["sessions"]
        assert bad["status"] == "quarantined" and not bad["records"]
        assert bad["gaps"] == [observation.gap(path, "invalid", "duplicate_json_member", "session")]
        assert good["status"] == "observed" and good["records"][-1]["current_eligible"]


@contextmanager
def _case_alias(target, alias, monkeypatch):
    """Expose one directory entry and two lookups of the same file on either volume type."""
    entries = observation._entries
    target.rename(target.with_suffix(".tmp")).rename(alias)
    emulate = not target.exists()
    if emulate:
        target.hardlink_to(alias)

    def visible_names(directory):
        return (p for p in entries(directory) if p.name != target.name or p.parent != target.parent)

    try:
        assert target.samefile(alias)
        with monkeypatch.context() as patch:
            if emulate:
                patch.setattr(observation, "_entries", visible_names)
            yield
    finally:
        if emulate:
            target.unlink()
        alias.rename(alias.with_suffix(".tmp")).rename(target)


@pytest.mark.parametrize(("path", "member"), [
    ("state.json", '"pending":{"attempt_id":"busy"}'),
    ("zygote/campaign-owner.json", '"state":"active"'),
    ("zygote/cleanup-receipt.json", '"cleanup_complete":false'),
])
def test_native_activity_lookup_cannot_bypass_inventory(
    committed, cleaned_peer, monkeypatch, path, member,
):
    target = cleaned_peer / path
    original = target.read_text(encoding="utf-8")
    target.write_text("{" + member + "," + original[1:], encoding="utf-8")
    assert collect_settlement(cleaned_peer)["gaps"][0]["reason"] == "duplicate_json_member"
    for alias in (target.with_name(target.name.capitalize()), target.with_suffix(".JSON")):
        with _case_alias(target, alias, monkeypatch):
            bad, good = collect_settlements([(cleaned_peer, None), (committed, None)])["sessions"]
        assert bad["status"] == "quarantined" and not bad["records"]
        assert bad["gaps"] == [
            observation.gap(path, "unsafe", "noncanonical_activity_path", "session")
        ]
        assert good["records"][-1]["current_eligible"]


def test_activity_lookup_must_still_identify_the_inventoried_file(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    state = root / "state.json"
    _write(state, {"pending": None})
    replacement = tmp_path / "replacement"
    shutil.copyfile(state, replacement)

    def replace_after_read(directory):
        yield state
        replacement.replace(state)

    monkeypatch.setattr(observation, "_entries", replace_after_read)
    with pytest.raises(observation.ObservationError, match="changed_during_observation"):
        observation.inventory(root)


def test_quiescence_is_checked_before_and_after_native_read(committed, monkeypatch):
    root = committed
    state = _state(root)
    for pending in ({}, False, {"attempt_id": "busy"}, ...):
        changed = {**state, "pending": pending}
        if pending is ...:
            changed.pop("pending")
        _write(root / "state.json", changed)
        assert collect_settlement(root)["status"] == "pending"
    _write(root / "state.json", state)
    for path in ("service-search-owner.json", "zygote/campaign-owner.json"):
        marker = root / path
        marker.parent.mkdir(exist_ok=True)
        _write(marker, {"state": "active"})
        assert collect_settlement(root)["status"] == "pending"
        marker.unlink()
    observe = settlement.observe_service_records

    for change in ("rewrite", "delete", "owner", "pending"):
        def drift(root, change=change):
            value = observe(root)
            if change == "rewrite":
                summary = root / "summary.json"
                summary.write_bytes(b" " * summary.stat().st_size)
            elif change == "delete":
                (root / "summary.json").unlink()
            elif change == "owner":
                _write(root / "service-search-owner.json", {"state": "active"})
            else:
                _write(root / "state.json", {**state, "pending": {}})
            return value

        monkeypatch.setattr(settlement, "observe_service_records", drift)
        result = collect_settlement(root)
        assert result["status"] == "pending" and not result["records"]
        (root / "service-search-owner.json").unlink(missing_ok=True)


def test_real_reference_refresh_expires_old_acceptance(committed, campaign, tmp_path):
    old = _binding(committed)
    conditions = tmp_path / "changed.json"
    _write(conditions, {**_state(committed)["conditions"], "id": "next", "workload": "next"})
    call(campaign, "refresh-references", "--reason", "New workload", "--conditions", conditions)
    report = collect_settlement(committed)
    assert report["accepted_attempt_ids"] == [] and report["reference_epoch"] == 1
    previous, refresh = report["records"][-2:]
    assert previous["assessment"]["eligible"] and not previous["current_eligible"]
    assert not previous["current_epoch"]
    assert refresh["category"] == "refresh" and not refresh["current_eligible"]
    assert refresh["assessment"]["reason"] == "references_refreshed_not_candidate_acceptance"
    child = refresh["execution"]["runs"][-1]
    assert child["assessment"]["reason"] == "performance_reference_refreshed"
    assert child["assessment"]["eligible"] is False
    assert "current_eligible" not in child
    assert collect_settlement(committed, old)["status"] == "quarantined"
    bound = {**old, "reference_epoch": 1, "attempt_id": refresh["attempt_id"],
             "revision": refresh["revision"]}
    del bound["run_id"]
    assert collect_settlement(committed, bound)["records"] == [refresh]
    bound["run_id"] = child["binding"]["run_id"]
    assert collect_settlement(committed, bound)["status"] == "quarantined"


def test_screening_batch_case_alias_preserves_diagnostics(campaign, monkeypatch):
    begin(campaign)
    call(campaign, "screen-candidates", "--candidate", campaign["repo"])
    root = campaign["root"]
    expected = collect_settlement(root)
    assert [r["category"] for r in expected["records"]] == ["baseline", "search", "search"]
    path, = (root / "search").glob("*/search.json")
    alias = path.with_name("Search.JSON")
    with _case_alias(path, alias, monkeypatch):
        assert collect_settlement(root) == expected
    if not alias.exists():
        # On a case-sensitive volume an unrelated namesake cannot substitute for a batch.
        _write(alias, {"qualification": "unrelated"})
        assert collect_settlement(root) == expected


def test_real_screening_batch_is_indexed_only_as_diagnostics(campaign):
    begin(campaign)
    batch = call(campaign, "screen-candidates", "--candidate", campaign["repo"])
    root = campaign["root"]
    before = _tree(root)
    report = collect_settlement(root)
    assert report["status"] == "observed", report["gaps"]
    baseline, parent, candidate = report["records"]
    assert baseline["kind"] == "baseline"
    for item, child in zip((parent, candidate), batch["attempts"], strict=True):
        assert item["category"] == "search" and not item["current_eligible"]
        assert item["attempt_id"] == child["execution"]["binding"]["attempt_id"]
        assert item["assessment"] == child["execution"]["assessment"]
        assert item["execution"]["qualification"] == "search_only"
        assert item["reference_epoch"] is None and item["current_epoch"] is None
    assert not report["rounds"] and not report["accepted_attempt_ids"]
    assert before == _tree(root)
    (batch_path,) = (root / "search").glob("*/search.json")
    raw = json.loads(batch_path.read_bytes())
    raw["attempts"][1]["execution"]["status"] = "wrong"
    _write(batch_path, raw)
    assert collect_settlement(root)["gaps"][0]["reason"] == "search_execution_mismatch"


def test_repaired_round_and_final_preserve_distinct_attempt_statuses(campaign):
    begin(campaign)
    first = submit(campaign, missing_metric=True, expected=2)["latest_observation"]
    submit(campaign, a=90, retry=first["attempt_id"])
    root = campaign["root"]
    binding = _binding(root)
    call(campaign, "final", "--reason", "Completed fixture")
    report = collect_settlement(root)
    baseline, incomplete, repaired, final = report["records"]
    assert baseline["category"] == "baseline" and final["category"] == "final"
    assert final["assessment"]["verdict"] == "PASS" and not final["current_eligible"]
    assert not incomplete["current_eligible"] and repaired["current_eligible"]
    (settled,) = report["rounds"]
    assert settled["attempt_ids"] == [first["attempt_id"], repaired["attempt_id"]]
    assert settled["comparable"] and settled["promoted"] and not settled["search_only"]
    assert collect_settlement(root, binding)["records"] == [repaired]


def test_accepted_but_unselected_is_not_the_best(campaign):
    begin(campaign)
    submit(campaign, a=102, b=90)
    report = collect_settlement(campaign["root"])
    baseline, attempt = report["records"]
    assert baseline["current_best"] and not attempt["current_best"]
    assert not attempt["selected"] and not report["rounds"][0]["promoted"]
    assert attempt["current_eligible"] and attempt["in_acceptance_list"]


@pytest.mark.parametrize("kind", ["baseline", "final", "search"])
def test_non_round_records_are_audit_only(kind):
    assert classify({"kind": kind}, unrun=False) == kind


@pytest.mark.parametrize("verdict", ["PASS", "INCONCLUSIVE"])
def test_stage_refresh_is_always_excluded(verdict):
    record = {"kind": "refresh", "switch_target": {"stage_id": "later"},
              "assessment": {"verdict": verdict, "eligible": False}}
    assert classify(record, unrun=False) == "stage_refresh"


def test_non_candidate_and_superseded_assessments(committed):
    state = _state(committed)
    row = state["attempts"][-1]
    assert classify(row, unrun=True) == "unrun"
    snapshot = row["assessment"].copy()
    for reason in (
        "performance_reference_refreshed", "references_refreshed_not_candidate_acceptance",
    ):
        row["assessment"]["reason"] = reason
        _store(committed, state)
        item = collect_settlement(committed)["records"][-1]
        assert item["category"] == "reference_measurement" and not item["current_eligible"]
    row["assessment"] = snapshot
    row["execution"]["qualification"] = "search_only"
    _store(committed, state)
    assert collect_settlement(committed)["records"][-1]["category"] == "search_only"
    del row["execution"]["qualification"]
    row["execution"]["status"] = "interrupted"
    _store(committed, state)
    assert not collect_settlement(committed)["records"][-1]["current_eligible"]
    row["assessment_before_settlement"] = snapshot
    row["assessment"] = {**snapshot, "verdict": "INCONCLUSIVE", "eligible": False}
    _store(committed, state)
    item = collect_settlement(committed)["records"][-1]
    assert item["assessment_before_settlement"]["verdict"] == "PASS"
    assert item["assessment"]["verdict"] == "INCONCLUSIVE" and not item["current_eligible"]
