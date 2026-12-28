"""Exercise CPU Final with a real loopback service and isolated synthetic holdouts."""

import json
import os
from pathlib import Path

import pytest
from stream_pool_cpu import rehearse

from tests.fixtures.target_review import functional_cpu_calibration


@pytest.mark.parametrize("case", ["normal", "lost-reply", "blocked", "no-candidate"])
def test_public_cpu_final(tmp_path, monkeypatch, case):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "src"),
                       prepend=os.pathsep)
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(key, "127.0.0.1,localhost")
    existing = tuple(tmp_path / x for x in ("legacy", "admission", "round", "work", "session"))
    for path in existing:
        path.mkdir()
    root = tmp_path / case
    report = rehearse.execute(root, case=case, other_roots=existing,
                              calibrate=functional_cpu_calibration)
    search = report["search_id"]

    def load(path):
        return json.loads((root / path).read_bytes())

    start = load("settlement/evidence/StartProjectSession-1.json")
    assert start["target_review"]["objectives"]["compute"]["baseline_samples"] == [100, 100]
    source = load("settlement/pool/control/operation.json")
    journal = load(f"final-pool/control/final/{search}/operation.json")
    plan = load("plan.json")
    assert source["job"]["pool_id"] == plan["search_id"] == search
    assert report == load("report.json")
    assert all(not list(path.iterdir()) for path in (*existing, root / "idle"))
    assert len(journal["script"]["slots"]) == 2
    result = report["result"]
    assert rehearse.reconcile(root, other_roots=existing) == result
    assert report["notice"] == result["notice"] == rehearse.NOTICE
    assert report["publications"] == result["publications"] == 0
    assert result == journal["result"] and result["promotion_allowed"] is False
    assert result["pool_gaps"] == source["result"]["pool_gaps"]
    assert result["request_count"] == report["calls"]["requests"] == int(case != "no-candidate")
    assert result["execution_count"] == report["calls"]["forwarded"]
    assert not result["charge_pending"] and result["reserved_seconds"] == 0
    if case == "no-candidate":
        assert journal["before"]["accepted_attempt_ids"] == []
        assert report["projection"]["outcomes"] == ["no_candidate"]
        assert result["status"] == "not_performed" and result["execution_count"] == 0
        return
    assert journal["pre_call"]["can_finalize"] is True
    assert journal["pre_call"]["final_attempts"] == []
    if case == "blocked":
        assert report["injected_direct_return"]
        assert journal["reply"] == journal["after"]
        assert result["status"] == "not_performed" and result["reason"] == "deadline_exhausted"
        assert result["execution_count"] == result["known_seconds"] == 0
        return
    assert result["verdict"] == "PASS" and result["execution_count"] == 1
    assert load("holdout/receipts.json") == journal["receipts"]
    assert report["projection"]["outcomes"][-1] == "matched"
    target, row = journal["selection"], journal["after"]["final"]
    assert row["attempt_id"] == result["charge_attempt"] != target["source_attempt_id"]
    assert target["source_attempt_id"] == source["result"]["attempt_id"]
    assert row["revision"] == source["job"]["revision"] == target["revision"]
    assert row["parent"] == journal["before"]["best"]["parent_reference_at_acceptance"]
    assert row["elapsed_seconds"] == result["known_seconds"] > 0
    assert target["final_operation_id"] in row["hypothesis"]
    assert result["reply_lost"] is (case == "lost-reply")
    assert result["checks"] == dict.fromkeys(("native", "L3", "L4", "cleanup", "return"), "PASS")
    for role in ("L3", "L4"):
        receipt = journal["receipts"][role]
        assert receipt["notice"] == rehearse.NOTICE
        assert receipt["target"]["attempt_id"] == row["attempt_id"]
        assert receipt["manifest"] == plan["manifests"][role] == load(f"holdout/{role}.json")
        for state in (journal["before"], journal["after"], source):
            assert receipt["manifest"]["manifest_id"] not in json.dumps(state)
    if case == "lost-reply":
        first = load("in-flight.json")
        assert "reply" not in first and "reply" not in journal
        assert first["after"]["pending"]["attempt_id"] == row["attempt_id"]
        assert first["after"]["final_attempts"] == []
        assert first["result"]["execution_count"] is None
        assert first["result"]["slot"] == "isolated" and first["result"]["reserved_seconds"] > 0
        assert report["transitions"] == [{"attempt_id": row["attempt_id"], "stage": stage}
                                         for stage in ("pending", "settled")]


@pytest.mark.parametrize("role", ["L3", "L4"])
def test_missing_role_manifest_preserves_independent_receipts(tmp_path, role):
    rehearse.freeze(tmp_path)
    (tmp_path / f"{role}.json").rename(tmp_path / "missing.json")
    data = rehearse.receipts(tmp_path, "normal", {
        "baseline_revision": "a", "parent_revision": "a", "revision": "b",
    })
    assert role not in data
    assert data["L4" if role == "L3" else "L3"]["verdict"] == "PASS"
    assert data["return"]["returned"] is True


def test_negative_control_rejects_an_unrelated_inconclusive_result(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2] / "src"),
                       prepend=os.pathsep)
    for key in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(key, "127.0.0.1,localhost")
    original = rehearse.receipts

    def wrong_fault(holdout, case, target):
        return original(holdout, "l4-missing", target)

    monkeypatch.setattr(rehearse, "receipts", wrong_fault)
    with pytest.raises(RuntimeError, match="Unexpected Final evidence"):
        rehearse.execute(tmp_path / "case", case="wrong-generation",
                         calibrate=functional_cpu_calibration)
