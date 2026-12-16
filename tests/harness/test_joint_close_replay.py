"""Verify the offline API against retained, digest-bound joint decisions."""

import json

import pytest

from inferrsi.harness.evaluator.joint_close import (
    joint_evidence_digest,
    replay_joint_close_evidence,
)
from inferrsi.harness.manager._parallel_round import (
    replay_joint_close_evidence as replay_from_manager,
)


@pytest.fixture
def documents():
    bindings = {
        side: {"replica": "g0", "workload": "cpu", "repetition": 1, "side": side}
        for side in ("incumbent", "candidate")
    }
    return {
        "replicas.json": [{"id": "g0", "assess": "PASS"}],
        "gate.json": {
            "status": "closed", "finalized": True, "promotable": True,
            "minimum_pairs": 1, "better": "lower",
        },
        "samples.json": [
            {**bindings[side], "receipt": side, "ok": True, "value": value}
            for side, value in (("incumbent", 100), ("candidate", 75))
        ],
        "receipt-plan.json": bindings,
    }


def _write_retained_close(round_dir, documents, *, accepted):
    evidence = round_dir / "runs" / "joint-close"
    evidence.mkdir(parents=True)
    parts = {name: json.dumps(value).encode("utf-8") for name, value in documents.items()}
    for name, raw in parts.items():
        (evidence / name).write_bytes(raw)
    (round_dir / "close.json").write_text(
        json.dumps({"status": "closed", "accepted": accepted,
                    "evidence_digest": joint_evidence_digest(parts)}),
        encoding="utf-8",
    )
    return evidence


def _snapshot(directory):
    return {
        path.relative_to(directory): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in directory.rglob("*") if path.is_file()
    }


def test_replay_public_and_compatibility_imports_leave_evidence_untouched(tmp_path, documents):
    documents["replicas.json"].append({"id": "skipped", "ready": False})
    evidence = _write_retained_close(tmp_path, documents, accepted=True)
    before = _snapshot(tmp_path)

    verdict = replay_joint_close_evidence(evidence)
    assert verdict == replay_from_manager(evidence)
    assert verdict["verdict"] == "promote"
    assert verdict["improvement_pct"] == 25.0
    assert verdict["pairs"] == 1
    assert verdict["dropped"] == []
    assert _snapshot(tmp_path) == before


def test_replay_refuses_a_close_marker_that_is_not_a_file(tmp_path, documents):
    evidence = _write_retained_close(tmp_path, documents, accepted=True)
    close = tmp_path / "close.json"
    close.unlink()
    close.mkdir()

    refusal = replay_joint_close_evidence(evidence)
    assert refusal["status"] == "refused"
    assert refusal["reason"] == "close receipt missing"


@pytest.mark.parametrize(
    ("hard_fail", "reason"), [
        (False, "below minimum complete pairs"),
        (True, "replica assess FAIL"),
    ],
)
def test_replay_retains_after_an_arm_is_missing(tmp_path, documents, hard_fail, reason):
    documents["samples.json"].pop()
    if hard_fail:
        documents["replicas.json"][0].pop("assess")
        documents["replicas.json"].append({"id": "g1", "assess": "FAIL"})
    evidence = _write_retained_close(tmp_path, documents, accepted=False)

    verdict = replay_joint_close_evidence(evidence)
    assert verdict == replay_from_manager(evidence)
    assert verdict["verdict"] == "retain"
    assert verdict["reason"] == reason
    assert verdict["pairs"] == 0
    assert verdict["dropped"] == ([] if hard_fail else [{
        "replica": "g0", "workload": "cpu", "repetition": 1, "reason": "candidate missing",
    }])


@pytest.mark.parametrize(
    "replicas", [
        [],
        [{"id": "g0"}],
        [{"id": "g0", "assess": "INCONCLUSIVE"}, {"id": "g1", "assess": "PASS"}],
    ],
)
def test_replay_refuses_promotion_without_a_contributing_replica_pass(
    tmp_path, documents, replicas,
):
    documents["replicas.json"] = replicas
    evidence = _write_retained_close(tmp_path, documents, accepted=True)

    refusal = replay_joint_close_evidence(evidence)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert "promotable samples require replica PASS" in refusal["reason"]


@pytest.mark.parametrize(
    ("filename", "value", "reason"), [
        ("replicas.json", [None], "replicas must be an array of objects"),
        ("replicas.json", [{"id": "g0", "assess": "PASS"}, {"id": "g0"}],
         "replica IDs must be non-empty and unique"),
        ("receipt-plan.json", [], "samples or receipt plan has the wrong type"),
        ("gate.json", {"minimum_pairs": 0, "better": "lower"}, "minimum_pairs must be a positive"),
        ("gate.json", {"minimum_pairs": 1, "better": "lower", "promotable": "false"},
         "promotable must be a boolean"),
    ],
)
def test_replay_refuses_malformed_documents_even_when_digest_matches(
    tmp_path, documents, filename, value, reason,
):
    documents[filename] = value
    evidence = _write_retained_close(tmp_path, documents, accepted=False)
    before = _snapshot(tmp_path)

    refusal = replay_joint_close_evidence(evidence)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert reason in refusal["reason"]
    assert _snapshot(tmp_path) == before


def test_replay_refuses_overflowing_min_improvement_pct(tmp_path, documents):
    documents["gate.json"]["min_improvement_pct"] = 10**400
    evidence = _write_retained_close(tmp_path, documents, accepted=True)
    before = _snapshot(tmp_path)

    refusal = replay_joint_close_evidence(evidence)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert "min_improvement_pct must be a finite non-negative number" in refusal["reason"]
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("bad_value", [0, -10])
def test_replay_rejects_non_positive_sample_promotion_and_retains_when_unaccepted(
    tmp_path, documents, bad_value
):
    documents["samples.json"][1]["value"] = bad_value
    promoted_dir = tmp_path / "accepted"
    promoted_evidence = _write_retained_close(promoted_dir, documents, accepted=True)
    refusal = replay_joint_close_evidence(promoted_evidence)
    assert refusal["status"] == "refused"
    assert "verdict" not in refusal
    assert refusal["reason"] == "close receipt accepted but evidence does not promote"

    retained_dir = tmp_path / "retained"
    retained_evidence = _write_retained_close(retained_dir, documents, accepted=False)
    verdict = replay_joint_close_evidence(retained_evidence)
    assert verdict["verdict"] == "retain"
    assert verdict["reason"] == "below minimum complete pairs"
    assert verdict["pairs"] == 0
    assert verdict["dropped"] == [{
        "replica": "g0",
        "workload": "cpu",
        "repetition": 1,
        "reason": "candidate invalid measurement",
    }]
