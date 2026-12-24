"""Assess joint-close pairs and replay the retained decision inputs offline."""

import hashlib
import json
from pathlib import Path

from .joint_pairs import joint_verdict, validate_joint_gate

JOINT_COMPOSITION = "joint-replica-pairs"
JOINT_EVIDENCE_FILES = ("replicas.json", "gate.json", "samples.json", "receipt-plan.json")


def joint_evidence_digest(parts: dict[str, bytes]) -> str:
    """Bind each retained input, including the gate, in the original file order."""
    digest = hashlib.sha256()
    for name in JOINT_EVIDENCE_FILES:
        raw = parts[name]
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(len(raw).to_bytes(8, "big"))
        digest.update(raw)
    return digest.hexdigest()


def decide_joint_close_from_evidence(
    *,
    replicas: list,
    samples: list,
    receipt_plan: dict,
    minimum_pairs: int,
    better: str,
    min_improvement_pct=0,
    promotable: bool,
) -> dict:
    """Shared close/replay gate: FAIL hard-reject, then PASS pool vs diagnostic.

    ``promotable`` is true only when ``samples`` came from assess-PASS replicas.
    Diagnostic-only rows may explain missing arms but never promote.
    """
    if any(item.get("assess") == "FAIL" for item in replicas):
        return {
            "verdict": "retain",
            "reason": "replica assess FAIL",
            "pairs": 0,
            "dropped": [],
        }
    verdict = joint_verdict(
        samples,
        minimum_pairs=minimum_pairs,
        better=better,
        min_improvement_pct=min_improvement_pct,
        receipt_plan=receipt_plan,
    )
    if not promotable and verdict["verdict"] == "promote":
        return {
            **verdict,
            "verdict": "retain",
            "reason": "replica assess incomplete",
        }
    return verdict


def _refusal(reason: str) -> dict:
    return {"status": "refused", "composition": JOINT_COMPOSITION, "reason": reason}


def _replica_assessments(replicas: list[dict]) -> dict[str, object]:
    assessments = {}
    for row in replicas:
        replica = row.get("id")
        if not isinstance(replica, str) or not replica or replica in assessments:
            raise ValueError("replica IDs must be non-empty and unique")
        assessments[replica] = row.get("assess")
    return assessments


def replay_joint_close_evidence(evidence_dir: Path) -> dict:
    """Read a retained runs/joint-close directory and recompute promote or retain.

    The round's close marker must bind the same bytes and agree with
    the result. Missing, damaged, or uncommitted evidence returns a refusal.
    """
    try:
        parts = {name: (evidence_dir / name).read_bytes() for name in JOINT_EVIDENCE_FILES}
        replicas = json.loads(parts["replicas.json"].decode("utf-8"))
        gate = json.loads(parts["gate.json"].decode("utf-8"))
        samples = json.loads(parts["samples.json"].decode("utf-8"))
        receipt_plan = json.loads(parts["receipt-plan.json"].decode("utf-8"))
    except (OSError, ValueError) as exc:
        return _refusal(f"joint evidence incomplete: {exc}")
    if not isinstance(gate, dict):
        return _refusal("joint evidence incomplete: gate is not an object")
    if gate.get("status") == "refused" or gate.get("finalized") is False:
        reason = gate.get("reason")
        fallback = "replica measurement incomplete"
        return _refusal(reason if isinstance(reason, str) and reason else fallback)
    if gate.get("status", "closed") != "closed" or gate.get("finalized", True) is not True:
        return _refusal("joint evidence incomplete: gate finalization invalid")

    close_path = evidence_dir.parent.parent / "close.json"
    try:
        if not close_path.is_file():
            return _refusal("close receipt missing")
        close = json.loads(close_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _refusal("close receipt missing")
    except (OSError, ValueError) as exc:
        return _refusal(f"close receipt unreadable: {exc}")
    if not isinstance(close, dict):
        return _refusal("close receipt is not an object")
    if close.get("evidence_digest") != joint_evidence_digest(parts):
        return _refusal("close receipt does not match evidence")
    accepted = close.get("accepted")
    if not isinstance(accepted, bool) or close.get("status", "closed") != "closed":
        return _refusal("close receipt does not record a completed decision")

    if not isinstance(replicas, list) or not all(isinstance(row, dict) for row in replicas):
        return _refusal("joint evidence incomplete: replicas must be an array of objects")
    if not isinstance(samples, list) or not isinstance(receipt_plan, dict):
        return _refusal("joint evidence incomplete: samples or receipt plan has the wrong type")
    promotable = gate.get("promotable", False)
    if not isinstance(promotable, bool):
        return _refusal("joint evidence incomplete: promotable must be a boolean")
    try:
        assessments = _replica_assessments(replicas)
    except ValueError as exc:
        return _refusal(f"joint evidence incomplete: {exc}")
    # A recorded FAIL already retains the incumbent, even with missing arms.
    if promotable and "FAIL" not in assessments.values() and (
        not samples or any(
            not isinstance(sample, dict)
            or not isinstance(sample.get("replica"), str)
            or assessments.get(sample["replica"]) != "PASS"
            for sample in samples
        )
    ):
        return _refusal("joint evidence incomplete: promotable samples require replica PASS")

    try:
        minimum_pairs = gate["minimum_pairs"]
        better = gate["better"]
        min_improvement_pct = gate.get("min_improvement_pct", 0)
        validate_joint_gate(minimum_pairs, better, min_improvement_pct)
    except (KeyError, ValueError, OverflowError) as exc:
        return _refusal(f"joint evidence incomplete: invalid gate: {exc}")

    verdict = decide_joint_close_from_evidence(
        replicas=replicas,
        samples=samples,
        receipt_plan=receipt_plan,
        minimum_pairs=minimum_pairs,
        better=better,
        min_improvement_pct=min_improvement_pct,
        promotable=promotable,
    )
    if verdict["verdict"] == "promote" and not accepted:
        return _refusal("close receipt did not accept promote")
    if accepted and verdict["verdict"] != "promote":
        return _refusal("close receipt accepted but evidence does not promote")
    return verdict
