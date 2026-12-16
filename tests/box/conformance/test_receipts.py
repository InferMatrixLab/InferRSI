"""Simulation of precluded receipt delivery and participant mismatch."""

from threading import Event
from time import monotonic, sleep

import pytest
from test_box import MODULE, candidate, details

from inferrsi.box.protocol import decode, encode


@pytest.mark.parametrize("interruption", ["deadline", "cancel"])
def test_late_success_cannot_commit(managed, monkeypatch, interruption):
    box, owner = managed
    patch = candidate(box, "late", ("return value + 1", "return value + 2"))
    exchange = owner.exchange
    cancellation = Event()

    def late(data, deadline, cancel):
        result = exchange(data, deadline, cancel)
        assert decode(result)["code"] == "ok"
        if interruption == "deadline":
            sleep(max(0, deadline - monotonic()) + 0.02)
        else:
            cancellation.set()
        return result

    monkeypatch.setattr(owner, "exchange", late)
    old = box.identity
    kwargs = {"operation_id": "late", "cancellation": cancellation}
    if interruption == "deadline":
        monkeypatch.setattr(box, "_timeout", 0.3)
    first = box.install(patch, **kwargs)
    assert first["code"] == "in_doubt"
    assert box.identity == old and box.isolated
    assert box.install(patch, **kwargs) == first
    assert box.diagnostics[-2]["reason"] == "late_receipt"
    assert box.source(MODULE)["code"] == "in_doubt"


@pytest.mark.parametrize("fault", ["missing", "wrong_phase", "duplicate", "prior_install"])
def test_undo_needs_a_complete_correlated_receipt(managed, monkeypatch, fault):
    box, owner = managed
    patch = candidate(box, "a", ("return value + 1", "return value + 2"))
    installed = box.install(patch)
    assert installed["code"] == "ok"
    exchange = owner.exchange

    def corrupt(data, deadline, cancellation):
        result = decode(exchange(data, deadline, cancellation))
        if fault == "prior_install":
            return encode(installed)
        if fault == "missing":
            result["participants"] = []
        elif fault == "duplicate":
            result["participants"] *= 2
        else:
            result["phase"] = "observed"
        return encode(result)

    monkeypatch.setattr(owner, "exchange", corrupt)
    old = box.identity
    assert box.uninstall()["code"] == "in_doubt"
    assert box.identity == old and box.isolated
    box.record_late_receipt(encode(installed))
    assert box.isolated and box.diagnostics[-1]["reason"] == "late_receipt"
    assert box.check("skip")["code"] == "in_doubt"
    assert details(box.reset("respawn"))["old_domain_empty"] is True


@pytest.mark.parametrize("operation", ["source", "check", "install", "uninstall", "reset_state"])
def test_incomplete_acknowledgement_does_not_settle(managed, monkeypatch, operation):
    box, owner = managed
    patch = candidate(box, "a", ("return value + 1", "return value + 2"))
    if operation == "uninstall":
        details(box.install(patch))
    original = box.identity

    def incomplete(data, deadline, cancellation):
        from dataclasses import replace
        from uuid import uuid4

        from inferrsi.box.protocol import OBSERVATIONS, Command, receipt

        command = Command.parse(data)
        next_identity, phase = original, "observed"
        if operation not in OBSERVATIONS:
            next_identity = replace(
                original,
                generation=original.generation + 1,
                activation_id=uuid4().hex,
            )
            phase = "committed"
        return encode(
            receipt(
                command,
                next_identity,
                "ok",
                phase=phase,
                details={"elapsed_seconds": 0.0},
            )
        )

    monkeypatch.setattr(owner, "exchange", incomplete)
    methods = {
        "source": lambda: box.source(MODULE),
        "check": lambda: box.check("skip"),
        "install": lambda: box.install(patch),
        "uninstall": box.uninstall,
        "reset_state": box.reset,
    }
    assert methods[operation]()["code"] == "in_doubt"
    assert box.isolated and box.identity == original


@pytest.mark.parametrize("lost_evidence", ["all_bindings", "affected_binding", "source_hash"])
def test_rollback_requires_verified_affected_binding(managed, monkeypatch, lost_evidence):
    box, owner = managed
    patch = candidate(box, "a", ("return value + 1", "return value + 2"))
    details(box.check("arm_failure", "rollback"))
    exchange = owner.exchange
    before = box.identity

    def incomplete(data, deadline, cancellation):
        result = decode(exchange(data, deadline, cancellation))
        assert result["code"] == "rolled_back"
        proof = result["details"]
        proof["failure_diagnostics"] = {
            "entries": [{
                "phase": "commit", "role": "worker", "rank": 0,
                "operation_id": result["operation_id"], "transaction_id": result["transaction_id"],
                "code": "worker_error", "reason": "missing_receipt", "mismatched_fields": [],
            }],
            "omitted_count": 0,
        }
        if lost_evidence == "all_bindings":
            proof["bindings"] = {}
        elif lost_evidence == "affected_binding":
            del proof["bindings"][MODULE]["transform"]
        else:
            proof["source_hashes"][MODULE] = "0" * 64
        return encode(result)

    monkeypatch.setattr(owner, "exchange", incomplete)
    result = box.install(patch)
    assert result["code"] == "in_doubt"
    [failure] = result["details"]["failure_diagnostics"]["entries"]
    assert (failure["phase"], failure["code"]) == ("commit", "worker_error")
    assert box.isolated and box.identity == before


@pytest.mark.parametrize("lost_evidence", ["bindings", "source_hashes", "reset_items"])
def test_reset_requires_current_bindings_and_declared_state(managed, monkeypatch, lost_evidence):
    box, owner = managed
    patch = candidate(box, "a", ("return value + 1", "return value + 2"))
    details(box.install(patch))
    exchange = owner.exchange
    before = box.identity

    def incomplete(data, deadline, cancellation):
        result = decode(exchange(data, deadline, cancellation))
        assert result["code"] == "ok"
        del result["details"][lost_evidence]
        return encode(result)

    monkeypatch.setattr(owner, "exchange", incomplete)
    assert box.reset()["code"] == "in_doubt"
    assert box.isolated and box.identity == before
