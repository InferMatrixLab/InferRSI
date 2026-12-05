"""Persistent whole-session accounting, including interrupted and final attempts."""

from fractions import Fraction

import pytest

from inferrsi.benchmark.artifacts import write_json
from inferrsi.benchmark.validators.vbench import digest, read
from inferrsi.harness.evaluator.quality_risk import allocate


def test_resume_does_not_refund_and_final_receives_new_allocation(tmp_path):
    ledger = tmp_path / "quality-risk.json"
    binding = {"protocol_sha256": "synthetic", "source_sha256": "candidate",
               "attempt": "round-1", "phase": "search"}

    def reserve(value):
        return allocate(ledger, value, 1, execution_token="synthetic-execution",
                        read=read, digest=digest)

    first = reserve(binding)
    assert reserve(binding) == first
    final = reserve({**binding, "attempt": "final-1", "phase": "final"})
    assert first["alpha"] == "1/200"
    assert final["alpha"] == "1/600"
    assert sum(Fraction(r["alpha"]) for r in read(ledger)["allocations"]) < Fraction(1, 100)
    # A different cache is irrelevant: the allocator receives the session ledger.
    assert reserve(binding) == first
    ledger.unlink()
    with pytest.raises(ValueError, match="cannot reset"):
        reserve(binding)


def test_crash_with_unindexed_risk_receipt_is_not_recycled(tmp_path):
    ledger = tmp_path / "quality-risk.json"
    binding = {"protocol_sha256": "synthetic", "source_sha256": "candidate",
               "attempt": "round-1", "phase": "search"}
    allocate(ledger, binding, 1, execution_token="synthetic", read=read, digest=digest)
    state = read(ledger)
    state["allocations"] = []
    write_json(ledger, state)
    with pytest.raises(ValueError, match="Unindexed"):
        allocate(ledger, binding, 1, execution_token="synthetic", read=read, digest=digest)


def test_risk_policy_cannot_change_mid_session(tmp_path):
    ledger = tmp_path / "risk.json"
    binding = {"protocol_sha256": "synthetic", "attempt": "r1", "phase": "search"}
    allocate(ledger, binding, 1, execution_token="synthetic", read=read, digest=digest)
    with pytest.raises(ValueError, match="policy changed"):
        allocate(ledger, binding, 2, execution_token="synthetic", read=read, digest=digest)
