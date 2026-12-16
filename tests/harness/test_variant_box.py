"""CPU contracts for a per-rank Box dispatch around an already loaded callable."""

import hashlib
import json
import sys

import pytest

from inferrsi.harness.executor import variant_box

DIGEST = hashlib.sha256(b"candidate").hexdigest()


def test_dispatch_is_witnessed_and_then_revoked():
    # A tensor-valued probe result must never enter the Box JSON envelope.
    sentinel = object()
    calls = []

    def candidate(x, *, scale):
        calls.append(x * scale)
        return sentinel

    with variant_box.activate(candidate, DIGEST, 2) as variant:
        retained = variant.function
        name = retained.func.__module__
        assert name in sys.modules and not variant.restored
        assert variant.check(lambda f: f(3, scale=2)) is sentinel
        assert json.loads(json.dumps(variant.witness)) == {
            "rank": 2,
            "sha256": DIGEST,
            "scope": "dispatch",
            "calls": 1,
            "hit": True,
            "generation": 1,
        }
        assert retained(1, scale=7) is sentinel

    assert calls == [6, 7]
    assert variant.restored
    assert name not in sys.modules
    assert not hasattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2])
    with pytest.raises(KeyError):
        retained(5, scale=1)


def test_missing_dispatch_invalidates_previous_witness():
    with variant_box.activate(lambda: 3, DIGEST, 0) as variant:
        assert variant.check(lambda f: [f(), f()]) == [3, 3]
        assert variant.witness["calls"] == 2
        with pytest.raises(RuntimeError, match="missing Box dispatch witness"):
            variant.check(lambda _: 3)
        assert not variant.witness["hit"]
        assert variant.witness["calls"] == 0


def test_error_unwinds_dispatch_and_next_candidate_is_fresh():
    def broken():
        raise ValueError("private workload details")

    with pytest.raises(RuntimeError, match="workload_error") as error:
        with variant_box.activate(broken, DIGEST, 0) as failed:
            failed.check(lambda f: f())
    assert "private workload details" not in str(error.value)
    assert failed.restored and not failed.witness["hit"]
    next_digest = hashlib.sha256(b"replacement").hexdigest()
    with variant_box.activate(lambda: 11, next_digest, 0) as next_variant:
        assert next_variant.check(lambda f: f()) == 11
        assert next_variant.witness["sha256"] == next_digest
    assert next_variant.restored


def test_cleanup_must_be_verified(monkeypatch):
    monkeypatch.setattr(variant_box._LocalLab, "cleanup", lambda *_: False)
    with pytest.raises(RuntimeError, match="discard worker"):
        with variant_box.activate(lambda: 13, DIGEST, 0) as active:
            assert active.check(lambda f: f()) == 13
    assert not active.restored


@pytest.mark.parametrize("fn,digest,rank", [(None, DIGEST, 0), (int, "bad", 0), (int, DIGEST, -1)])
def test_invalid_variant_refused_before_install(fn, digest, rank):
    with pytest.raises(ValueError):
        with variant_box.activate(fn, digest, rank):
            pytest.fail("invalid variant was admitted")
