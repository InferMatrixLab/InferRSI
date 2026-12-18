"""Check annotation settlement when a transaction fails or is reversed."""

from dataclasses import fields
from typing import get_type_hints

import pytest

from inferrsi.box.kernel.journal import Journal
from tests.box.conformance.test_dataclass_repair import BASE
from tests.box.conformance.test_dataclass_repair import participant as participant
from tests.box.conformance.test_structural_transactions import patch


@pytest.mark.parametrize("undo", [False, True])
def test_annotation_rollback_preserves_managed_cache_order(participant, undo):
    source = "CACHE = {}\n" + BASE
    candidate = source.replace("tokens: int", "tokens: str")
    mod, _, state, _, box = participant(source, caches={"Metadata": (lambda: mod.CACHE,)})
    if undo:
        assert box.install(patch(box, mod.__name__, candidate))["code"] == "ok"
    cached = get_type_hints(mod.Metadata)
    mod.CACHE[mod.Metadata] = cached
    mod.CACHE[str] = {}
    state.fail = True

    result = box.uninstall() if undo else box.install(patch(box, mod.__name__, candidate))

    assert result["code"] == "rolled_back" and not box.isolated, result
    assert tuple(mod.CACHE) == (mod.Metadata, str)
    assert mod.CACHE[mod.Metadata] is cached
    assert fields(mod.Metadata)[0].type is cached["tokens"]


@pytest.mark.parametrize("undo", [False, True])
def test_annotation_detached_during_reset_cannot_settle(participant, monkeypatch, undo):
    mod, _, state, _, box = participant()
    candidate = BASE.replace("tokens: int", "tokens: str")
    if undo:
        assert box.install(patch(box, mod.__name__, candidate))["code"] == "ok"
    reset = state.reset

    def detach():
        mod.Metadata.__annotations__ = {"tokens": bytes}
        return reset()

    monkeypatch.setattr(state, "reset", detach)
    result = box.uninstall() if undo else box.install(patch(box, mod.__name__, candidate))

    assert result["code"] == "in_doubt" and box.isolated, result


def test_annotation_drift_during_restore_cannot_claim_clean_reversal(participant, monkeypatch):
    mod, _, state, _, box = participant()
    restore = state.restore

    def detach(snapshot):
        mod.Metadata.__init__.__annotations__ = {"tokens": bytes}
        restore(snapshot)

    monkeypatch.setattr(state, "restore", detach)
    state.fail = True
    candidate = BASE.replace("tokens: int", "tokens: str")
    result = box.install(patch(box, mod.__name__, candidate))

    assert result["code"] == "in_doubt" and box.isolated, result


def test_annotation_uninstall_verifies_earliest_parent_for_stacked_field(participant):
    mod, _, _, _, box = participant()
    first = patch(box, mod.__name__, BASE.replace("tokens: int", "tokens: str"), name="first")
    assert box.install(first)["code"] == "ok"
    second = patch(box, mod.__name__, BASE.replace("tokens: int", "tokens: bytes"), name="second")
    assert box.install(second)["code"] == "ok"

    result = box.uninstall("first")

    assert result["code"] == "ok", result
    assert get_type_hints(mod.Metadata)["tokens"] is int
    assert fields(mod.Metadata)[0].type is int


def test_partial_annotation_write_restores_all_owned_slots(participant, monkeypatch):
    mod, _, _, _, box = participant()
    owner = mod.Metadata
    annotation = owner.__annotations__
    field = fields(owner)[0]
    constructor = owner.__init__.__annotations__
    original = Journal.attr

    def fail_after_write(journal, target, name, value):
        original(journal, target, name, value)
        if target is field and name == "type":
            raise ValueError("injected failure after Field.type write")

    monkeypatch.setattr(Journal, "attr", fail_after_write)
    candidate = BASE.replace("tokens: int", "tokens: str")
    result = box.install(patch(box, mod.__name__, candidate))

    assert result["code"] == "rolled_back" and not box.isolated, result
    assert owner.__annotations__ is annotation and annotation["tokens"] is int
    assert fields(owner)[0] is field and field.type is int
    assert owner.__init__.__annotations__ is constructor and constructor["tokens"] is int
