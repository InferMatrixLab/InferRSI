"""CPU checks for opt-in registration and native request witness correlation."""

from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from inferrsi.box.group_protocol import GroupCommand
from inferrsi.box.protocol import BoxError, Identity
from inferrsi.box.repos.vllm_ascend.group_engine import OPT_IN, UTILITY, load_ascend_group
from inferrsi.box.repos.vllm_ascend.group_witness import (
    GroupWitness,
    completion_payload,
    external_id,
    request_ids_from_worker,
)


def test_engine_plugin_inert_until_owned_launch(monkeypatch):
    import sys

    def install_module(name):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    module = install_module("vllm.v1.engine.core")
    module.EngineCoreProc = type("EngineCoreProc", (), {})
    monkeypatch.delenv(OPT_IN, raising=False)
    load_ascend_group()
    assert not hasattr(module.EngineCoreProc, UTILITY)
    monkeypatch.setenv(OPT_IN, "owned-instance")
    load_ascend_group()
    registered = getattr(module.EngineCoreProc, UTILITY)
    load_ascend_group()
    assert getattr(module.EngineCoreProc, UTILITY) is registered


def test_native_profile_uses_only_same_internal_request():
    class Worker:
        def target(self, input_batch):
            return input_batch

    owner = Worker()
    function = Worker.target
    proof = {"binding_id": "actual-target", "code_hash": "a" * 64, "verified_aliases": 0}
    bindings = {"worker:target": SimpleNamespace(function=function, describe=lambda: proof)}
    identity = Identity("instance", "lease", "group", 0, "active")
    command = GroupCommand("check", "check", "tx", 1.0, identity, "active", "arm", {})
    witness = GroupWitness(owner, request_ids_from_worker)
    issued = external_id(command)
    internal = issued + "-aaaaaaaa"
    witness.arm(command, bindings)
    owner.target(SimpleNamespace(req_ids=[internal]))
    end = replace(command, phase="observe")
    output = {
        "external_id": issued,
        "internal_id": internal,
        "token_ids": [1],
        "text": "x",
        "weight_versions": None,
    }
    result = witness.finish(end, bindings, output)
    assert result["witnesses"]["worker:target"] == {**proof, "hit": True, "calls": 1}
    witness.arm(command, bindings)
    owner.target(SimpleNamespace(req_ids=[internal, "unrelated"]))
    with pytest.raises(BoxError, match="does not match request"):
        witness.finish(end, bindings, output)


@pytest.mark.parametrize("spans", [None, [], [("parent", 0, 1), ("candidate", 1, 2)]])
def test_weight_version_span_encoding_preserves_none_empty_and_order(spans):
    from inferrsi.box.protocol import decode, encode

    native = (
        None
        if spans is None
        else [
            SimpleNamespace(version=version, start=start, end=end) for version, start, end in spans
        ]
    )
    result = SimpleNamespace(
        request_id="external",
        outputs=[SimpleNamespace(token_ids=(3, 4), text="ok", weight_versions=native)],
    )
    expected = (
        None
        if spans is None
        else [{"version": version, "start": start, "end": end} for version, start, end in spans]
    )
    payload = completion_payload(result, "internal")
    assert payload["weight_versions"] == expected
    assert decode(encode({"schema_version": 1, **payload}))["weight_versions"] == expected
