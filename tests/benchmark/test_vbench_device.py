"""Backend selection and fail-closed scoring qualification, without accelerator claims."""

import sys
import types

import pytest

from inferrsi.benchmark.validators import vbench_device as device


@pytest.mark.parametrize("declared,expected", [
    ("cpu", "cpu"), ("cuda", "cuda:0"), ("cuda:2", "cuda:2"),
    ("npu", "npu:0"), ("npu:01", "npu:1"),
])
def test_scoring_inherits_inference_device(declared, expected):
    profile = {"generation": {"device": declared}}
    assert device.from_profile(profile) == expected
    assert device.from_profile({**profile, "device": "inference"}) == expected
    assert device.from_profile({**profile, "device": expected}) == expected


@pytest.mark.parametrize("value", [None, "", "auto", "gpu", "cpu:0", "npu:-1", True])
def test_unknown_device_is_not_guessed(value):
    with pytest.raises(ValueError, match="Inference device"):
        device.from_profile({"generation": {"device": value}})


def test_missing_inference_device_and_cpu_override_are_rejected():
    with pytest.raises(ValueError, match="generation.device"):
        device.from_profile({"device": "cpu"})
    with pytest.raises(ValueError, match="must match"):
        device.from_profile({"generation": {"device": "npu"}, "device": "cpu"})


def plan(value):
    return {"generation": {"device": value}, "device": device.canonical(value),
            "scoring_device_policy": device.POLICY}


def test_generator_device_receipt_is_required_and_matches_frozen_device():
    binding = {"phase": "final", "attempt": "r1"}
    device.validate_generation(plan("npu"), {"identity": binding, "inference_device": "npu:0"},
                               binding)
    for result in ({}, {"inference_device": "cpu"}, {"inference_device": "npu:1"}):
        with pytest.raises(ValueError, match="device"):
            device.validate_generation(plan("npu"), {"identity": binding, **result}, binding)
    device.validate_generation({"device": "cpu"}, {"identity": binding}, binding)


def test_generator_must_return_the_exact_execution_identity_even_without_device_policy():
    binding = {"protocol_sha256": "p", "source_sha256": "s", "phase": "final", "attempt": "r1"}
    for field in binding:
        result = {"identity": {**binding, field: "other"}, "inference_device": "cpu"}
        with pytest.raises(ValueError, match="identity"):
            device.validate_generation(plan("cpu"), result, binding)
    for result in (None, {}, {"identity": None}, {"identity": {"attempt": "r1"}}):
        with pytest.raises(ValueError, match="identity"):
            device.validate_generation({"device": "cpu"}, result, binding)


def fake_torch(monkeypatch, *, available=True, count=2, actual=None):
    calls = []
    class Tensor:
        def __init__(self, selected):
            self.device = actual or selected

        def __add__(self, value):
            calls.append(("execute", self.device))
            return self

        def item(self):
            return 2

    api = types.SimpleNamespace(
        is_available=lambda: available, device_count=lambda: count,
        set_device=lambda selected: calls.append(("set", selected)),
        synchronize=lambda: calls.append(("synchronize",)),
        get_device_name=lambda index: "fixture accelerator " + str(index))
    torch = types.SimpleNamespace(__version__="fixture", cuda=api, npu=api,
                                  ones=lambda size, device: Tensor(device))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu", types.SimpleNamespace(__version__="bridge"))
    return calls


@pytest.mark.parametrize("selected", ["cpu", "cuda:1", "npu:0"])
def test_qualification_executes_on_requested_device_and_records_identity(monkeypatch, selected):
    calls = fake_torch(monkeypatch)
    result = device.qualify(plan(selected))
    assert result["device"] == selected
    assert ("execute", selected) in calls
    assert result["torch_npu"] == ("bridge" if selected.startswith("npu") else None)
    if selected != "cpu":
        assert calls == [("set", selected), ("execute", selected), ("synchronize",)]


@pytest.mark.parametrize("selected", ["cuda:0", "npu:0"])
@pytest.mark.parametrize("available,count", [(False, 2), (True, 0)])
def test_unavailable_accelerator_cannot_fall_back_to_cpu(monkeypatch, selected, available, count):
    calls = fake_torch(monkeypatch, available=available, count=count)
    with pytest.raises(ValueError, match="unavailable"):
        device.qualify(plan(selected))
    assert calls == []


def test_npu_bridge_is_required_in_scorer_interpreter(monkeypatch):
    fake_torch(monkeypatch)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    with pytest.raises(ValueError, match="torch_npu in --scorer-python"):
        device.qualify(plan("npu"))


def test_device_probe_rejects_wrong_allocation_and_propagates_runtime_errors(monkeypatch):
    fake_torch(monkeypatch, actual="cpu")
    with pytest.raises(ValueError, match="probe failed"):
        device.qualify(plan("npu"))
    fake_torch(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError("fixture device execution error")
    monkeypatch.setattr(sys.modules["torch"], "ones", fail)
    with pytest.raises(RuntimeError, match="execution error"):
        device.qualify(plan("npu"))


def test_frozen_device_mismatch_is_rejected_before_importing_torch():
    with pytest.raises(ValueError, match="must match"):
        device.qualify({**plan("npu"), "device": "cpu"})
