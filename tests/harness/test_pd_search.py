"""Local-only PD enrollment and device ownership rules."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving.pd_search import validate_pd, verify_resources


def test_lease_set_is_atomic_and_quarantined_across_interruption(tmp_path):
    lease = DeviceLease(tmp_path)
    with pytest.raises(LeaseError, match="overlapping"):
        with lease.guard_many(["npu-1", "npu-1"]):
            pytest.fail("overlap admitted")
    with lease.acquire("npu-2"):
        with pytest.raises(LeaseError, match="busy"):
            with lease.guard_many(["npu-2", "npu-1"]):
                pytest.fail("overlapping search admitted")
        with lease.acquire("npu-1"):
            pass
    with pytest.raises(KeyboardInterrupt):
        with lease.guard_many(["npu-1", "npu-2"]):
            raise KeyboardInterrupt
    for device in ("npu-1", "npu-2"):
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire(device)


def test_cleanup_requires_both_hbm_and_ports(monkeypatch):
    from inferrsi.harness.executor.serving import pd_search

    monkeypatch.setattr(pd_search, "_port_free", lambda port: port == 4568)
    monkeypatch.setattr(pd_search, "probe_ascend_hbm_mb", lambda *a, **kw: {"1": 0, "2": 3})
    plan = {
        "prefill": {"devices": [1], "kv_port": 4567},
        "decode": {"devices": [2], "kv_port": 4568},
    }
    assert verify_resources(plan, {"1": 0, "2": 0}, 0) == {
        "prefill": {"hbm_released": True, "transport_closed": False},
        "decode": {"hbm_released": False, "transport_closed": True},
    }


def test_only_eager_local_worker_profiles_with_exclusive_devices_can_enroll():
    spec = SimpleNamespace(
        native_serve={
            "backend": "vllm_ascend",
            "serve_args": [],
            "engine_args": {},
            "env": {},
            "default_sampling_params": {"temperature": 0},
            "pd": {
                "prefill": {"devices": [0, 1], "kv_port": 4096},
                "decode": {"devices": [2, 3], "kv_port": 4097},
                "kv_lease_duration": 30,
            },
        },
        is_compound=True,
        rebuild=(),
        sizes=None,
        create_module_roots=(),
        companion_test_paths=(),
        participant="pd",
        reset_items=("requests", "prefix_cache", "connector"),
        modules=[
            SimpleNamespace(
                module="vllm_ascend.layer",
                module_path="vllm_ascend/layer.py",
                role="worker",
                targets=("forward",),
            )
        ],
        workload="generate",
        workload_input={"prompt": "hello", "witness_policy": "all_ranks"},
    )
    validate_pd(spec)
    for field, value in (
        ("data_parallel_size", 2),
        ("pipeline_parallel_size", 2),
        ("decode_context_parallel_size", 2),
        ("prefill_context_parallel_size", 2),
        ("enforce_eager", False),
        ("speculative_config", {}),
        ("kv_transfer_config", {}),
    ):
        copy = deepcopy(spec)
        copy.native_serve["engine_args"][field] = value
        with pytest.raises(ValueError):
            validate_pd(copy)
    for change in ({"devices": [0, 3]}, {"kv_port": 4096}, {"env": {"NPU_VISIBLE_DEVICES": "0"}}):
        copy = deepcopy(spec)
        copy.native_serve["pd"]["decode"].update(change)
        with pytest.raises(ValueError):
            validate_pd(copy)
    spec.modules[0].role = "core"
    with pytest.raises(ValueError):
        validate_pd(spec)
