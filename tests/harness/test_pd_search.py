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
    result = verify_resources(plan, {"1": 0, "2": 0}, 0)
    assert result["prefill"]["hbm_released"] and not result["prefill"]["transport_closed"]
    assert result["decode"]["transport_closed"] and not result["decode"]["hbm_released"]
    assert result["decode"]["last_hbm_mb"] == {"2": 3}
    assert result["prefill"]["idle_verified"] is None
    assert result["decode"]["idle_verified"] is None


def test_idle_envelope_requires_positive_process_and_memory_evidence(monkeypatch):
    from inferrsi.box.repos.vllm_ascend import zygote_campaign
    from inferrsi.harness.executor.serving import pd_search

    plan = {
        "prefill": {"devices": [1], "kv_port": 4567},
        "decode": {"devices": [2], "kv_port": 4568},
        "idle_hbm_mb": {"1": 9, "2": 10},
    }
    monkeypatch.setattr(pd_search, "_port_free", lambda port: True)
    info = SimpleNamespace(returncode=0)
    monkeypatch.setattr(zygote_campaign.subprocess, "run", lambda *a, **kw: info)
    table = "| 1 NPU | OK |\n| 0 | 8 / 64 |\n| 2 NPU | OK |\n| 0 | 9 / 64 |\n"
    idle = "| No running processes found in NPU 1 |\n| No running processes found in NPU 2 |"
    info.stdout = table + idle
    baseline = pd_search._baseline(plan, (1, 2))
    assert baseline == {"1": 8, "2": 9}
    info.stdout = table.replace("9 /", "10 /") + idle
    result = verify_resources(plan, baseline, 0)
    assert result["decode"]["hbm_released"] and result["decode"]["require_idle"]
    assert result["decode"]["idle_verified"] is True
    assert result["decode"]["last_hbm_mb"] == result["decode"]["limit_hbm_mb"] == {"2": 10}
    info.stdout = table.replace("9 /", "11 /") + idle
    assert pd_search._baseline(plan, (1, 2)) is None
    over_limit = verify_resources(plan, baseline, 0)
    assert not over_limit["decode"]["hbm_released"]
    assert over_limit["decode"]["idle_verified"] is True
    for missing in ("", idle.replace("NPU 2", "NPU 20")):
        info.stdout = table + missing
        assert pd_search._baseline(plan, (1, 2)) is None
        missing_res = verify_resources(plan, baseline, 0)
        assert not missing_res["prefill"]["hbm_released"]
        assert missing_res["prefill"]["idle_verified"] is False
    info.returncode = 1
    info.stdout = table + idle
    failed_res = verify_resources(plan, baseline, 0)
    assert not failed_res["decode"]["hbm_released"]
    assert failed_res["decode"]["idle_verified"] is False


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
    plan = spec.native_serve["pd"]
    for caps in (
        None, {}, {"0": 5}, {"0": True, "1": 5, "2": 5, "3": 5}, dict.fromkeys("0123", -1),
    ):
        plan["idle_hbm_mb"] = caps
        with pytest.raises(ValueError, match="idle HBM"):
            validate_pd(spec)
    plan["idle_hbm_mb"] = dict.fromkeys("0123", 5)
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


def test_build_lab_trims_visible_device_whitespace_and_rejects_mismatched_tokens(
    tmp_path, monkeypatch
):
    from inferrsi.box.protocol import BoxError
    from inferrsi.harness.executor.serving import pd_search
    from inferrsi.harness.executor.serving.pd_search import ManagedPDSearch

    profile = SimpleNamespace(
        participant="pd",
        drain_seconds=10,
        modules=(
            SimpleNamespace(
                module="vllm_ascend.layer",
                module_path="vllm_ascend/layer.py",
                role="worker",
                targets=("forward",),
            ),
        ),
        native_serve={
            "backend": "vllm_ascend",
            "model": "m",
            "executable": "vllm",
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
    )
    owner = ManagedPDSearch(tmp_path, profile, {"sampling": {"stage_timeout_seconds": 30}}, None)
    monkeypatch.setattr(pd_search, "discover_ascend_container_devices", lambda: None)
    monkeypatch.setattr(
        pd_search, "probe_ascend_hbm_mb", lambda devices, **kw: {str(i): 0 for i in devices}
    )
    monkeypatch.setattr(pd_search, "_port_free", lambda _port: True)

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", " 0 , 1 , 2 , 3 ")
    lab = owner._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)
    assert lab.sides["prefill"].config.env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1"
    assert lab.sides["decode"].config.env["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"

    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2")
    with pytest.raises(BoxError, match="assigned set"):
        owner._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)
