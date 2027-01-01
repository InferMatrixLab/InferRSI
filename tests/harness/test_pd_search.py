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


def test_idle_hbm_tolerance_enforces_positive_idle_and_bounded_jitter(monkeypatch):
    from inferrsi.box.repos.vllm_ascend import zygote_campaign
    from inferrsi.harness.executor.serving import pd_search

    plan = {
        "prefill": {"devices": [1], "kv_port": 4567},
        "decode": {"devices": [2], "kv_port": 4568},
        "idle_hbm_tolerance_mb": 16,
    }
    monkeypatch.setattr(pd_search, "_port_free", lambda port: True)
    info = SimpleNamespace(returncode=0)
    monkeypatch.setattr(zygote_campaign.subprocess, "run", lambda *a, **kw: info)
    table = "| 1 NPU | OK |\n| 0 | 2900 / 32768 |\n| 2 NPU | OK |\n| 0 | 2899 / 32768 |\n"
    idle = "| No running processes found in NPU 1 |\n| No running processes found in NPU 2 |"

    info.stdout = table
    assert pd_search._baseline(plan, (1, 2)) is None

    info.stdout = table + idle
    baseline = pd_search._baseline(plan, (1, 2))
    assert baseline == {"1": 2900.0, "2": 2899.0}

    info.stdout = table.replace("2900 /", "2907 /").replace("2899 /", "2905 /") + idle
    jitter_ok = verify_resources(plan, baseline, 0)
    assert jitter_ok["prefill"]["hbm_released"] and jitter_ok["decode"]["hbm_released"]
    assert jitter_ok["prefill"]["require_idle"] and jitter_ok["decode"]["require_idle"]
    assert jitter_ok["prefill"]["idle_verified"] is True
    assert jitter_ok["decode"]["idle_verified"] is True
    assert jitter_ok["prefill"]["limit_hbm_mb"] == {"1": 2916.0}
    assert jitter_ok["decode"]["limit_hbm_mb"] == {"2": 2915.0}

    info.stdout = table.replace("2899 /", "2916 /") + idle
    over_tol = verify_resources(plan, baseline, 0)
    assert over_tol["prefill"]["hbm_released"]
    assert not over_tol["decode"]["hbm_released"]
    assert over_tol["decode"]["idle_verified"] is True

    info.stdout = table + "| No running processes found in NPU 1 |\n"
    busy_decode = verify_resources(plan, baseline, 0)
    assert not busy_decode["prefill"]["hbm_released"]
    assert not busy_decode["decode"]["hbm_released"]
    assert busy_decode["decode"]["idle_verified"] is False

    bad_both = {**plan, "idle_hbm_mb": {"1": 3000, "2": 3000}}
    with pytest.raises(ValueError, match="not both"):
        verify_resources(bad_both, baseline, 0)
    for bad_tol in (-1, True, 1.5, "16", None):
        with pytest.raises(ValueError, match="idle_hbm_tolerance_mb"):
            verify_resources({**plan, "idle_hbm_tolerance_mb": bad_tol}, baseline, 0)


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
    plan["idle_hbm_tolerance_mb"] = 16
    with pytest.raises(ValueError, match="not both"):
        validate_pd(spec)
    del plan["idle_hbm_mb"]
    validate_pd(spec)
    for bad_tol in (-1, True, 1.5, None):
        plan["idle_hbm_tolerance_mb"] = bad_tol
        with pytest.raises(ValueError, match="idle_hbm_tolerance_mb"):
            validate_pd(spec)
    del plan["idle_hbm_tolerance_mb"]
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


def _decode_graph_spec():
    return SimpleNamespace(
        native_serve={
            "backend": "vllm_ascend",
            "model": "m",
            "executable": "vllm",
            "serve_args": [],
            "engine_args": {
                "enforce_eager": True,
                "enable_expert_parallel": True,
                "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
            },
            "env": {"VLLM_USE_V2_MODEL_RUNNER": "1"},
            "default_sampling_params": {"temperature": 0},
            "pd": {
                "prefill": {"devices": [0, 1], "kv_port": 4096, "prefix_caching": True},
                "decode": {
                    "devices": [2, 3],
                    "kv_port": 4097,
                    "prefix_caching": False,
                    "enforce_eager": False,
                    "compilation_config": {
                        "mode": 0,
                        "cudagraph_mode": "FULL_DECODE_ONLY",
                        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
                    },
                },
                "kv_lease_duration": 30,
            },
        },
        is_compound=True,
        rebuild=("recapture",),
        sizes=(1, 2, 4),
        release_old=True,
        create_module_roots=(),
        companion_test_paths=(),
        participant="pd",
        reset_items=("requests", "prefix_cache", "connector"),
        drain_seconds=10,
        modules=(
            SimpleNamespace(
                module="vllm_ascend.layer",
                module_path="vllm_ascend/layer.py",
                role="worker",
                targets=("forward",),
            ),
        ),
        workload="generate",
        workload_input={"prompt": "hello", "witness_policy": "all_ranks"},
    )


def test_validate_pd_allows_decode_opt_in_aclgraph_and_speculative_config():
    spec = _decode_graph_spec()
    validate_pd(spec)

    # Mode "NONE", omitted sizes, release_old=False, and explicit prefill enforce_eager=True.
    alt = deepcopy(spec)
    alt.sizes = None
    alt.release_old = False
    alt.native_serve["pd"]["prefill"]["enforce_eager"] = True
    alt.native_serve["pd"]["decode"]["compilation_config"] = {
        "mode": "NONE",
        "cudagraph_mode": "FULL_DECODE_ONLY",
    }
    validate_pd(alt)

    # Per-side speculative_config (when absent from shared engine_args).
    per_side = deepcopy(spec)
    del per_side.native_serve["engine_args"]["speculative_config"]
    per_side.native_serve["pd"]["prefill"]["speculative_config"] = {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    per_side.native_serve["pd"]["decode"]["speculative_config"] = {
        "method": "mtp",
        "num_speculative_tokens": 3,
        "enforce_eager": False,
    }
    validate_pd(per_side)

    # Eager PD with valid shared speculative_config works when rebuild/sizes/release_old are off.
    eager_mtp = deepcopy(spec)
    del eager_mtp.native_serve["pd"]["decode"]["enforce_eager"]
    del eager_mtp.native_serve["pd"]["decode"]["compilation_config"]
    eager_mtp.rebuild = ()
    eager_mtp.sizes = None
    eager_mtp.release_old = False
    validate_pd(eager_mtp)


def test_validate_pd_rejects_invalid_decode_graph_and_speculative_combinations():
    base = _decode_graph_spec()

    # Prefill cannot opt out of eager or declare compilation_config.
    for mut in (
        lambda s: s.native_serve["pd"]["prefill"].update({"enforce_eager": False}),
        lambda s: s.native_serve["pd"]["prefill"].update({"enforce_eager": 1}),
        lambda s: s.native_serve["pd"]["prefill"].update(
            {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}}
        ),
        lambda s: s.native_serve["engine_args"].update(
            {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}}
        ),
    ):
        copy = deepcopy(base)
        mut(copy)
        with pytest.raises(ValueError):
            validate_pd(copy)

    # Decode graph compilation_config must be a dict with mode in {0, "NONE"} and FULL_DECODE_ONLY.
    for bad_comp in (
        None,
        '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}',
        {},
        {"cudagraph_mode": "FULL_DECODE_ONLY"},
        {"mode": False, "cudagraph_mode": "FULL_DECODE_ONLY"},
        {"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY"},
        {"mode": "VLLM_COMPILE", "cudagraph_mode": "FULL_DECODE_ONLY"},
        {"mode": 0, "cudagraph_mode": "NONE"},
        {"mode": 0, "cudagraph_mode": "FULL"},
        {"mode": 0, "cudagraph_mode": "PIECEWISE"},
        {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "level": 3},
        {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "use_cudagraph": False},
    ):
        copy = deepcopy(base)
        if bad_comp is None:
            copy.native_serve["pd"]["decode"].pop("compilation_config", None)
        else:
            copy.native_serve["pd"]["decode"]["compilation_config"] = bad_comp
        with pytest.raises(ValueError):
            validate_pd(copy)

    # Eager decode cannot declare compilation_config or recapture options.
    eager_with_comp = deepcopy(base)
    eager_with_comp.native_serve["pd"]["decode"]["enforce_eager"] = True
    eager_with_comp.rebuild = ()
    eager_with_comp.sizes = None
    eager_with_comp.release_old = False
    with pytest.raises(ValueError):
        validate_pd(eager_with_comp)

    for rebuild_mut in (
        lambda s: setattr(s, "rebuild", ("recapture",)),
        lambda s: setattr(s, "sizes", (1,)),
        lambda s: setattr(s, "release_old", True),
    ):
        eager = deepcopy(base)
        eager.native_serve["pd"]["decode"].pop("enforce_eager")
        eager.native_serve["pd"]["decode"].pop("compilation_config")
        eager.rebuild = ()
        eager.sizes = None
        eager.release_old = False
        rebuild_mut(eager)
        with pytest.raises(ValueError):
            validate_pd(eager)

    # Non-eager decode requires rebuild=('recapture',) and valid distinct positive sizes.
    for mut in (
        lambda s: setattr(s, "rebuild", ()),
        lambda s: setattr(s, "rebuild", ("other",)),
        lambda s: setattr(s, "sizes", ()),
        lambda s: setattr(s, "sizes", (0,)),
        lambda s: setattr(s, "sizes", (True,)),
        lambda s: setattr(s, "sizes", (2, 2)),
        lambda s: setattr(s, "release_old", "yes"),
    ):
        copy = deepcopy(base)
        mut(copy)
        with pytest.raises(ValueError):
            validate_pd(copy)

    # Invalid or ambiguous speculative_config fails closed.
    for mut in (
        lambda s: s.native_serve["pd"]["decode"].update(
            {"speculative_config": {"method": "mtp", "num_speculative_tokens": 3}}
        ),
        lambda s: s.native_serve["engine_args"].update({"speculative_config": None}),
        lambda s: s.native_serve["engine_args"].update({"speculative_config": {}}),
        lambda s: s.native_serve["engine_args"].update(
            {"speculative_config": {"method": "mtp", "num_speculative_tokens": 0}}
        ),
        lambda s: s.native_serve["engine_args"].update(
            {"speculative_config": {"method": "mtp", "num_speculative_tokens": True}}
        ),
        lambda s: s.native_serve["engine_args"].update(
            {"speculative_config": {"method": "mtp", "enforce_eager": False}}
        ),
    ):
        copy = deepcopy(base)
        mut(copy)
        with pytest.raises(ValueError):
            validate_pd(copy)


def test_build_lab_propagates_decode_aclgraph_and_speculative_config(tmp_path, monkeypatch):
    from inferrsi.box.protocol import BoxError
    from inferrsi.harness.executor.serving import pd_search
    from inferrsi.harness.executor.serving.pd_search import ManagedPDSearch

    profile = _decode_graph_spec()
    owner = ManagedPDSearch(tmp_path, profile, {"sampling": {"stage_timeout_seconds": 30}}, None)
    monkeypatch.setattr(pd_search, "discover_ascend_container_devices", lambda: None)
    monkeypatch.setattr(
        pd_search, "probe_ascend_hbm_mb", lambda devices, **kw: {str(i): 0 for i in devices}
    )
    monkeypatch.setattr(pd_search, "_port_free", lambda _port: True)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")

    lab = owner._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)
    assert lab.graph_sides == frozenset({"decode"})

    p_args = lab.sides["prefill"].config.effective_engine_args()
    d_args = lab.sides["decode"].config.effective_engine_args()
    assert p_args["enforce_eager"] is True
    assert p_args["compilation_config"] == {"mode": 0, "cudagraph_mode": "NONE"}
    assert p_args["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    assert d_args["enforce_eager"] is False
    assert d_args["compilation_config"] == {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
    }
    assert d_args["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}

    # Direct _build_lab call without rebuild=['recapture'] fails closed at runtime.
    bad_profile = deepcopy(profile)
    bad_profile.rebuild = ()
    bad_owner = ManagedPDSearch(
        tmp_path, bad_profile, {"sampling": {"stage_timeout_seconds": 30}}, None
    )
    with pytest.raises(BoxError, match="rebuild"):
        bad_owner._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)

    # Direct _build_lab call with prefill enforce_eager=False fails closed at runtime.
    bad_prefill = deepcopy(profile)
    bad_prefill.native_serve["pd"]["prefill"]["enforce_eager"] = False
    bad_owner2 = ManagedPDSearch(
        tmp_path, bad_prefill, {"sampling": {"stage_timeout_seconds": 30}}, None
    )
    with pytest.raises(BoxError, match="prefill must remain eager"):
        bad_owner2._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)


def test_xpyd_plan_normalization_validation_and_resources(monkeypatch):
    from inferrsi.harness.executor.serving import pd_search
    from inferrsi.harness.executor.serving.pd_search import (
        normalize_pd_plan,
        pd_devices_map,
        pd_lease_devices,
    )

    plan_2p1d = {
        "prefill": [
            {"devices": [0], "kv_port": 4096, "prefix_caching": True},
            {"devices": [1], "kv_port": 4097, "prefix_caching": True},
        ],
        "decode": {"devices": [2, 3], "kv_port": 4098, "prefix_caching": False},
        "kv_lease_duration": 30,
        "idle_hbm_mb": {"0": 10, "1": 10, "2": 10, "3": 10},
    }
    assert [name for name, _, _ in normalize_pd_plan(plan_2p1d)] == [
        "prefill-0",
        "prefill-1",
        "decode",
    ]
    assert pd_devices_map(plan_2p1d) == {"prefill-0": [0], "prefill-1": [1], "decode": [2, 3]}
    assert pd_lease_devices(plan_2p1d) == ("npu-0", "npu-1", "npu-2", "npu-3")

    monkeypatch.setattr(pd_search, "_port_free", lambda port: port != 4097)
    monkeypatch.setattr(
        pd_search, "probe_ascend_hbm_mb", lambda *a, **kw: {"0": 5, "1": 5, "2": 5, "3": 5}
    )
    res = verify_resources(plan_2p1d, {"0": 5, "1": 5, "2": 5, "3": 5}, 0)
    assert res["prefill-0"]["hbm_released"] and res["prefill-0"]["transport_closed"]
    assert res["prefill-1"]["hbm_released"] and not res["prefill-1"]["transport_closed"]
    assert res["decode"]["hbm_released"] and res["decode"]["transport_closed"]

    # Validate 2P1D eager and 1P2D/2P2D Decode ACLGraph + MTP specs.
    eager_2p1d = _decode_graph_spec()
    eager_2p1d.native_serve["pd"] = deepcopy(plan_2p1d)
    eager_2p1d.rebuild = ()
    eager_2p1d.sizes = None
    eager_2p1d.release_old = False
    validate_pd(eager_2p1d)

    graph_1p2d = _decode_graph_spec()
    comp = {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": [1, 2],
    }
    graph_1p2d.native_serve["pd"] = {
        "prefill": {"devices": [0, 1], "kv_port": 4096, "prefix_caching": True},
        "decode": [
            {
                "devices": [2],
                "kv_port": 4097,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": deepcopy(comp),
            },
            {
                "devices": [3],
                "kv_port": 4098,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": deepcopy(comp),
            },
        ],
        "kv_lease_duration": 30,
        "idle_hbm_mb": {"0": 10, "1": 10, "2": 10, "3": 10},
    }
    validate_pd(graph_1p2d)

    # Reject invalid xPyD shapes and intra-role mismatches.
    for mut in (
        lambda s: s.native_serve["pd"].update({"decode": []}),
        lambda s: s.native_serve["pd"].update({"decode": ["not-a-dict"]}),
        lambda s: s.native_serve["pd"]["decode"][1].update({"devices": [3, 4]}),
        lambda s: s.native_serve["pd"]["decode"][1].update({"prefix_caching": True}),
        lambda s: s.native_serve["pd"]["decode"][1].update({"enforce_eager": True}),
        lambda s: s.native_serve["pd"]["decode"][1].update(
            {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}}
        ),
        lambda s: s.native_serve["pd"]["decode"][1].update({"devices": [2]}),
        lambda s: s.native_serve["pd"]["decode"][1].update({"kv_port": 4097}),
        lambda s: s.native_serve["pd"]["idle_hbm_mb"].pop("3"),
    ):
        bad = deepcopy(graph_1p2d)
        mut(bad)
        with pytest.raises(ValueError):
            validate_pd(bad)

    # Reject mismatched per-side speculative_config within a role.
    spec_mismatch = deepcopy(graph_1p2d)
    del spec_mismatch.native_serve["engine_args"]["speculative_config"]
    spec_mismatch.native_serve["pd"]["decode"][0]["speculative_config"] = {
        "method": "mtp",
        "num_speculative_tokens": 3,
    }
    spec_mismatch.native_serve["pd"]["decode"][1]["speculative_config"] = {
        "method": "mtp",
        "num_speculative_tokens": 2,
    }
    with pytest.raises(ValueError, match="speculative_config"):
        validate_pd(spec_mismatch)


def test_build_lab_xpyd_assigns_distinct_devices_ports_and_graph_sides(tmp_path, monkeypatch):
    from inferrsi.harness.executor.serving import pd_search
    from inferrsi.harness.executor.serving.pd_search import ManagedPDSearch

    profile = _decode_graph_spec()
    comp = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    profile.native_serve["pd"] = {
        "prefill": [
            {"devices": [0], "kv_port": 4100, "prefix_caching": True},
            {"devices": [1], "kv_port": 4101, "prefix_caching": True},
        ],
        "decode": [
            {
                "devices": [2],
                "kv_port": 4102,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": deepcopy(comp),
            },
            {
                "devices": [3],
                "kv_port": 4103,
                "prefix_caching": False,
                "enforce_eager": False,
                "compilation_config": deepcopy(comp),
            },
        ],
        "kv_lease_duration": 30,
    }
    owner = ManagedPDSearch(tmp_path, profile, {"sampling": {"stage_timeout_seconds": 30}}, None)
    monkeypatch.setattr(pd_search, "discover_ascend_container_devices", lambda: None)
    monkeypatch.setattr(
        pd_search, "probe_ascend_hbm_mb", lambda devices, **kw: {str(i): 0 for i in devices}
    )
    monkeypatch.setattr(pd_search, "_port_free", lambda _port: True)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")

    lab = owner._build_lab(tmp_path, {}, {"role": "parent"}, lambda: None)
    assert lab.prefill_names == ("prefill-0", "prefill-1")
    assert lab.decode_names == ("decode-0", "decode-1")
    assert lab.graph_sides == frozenset({"decode-0", "decode-1"})
    for name, dev, port, eager in (
        ("prefill-0", "0", 4100, True),
        ("prefill-1", "1", 4101, True),
        ("decode-0", "2", 4102, False),
        ("decode-1", "3", 4103, False),
    ):
        side = lab.sides[name]
        assert side.config.env["ASCEND_RT_VISIBLE_DEVICES"] == dev
        eff = side.config.effective_engine_args()
        assert eff["enforce_eager"] is eager
        assert eff["tensor_parallel_size"] == 1
        assert eff["kv_transfer_config"]["kv_port"] == port
        assert eff["kv_transfer_config"]["kv_connector_extra_config"]["prefill"]["tp_size"] == 1
        assert eff["kv_transfer_config"]["kv_connector_extra_config"]["decode"]["tp_size"] == 1


def test_runtime_box_round_adapter_pd_admission_and_module_boundaries():
    from inferrsi.box.repos.vllm_ascend.pd import PDConfig
    from inferrsi.harness.executor.serving.box_search import (
        CompoundBoxSearchProfile,
        EnrolledModule,
        runtime_box_round_adapter,
    )

    # PDConfig auto_bind_modules keeps preload empty and blocks kv_transfer + create.
    cfg = PDConfig.from_dict(
        {
            "model": "m",
            "engine_args": {
                "enforce_eager": False,
                "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                "kv_transfer_config": {"kv_role": "kv_consumer"},
            },
            "allowed_modules": None,
            "allowed_targets": None,
            "module_prefixes": ["vllm_ascend."],
            "auto_bind_modules": True,
        }
    )
    assert cfg.preload_modules == () and cfg.preload_core_modules == ()
    assert cfg.is_module_allowed("vllm_ascend.ops.rmsnorm") is True
    assert cfg.is_module_allowed("vllm_ascend.ops.rmsnorm", create=True) is False
    assert cfg.is_module_allowed("vllm_ascend.distributed.kv_transfer") is False
    assert cfg.is_module_allowed("vllm_ascend.distributed.kv_transfer.mooncake") is False

    # Valid xPyD RuntimeBoxRoundAdapter with Decode ACLGraph + MTP + release_old.
    comp = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    raw_adapter = {
        "id": "xpyd-runtime",
        "qualification": "CPU PD fixture",
        "round_qualification": "CPU managed PD rounds",
        "device": "npu-0",
        "conditions_digest": "sha256:cond",
        "protocol_digest": "sha256:proto",
        "workload": "generate",
        "workload_input": {
            "prompt": "hello",
            "sampling_params": {"max_tokens": 2, "temperature": 0},
            "witness_policy": "all_ranks",
        },
        "reset_items": ["requests", "prefix_cache", "connector"],
        "warmup_requests": 1,
        "participant": "pd",
        "rebuild": ["recapture"],
        "sizes": [1, 2],
        "release_old": True,
        "native_serve": {
            "backend": "vllm_ascend",
            "model": "m",
            "executable": "vllm",
            "engine_args": {
                "enforce_eager": True,
                "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
            },
            "source_roots": {"vllm_ascend": "{candidate}/vllm_ascend"},
            "pd": {
                "prefill": [
                    {"devices": [0], "kv_port": 4201, "prefix_caching": True},
                    {"devices": [1], "kv_port": 4202, "prefix_caching": True},
                ],
                "decode": {
                    "devices": [2, 3],
                    "kv_port": 4203,
                    "prefix_caching": False,
                    "enforce_eager": False,
                    "compilation_config": comp,
                },
                "kv_lease_duration": 30,
            },
        },
    }
    adapter = runtime_box_round_adapter(raw_adapter)
    assert adapter.rebuild == ("recapture",)
    assert adapter.sizes == (1, 2)
    assert adapter.release_old is True
    assert adapter.module_for_path(
        "vllm_ascend/ops/rmsnorm.py", package_exists=lambda _: True
    ) == EnrolledModule("vllm_ascend.ops.rmsnorm", "vllm_ascend/ops/rmsnorm.py")
    assert adapter.module_for_path(
        "vllm_ascend/distributed/kv_transfer/mooncake.py", package_exists=lambda _: True
    ) is None
    assert adapter.module_for_path(
        "vllm_ascend/distributed/kv_transfer.py", package_exists=lambda _: True
    ) is None
    assert adapter.module_for_path(
        "vllm/model_executor/foo.py", package_exists=lambda _: True
    ) is None

    # Invalid source_roots or non-PD rebuild fails closed.
    bad_roots = deepcopy(raw_adapter)
    bad_roots["native_serve"]["source_roots"] = {"vllm": "{candidate}/vllm"}
    with pytest.raises(ValueError):
        runtime_box_round_adapter(bad_roots)

    bad_non_pd = deepcopy(raw_adapter)
    bad_non_pd["native_serve"].pop("pd")
    bad_non_pd["participant"] = "worker-0"
    with pytest.raises(ValueError, match="require a PD"):
        runtime_box_round_adapter(bad_non_pd)

    # CompoundBoxSearchProfile with PD validates cleanly and preserves default registration.
    static_pd = CompoundBoxSearchProfile(
        id="pd-static",
        qualification="CPU",
        round_qualification="CPU rounds",
        device="npu-0",
        conditions_digest="sha256:cond",
        protocol_digest="sha256:proto",
        modules=(
            EnrolledModule("vllm_ascend.shared", "vllm_ascend/shared.py", ("render",)),
        ),
        workload="generate",
        workload_input={"prompt": "hello", "witness_policy": "all_ranks"},
        reset_items=("requests", "prefix_cache", "connector"),
        warmup_requests=1,
        participant="pd",
        native_serve={
            "backend": "vllm_ascend",
            "model": "m",
            "executable": "vllm",
            "engine_args": {"enforce_eager": True},
            "default_sampling_params": {"temperature": 0},
            "pd": {
                "prefill": {"devices": [0], "kv_port": 4301},
                "decode": {"devices": [1], "kv_port": 4302},
                "kv_lease_duration": 30,
            },
        },
    )
    assert static_pd.registration.startswith("sha256:")


def test_frozen_round_profile_registration_round_trips_compound_pd_options(tmp_path):
    import json
    from dataclasses import asdict

    from inferrsi.harness.executor.serving.box_resident import (
        ROUND_PROFILE_PATH,
        read_round_profile,
    )
    from inferrsi.harness.executor.serving.box_search import (
        BoxSearchProfile,
        CompoundBoxSearchProfile,
        EnrolledModule,
    )
    from inferrsi.harness.records import service_io

    frozen = tmp_path / ROUND_PROFILE_PATH
    frozen.parent.mkdir(parents=True, exist_ok=True)

    # 1. Default CompoundBoxSearchProfile (omitted rebuild/sizes/release_old/drain_seconds).
    plain_compound = CompoundBoxSearchProfile(
        id="compound-default",
        qualification="cpu",
        device="cpu",
        conditions_digest="sha256:cond",
        protocol_digest="sha256:proto",
        modules=(EnrolledModule("m", "m.py", ("fn",)),),
        workload="work",
        workload_input={},
        reset_items=(),
        warmup_requests=0,
        participant="worker",
        round_qualification="rq-1",
    )
    frozen.write_text(json.dumps(asdict(plain_compound)), encoding="utf-8")
    loaded_plain = read_round_profile(tmp_path, plain_compound.registration)
    assert loaded_plain == plain_compound

    # 2. CompoundBoxSearchProfile with non-default PD rebuild/sizes/release_old/drain_seconds.
    pd_compound = CompoundBoxSearchProfile(
        id="compound-pd-graph",
        qualification="cpu",
        device="npu-0",
        conditions_digest="sha256:cond",
        protocol_digest="sha256:proto",
        modules=(
            EnrolledModule("vllm_ascend.shared", "vllm_ascend/shared.py", ("render",)),
        ),
        workload="generate",
        workload_input={"prompt": "hello", "witness_policy": "all_ranks"},
        reset_items=("requests", "prefix_cache", "connector"),
        warmup_requests=1,
        participant="pd",
        round_qualification="rq-pd",
        native_serve={
            "backend": "vllm_ascend",
            "model": "m",
            "executable": "vllm",
            "engine_args": {"enforce_eager": True},
            "default_sampling_params": {"temperature": 0},
            "pd": {
                "prefill": {"devices": [0], "kv_port": 4301},
                "decode": {
                    "devices": [1],
                    "kv_port": 4302,
                    "enforce_eager": False,
                    "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
                },
                "kv_lease_duration": 30,
            },
        },
        rebuild=("recapture",),
        sizes=(1, 2),
        release_old=True,
        drain_seconds=5.0,
    )
    frozen.write_text(json.dumps(asdict(pd_compound)), encoding="utf-8")
    loaded_pd = read_round_profile(tmp_path, pd_compound.registration)
    assert loaded_pd == pd_compound

    # 3. Tampering with release_old on a frozen compound profile fails closed.
    tampered_pd = asdict(pd_compound)
    tampered_pd["release_old"] = False
    frozen.write_text(json.dumps(tampered_pd), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the approved registration"):
        service_io.read_verified_round_profile_data(tmp_path, pd_compound.registration)

    # 4. Non-compound BoxSearchProfile rejects injected compound-only default keys.
    single = BoxSearchProfile(
        id="single-default",
        qualification="cpu",
        device="cpu",
        conditions_digest="sha256:cond",
        protocol_digest="sha256:proto",
        module="m",
        module_path="m.py",
        targets=("fn",),
        workload="work",
        workload_input={},
        reset_items=(),
        warmup_requests=0,
        participant="worker",
        round_qualification="rq-single",
    )
    injected = {**asdict(single), "rebuild": [], "release_old": False}
    frozen.write_text(json.dumps(injected), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the approved registration"):
        service_io.read_verified_round_profile_data(tmp_path, single.registration)
