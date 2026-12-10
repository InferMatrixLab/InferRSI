"""Contract and integration tests for session-scoped Harness Ascend Zygote wiring (#1347)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.repos.vllm_ascend import (
    ZygoteCampaign,
    ZygoteCampaignConfig,
    ZygotePreloadPolicy,
    parse_npu_smi_hbm_mb,
    probe_ascend_hbm_mb,
    reconcile_campaign,
    resolve_ascend_physical_devices,
)
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.serving import box_search
from inferrsi.harness.executor.serving._plan import validate_service_settings
from inferrsi.harness.executor.serving.box_resident import (
    OWNER_RECORD_NAME,
    RESIDENT_MODE,
    RESIDENT_SCHEMA_VERSION,
    reconcile_resident_cleanup,
    retire_session_zygote,
    session_zygote_cleanup_pending,
)
from inferrsi.harness.executor.serving.box_search import (
    DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS,
    ENROLLMENT_AD_HOC_LOCAL,
    BoxSearchError,
    LocalBoxSearchSpec,
    NativeVllmBoxSearch,
    local_box_search_spec,
    parse_box_zygote_settings,
)
from inferrsi.harness.records.atomic_json import atomic_write_json
from tests.fixtures.service_reuse import settings as base_service_settings

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
VLLM_COMMON_TESTS = REPO_ROOT / "tests/box/vllm_common"

POSIX_ONLY = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socket, "AF_UNIX"),
    reason="Ascend Zygote fork/UDS/PGID tests require POSIX",
)

_NPU_SMI_950DT_SAMPLE = "\n".join(
    [
        "+------------------------------------------------------------------------------+",
        "| npu-smi 25.6.rc1                     Version: 25.6.rc1                       |",
        "+--------+-------------+--------+----------------------------------------------+",
        "| NPU ID | Name        | Health | Power(W)    Temp(C)    Hugepages-Usage(page) |",
        "|        |             | Bus-Id | NPU Util(%) Mem(MB)    HBM-Usage(MB)         |",
        "+========+=============+========+==============================================+",
        "| 0      | Ascend950DT | OK     | 387.1       48         0     / 0             |",
        "|        |             | NA     | 0           0 / 0      4757  / 98304         |",
        "+======================+========+==============================================+",
        "| 2      | Ascend950DT | OK     | 393.2       49         0     / 0             |",
        "|        |             | NA     | 0           0 / 0      59266 / 98304         |",
        "+======================+========+==============================================+",
        "| NPU ID | Process id  | Process name  | Process memory(MB)                    |",
        "+======================+=======================================================+",
        "| 0      | 891387      | VLLMWorker_DP | 54436                                 |",
        "+======================+=======================================================+",
    ]
)

_NPU_SMI_910B_SAMPLE = "\n".join(
    [
        "+----------------------------------------------------------------------------+",
        "| npu-smi 24.1.rc2             Version: 24.1.rc2                             |",
        "+----------------------+--------+--------------------------------------------+",
        "| NPU   Name           | Health | Power(W)  Temp(C)  Hugepages-Usage(page)   |",
        "| Chip                 | Bus-Id | AICore(%) Mem(MB)  HBM-Usage(MB)           |",
        "+======================+========+============================================+",
        "| 0     910B4          | OK     | 92.3      41       0    / 0                |",
        "| 0                    | 00:00  | 0         0 / 0    3372 / 65536            |",
        "+======================+========+============================================+",
        "| 1     910B4          | OK     | 91.0      40       0    / 0                |",
        "| 0                    | 00:01  | 0         0 / 0    3410 / 65536            |",
        "+======================+========+============================================+",
        "| NPU   Chip           | Process id | Process name | Process memory(MB)      |",
        "+======================+=====================================================+",
        "| No running processes found in NPU 0                                        |",
        "+======================+=====================================================+",
    ]
)


def _make_ascend_spec(
    *,
    device: str = "npu-0",
    backend: str = "vllm_ascend",
    tp: int = 1,
    executable: str = "fake-vllm",
    workspace_on_pythonpath: bool = True,
    native_env: dict[str, str] | None = None,
) -> LocalBoxSearchSpec:
    ns: dict[str, object] = {
        "backend": backend,
        "model": "fake-model",
        "executable": executable,
        "drain": "quiesce",
        "control_plane": "native_http",
        "engine_args": {
            "tensor_parallel_size": tp,
            "worker_extension_cls": "native_fixture.AscendExtension",
            "enable_prefix_caching": False,
        },
        "serve_args": [],
        "env": dict(native_env or {}),
        "default_sampling_params": {},
    }
    if not workspace_on_pythonpath:
        ns["workspace_on_pythonpath"] = False
    return LocalBoxSearchSpec(
        device=device,
        conditions_digest="sha256:cond",
        protocol_digest="sha256:proto",
        module="native_fixture",
        module_path="native_fixture.py",
        targets=("render_token",),
        workload="generate",
        workload_input={"prompt": "hello", "stream": False},
        reset_items=("kv_cache",),
        warmup_requests=1,
        participant="worker-0",
        adapter="native_vllm_serve",
        native_serve=ns,
    )


def _write_http_standin_workspace(workspace: Path, *, token_offset: int = 1) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    fixture_src = (VLLM_COMMON_TESTS / "native_fixture.py").read_text(encoding="utf-8")
    if token_offset != 1:
        fixture_src = fixture_src.replace("return value + 1", f"return value + {token_offset}", 1)
    (workspace / "native_fixture.py").write_text(fixture_src, encoding="utf-8")
    shutil.copyfile(VLLM_COMMON_TESTS / "fake_jit.py", workspace / "fake_jit.py")
    standin = workspace / "zygote_http_standin.py"
    standin.write_text(
        "import sys\n"
        f"sys.path.append({str(VLLM_COMMON_TESTS)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    return standin


def _write_cold_http_cli(path: Path, workspace: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(workspace)!r})\n"
        f"sys.path.append({str(VLLM_COMMON_TESTS)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    path.chmod(0o700)
    return path


# ---------------------------------------------------------------------------
# 1. Ascend npu-smi HBM parser & physical device resolver
# ---------------------------------------------------------------------------


def test_parse_npu_smi_hbm_mb_and_resolve_physical_devices(monkeypatch: pytest.MonkeyPatch):
    assert parse_npu_smi_hbm_mb(_NPU_SMI_950DT_SAMPLE) == {0: 4757.0, 2: 59266.0}
    assert parse_npu_smi_hbm_mb(_NPU_SMI_910B_SAMPLE) == {0: 3372.0, 1: 3410.0}
    assert parse_npu_smi_hbm_mb("dcmi module initialize failed. ret is -8005\n") == {}
    assert parse_npu_smi_hbm_mb("") == {}

    # probe_ascend_hbm_mb returns None when npu-smi is absent or fails.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("npu-smi")),
    )
    assert probe_ascend_hbm_mb((0,)) is None

    # probe_ascend_hbm_mb returns exact map when every requested device is present, else None.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=_NPU_SMI_950DT_SAMPLE),
    )
    assert probe_ascend_hbm_mb((0, 2)) == {"0": 4757.0, "2": 59266.0}
    assert probe_ascend_hbm_mb((0, 7)) is None

    # Physical device resolution priority and single-mapped container remapping.
    assert resolve_ascend_physical_devices("npu:2", {}, explicit_devices=[5]) == (5,)
    assert resolve_ascend_physical_devices("npu:0", {"ASCEND_RT_VISIBLE_DEVICES": "2"}) == (2,)
    assert resolve_ascend_physical_devices("npu-3", {}) == (3,)
    assert resolve_ascend_physical_devices("ascend-device", {}) == (0,)
    # Single-mapped container exposes only device 0 while device_id references host card 2.
    assert (
        resolve_ascend_physical_devices(
            "npu:2", {}, observed_devices={0: 4757.0}
        )
        == (0,)
    )
    # Multi-device snapshot never guesses an unknown card index for single-card topologies.
    assert (
        resolve_ascend_physical_devices(
            "npu:5", {}, observed_devices={0: 4757.0, 1: 4758.0}
        )
        == (5,)
    )
    # Multi-rank topologies (TP=2, TP=4, TP=8, TP*PP) resolve all rank physical devices.
    assert resolve_ascend_physical_devices(
        "npu-0", {"ASCEND_RT_VISIBLE_DEVICES": "2,3"}, tensor_parallel_size=2
    ) == (2, 3)
    assert resolve_ascend_physical_devices(
        "npu-0",
        {},
        observed_devices={i: 4750.0 for i in range(8)},
        tensor_parallel_size=8,
    ) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert resolve_ascend_physical_devices(
        "npu-0",
        {},
        observed_devices={i: 4750.0 for i in range(8)},
        tensor_parallel_size=2,
        required_devices=4,
    ) == (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# 2. box_zygote settings parser (default enabled=True) & validation
# ---------------------------------------------------------------------------


def test_parse_box_zygote_settings_defaults_and_validation(tmp_path: Path):
    # Omitted -> default enabled=True, explicit=False.
    default_cfg = parse_box_zygote_settings({})
    assert default_cfg["enabled"] is True
    assert default_cfg["explicit"] is False
    assert default_cfg["idle_timeout_seconds"] == DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS
    assert default_cfg["enable_forksafe_npu"] is True
    assert parse_box_zygote_settings(None) == default_cfg

    # Explicit opt-out and explicit opt-in.
    disabled = parse_box_zygote_settings({"box_zygote": {"enabled": False}})
    assert disabled["enabled"] is False
    assert disabled["explicit"] is True

    explicit_on = parse_box_zygote_settings(
        {
            "box_zygote": {
                "enabled": True,
                "physical_devices": [2, 2],
                "hbm_tolerance_mb": 0,
                "idle_timeout_seconds": 120,
                "base_modules": ["json", "http.server"],
                "excluded_prefixes": ["vllm_ascend.models"],
                "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            }
        }
    )
    assert explicit_on["enabled"] is True
    assert explicit_on["explicit"] is True
    assert explicit_on["physical_devices"] == (2,)
    assert explicit_on["hbm_tolerance_mb"] == 0.0
    assert explicit_on["idle_timeout_seconds"] == 120.0

    # Strict validation rejects bad types, unknown keys, bools, NaN/inf, negative values.
    bad_payloads = [
        None,
        True,
        "on",
        {"unknown_key": 1},
        {"enabled": "true"},
        {"enabled": 1},
        {"enable_forksafe_npu": 0},
        {"physical_devices": []},
        {"physical_devices": [-1]},
        {"physical_devices": [True]},
        {"hbm_tolerance_mb": -1.0},
        {"hbm_tolerance_mb": True},
        {"hbm_tolerance_mb": float("nan")},
        {"hbm_timeout_seconds": 0},
        {"hbm_timeout_seconds": float("inf")},
        {"startup_timeout_seconds": -5},
        {"spawn_timeout_seconds": 0},
        {"idle_timeout_seconds": 0},
        {"idle_timeout_seconds": False},
        {"drain_seconds": -1},
        {"base_modules": ["not-valid-ident"]},
        {"excluded_prefixes": [""]},
        {"executable_module_map": {"": "mod"}},
        {"python_executable": ""},
    ]
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            parse_box_zygote_settings({"box_zygote": bad})

    # validate_service_settings enforces box_zygote at campaign start.
    cfg = base_service_settings()
    cfg["box_zygote"] = {"enabled": "invalid"}
    with pytest.raises(ValueError, match="box_zygote"):
        validate_service_settings(cfg)

    # Omitting box_zygote preserves LocalBoxSearchSpec registration digest identically.
    proto = tmp_path / "proto"
    proto.mkdir()
    (proto / "run.py").write_text("print('ok')\n", encoding="utf-8")
    parent = {"conditions": {"device": "ascend"}, "protocol_path": "proto"}
    plan = {
        "evaluation_settings": {
            "box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL,
            "box_local_spec": {
                "device": "npu-0",
                "module": "native_fixture",
                "module_path": "native_fixture.py",
                "targets": ["render_token"],
                "workload": "generate",
                "workload_input": {"prompt": "hi"},
                "reset_items": ["kv_cache"],
                "warmup_requests": 1,
                "participant": "worker-0",
                "adapter": "native_vllm_serve",
                "native_serve": {"backend": "vllm_ascend", "model": "fixture"},
            },
            "quality": {},
        },
        "service_lifetime": {"scope": "attempt"},
        "python": sys.executable,
        "comparison": {"protocol": "reference_then_candidate"},
        "evaluation_prefix": [],
    }
    spec = local_box_search_spec(tmp_path, plan, parent, (parent,))
    assert spec is not None
    payload = asdict(spec)
    for k in (
        "modules",
        "create_module_roots",
        "companion_test_paths",
        "release_old",
        "drain_seconds",
        "worker_check_evidence",
    ):
        payload.pop(k, None)
    assert "box_zygote" not in payload


# ---------------------------------------------------------------------------
# 3. Gate enforcement and default-on CPU fallback vs explicit fail-closed
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_native_vllm_box_search_gates_and_fallback_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ws = tmp_path / "ws"
    ws.mkdir()
    base_settings = {"sampling": {"stage_timeout_seconds": 10.0}}
    cold_calls: list[list[str]] = []

    @contextmanager
    def fake_supervised_service(argv, cwd, env, service_dir, expected, **kwargs):
        cold_calls.append(list(argv))
        yield SimpleNamespace(poll=lambda: 0, pid=99999), {"pid": 99999, "process_group_id": 99999}

    monkeypatch.setattr(box_search, "supervised_service", fake_supervised_service)

    # Gate 1: non-Ascend backend never activates Zygote.
    s_cuda = NativeVllmBoxSearch(
        tmp_path / "r_cuda",
        _make_ascend_spec(backend="vllm", executable="vllm"),
        base_settings,
        None,
    )
    lab = s_cuda._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_cuda._zygote_state["reason"] == "non_ascend_backend"
    assert s_cuda._zygote_campaign is None
    with lab.launch(["vllm", "serve"], 1):
        pass
    assert len(cold_calls) == 1

    # Gate 2: Insufficient physical devices for multi-rank TP fails closed.
    s_tp4_short = NativeVllmBoxSearch(
        tmp_path / "r_tp4_short", _make_ascend_spec(tp=4, executable="vllm"), base_settings, None
    )
    s_tp4_short._zygote_hbm_probe = lambda devs: {str(d): 4750.0 for d in devs}
    s_tp4_short._build_lab(
        ws, {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}, {"revision": "r1"}, lambda: None
    )
    assert s_tp4_short._zygote_state["reason"] == "insufficient_physical_devices_for_topology"
    assert s_tp4_short._zygote_campaign is None

    s_tp4_short_exp = NativeVllmBoxSearch(
        tmp_path / "r_tp4_short_exp",
        _make_ascend_spec(tp=4, executable="vllm"),
        {**base_settings, "box_zygote": {"enabled": True}},
        None,
    )
    s_tp4_short_exp._zygote_hbm_probe = lambda devs: {str(d): 4750.0 for d in devs}
    with pytest.raises(BoxSearchError, match="world_size"):
        s_tp4_short_exp._build_lab(
            ws, {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}, {"revision": "r1"}, lambda: None
        )

    # Gate 3: External binary launch prefix falls back safely to cold supervised_service;
    # env-only launch prefix is adapted natively without blocking Zygote!
    s_pref = NativeVllmBoxSearch(
        tmp_path / "r_pref", _make_ascend_spec(executable="vllm"), base_settings, None
    )
    s_pref._build_lab(
        ws,
        {},
        {"revision": "r1"},
        lambda: None,
        launch={"prefix": ["numactl", "--cpunodebind=0"], "paths": {}},
    )
    assert s_pref._zygote_state["reason"] == "launch_prefix_requires_cold_exec"

    s_env_pref = NativeVllmBoxSearch(
        tmp_path / "r_env_pref",
        _make_ascend_spec(executable="vllm"),
        {
            **base_settings,
            "box_zygote": {
                "base_modules": ["json"],
                "enable_forksafe_npu": False,
                "startup_timeout_seconds": 30.0,
            },
        },
        None,
    )
    s_env_pref._zygote_hbm_probe = lambda devs: {str(d): 4750.0 for d in devs}
    try:
        s_env_pref._build_lab(
            ws,
            {"DROP_ME": "stale"},
            {"revision": "r1"},
            lambda: None,
            launch={"prefix": ["env", "-u", "DROP_ME", "CUSTOM_FLAG=42"], "paths": {}},
        )
        assert s_env_pref._zygote_state["active"] is True
        assert s_env_pref._zygote_campaign is not None
    finally:
        assert s_env_pref.close() is True

    # Gate 4: Capability detection (not hardcoded OS check) drives platform fallback/fail-closed.
    import inferrsi.box.repos.vllm_ascend as ascend_pkg

    monkeypatch.setattr(
        ascend_pkg,
        "zygote_platform_capabilities",
        lambda: {"fork": False, "setsid": True, "af_unix": True, "flock": True},
    )
    s_nocap = NativeVllmBoxSearch(
        tmp_path / "r_nocap", _make_ascend_spec(executable="vllm"), base_settings, None
    )
    s_nocap._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_nocap._zygote_state["reason"] == "platform_fork_capability_unavailable"
    assert s_nocap._zygote_state["missing_capabilities"] == ["fork"]

    s_nocap_exp = NativeVllmBoxSearch(
        tmp_path / "r_nocap_exp",
        _make_ascend_spec(executable="vllm"),
        {**base_settings, "box_zygote": {"enabled": True}},
        None,
    )
    with pytest.raises(BoxSearchError, match="host capabilities"):
        s_nocap_exp._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    monkeypatch.undo()
    monkeypatch.setattr(box_search, "supervised_service", fake_supervised_service)

    # Gate 5: explicit box_zygote.enabled=False disables Zygote.
    s_off = NativeVllmBoxSearch(
        tmp_path / "r_off",
        _make_ascend_spec(executable="vllm"),
        {**base_settings, "box_zygote": {"enabled": False}},
        None,
    )
    s_off._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_off._zygote_state["reason"] == "disabled_by_config"

    # Gate 6: cold launch without changed_files fails closed to cold spawn.
    s_cold_none = NativeVllmBoxSearch(
        tmp_path / "r_cold_none", _make_ascend_spec(executable="vllm"), base_settings, None
    )
    s_cold_none._build_lab(
        ws, {}, {"revision": "r1"}, lambda: None, launch={"cold": True, "paths": {}}
    )
    assert s_cold_none._zygote_state["reason"] == "cold_launch_changed_files_unspecified"

    # Gate 7: Default-on (omitted) falls back safely on CPU host with no npu-smi.
    monkeypatch.setattr(ascend_pkg, "query_ascend_hbm_snapshot", lambda **_k: None)
    s_cpu = NativeVllmBoxSearch(
        tmp_path / "r_cpu", _make_ascend_spec(executable="vllm"), base_settings, None
    )
    s_cpu._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_cpu._zygote_state["enabled"] is True
    assert s_cpu._zygote_state["active"] is False
    assert s_cpu._zygote_state["reason"] == "ascend_hbm_probe_unavailable"
    assert s_cpu._zygote_campaign is None

    # Gate 7: Explicit enabled=True fails closed when npu-smi HBM probe is unavailable.
    s_explicit = NativeVllmBoxSearch(
        tmp_path / "r_explicit",
        _make_ascend_spec(executable="vllm"),
        {**base_settings, "box_zygote": {"enabled": True}},
        None,
    )
    with pytest.raises(BoxSearchError, match="Ascend HBM probe"):
        s_explicit._build_lab(ws, {}, {"revision": "r1"}, lambda: None)


# ---------------------------------------------------------------------------
# 4. Standalone NativeVllmBoxSearch real fork + NativeHttpVllmLab + Box 2PC
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_standalone_native_vllm_box_search_real_fork_and_2pc_default_on(tmp_path: Path):
    ws = tmp_path / "workspace"
    _write_http_standin_workspace(ws, token_offset=1)
    env = {
        **os.environ,
        "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
    }
    spec = _make_ascend_spec(
        device="npu-0",
        executable="fake-vllm",
        native_env={
            "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path)}),
        },
    )
    # Note: "enabled" is OMITTED inside box_zygote -> defaults to True!
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json", "http.server"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "startup_timeout_seconds": 30.0,
        },
    }
    lease = DeviceLease(tmp_path / "leases")
    run_dir = tmp_path / "run_standalone"
    run_dir.mkdir()
    search = NativeVllmBoxSearch(run_dir, spec, settings, None)
    search._zygote_hbm_probe = lambda devs: {str(d): 4750.0 for d in devs}

    expected = {"revision": "rev-parent", "service_id": search.service_id, "conditions": {}}
    with lease.guard("npu-0") as reservation:
        try:
            lab = search._build_lab(ws, env, expected, lambda: None)
            search._lab = lab
            search.box = Box(lab, timeout=30.0)
            search.process = lab._process
            search.owner = lab._owner
            assert search._zygote_state["active"] is True
            assert search._zygote_state["session_scoped"] is False
            assert lab._owner["zygote_route"]["mode"] == "zygote"
            assert lab._owner["process_group_id"] == lab._process.pid

            # service/owner.json must be written matching supervised_service contract.
            owner_file = run_dir / "service/owner.json"
            assert owner_file.is_file()
            owner_doc = json.loads(owner_file.read_text(encoding="utf-8"))
            assert owner_doc["pid"] == lab._process.pid
            assert owner_doc["process_group_id"] == lab._process.pid
            assert owner_doc["revision"] == "rev-parent"
            assert owner_doc["cwd"] == str(ws.resolve())

            # Real Box 2PC install + check + uninstall over the Zygote-forked server.
            base_chk = search.box.check("generate", {"prompt": "hello", "stream": False})
            assert base_chk["code"] == "ok"
            base_tokens = base_chk["details"]["output"]["token_ids"]

            src_res = search.box.source("native_fixture")
            patched = src_res["details"]["source"].replace(
                "return value + 1", "return value + 9", 1
            )
            inst = search.box.install(
                PatchSpec(
                    patch_id="p-harness-1",
                    module="native_fixture",
                    targets=("render_token",),
                    source=patched,
                    base_hash=src_res["details"]["source_hash"],
                    instance_id=search.box.identity.instance_id,
                    generation=search.box.identity.generation,
                    role="worker",
                )
            )
            assert inst["code"] == "ok"
            chk = search.box.check("generate", {"prompt": "hello", "stream": False})
            assert chk["code"] == "ok"
            assert chk["details"]["output"]["token_ids"] != base_tokens
            assert chk["details"]["witnesses"]["native_fixture:render_token"]["hit"] is True
            assert search.box.uninstall("p-harness-1")["code"] == "ok"
        finally:
            cleaned = search.close()
            if cleaned:
                reservation.confirm_cleanup()

    assert search.cleanup_verified is True
    assert search.zygote_cleanup_receipt is not None
    assert search.zygote_cleanup_receipt["cleanup_complete"] is True
    assert search.zygote_cleanup_receipt["hbm_verified"] is True
    owner_after = json.loads((run_dir / "service/owner.json").read_text(encoding="utf-8"))
    assert owner_after["domain_empty"] is True
    assert owner_after["ended_at"] is not None
    with lease.acquire("npu-0"):
        pass


# ---------------------------------------------------------------------------
# 5. Option A: Session-scoped Zygote across session round + resident_cold + final
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_session_scoped_zygote_reused_across_round_and_resident_cold_scenarios(tmp_path: Path):
    """Verify Option A:
    - Round 1 (formal=True) starts <session>/zygote/ and keeps it warm after resident close.
    - Round 2 resident_cold (Scenario B: hot-zone edit only) reuses the SAME Zygote PID
      without re-preloading and serves the candidate's edited code via warm fork().
    - Round 3 resident_cold (Scenario D: touches preloaded base file) fails closed to cold spawn.
    - retire_session_zygote() (before session final) drains Zygote and verifies HBM.
    """
    session_root = tmp_path / "session"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")

    ws_parent = tmp_path / "ws_parent"
    _write_http_standin_workspace(ws_parent, token_offset=1)
    (ws_parent / "base_preloaded.py").write_text("TAG = 'base-v1'\n", encoding="utf-8")

    ws_cand_hot = tmp_path / "ws_cand_hot"
    _write_http_standin_workspace(ws_cand_hot, token_offset=7)
    (ws_cand_hot / "base_preloaded.py").write_text("TAG = 'base-v1'\n", encoding="utf-8")

    ws_cand_base = tmp_path / "ws_cand_base"
    _write_http_standin_workspace(ws_cand_base, token_offset=11)
    (ws_cand_base / "base_preloaded.py").write_text("TAG = 'base-v2'\n", encoding="utf-8")

    cold_cli_base = _write_cold_http_cli(tmp_path / "fake-vllm", ws_cand_base)

    def _hbm(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): 4750.0 for d in devs}

    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json", "base_preloaded"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "startup_timeout_seconds": 30.0,
            "idle_timeout_seconds": 120.0,
        },
    }

    # --- Step A: Round 1 (formal=True, unmodified parent) starts <session>/zygote/ ---
    spec_r1 = _make_ascend_spec(
        device="npu-0",
        executable=str(cold_cli_base),
        native_env={
            "PYTHONPATH": f"{ws_parent}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "s1")}),
        },
    )
    (tmp_path / "s1").mkdir()
    r1_dir = session_root / "search/resident-1"
    r1_dir.mkdir(parents=True)
    s1 = NativeVllmBoxSearch(
        r1_dir, spec_r1, settings, None, session_root=session_root, lease_dir=lease.directory
    )
    s1.formal = True
    s1._close_external = lambda: True
    s1._zygote_hbm_probe = _hbm
    env_r1 = {
        **os.environ,
        "PYTHONPATH": f"{ws_parent}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
    }
    try:
        with lease.guard("npu-0") as res1:
            lab1 = s1._build_lab(
                ws_parent,
                env_r1,
                {"revision": "rev-parent", "service_id": "svc-1"},
                lambda: None,
                launch={"cold": False, "paths": {}, "prefix": []},
            )
            s1._lab = lab1
            s1.box = Box(lab1, timeout=30.0)
            s1.process, s1.owner = lab1._process, lab1._owner
            assert s1._zygote_state["active"] is True
            assert s1._zygote_state["purpose"] == "round"
            assert s1._zygote_state["session_scoped"] is True
            assert s1._zygote_state["reused"] is False
            assert lab1._owner["zygote_route"]["mode"] == "zygote"
            chk1 = s1.box.check("generate", {"prompt": "hi", "stream": False})
            r1_tokens = chk1["details"]["output"]["token_ids"]
            assert s1.close() is True
            assert s1._zygote_state["session_kept_warm"] is True
            assert s1._zygote_state["post_consumer_hbm_verified"] is True
            res1.confirm_cleanup()

        owner_after_r1 = json.loads((session_root / "zygote/campaign-owner.json").read_text())
        assert owner_after_r1["state"] == "active"
        zygote_pid_r1 = owner_after_r1["zygote_pid"]
        zygote_gen_r1 = owner_after_r1["generation"]
        assert session_zygote_cleanup_pending(session_root, allow_active=True) is False
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True

        # --- Step B: Round 2 resident_cold (Scenario B: hot-zone native_fixture.py edit) ---
        spec_r2 = _make_ascend_spec(
            device="npu-0",
            executable=str(cold_cli_base),
            native_env={
                "PYTHONPATH": f"{ws_cand_hot}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
                "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "s2")}),
            },
        )
        (tmp_path / "s2").mkdir()
        r2_dir = session_root / "search/resident-2"
        r2_dir.mkdir(parents=True)
        s2 = NativeVllmBoxSearch(
            r2_dir, spec_r2, settings, None, session_root=session_root, lease_dir=lease.directory
        )
        s2.formal = True
        s2._close_external = lambda: True
        s2._zygote_hbm_probe = _hbm
        env_r2 = {
            **os.environ,
            "PYTHONPATH": f"{ws_cand_hot}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
        }
        with lease.guard("npu-0") as res2:
            lab2 = s2._build_lab(
                ws_cand_hot,
                env_r2,
                {"revision": "rev-cand-hot", "service_id": "svc-2"},
                lambda: None,
                launch={
                    "cold": True,
                    "changed_files": ["native_fixture.py"],
                    "paths": {},
                    "prefix": [],
                },
            )
            s2._lab = lab2
            s2.box = Box(lab2, timeout=30.0)
            s2.process, s2.owner = lab2._process, lab2._owner
            # Must REUSE exact same Zygote generation & PID without re-preloading!
            assert s2._zygote_state["reused"] is True
            assert s2._zygote_state["generation"] == zygote_gen_r1
            owner_r2 = json.loads((session_root / "zygote/campaign-owner.json").read_text())
            assert owner_r2["zygote_pid"] == zygote_pid_r1
            assert lab2._owner["zygote_route"]["mode"] == "zygote"
            assert lab2._owner["zygote_route"]["reason"] == "disjoint_from_preloaded"
            # Candidate's hot-zone edit (+7 instead of +1) must take effect!
            chk2 = s2.box.check("generate", {"prompt": "hi", "stream": False})
            r2_tokens = chk2["details"]["output"]["token_ids"]
            assert r2_tokens != r1_tokens
            assert s2.close() is True
            res2.confirm_cleanup()

        # --- Step C: Round 3 resident_cold (Scenario D: touches preloaded base_preloaded.py) ---
        spec_r3 = _make_ascend_spec(
            device="npu-0",
            executable=str(cold_cli_base),
            native_env={
                "PYTHONPATH": f"{ws_cand_base}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
                "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "s3")}),
            },
        )
        (tmp_path / "s3").mkdir()
        r3_dir = session_root / "search/resident-3"
        r3_dir.mkdir(parents=True)
        s3 = NativeVllmBoxSearch(
            r3_dir, spec_r3, settings, None, session_root=session_root, lease_dir=lease.directory
        )
        s3.formal = True
        s3._close_external = lambda: True
        s3._zygote_hbm_probe = _hbm
        env_r3 = {
            **os.environ,
            "PYTHONPATH": f"{ws_cand_base}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
        }
        with lease.guard("npu-0") as res3:
            lab3 = s3._build_lab(
                ws_cand_base,
                env_r3,
                {"revision": "rev-cand-base", "service_id": "svc-3"},
                lambda: None,
                launch={
                    "cold": True,
                    "changed_files": ["base_preloaded.py"],
                    "paths": {},
                    "prefix": [],
                },
            )
            s3._lab = lab3
            s3.box = Box(lab3, timeout=30.0)
            s3.process, s3.owner = lab3._process, lab3._owner
            # Must FAIL CLOSED to cold supervised_service!
            assert lab3._owner["zygote_route"]["mode"] == "cold"
            assert "preloaded" in lab3._owner["zygote_route"]["reason"]
            assert s3.close() is True
            res3.confirm_cleanup()

        # --- Step D: Before session final -> retire_session_zygote drains & verifies HBM ---
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=_hbm) is True
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is False
        receipt_doc = json.loads((session_root / "zygote/cleanup-receipt.json").read_text())
        assert receipt_doc["cleanup_complete"] is True
        assert receipt_doc["hbm_verified"] is True
        # Reap direct child handle in this in-process test (in production, supervisor 1 has exited).
        s1._zygote_campaign._reap_owned_procs()
        with pytest.raises(ProcessLookupError):
            os.kill(zygote_pid_r1, 0)
        with lease.acquire("npu-0"):
            pass
    finally:
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=_hbm)


# ---------------------------------------------------------------------------
# 6. Post-consumer HBM exceedance quarantines DeviceLease and fences session Zygote
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_session_zygote_post_consumer_hbm_leak_quarantines_device_lease(tmp_path: Path):
    session_root = tmp_path / "session_leak"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    ws = tmp_path / "ws"
    _write_http_standin_workspace(ws)

    hbm_state = {"mb": 4750.0}

    def _leaky_hbm(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): hbm_state["mb"] for d in devs}

    spec = _make_ascend_spec(
        device="npu-0",
        executable="fake-vllm",
        native_env={
            "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path)}),
        },
    )
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "hbm_tolerance_mb": 64.0,
            "hbm_timeout_seconds": 0.3,
            "startup_timeout_seconds": 30.0,
        },
    }
    run_dir = session_root / "search/r1"
    run_dir.mkdir(parents=True)
    search = NativeVllmBoxSearch(
        run_dir, spec, settings, None, session_root=session_root, lease_dir=lease.directory
    )
    search._zygote_hbm_probe = _leaky_hbm
    env = {**os.environ, "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}"}

    try:
        with lease.guard("npu-0") as reservation:
            lab = search._build_lab(ws, env, {"revision": "r1"}, lambda: None)
            search._lab = lab
            search.box = Box(lab, timeout=30.0)
            search.process, search.owner = lab._process, lab._owner

            # Simulate HBM leak after consumer exits!
            hbm_state["mb"] = 9999.0
            cleaned = search.close()
            assert cleaned is False
            assert search.cleanup_verified is False
            assert search.cleanup_error is not None
            assert "HBM" in search.cleanup_error
            if cleaned:
                reservation.confirm_cleanup()

        # DeviceLease MUST stay quarantined and session cleanup must stay pending!
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")
        assert session_zygote_cleanup_pending(session_root, allow_active=True) is True
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=_leaky_hbm) is False
    finally:
        hbm_state["mb"] = 4750.0
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=_leaky_hbm)


# ---------------------------------------------------------------------------
# 7. box_resident.reconcile_resident_cleanup enforces Zygote receipt
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_box_resident_reconcile_cleanup_enforces_zygote_receipt(tmp_path: Path):
    root = tmp_path / "session_recover"
    resident_rel = "search/resident-crash"
    resident_dir = root / resident_rel
    resident_dir.mkdir(parents=True)
    lease = DeviceLease(tmp_path / "leases")
    lease.quarantine("npu-0", "simulated crash")

    def hbm_ok(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): 4750.0 for d in devs}
    cfg = ZygoteCampaignConfig(
        campaign_dir=root / "zygote",
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        use_watchdog_pipe=False,
        lease_dir=str(lease.directory.resolve()),
        startup_timeout_seconds=30.0,
    )
    camp = ZygoteCampaign(cfg, hbm_probe=hbm_ok)
    camp.start()

    owner_record = {
        "schema_version": RESIDENT_SCHEMA_VERSION,
        "mode": RESIDENT_MODE,
        "state": "unverified_terminal",
        "path": resident_rel,
        "service_id": "svc-crash",
        "instance_id": "inst-crash",
        "lease_id": "lease-crash",
        "device": "npu-0",
        "lease_dir": str(lease.directory.resolve()),
    }
    atomic_write_json(root / OWNER_RECORD_NAME, owner_record)
    proof_path = tmp_path / "cleanup-proof.json"
    atomic_write_json(
        proof_path,
        {
            "schema_version": 1,
            "status": "completed",
            "domain_empty": True,
            "service_id": "svc-crash",
            "instance_id": "inst-crash",
            "lease_id": "lease-crash",
            "device": "npu-0",
            "lease_dir": str(lease.directory.resolve()),
        },
    )

    try:
        # 1. While session Zygote is still live/active -> reconcile_resident_cleanup MUST refuse!
        with pytest.raises(ValueError, match="Zygote"):
            reconcile_resident_cleanup(root, proof_path)
        assert lease._marker("npu-0").exists()

        # 2. Reconciling WITHOUT HBM probe leaves quarantined state -> MUST still refuse!
        bad_rec = reconcile_campaign(
            root / "zygote", hbm_probe=None, reap_hook=camp._reap_owned_procs
        )
        assert bad_rec.cleanup_complete is False
        with pytest.raises(ValueError, match="Zygote"):
            reconcile_resident_cleanup(root, proof_path)
        assert lease._marker("npu-0").exists()

        # 3. Complete reconciliation WITH HBM proof -> succeeds & unquarantines!
        good_rec = reconcile_campaign(
            root / "zygote", hbm_probe=hbm_ok, reap_hook=camp._reap_owned_procs
        )
        assert good_rec.cleanup_complete is True
        assert good_rec.hbm_verified is True

        summary = reconcile_resident_cleanup(root, proof_path)
        assert summary is not None
        assert summary["quarantine_cleared"] is True
        assert summary["zygote_cleanup_verified"] is True
        assert summary["zygote_campaign_id"] == camp.campaign_id
        assert not (root / OWNER_RECORD_NAME).exists()
        with lease.acquire("npu-0"):
            pass
    finally:
        if (root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(root / "zygote", hbm_probe=hbm_ok, reap_hook=camp._reap_owned_procs)


# ---------------------------------------------------------------------------
# 8. Idle timeout auto-exit & clean reconciliation on next attach_or_start
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_zygote_idle_timeout_auto_exits_and_reconciles_on_next_attach(tmp_path: Path):
    camp_dir = tmp_path / "idle_camp"
    def hbm_ok(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): 4750.0 for d in devs}
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        use_watchdog_pipe=False,
        idle_timeout_seconds=0.4,
        startup_timeout_seconds=30.0,
    )
    camp1, reused1 = ZygoteCampaign.attach_or_start(cfg, hbm_probe=hbm_ok)
    assert reused1 is False
    assert camp1.socket_path is not None
    sock1 = camp1.socket_path
    gen1 = camp1.generation

    # Wait for idle timeout to trigger server self-exit and socket unlink.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and sock1.exists():
        time.sleep(0.05)
    assert not sock1.exists()

    # Next attach_or_start must cleanly reconcile the exited server and start a fresh generation.
    cfg2 = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        use_watchdog_pipe=False,
        idle_timeout_seconds=60.0,
        startup_timeout_seconds=30.0,
    )
    camp2, reused2 = ZygoteCampaign.attach_or_start(cfg2, hbm_probe=hbm_ok)
    try:
        assert reused2 is False
        assert camp2.generation != gen1
        assert camp2.is_healthy()
    finally:
        rec = camp2.close()
        assert rec.cleanup_complete is True


# ---------------------------------------------------------------------------
# 9. workspace_on_pythonpath=False compatibility with Zygote enabled
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_workspace_on_pythonpath_false_keeps_workspace_stripped_with_zygote(tmp_path: Path):
    ws = tmp_path / "ws_no_pp"
    ws.mkdir()
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    spec = _make_ascend_spec(
        device="npu-0",
        executable="vllm",
        workspace_on_pythonpath=False,
        native_env={"PYTHONPATH": str(overlay)},
    )
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json"],
            "enable_forksafe_npu": False,
            "startup_timeout_seconds": 30.0,
        },
    }
    search = NativeVllmBoxSearch(tmp_path / "run_nopp", spec, settings, None)
    search._zygote_hbm_probe = lambda devs: {str(d): 4750.0 for d in devs}
    try:
        search._build_lab(
            ws,
            {**os.environ, "PYTHONPATH": f"{ws}{os.pathsep}{SRC_DIR}"},
            {"revision": "r1"},
            lambda: None,
        )
        assert search._zygote_campaign is not None
        assert search._zygote_campaign.parent_root is None
        owner_doc = json.loads(search._zygote_campaign.owner_path.read_text(encoding="utf-8"))
        assert owner_doc["parent_root"] is None
    finally:
        assert search.close() is True


# ---------------------------------------------------------------------------
# 10. Manager cleanup_status / retire_idle_resident & auto-promote on root drift
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_session_zygote_status_retirement_and_promote_on_preloaded_root_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from inferrsi.harness.manager import _service_search as svc_search

    session_root = tmp_path / "session_mgr"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")

    p1 = tmp_path / "parent_v1"
    p2 = tmp_path / "parent_v2"
    p1.mkdir()
    p2.mkdir()
    (p1 / "promo_base.py").write_text("VER = 1\n", encoding="utf-8")
    (p2 / "promo_base.py").write_text("VER = 2\n", encoding="utf-8")

    def hbm_ok(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): 4750.0 for d in devs}

    cfg1 = ZygoteCampaignConfig(
        campaign_dir=session_root / "zygote",
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("promo_base",), enable_forksafe_npu=False),
        parent_root=p1,
        use_watchdog_pipe=False,
        idle_timeout_seconds=120.0,
        lease_dir=str(lease.directory.resolve()),
        startup_timeout_seconds=30.0,
    )
    camp1, reused1 = ZygoteCampaign.attach_or_start(cfg1, hbm_probe=hbm_ok)
    try:
        assert reused1 is False
        gen1 = camp1.generation
        assert camp1.has_preloaded_under(p1) is True

        # Active healthy session Zygote is reported non-blocking in cleanup_status.
        st_active = svc_search.cleanup_status(session_root, {"state": "active"})
        assert st_active is not None
        assert st_active["state"] == "active"
        assert st_active["box_zygote_state"] == "active"
        assert st_active["box_search_cleanup_pending"] is False

        # Attaching with a new parent_root when a preloaded file lives under old parent_root
        # must auto-promote to a fresh generation bound to p2.
        cfg2 = ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("promo_base",), enable_forksafe_npu=False),
            parent_root=p2,
            use_watchdog_pipe=False,
            idle_timeout_seconds=120.0,
            lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        )
        camp2, reused2 = ZygoteCampaign.attach_or_start(cfg2, hbm_probe=hbm_ok)
        assert reused2 is True
        assert camp2.generation != gen1
        assert camp2.has_preloaded_under(p2) is True
        assert camp2.has_preloaded_under(p1) is False

        # Simulating session final entry: retire_idle_resident retires session Zygote cleanly.
        import inferrsi.box.repos.vllm_ascend as ascend_pkg

        monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", hbm_ok)
        assert svc_search.retire_idle_resident(session_root) is True
        assert svc_search.cleanup_pending(session_root, allow_idle=False) is False
        assert svc_search.cleanup_status(session_root, {"state": "active"}) is None
        with lease.acquire("npu-0"):
            pass
    finally:
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=hbm_ok)


# ---------------------------------------------------------------------------
# 11. Multi-rank TP=2 NativeVllmBoxSearch + all-ranks HBM & leak isolation
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_multi_rank_tp2_native_vllm_box_search_and_all_ranks_hbm_monitoring(tmp_path: Path):
    """TP=2 warm launch runs 2 distinct worker ranks in one PGID and monitors BOTH NPUs."""
    session_root = tmp_path / "session_tp2"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    ws = tmp_path / "ws_tp2"
    _write_http_standin_workspace(ws, token_offset=1)

    hbm_per_card = {"2": 4750.0, "3": 4760.0}

    def _hbm(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): hbm_per_card[str(d)] for d in devs}

    spec = _make_ascend_spec(
        device="npu-tp2",
        tp=2,
        executable="fake-vllm",
        native_env={
            "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "tp2_state")}),
        },
    )
    (tmp_path / "tp2_state").mkdir()
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json", "http.server"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "hbm_tolerance_mb": 64.0,
            "hbm_timeout_seconds": 0.3,
            "startup_timeout_seconds": 30.0,
            "idle_timeout_seconds": 120.0,
        },
    }
    env = {
        **os.environ,
        "ASCEND_RT_VISIBLE_DEVICES": "2,3",
        "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
    }
    r1_dir = session_root / "search/r1"
    r1_dir.mkdir(parents=True)
    s1 = NativeVllmBoxSearch(
        r1_dir, spec, settings, None, session_root=session_root, lease_dir=lease.directory
    )
    s1.formal = True
    s1._close_external = lambda: True
    s1._zygote_hbm_probe = _hbm

    try:
        with lease.guard("npu-tp2") as res1:
            lab1 = s1._build_lab(ws, env, {"revision": "r1"}, lambda: None)
            s1._lab = lab1
            s1.box = Box(lab1, timeout=30.0)
            s1.process, s1.owner = lab1._process, lab1._owner
            assert s1._zygote_state["active"] is True
            assert s1._zygote_state["tensor_parallel_size"] == 2
            assert s1._zygote_state["world_size"] == 2
            assert s1._zygote_state["physical_devices"] == [2, 3]
            assert lab1._owner["zygote_route"]["mode"] == "zygote"
            assert len(lab1.startup["workers"]) == 2
            worker_pids = [w["pid"] for w in lab1.startup["workers"]]
            assert len(set(worker_pids)) == 2

            # Verify all_ranks witness check passes on the TP=2 Zygote-launched service.
            chk = s1.box.check(
                "generate",
                {"prompt": "hi", "stream": False, "witness_policy": "all_ranks"},
            )
            assert chk["code"] == "ok"
            assert chk["details"]["witness_policy"] == "all_ranks"
            assert chk["details"]["witnesses"]["native_fixture:render_token"]["policy_satisfied"]

            # Simulate HBM leak on rank 1 ONLY (card 3 leaks while card 2 stays clean!).
            hbm_per_card["3"] = 9999.0
            cleaned = s1.close()
            assert cleaned is False
            assert s1.cleanup_verified is False
            assert s1.cleanup_error is not None and "device 3" in s1.cleanup_error
            if cleaned:
                res1.confirm_cleanup()

        # DeviceLease must stay quarantined because card 3 leaked!
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-tp2")
    finally:
        hbm_per_card["3"] = 4760.0
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=_hbm)


# ---------------------------------------------------------------------------
# 12. Dual HBM baselines (resident_ready vs pre_campaign) & receipt check
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_dual_hbm_baselines_resident_ready_vs_pre_campaign_teardown(tmp_path: Path):
    """Per-consumer HBM checks compare against resident_baseline_hbm_mb; full teardown
    compares against pre-campaign baseline_hbm_mb and writes hbm_baseline_kind='pre_campaign'.
    """
    session_root = tmp_path / "session_dual_hbm"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    ws = tmp_path / "ws"
    _write_http_standin_workspace(ws)

    # Pre-campaign HBM = 4700 MB; after Zygote starts (call >= 2), steady resident HBM = 5200 MB.
    hbm_state = {"calls": 0, "override": None}

    def _dual_hbm(devs: tuple[int, ...]) -> dict[str, float]:
        if hbm_state["override"] is not None:
            return {str(d): hbm_state["override"] for d in devs}
        hbm_state["calls"] += 1
        # Call 1 = pre-check in _prepare_zygote_launcher, Call 2 = start() pre-campaign baseline.
        # Call 3+ = post-ready resident steady-state baseline (5200 MB, +500 MB > 64 MB tol!).
        val = 4700.0 if hbm_state["calls"] <= 2 else 5200.0
        return {str(d): val for d in devs}

    spec = _make_ascend_spec(
        device="npu-0",
        executable="fake-vllm",
        native_env={
            "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "s_dual")}),
        },
    )
    (tmp_path / "s_dual").mkdir()
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "hbm_tolerance_mb": 64.0,
            "hbm_timeout_seconds": 0.3,
            "startup_timeout_seconds": 30.0,
            "idle_timeout_seconds": 120.0,
        },
    }
    env = {**os.environ, "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}"}
    r1_dir = session_root / "search/r1"
    r1_dir.mkdir(parents=True)
    s1 = NativeVllmBoxSearch(
        r1_dir, spec, settings, None, session_root=session_root, lease_dir=lease.directory
    )
    s1._zygote_hbm_probe = _dual_hbm

    try:
        with lease.guard("npu-0") as res1:
            lab1 = s1._build_lab(ws, env, {"revision": "r1"}, lambda: None)
            s1._lab = lab1
            s1.box = Box(lab1, timeout=30.0)
            s1.process, s1.owner = lab1._process, lab1._owner

            owner_doc = json.loads((session_root / "zygote/campaign-owner.json").read_text())
            assert owner_doc["baseline_hbm_mb"] == {"0": 4700.0}
            assert owner_doc["resident_baseline_hbm_mb"] == {"0": 5200.0}

            # Post-consumer HBM returns to 5210 MB (within 5200 + 64, even though > 4700 + 64!).
            # Must PASS per-consumer check so session Zygote stays warm!
            hbm_state["override"] = 5210.0
            assert s1.close() is True
            assert s1._zygote_state["session_kept_warm"] is True
            assert s1._zygote_state["post_consumer_hbm_verified"] is True
            assert s1._zygote_state["post_consumer_hbm_baseline_kind"] == "resident_ready"
            res1.confirm_cleanup()

        # Full teardown while HBM is STILL 5210 MB (> pre-campaign 4700 + 64) MUST FAIL!
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=_dual_hbm) is False
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")

        # Once HBM drops back to pre-campaign baseline (4710 MB), reconcile_campaign PASSES!
        hbm_state["override"] = 4710.0
        rec = reconcile_campaign(session_root / "zygote", hbm_probe=_dual_hbm)
        assert rec.cleanup_complete is True
        assert rec.hbm_verified is True
        assert rec.hbm_baseline_kind == "pre_campaign"
        assert rec.baseline_hbm_mb == {"0": 4700.0}
        assert rec.resident_baseline_hbm_mb == {"0": 5200.0}

        # Tampering cleanup-receipt.json hbm_baseline_kind to 'resident_ready' MUST be rejected!
        receipt_path = session_root / "zygote/cleanup-receipt.json"
        tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
        tampered["hbm_baseline_kind"] = "resident_ready"
        receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True

        proof_path = tmp_path / "proof.json"
        atomic_write_json(
            proof_path,
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "device": "npu-0",
                "lease_dir": str(lease.directory.resolve()),
            },
        )
        with pytest.raises(ValueError, match="Zygote cleanup receipt"):
            reconcile_resident_cleanup(session_root, proof_path)

        # Restoring verified pre_campaign receipt allows session recover to clear quarantine.
        tampered["hbm_baseline_kind"] = "pre_campaign"
        receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is False
        cleared = reconcile_resident_cleanup(session_root, proof_path)
        assert cleared is not None and cleared["quarantine_cleared"] is True
        with lease.acquire("npu-0"):
            pass
    finally:
        hbm_state["override"] = 4700.0
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=_dual_hbm)


# ---------------------------------------------------------------------------
# 13. Idle timeout refuses exit with live_children > 0; rebuilds gen N+1 without promote()
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_idle_timeout_refuses_exit_with_live_child_and_rebuilds_without_promote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    camp_dir = tmp_path / "idle_live_child"
    sleeper_dir = tmp_path / "sleeper_mod"
    sleeper_dir.mkdir()
    (sleeper_dir / "sleep_worker.py").write_text(
        "import sys, time\ntime.sleep(float(sys.argv[1]))\n",
        encoding="utf-8",
    )

    def hbm_ok(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): 4750.0 for d in devs}

    env = {**os.environ, "PYTHONPATH": f"{sleeper_dir}{os.pathsep}{SRC_DIR}"}
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        use_watchdog_pipe=False,
        idle_timeout_seconds=0.4,
        startup_timeout_seconds=30.0,
    )
    camp1, reused1 = ZygoteCampaign.attach_or_start(cfg, hbm_probe=hbm_ok)
    assert reused1 is False
    gen1 = camp1.generation
    sock1 = camp1.socket_path
    assert sock1 is not None

    # (a) With live_children > 0, server MUST refuse to exit even past 2x idle_timeout_seconds.
    launcher = camp1.launcher(cold_launch=lambda *_: None, changed_files=(), base_env=env)
    with launcher([sys.executable, "-m", "sleep_worker", "1.0"], 1) as (proc, owner):
        assert owner["zygote_route"]["mode"] == "zygote"
        time.sleep(0.75)
        assert camp1.is_healthy() is True
        assert sock1.exists()
        assert proc.wait(timeout=5.0) == 0

    # Once child finishes, server exits cleanly under recovery.lock and unlinks socket.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and sock1.exists():
        time.sleep(0.05)
    assert not sock1.exists()

    # (b) Attach after idle exit creates generation N+1 cleanly WITHOUT calling promote()!
    promote_called = False
    orig_promote = ZygoteCampaign.promote

    def _forbid_promote(self, *args, **kwargs):
        nonlocal promote_called
        promote_called = True
        return orig_promote(self, *args, **kwargs)

    monkeypatch.setattr(ZygoteCampaign, "promote", _forbid_promote)
    cfg2 = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        purpose="round",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        use_watchdog_pipe=False,
        idle_timeout_seconds=60.0,
        startup_timeout_seconds=30.0,
    )
    camp2, reused2 = ZygoteCampaign.attach_or_start(cfg2, hbm_probe=hbm_ok)
    try:
        assert promote_called is False
        assert reused2 is False
        assert camp2.generation != gen1
        assert camp2.is_healthy() is True
    finally:
        assert camp2.close().cleanup_complete is True


# ---------------------------------------------------------------------------
# 14. Single continuous session: round -> screening reuse -> final gate
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_continuous_session_round_to_screening_reuse_and_final_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from inferrsi.harness.manager import _service_search as svc_search

    session_root = tmp_path / "session_continuous"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    ws = tmp_path / "ws_cont"
    _write_http_standin_workspace(ws)

    hbm_val = {"mb": 4750.0}

    def _hbm(devs: tuple[int, ...]) -> dict[str, float]:
        return {str(d): hbm_val["mb"] for d in devs}

    spec = _make_ascend_spec(
        device="npu-0",
        executable="fake-vllm",
        native_env={
            "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path / "s_cont")}),
        },
    )
    (tmp_path / "s_cont").mkdir()
    settings = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json"],
            "excluded_prefixes": ["native_fixture"],
            "enable_forksafe_npu": False,
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
            "hbm_tolerance_mb": 64.0,
            "hbm_timeout_seconds": 0.3,
            "startup_timeout_seconds": 30.0,
            "idle_timeout_seconds": 120.0,
        },
    }
    env = {**os.environ, "PYTHONPATH": f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}"}

    try:
        # 1. Formal Box round creates session Zygote (gen1, pid1).
        r_dir = session_root / "search/round-1"
        r_dir.mkdir(parents=True)
        s_round = NativeVllmBoxSearch(
            r_dir, spec, settings, None, session_root=session_root, lease_dir=lease.directory
        )
        s_round.formal = True
        s_round._close_external = lambda: True
        s_round._zygote_hbm_probe = _hbm
        with lease.guard("npu-0") as res1:
            lab_r = s_round._build_lab(ws, env, {"revision": "r1"}, lambda: None)
            s_round._lab = lab_r
            s_round.box = Box(lab_r, timeout=30.0)
            s_round.process, s_round.owner = lab_r._process, lab_r._owner
            assert s_round._zygote_state["purpose"] == "round"
            assert s_round._zygote_state["reused"] is False
            assert s_round.close() is True
            res1.confirm_cleanup()

        owner_1 = json.loads((session_root / "zygote/campaign-owner.json").read_text())
        gen1, pid1 = owner_1["generation"], owner_1["zygote_pid"]

        # 2. Subsequent screen-candidates batch reuses the EXACT same pid1 and gen1!
        sc_dir = session_root / "search/screen-1"
        sc_dir.mkdir(parents=True)
        s_screen = NativeVllmBoxSearch(
            sc_dir, spec, settings, None, session_root=session_root, lease_dir=lease.directory
        )
        s_screen.formal = False
        s_screen._zygote_hbm_probe = _hbm
        with lease.guard("npu-0") as res2:
            lab_s = s_screen._build_lab(ws, env, {"revision": "r1"}, lambda: None)
            s_screen._lab = lab_s
            s_screen.box = Box(lab_s, timeout=30.0)
            s_screen.process, s_screen.owner = lab_s._process, lab_s._owner
            assert s_screen._zygote_state["purpose"] == "screening"
            assert s_screen._zygote_state["reused"] is True
            assert s_screen._zygote_state["generation"] == gen1
            owner_2 = json.loads((session_root / "zygote/campaign-owner.json").read_text())
            assert owner_2["zygote_pid"] == pid1
            assert s_screen.close() is True
            res2.confirm_cleanup()

        # 3. Before session final: verified teardown clears old Zygote domain and HBM.
        import inferrsi.box.repos.vllm_ascend as ascend_pkg

        monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", _hbm)
        assert svc_search.retire_idle_resident(session_root) is True
        assert svc_search.cleanup_pending(session_root, allow_idle=False) is False
        rec = json.loads((session_root / "zygote/cleanup-receipt.json").read_text())
        assert rec["cleanup_complete"] is True
        assert rec["hbm_verified"] is True
        assert rec["hbm_baseline_kind"] == "pre_campaign"
        assert rec["zygote_empty"] is True
        assert rec["consumers_empty"] is True

        # 4. Independent cold-start final service runs without activating session Zygote.
        with lease.acquire("npu-0"):
            with pytest.raises(ValueError, match="purpose"):
                ZygoteCampaignConfig(
                    campaign_dir=session_root / "zygote",
                    device_id="npu-0",
                    purpose="final",
                ).validate()
            final_proc = subprocess.run(
                [sys.executable, "-c", "import os; print(os.getpid())"],
                capture_output=True,
                text=True,
                check=True,
            )
            final_pid = int(final_proc.stdout.strip())
            assert final_pid != pid1
            assert svc_search.cleanup_pending(session_root, allow_idle=False) is False

        # 5. Same control flow with injected HBM cleanup failure blocks final from starting.
        blocked_session = tmp_path / "session_cont_blocked"
        blocked_session.mkdir()
        blocked_dir = blocked_session / "search/round-1"
        blocked_dir.mkdir(parents=True)
        s_blocked = NativeVllmBoxSearch(
            blocked_dir,
            spec,
            settings,
            None,
            session_root=blocked_session,
            lease_dir=lease.directory,
        )
        s_blocked.formal = True
        s_blocked._close_external = lambda: True
        s_blocked._zygote_hbm_probe = _hbm
        try:
            with lease.guard("npu-0") as res_b:
                lab_b = s_blocked._build_lab(ws, env, {"revision": "r1"}, lambda: None)
                s_blocked._lab = lab_b
                s_blocked.box = Box(lab_b, timeout=30.0)
                s_blocked.process, s_blocked.owner = lab_b._process, lab_b._owner
                assert s_blocked.close() is True
                res_b.confirm_cleanup()

            hbm_val["mb"] = 9999.0
            assert svc_search.retire_idle_resident(blocked_session) is False
            assert svc_search.cleanup_pending(blocked_session, allow_idle=False) is True
            with pytest.raises(LeaseError, match="quarantined"):
                lease.acquire("npu-0")
        finally:
            hbm_val["mb"] = 4750.0
            if (blocked_session / "zygote/campaign-owner.json").is_file():
                reconcile_campaign(blocked_session / "zygote", hbm_probe=_hbm)
    finally:
        hbm_val["mb"] = 4750.0
        if (session_root / "zygote/campaign-owner.json").is_file():
            reconcile_campaign(session_root / "zygote", hbm_probe=_hbm)


# ---------------------------------------------------------------------------
# 15. Real forked child honors adapted `env -u KEY KEY=VAL` launch prefix
# ---------------------------------------------------------------------------


@POSIX_ONLY
def test_env_launch_prefix_sets_and_unsets_inside_real_forked_child(tmp_path: Path):
    """Adapted `env [-u KEY] [KEY=VAL]` prefixes take effect in the forked child."""
    ws = tmp_path / "ws_env"
    ws.mkdir()
    out_file = tmp_path / "child_env.json"
    (ws / "env_probe_worker.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "    'drop_me': os.environ.get('DROP_ME'),\n"
        "    'custom_flag': os.environ.get('CUSTOM_FLAG'),\n"
        "}))\n",
        encoding="utf-8",
    )
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "zygote_env",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(
                base_modules=("json",),
                excluded_prefixes=("env_probe_worker",),
                enable_forksafe_npu=False,
            ),
            env={**os.environ, "DROP_ME": "from_zygote_parent"},
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=lambda devs: {str(d): 4750.0 for d in devs},
    )
    camp.start()
    try:
        ok, overrides, unsets = box_search._adapt_launch_prefix(
            ["env", "-u", "DROP_ME", "CUSTOM_FLAG=42", "--"]
        )
        assert ok is True
        extra_env: dict[str, str | None] = {**overrides}
        for key in unsets:
            extra_env[key] = None

        @contextmanager
        def _forbid_cold(*_a, **_k):
            raise AssertionError("should not fall back to cold launch")
            yield  # pragma: no cover

        launcher = camp.launcher(
            cold_launch=_forbid_cold,
            changed_files=(),
            candidate_root=ws,
            candidate_pythonpath=(ws,),
            cwd=ws,
            base_env={**os.environ, "DROP_ME": "stale_base"},
            extra_env=extra_env,
            log_dir=tmp_path / "logs",
        )
        with launcher([sys.executable, "-m", "env_probe_worker", str(out_file)], 1) as (proc, _):
            assert proc.wait(timeout=15.0) == 0
        observed = json.loads(out_file.read_text(encoding="utf-8"))
        assert observed["drop_me"] is None
        assert observed["custom_flag"] == "42"
    finally:
        assert camp.close().cleanup_complete is True
