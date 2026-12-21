"""Contract and integration tests for session-scoped Harness Ascend Zygote wiring (#1347)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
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
    discover_ascend_container_devices,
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

_NPU_SMI_950DT_SAMPLE = "\n".join([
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
])

_NPU_SMI_910B_SAMPLE = "\n".join([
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
])


def _hbm_const(val: float = 4750.0):
    return lambda devs: {str(d): val for d in devs}


def _ws_pp(ws: Path) -> str:
    return f"{ws}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC_DIR}"


def _make_ascend_spec(
    *, device: str = "npu-0", backend: str = "vllm_ascend", tp: int = 1,
    executable: str = "fake-vllm", workspace_on_pythonpath: bool = True,
    native_env: dict[str, str] | None = None,
) -> LocalBoxSearchSpec:
    ns: dict[str, object] = {
        "backend": backend, "model": "fake-model", "executable": executable,
        "drain": "quiesce", "control_plane": "native_http",
        "engine_args": {
            "tensor_parallel_size": tp,
            "worker_extension_cls": "native_fixture.AscendExtension",
            "enable_prefix_caching": False,
        },
        "serve_args": [], "env": dict(native_env or {}), "default_sampling_params": {},
    }
    if not workspace_on_pythonpath:
        ns["workspace_on_pythonpath"] = False
    return LocalBoxSearchSpec(
        device=device, conditions_digest="sha256:cond", protocol_digest="sha256:proto",
        module="native_fixture", module_path="native_fixture.py", targets=("render_token",),
        workload="generate", workload_input={"prompt": "hello", "stream": False},
        reset_items=("kv_cache",), warmup_requests=1, participant="worker-0",
        adapter="native_vllm_serve", native_serve=ns,
    )


def _standin_spec(
    ws: Path, state_dir: Path, *, device: str = "npu-0", tp: int = 1, executable: str = "fake-vllm",
) -> LocalBoxSearchSpec:
    state_dir.mkdir(parents=True, exist_ok=True)
    return _make_ascend_spec(
        device=device, tp=tp, executable=executable,
        native_env={
            "PYTHONPATH": _ws_pp(ws),
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(state_dir)}),
        },
    )


def _zygote_settings(**overrides) -> dict:
    cfg = {
        "base_modules": ["json"], "excluded_prefixes": ["native_fixture"],
        "enable_forksafe_npu": False,
        "executable_module_map": {"fake-vllm": "zygote_http_standin"},
        "hbm_tolerance_mb": 64.0, "hbm_timeout_seconds": 0.3,
        "startup_timeout_seconds": 30.0, "idle_timeout_seconds": 120.0,
    }
    cfg.update(overrides)
    return {"sampling": {"stage_timeout_seconds": 30.0}, "box_zygote": cfg}


def _write_standin_ws(workspace: Path, *, token_offset: int = 1) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    src = (VLLM_COMMON_TESTS / "native_fixture.py").read_text(encoding="utf-8")
    if token_offset != 1:
        src = src.replace("return value + 1", f"return value + {token_offset}", 1)
    (workspace / "native_fixture.py").write_text(src, encoding="utf-8")
    shutil.copyfile(VLLM_COMMON_TESTS / "fake_jit.py", workspace / "fake_jit.py")
    standin = workspace / "zygote_http_standin.py"
    standin.write_text(
        f"import sys\nsys.path.append({str(VLLM_COMMON_TESTS)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    return standin


def _write_cold_cli(path: Path, workspace: Path) -> Path:
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(workspace)!r})\n"
        f"sys.path.append({str(VLLM_COMMON_TESTS)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    path.chmod(0o700)
    return path


def _boot_search(
    run_dir: Path, ws: Path, *, spec: LocalBoxSearchSpec, settings: dict, hbm_probe,
    session_root: Path | None = None, lease: DeviceLease | None = None, formal: bool = False,
    env_extra: dict[str, str] | None = None,
    expected: dict | None = None, launch: dict | None = None,
) -> tuple[NativeVllmBoxSearch, object]:
    run_dir.mkdir(parents=True, exist_ok=True)
    search = NativeVllmBoxSearch(
        run_dir, spec, settings, None, session_root=session_root,
        lease_dir=lease.directory if lease is not None else None,
    )
    search.formal = formal
    if formal:
        search._close_external = lambda: True
    search._zygote_hbm_probe = hbm_probe
    env = {**os.environ, "PYTHONPATH": _ws_pp(ws), **(env_extra or {})}
    lab = search._build_lab(ws, env, expected or {"revision": "r1"}, lambda: None, launch=launch)
    search._lab, search.box = lab, Box(lab, timeout=30.0)
    search.process, search.owner = lab._process, lab._owner
    return search, lab


def _cleanup_zygote(session_root: Path, hbm_probe, *, reap_hook=None) -> None:
    if (session_root / "zygote/campaign-owner.json").is_file():
        reconcile_campaign(session_root / "zygote", hbm_probe=hbm_probe, reap_hook=reap_hook)


def test_parse_npu_smi_hbm_mb_and_resolve_physical_devices(monkeypatch: pytest.MonkeyPatch):
    assert parse_npu_smi_hbm_mb(_NPU_SMI_950DT_SAMPLE) == {0: 4757.0, 2: 59266.0}
    assert parse_npu_smi_hbm_mb(_NPU_SMI_910B_SAMPLE) == {0: 3372.0, 1: 3410.0}
    assert parse_npu_smi_hbm_mb("dcmi module initialize failed. ret is -8005\n") == {}
    assert parse_npu_smi_hbm_mb("") == {}

    monkeypatch.setattr(
        subprocess, "run", lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("npu-smi"))
    )
    assert probe_ascend_hbm_mb((0,)) is None

    ok_out = SimpleNamespace(returncode=0, stdout=_NPU_SMI_950DT_SAMPLE)
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: ok_out)
    assert probe_ascend_hbm_mb((0, 2)) == {"0": 4757.0, "2": 59266.0}
    assert probe_ascend_hbm_mb((0, 7)) is None

    assert resolve_ascend_physical_devices("npu:2", {}, explicit_devices=[5]) == (5,)
    assert resolve_ascend_physical_devices("npu:0", {"ASCEND_RT_VISIBLE_DEVICES": "2"}) == (2,)
    assert resolve_ascend_physical_devices("npu-3", {}) == (3,)
    assert resolve_ascend_physical_devices("ascend-device", {}) == (0,)
    assert resolve_ascend_physical_devices("npu:2", {}, observed_devices={0: 4757.0}) == (0,)
    obs2 = {0: 4757.0, 1: 4758.0}
    assert resolve_ascend_physical_devices("npu:5", {}, observed_devices=obs2) == (5,)
    assert resolve_ascend_physical_devices(
        "npu-0", {"ASCEND_RT_VISIBLE_DEVICES": "2,3"}, tensor_parallel_size=2
    ) == (2, 3)
    obs8 = {i: 4750.0 for i in range(8)}
    assert resolve_ascend_physical_devices(
        "npu-0", {}, observed_devices=obs8, tensor_parallel_size=8
    ) == (0, 1, 2, 3, 4, 5, 6, 7)
    assert resolve_ascend_physical_devices(
        "npu-0", {}, observed_devices=obs8, tensor_parallel_size=2, required_devices=4
    ) == (0, 1, 2, 3)
    # Short observed snapshot returns short tuple so callers fail closed on count check.
    assert resolve_ascend_physical_devices(
        "npu-0", {}, observed_devices={0: 4750.0, 1: 4750.0}, tensor_parallel_size=4
    ) == (0, 1)
    # Explicit devices vs visible-device env conflicts (even equal length) must raise.
    with pytest.raises(ValueError, match="conflicts with visible-device"):
        resolve_ascend_physical_devices(
            "npu-tp4", {"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"},
            explicit_devices=[0, 1, 2, 3], tensor_parallel_size=4,
        )
    with pytest.raises(ValueError, match="conflicting_visible_device_env"):
        resolve_ascend_physical_devices(
            "npu-tp2", {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "NPU_VISIBLE_DEVICES": "2,3"},
            tensor_parallel_size=2,
        )
    with pytest.raises(ValueError, match="malformed_visible_device_env"):
        resolve_ascend_physical_devices("npu-0", {"ASCEND_RT_VISIBLE_DEVICES": "bad"})
    with pytest.raises(ValueError, match="duplicate_visible_device_env"):
        resolve_ascend_physical_devices("npu-tp2", {"ASCEND_RT_VISIBLE_DEVICES": "0,0"})


def test_parse_box_zygote_settings_defaults_and_validation(tmp_path: Path):
    default_cfg = parse_box_zygote_settings({})
    assert default_cfg["enabled"] is True and default_cfg["explicit"] is False
    assert default_cfg["hbm_tolerance_mb"] == 2048.0
    assert default_cfg["idle_timeout_seconds"] == DEFAULT_ZYGOTE_IDLE_TIMEOUT_SECONDS
    assert default_cfg["enable_forksafe_npu"] is True
    assert parse_box_zygote_settings(None) == default_cfg
    enabled_only = parse_box_zygote_settings({"box_zygote": {"enabled": True}})
    assert enabled_only["hbm_tolerance_mb"] == 2048.0

    disabled = parse_box_zygote_settings({"box_zygote": {"enabled": False}})
    assert disabled["enabled"] is False and disabled["explicit"] is True

    explicit_on = parse_box_zygote_settings({
        "box_zygote": {
            "enabled": True, "physical_devices": [2, 2], "hbm_tolerance_mb": 0,
            "idle_timeout_seconds": 120, "base_modules": ["json", "http.server"],
            "excluded_prefixes": ["vllm_ascend.models"],
            "executable_module_map": {"fake-vllm": "zygote_http_standin"},
        }
    })
    assert explicit_on["explicit"] is True and explicit_on["physical_devices"] == (2,)
    assert explicit_on["hbm_tolerance_mb"] == 0.0 and explicit_on["idle_timeout_seconds"] == 120.0

    for bad in (
        None, True, "on", {"unknown_key": 1}, {"enabled": "true"}, {"enabled": 1},
        {"enable_forksafe_npu": 0}, {"physical_devices": []}, {"physical_devices": [-1]},
        {"physical_devices": [True]}, {"hbm_tolerance_mb": -1.0}, {"hbm_tolerance_mb": True},
        {"hbm_tolerance_mb": float("nan")}, {"hbm_timeout_seconds": 0},
        {"hbm_timeout_seconds": float("inf")}, {"startup_timeout_seconds": -5},
        {"spawn_timeout_seconds": 0}, {"idle_timeout_seconds": 0}, {"idle_timeout_seconds": False},
        {"drain_seconds": -1}, {"base_modules": ["not-valid-ident"]}, {"excluded_prefixes": [""]},
        {"executable_module_map": {"": "mod"}}, {"python_executable": ""},
    ):
        with pytest.raises(ValueError):
            parse_box_zygote_settings({"box_zygote": bad})

    cfg = base_service_settings()
    cfg["box_zygote"] = {"enabled": "invalid"}
    with pytest.raises(ValueError, match="box_zygote"):
        validate_service_settings(cfg)

    proto = tmp_path / "proto"
    proto.mkdir()
    (proto / "run.py").write_text("print('ok')\n", encoding="utf-8")
    parent = {"conditions": {"device": "ascend"}, "protocol_path": "proto"}
    plan = {
        "evaluation_settings": {
            "box_enrollment_mode": ENROLLMENT_AD_HOC_LOCAL,
            "box_local_spec": {
                "device": "npu-0", "module": "native_fixture", "module_path": "native_fixture.py",
                "targets": ["render_token"], "workload": "generate",
                "workload_input": {"prompt": "hi"}, "reset_items": ["kv_cache"],
                "warmup_requests": 1, "participant": "worker-0", "adapter": "native_vllm_serve",
                "native_serve": {"backend": "vllm_ascend", "model": "fixture"},
            },
            "quality": {},
        },
        "service_lifetime": {"scope": "attempt"}, "python": sys.executable,
        "comparison": {"protocol": "reference_then_candidate"}, "evaluation_prefix": [],
    }
    spec = local_box_search_spec(tmp_path, plan, parent, (parent,))
    assert spec is not None and "box_zygote" not in asdict(spec)


@POSIX_ONLY
def test_native_vllm_box_search_gates_and_fallback_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import inferrsi.box.repos.vllm_ascend as ascend_pkg

    ws = tmp_path / "ws"
    ws.mkdir()
    base = {"sampling": {"stage_timeout_seconds": 10.0}}
    cold_calls: list[list[str]] = []

    @contextmanager
    def fake_supervised(argv, cwd, env, service_dir, expected, **kwargs):
        cold_calls.append(list(argv))
        yield SimpleNamespace(poll=lambda: 0, pid=99999), {"pid": 99999, "process_group_id": 99999}

    monkeypatch.setattr(box_search, "supervised_service", fake_supervised)

    s_cuda = NativeVllmBoxSearch(
        tmp_path / "r_cuda", _make_ascend_spec(backend="vllm", executable="vllm"), base, None
    )
    lab = s_cuda._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_cuda._zygote_state["reason"] == "non_ascend_backend"
    assert s_cuda._zygote_campaign is None
    with lab.launch(["vllm", "serve"], 1):
        pass
    assert len(cold_calls) == 1

    # Insufficient physical devices for multi-rank TP falls back (default) or raises (explicit).
    for name, settings, raises in (
        ("tp4_def", base, False), ("tp4_exp", {**base, "box_zygote": {"enabled": True}}, True),
    ):
        s = NativeVllmBoxSearch(
            tmp_path / name, _make_ascend_spec(tp=4, executable="vllm"), settings, None
        )
        s._zygote_hbm_probe = _hbm_const()
        vis = {"ASCEND_RT_VISIBLE_DEVICES": "0,1"}
        if raises:
            with pytest.raises(BoxSearchError, match="world_size"):
                s._build_lab(ws, vis, {"revision": "r1"}, lambda: None)
        else:
            s._build_lab(ws, vis, {"revision": "r1"}, lambda: None)
            assert s._zygote_state["reason"] == "insufficient_physical_devices_for_topology"

    # External binary launch prefix falls back; env-only prefix is adopted natively.
    s_pref = NativeVllmBoxSearch(
        tmp_path / "r_pref", _make_ascend_spec(executable="vllm"), base, None
    )
    s_pref._build_lab(
        ws, {}, {"revision": "r1"}, lambda: None,
        launch={"prefix": ["numactl", "--cpunodebind=0"], "paths": {}},
    )
    assert s_pref._zygote_state["reason"] == "launch_prefix_requires_cold_exec"

    env_cfg = {
        **base,
        "box_zygote": {
            "base_modules": ["json"], "enable_forksafe_npu": False, "startup_timeout_seconds": 30.0
        },
    }
    s_env = NativeVllmBoxSearch(
        tmp_path / "r_env", _make_ascend_spec(executable="vllm"), env_cfg, None
    )
    s_env._zygote_hbm_probe = _hbm_const()
    try:
        s_env._build_lab(
            ws, {"DROP_ME": "stale"}, {"revision": "r1"}, lambda: None,
            launch={"prefix": ["env", "-u", "DROP_ME", "CUSTOM_FLAG=42"], "paths": {}},
        )
        assert s_env._zygote_state["active"] is True and s_env._zygote_campaign is not None
    finally:
        assert s_env.close() is True

    # Capability detection (not hardcoded OS) drives fallback vs explicit fail-closed.
    monkeypatch.setattr(
        ascend_pkg, "zygote_platform_capabilities",
        lambda: {"fork": False, "setsid": True, "af_unix": True, "flock": True},
    )
    s_nc = NativeVllmBoxSearch(tmp_path / "r_nc", _make_ascend_spec(executable="vllm"), base, None)
    s_nc._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_nc._zygote_state["reason"] == "platform_fork_capability_unavailable"
    assert s_nc._zygote_state["missing_capabilities"] == ["fork"]

    s_nce = NativeVllmBoxSearch(
        tmp_path / "r_nce", _make_ascend_spec(executable="vllm"),
        {**base, "box_zygote": {"enabled": True}}, None,
    )
    with pytest.raises(BoxSearchError, match="host capabilities"):
        s_nce._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    monkeypatch.undo()
    monkeypatch.setattr(box_search, "supervised_service", fake_supervised)

    s_off = NativeVllmBoxSearch(
        tmp_path / "r_off", _make_ascend_spec(executable="vllm"),
        {**base, "box_zygote": {"enabled": False}}, None,
    )
    s_off._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_off._zygote_state["reason"] == "disabled_by_config"

    s_cold = NativeVllmBoxSearch(
        tmp_path / "r_cold", _make_ascend_spec(executable="vllm"), base, None
    )
    s_cold._build_lab(ws, {}, {"revision": "r1"}, lambda: None, launch={"cold": True, "paths": {}})
    assert s_cold._zygote_state["reason"] == "cold_launch_changed_files_unspecified"

    monkeypatch.setattr(ascend_pkg, "query_ascend_hbm_snapshot", lambda **_k: None)
    s_cpu = NativeVllmBoxSearch(
        tmp_path / "r_cpu", _make_ascend_spec(executable="vllm"), base, None
    )
    s_cpu._build_lab(ws, {}, {"revision": "r1"}, lambda: None)
    assert s_cpu._zygote_state["enabled"] is True and s_cpu._zygote_state["active"] is False
    assert s_cpu._zygote_state["reason"] == "ascend_hbm_probe_unavailable"

    s_exp = NativeVllmBoxSearch(
        tmp_path / "r_exp", _make_ascend_spec(executable="vllm"),
        {**base, "box_zygote": {"enabled": True}}, None,
    )
    with pytest.raises(BoxSearchError, match="Ascend HBM probe"):
        s_exp._build_lab(ws, {}, {"revision": "r1"}, lambda: None)


@POSIX_ONLY
def test_standalone_native_vllm_box_search_real_fork_and_2pc_default_on(tmp_path: Path):
    ws = tmp_path / "workspace"
    _write_standin_ws(ws, token_offset=1)
    spec = _standin_spec(ws, tmp_path / "s_standalone")
    settings = _zygote_settings(base_modules=["json", "http.server"])
    lease, run_dir = DeviceLease(tmp_path / "leases"), tmp_path / "run_standalone"

    with lease.guard("npu-0") as reservation:
        search, lab = _boot_search(
            run_dir, ws, spec=spec, settings=settings, hbm_probe=_hbm_const(),
            expected={"revision": "rev-parent", "service_id": "svc-standalone", "conditions": {}},
        )
        try:
            assert search._zygote_state["active"] is True
            assert search._zygote_state["session_scoped"] is False
            assert lab._owner["zygote_route"]["mode"] == "zygote"
            assert lab._owner["process_group_id"] == lab._process.pid

            owner_doc = json.loads((run_dir / "service/owner.json").read_text(encoding="utf-8"))
            assert owner_doc["pid"] == lab._process.pid and owner_doc["revision"] == "rev-parent"
            assert owner_doc["cwd"] == str(ws.resolve())

            base_tok = search.box.check("generate", {"prompt": "hello", "stream": False})[
                "details"
            ]["output"]["token_ids"]
            src_res = search.box.source("native_fixture")
            patched = src_res["details"]["source"].replace(
                "return value + 1", "return value + 9", 1
            )
            inst = search.box.install(PatchSpec(
                patch_id="p-harness-1", module="native_fixture", targets=("render_token",),
                source=patched, base_hash=src_res["details"]["source_hash"],
                instance_id=search.box.identity.instance_id,
                generation=search.box.identity.generation, role="worker",
            ))
            assert inst["code"] == "ok"
            chk = search.box.check("generate", {"prompt": "hello", "stream": False})
            assert chk["code"] == "ok" and chk["details"]["output"]["token_ids"] != base_tok
            assert chk["details"]["witnesses"]["native_fixture:render_token"]["hit"] is True
            assert search.box.uninstall("p-harness-1")["code"] == "ok"
        finally:
            assert search.close() is True and search.cleanup_verified is True
            assert search.zygote_cleanup_receipt is not None
            assert search.zygote_cleanup_receipt["cleanup_complete"] is True
            assert search.zygote_cleanup_receipt["hbm_verified"] is True
            reservation.confirm_cleanup()
    with lease.acquire("npu-0"):
        pass


@POSIX_ONLY
def test_session_scoped_zygote_reused_across_round_and_resident_cold_scenarios(tmp_path: Path):
    session_root, lease = tmp_path / "session", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    ws_p, ws_h, ws_b = tmp_path / "ws_parent", tmp_path / "ws_hot", tmp_path / "ws_base"
    for ws, off, tag in ((ws_p, 1, "base-v1"), (ws_h, 7, "base-v1"), (ws_b, 11, "base-v2")):
        _write_standin_ws(ws, token_offset=off)
        (ws / "base_preloaded.py").write_text(f"TAG = '{tag}'\n", encoding="utf-8")
    cold_cli, hbm = str(_write_cold_cli(tmp_path / "fake-vllm", ws_b)), _hbm_const()
    settings = _zygote_settings(base_modules=["json", "base_preloaded"])
    owner_file = session_root / "zygote/campaign-owner.json"

    try:
        # Round 1 starts <session>/zygote/ and keeps it warm after resident close.
        with lease.guard("npu-0") as res1:
            s1, lab1 = _boot_search(
                session_root / "search/r1", ws_p,
                spec=_standin_spec(ws_p, tmp_path / "s1", executable=cold_cli),
                settings=settings, hbm_probe=hbm, session_root=session_root, lease=lease,
                formal=True, expected={"revision": "rev-parent", "service_id": "svc-1"},
                launch={"cold": False, "paths": {}, "prefix": []},
            )
            assert s1._zygote_state["purpose"] == "round" and s1._zygote_state["reused"] is False
            assert lab1._owner["zygote_route"]["mode"] == "zygote"
            r1_tok = s1.box.check("generate", {"prompt": "hi", "stream": False})[
                "details"
            ]["output"]["token_ids"]
            assert s1.close() is True and s1._zygote_state["session_kept_warm"] is True
            res1.confirm_cleanup()

        owner_1 = json.loads(owner_file.read_text())
        zpid1, zgen1 = owner_1["zygote_pid"], owner_1["generation"]
        assert session_zygote_cleanup_pending(session_root, allow_active=True) is False
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True

        # Round 2 resident_cold (hot-zone edit) reuses exact same Zygote generation & PID.
        with lease.guard("npu-0") as res2:
            s2, lab2 = _boot_search(
                session_root / "search/r2", ws_h,
                spec=_standin_spec(ws_h, tmp_path / "s2", executable=cold_cli),
                settings=settings, hbm_probe=hbm, session_root=session_root, lease=lease,
                formal=True, expected={"revision": "rev-hot", "service_id": "svc-2"},
                launch={
                    "cold": True, "changed_files": ["native_fixture.py"], "paths": {}, "prefix": []
                },
            )
            assert s2._zygote_state["reused"] is True and s2._zygote_state["generation"] == zgen1
            assert json.loads(owner_file.read_text())["zygote_pid"] == zpid1
            assert lab2._owner["zygote_route"]["mode"] == "zygote"
            assert lab2._owner["zygote_route"]["reason"] == "disjoint_from_preloaded"
            r2_tok = s2.box.check("generate", {"prompt": "hi", "stream": False})[
                "details"
            ]["output"]["token_ids"]
            assert r2_tok != r1_tok and s2.close() is True
            res2.confirm_cleanup()

        # Round 3 resident_cold touching preloaded base fails closed to cold spawn.
        with lease.guard("npu-0") as res3:
            s3, lab3 = _boot_search(
                session_root / "search/r3", ws_b,
                spec=_standin_spec(ws_b, tmp_path / "s3", executable=cold_cli),
                settings=settings, hbm_probe=hbm, session_root=session_root, lease=lease,
                formal=True, expected={"revision": "rev-base", "service_id": "svc-3"},
                launch={
                    "cold": True, "changed_files": ["base_preloaded.py"], "paths": {}, "prefix": []
                },
            )
            assert lab3._owner["zygote_route"]["mode"] == "cold"
            assert "preloaded" in lab3._owner["zygote_route"]["reason"]
            assert s3.close() is True
            res3.confirm_cleanup()

        # Pre-final retire_session_zygote drains Zygote and verifies pre-campaign HBM.
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=hbm) is True
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is False
        receipt = json.loads((session_root / "zygote/cleanup-receipt.json").read_text())
        assert receipt["cleanup_complete"] is True and receipt["hbm_verified"] is True
        s1._zygote_campaign._reap_owned_procs()
        with pytest.raises(ProcessLookupError):
            os.kill(zpid1, 0)
        with lease.acquire("npu-0"):
            pass
    finally:
        _cleanup_zygote(session_root, hbm)


@POSIX_ONLY
def test_session_zygote_post_consumer_hbm_leak_quarantines_device_lease(tmp_path: Path):
    session_root, lease = tmp_path / "session_leak", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    ws = tmp_path / "ws"
    _write_standin_ws(ws)
    hbm_state = {"mb": 4750.0}
    probe = lambda devs: {str(d): hbm_state["mb"] for d in devs}  # noqa: E731

    try:
        with lease.guard("npu-0"):
            search, _ = _boot_search(
                session_root / "search/r1", ws, spec=_standin_spec(ws, tmp_path / "s_leak"),
                settings=_zygote_settings(), hbm_probe=probe,
                session_root=session_root, lease=lease,
            )
            hbm_state["mb"] = 9999.0
            assert search.close() is False and search.cleanup_verified is False
            assert search.cleanup_error is not None and "HBM" in search.cleanup_error

        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")
        assert session_zygote_cleanup_pending(session_root, allow_active=True) is True
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=probe) is False
    finally:
        hbm_state["mb"] = 4750.0
        _cleanup_zygote(session_root, probe)


@POSIX_ONLY
def test_box_resident_reconcile_cleanup_enforces_zygote_receipt(tmp_path: Path):
    root, resident_rel = tmp_path / "session_recover", "search/resident-crash"
    (root / resident_rel).mkdir(parents=True)
    lease, hbm = DeviceLease(tmp_path / "leases"), _hbm_const()
    lease.quarantine("npu-0", "simulated crash")

    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=root / "zygote", device_id="npu-0", purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            use_watchdog_pipe=False, lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=hbm,
    )
    camp.start()

    common = {
        "service_id": "svc-crash", "instance_id": "inst-crash", "lease_id": "lease-crash",
        "device": "npu-0", "lease_dir": str(lease.directory.resolve()),
    }
    atomic_write_json(root / OWNER_RECORD_NAME, {
        "schema_version": RESIDENT_SCHEMA_VERSION, "mode": RESIDENT_MODE,
        "state": "unverified_terminal", "path": resident_rel, **common,
    })
    proof_path = tmp_path / "cleanup-proof.json"
    atomic_write_json(
        proof_path, {"schema_version": 1, "status": "completed", "domain_empty": True, **common}
    )

    try:
        with pytest.raises(ValueError, match="Zygote"):
            reconcile_resident_cleanup(root, proof_path)
        assert lease._marker("npu-0").exists()

        assert reconcile_campaign(
            root / "zygote", hbm_probe=None, reap_hook=camp._reap_owned_procs
        ).cleanup_complete is False
        with pytest.raises(ValueError, match="Zygote"):
            reconcile_resident_cleanup(root, proof_path)
        assert lease._marker("npu-0").exists()

        good = reconcile_campaign(root / "zygote", hbm_probe=hbm, reap_hook=camp._reap_owned_procs)
        assert good.cleanup_complete is True and good.hbm_verified is True
        summary = reconcile_resident_cleanup(root, proof_path)
        assert summary is not None and summary["quarantine_cleared"] is True
        assert summary["zygote_cleanup_verified"] is True
        assert summary["zygote_campaign_id"] == camp.campaign_id
        assert not (root / OWNER_RECORD_NAME).exists()
        with lease.acquire("npu-0"):
            pass
    finally:
        _cleanup_zygote(root, hbm, reap_hook=camp._reap_owned_procs)


@POSIX_ONLY
def test_workspace_on_pythonpath_false_keeps_workspace_stripped_with_zygote(tmp_path: Path):
    ws, overlay = tmp_path / "ws_no_pp", tmp_path / "overlay"
    ws.mkdir()
    overlay.mkdir()
    spec = _make_ascend_spec(
        executable="vllm", workspace_on_pythonpath=False, native_env={"PYTHONPATH": str(overlay)}
    )
    cfg = {
        "sampling": {"stage_timeout_seconds": 30.0},
        "box_zygote": {
            "base_modules": ["json"], "enable_forksafe_npu": False, "startup_timeout_seconds": 30.0
        },
    }
    search = NativeVllmBoxSearch(tmp_path / "run_nopp", spec, cfg, None)
    search._zygote_hbm_probe = _hbm_const()
    try:
        env = {**os.environ, "PYTHONPATH": f"{ws}{os.pathsep}{SRC_DIR}"}
        search._build_lab(ws, env, {"revision": "r1"}, lambda: None)
        assert search._zygote_campaign is not None and search._zygote_campaign.parent_root is None
        owner_doc = json.loads(search._zygote_campaign.owner_path.read_text(encoding="utf-8"))
        assert owner_doc["parent_root"] is None
    finally:
        assert search.close() is True


@POSIX_ONLY
def test_session_zygote_status_retirement_and_promote_on_preloaded_root_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import inferrsi.box.repos.vllm_ascend as ascend_pkg
    from inferrsi.harness.manager import _service_search as svc_search

    session_root, lease = tmp_path / "session_mgr", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    p1, p2 = tmp_path / "parent_v1", tmp_path / "parent_v2"
    p1.mkdir()
    p2.mkdir()
    (p1 / "promo_base.py").write_text("VER = 1\n", encoding="utf-8")
    (p2 / "promo_base.py").write_text("VER = 2\n", encoding="utf-8")
    hbm = _hbm_const()

    def _cfg(parent_root: Path) -> ZygoteCampaignConfig:
        return ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote", device_id="npu-0", purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("promo_base",), enable_forksafe_npu=False),
            parent_root=parent_root, use_watchdog_pipe=False, idle_timeout_seconds=120.0,
            lease_dir=str(lease.directory.resolve()), startup_timeout_seconds=30.0,
        )

    camp1, reused1 = ZygoteCampaign.attach_or_start(_cfg(p1), hbm_probe=hbm)
    try:
        assert reused1 is False and camp1.has_preloaded_under(p1) is True
        st = svc_search.cleanup_status(session_root, {"state": "active"})
        assert st is not None and st["box_zygote_state"] == "active"
        assert st["box_search_cleanup_pending"] is False

        camp2, reused2 = ZygoteCampaign.attach_or_start(_cfg(p2), hbm_probe=hbm)
        assert reused2 is True and camp2.generation != camp1.generation
        assert camp2.has_preloaded_under(p2) is True and camp2.has_preloaded_under(p1) is False

        monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", hbm)
        assert svc_search.retire_idle_resident(session_root) is True
        assert svc_search.cleanup_pending(session_root, allow_idle=False) is False
        assert svc_search.cleanup_status(session_root, {"state": "active"}) is None
        with lease.acquire("npu-0"):
            pass
    finally:
        _cleanup_zygote(session_root, hbm)


@POSIX_ONLY
def test_multi_rank_tp2_native_vllm_box_search_and_all_ranks_hbm_monitoring(tmp_path: Path):
    session_root, lease = tmp_path / "session_tp2", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    ws = tmp_path / "ws_tp2"
    _write_standin_ws(ws)
    hbm_per_card = {"2": 4750.0, "3": 4760.0}
    probe = lambda devs: {str(d): hbm_per_card[str(d)] for d in devs}  # noqa: E731

    try:
        with lease.guard("npu-tp2"):
            s1, lab1 = _boot_search(
                session_root / "search/r1", ws,
                spec=_standin_spec(ws, tmp_path / "tp2_state", device="npu-tp2", tp=2),
                settings=_zygote_settings(), hbm_probe=probe, session_root=session_root,
                lease=lease, formal=True, env_extra={"ASCEND_RT_VISIBLE_DEVICES": "2,3"},
            )
            assert s1._zygote_state["tensor_parallel_size"] == 2
            assert s1._zygote_state["world_size"] == 2
            assert s1._zygote_state["physical_devices"] == [2, 3]
            assert len({w["pid"] for w in lab1.startup["workers"]}) == 2

            chk = s1.box.check(
                "generate", {"prompt": "hi", "stream": False, "witness_policy": "all_ranks"}
            )
            assert chk["code"] == "ok"
            assert chk["details"]["witnesses"]["native_fixture:render_token"]["policy_satisfied"]

            # Leak on rank 1 ONLY (card 3) must fail close and keep DeviceLease quarantined.
            hbm_per_card["3"] = 9999.0
            assert s1.close() is False
            assert s1.cleanup_error is not None and "device 3" in s1.cleanup_error

        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-tp2")
    finally:
        hbm_per_card["3"] = 4760.0
        _cleanup_zygote(session_root, probe)


@POSIX_ONLY
def test_dual_hbm_baselines_resident_ready_vs_pre_campaign_teardown(tmp_path: Path):
    session_root, lease = tmp_path / "session_dual_hbm", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    ws = tmp_path / "ws"
    _write_standin_ws(ws)

    # Pre-campaign = 4700 MB; post-ready steady-state resident = 5200 MB (+500 MB > 64 MB tol).
    hbm_state = {"calls": 0, "override": None}

    def _dual_hbm(devs: tuple[int, ...]) -> dict[str, float]:
        if hbm_state["override"] is not None:
            return {str(d): hbm_state["override"] for d in devs}
        hbm_state["calls"] += 1
        return {str(d): (4700.0 if hbm_state["calls"] <= 2 else 5200.0) for d in devs}

    try:
        with lease.guard("npu-0") as res1:
            s1, _ = _boot_search(
                session_root / "search/r1", ws, spec=_standin_spec(ws, tmp_path / "s_dual"),
                settings=_zygote_settings(), hbm_probe=_dual_hbm,
                session_root=session_root, lease=lease,
            )
            owner_doc = json.loads((session_root / "zygote/campaign-owner.json").read_text())
            assert owner_doc["baseline_hbm_mb"] == {"0": 4700.0}
            assert owner_doc["resident_baseline_hbm_mb"] == {"0": 5200.0}

            # Post-consumer 5210 MB fits resident_ready (5200+64) though > pre_campaign (4700+64).
            hbm_state["override"] = 5210.0
            assert s1.close() is True and s1._zygote_state["session_kept_warm"] is True
            assert s1._zygote_state["post_consumer_hbm_baseline_kind"] == "resident_ready"
            res1.confirm_cleanup()

        assert retire_session_zygote(session_root, lease=lease, hbm_probe=_dual_hbm) is False
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")

        hbm_state["override"] = 4710.0
        rec = reconcile_campaign(session_root / "zygote", hbm_probe=_dual_hbm)
        assert rec.cleanup_complete is True and rec.hbm_verified is True
        assert rec.hbm_baseline_kind == "pre_campaign"
        assert rec.baseline_hbm_mb == {"0": 4700.0}
        assert rec.resident_baseline_hbm_mb == {"0": 5200.0}

        # Tampering receipt hbm_baseline_kind -> 'resident_ready' MUST be rejected.
        receipt_path = session_root / "zygote/cleanup-receipt.json"
        tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
        tampered["hbm_baseline_kind"] = "resident_ready"
        receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True

        proof_path = tmp_path / "proof.json"
        atomic_write_json(proof_path, {
            "schema_version": 1, "status": "completed", "domain_empty": True,
            "device": "npu-0", "lease_dir": str(lease.directory.resolve()),
        })
        with pytest.raises(ValueError, match="Zygote cleanup receipt"):
            reconcile_resident_cleanup(session_root, proof_path)

        tampered["hbm_baseline_kind"] = "pre_campaign"
        receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is False
        cleared = reconcile_resident_cleanup(session_root, proof_path)
        assert cleared is not None and cleared["quarantine_cleared"] is True
        with lease.acquire("npu-0"):
            pass
    finally:
        hbm_state["override"] = 4700.0
        _cleanup_zygote(session_root, _dual_hbm)


@POSIX_ONLY
def test_idle_timeout_refuses_exit_with_live_child_and_rebuilds_without_promote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    camp_dir, sleeper_dir = tmp_path / "idle_live_child", tmp_path / "sleeper_mod"
    sleeper_dir.mkdir()
    (sleeper_dir / "sleep_worker.py").write_text(
        "import sys, time\ntime.sleep(float(sys.argv[1]))\n", encoding="utf-8"
    )
    hbm, env = _hbm_const(), {**os.environ, "PYTHONPATH": f"{sleeper_dir}{os.pathsep}{SRC_DIR}"}

    def _cfg(idle_s: float) -> ZygoteCampaignConfig:
        return ZygoteCampaignConfig(
            campaign_dir=camp_dir, device_id="npu-0", purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            env=env, use_watchdog_pipe=False, idle_timeout_seconds=idle_s,
            startup_timeout_seconds=30.0,
        )

    camp1, reused1 = ZygoteCampaign.attach_or_start(_cfg(0.4), hbm_probe=hbm)
    assert reused1 is False and camp1.socket_path is not None
    gen1, sock1 = camp1.generation, camp1.socket_path

    # (a) Live child keeps server alive past 2x idle_timeout_seconds.
    launcher = camp1.launcher(cold_launch=lambda *_: None, changed_files=(), base_env=env)
    with launcher([sys.executable, "-m", "sleep_worker", "1.0"], 1) as (proc, owner):
        assert owner["zygote_route"]["mode"] == "zygote"
        time.sleep(0.75)
        assert camp1.is_healthy() is True and sock1.exists()
        assert proc.wait(timeout=5.0) == 0

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and sock1.exists():
        time.sleep(0.05)
    assert not sock1.exists()

    # (b) Subsequent attach_or_start reconciles and builds gen N+1 without calling promote().
    promote_called, orig_promote = False, ZygoteCampaign.promote

    def _spy_promote(self, *args, **kwargs):
        nonlocal promote_called
        promote_called = True
        return orig_promote(self, *args, **kwargs)

    monkeypatch.setattr(ZygoteCampaign, "promote", _spy_promote)
    camp2, reused2 = ZygoteCampaign.attach_or_start(_cfg(60.0), hbm_probe=hbm)
    try:
        assert promote_called is False and reused2 is False
        assert camp2.generation != gen1 and camp2.is_healthy() is True
    finally:
        assert camp2.close().cleanup_complete is True


@POSIX_ONLY
def test_continuous_session_round_to_screening_reuse_and_final_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import inferrsi.box.repos.vllm_ascend as ascend_pkg
    from inferrsi.harness.manager import _service_search as svc_search

    session_root, lease = tmp_path / "session_continuous", DeviceLease(tmp_path / "leases")
    session_root.mkdir()
    ws = tmp_path / "ws_cont"
    _write_standin_ws(ws)
    spec, settings = _standin_spec(ws, tmp_path / "s_cont"), _zygote_settings()
    hbm_val = {"mb": 4750.0}
    probe = lambda devs: {str(d): hbm_val["mb"] for d in devs}  # noqa: E731
    owner_file = session_root / "zygote/campaign-owner.json"

    try:
        # 1. Formal round creates session Zygote (gen1, pid1).
        with lease.guard("npu-0") as res1:
            s_r, _ = _boot_search(
                session_root / "search/round-1", ws, spec=spec, settings=settings,
                hbm_probe=probe, session_root=session_root, lease=lease, formal=True,
            )
            assert s_r._zygote_state["purpose"] == "round"
            assert s_r._zygote_state["reused"] is False and s_r.close() is True
            res1.confirm_cleanup()
        owner_1 = json.loads(owner_file.read_text())
        gen1, pid1 = owner_1["generation"], owner_1["zygote_pid"]

        # 2. Subsequent screen-candidates batch reuses exact same pid1 & gen1.
        with lease.guard("npu-0") as res2:
            s_s, _ = _boot_search(
                session_root / "search/screen-1", ws, spec=spec, settings=settings,
                hbm_probe=probe, session_root=session_root, lease=lease, formal=False,
            )
            assert s_s._zygote_state["purpose"] == "screening"
            assert s_s._zygote_state["reused"] is True and s_s._zygote_state["generation"] == gen1
            assert json.loads(owner_file.read_text())["zygote_pid"] == pid1
            assert s_s.close() is True
            res2.confirm_cleanup()

        # 3. Pre-final teardown clears Zygote domain and verifies pre_campaign HBM.
        monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", probe)
        assert svc_search.retire_idle_resident(session_root) is True
        assert svc_search.cleanup_pending(session_root, allow_idle=False) is False
        rec = json.loads((session_root / "zygote/cleanup-receipt.json").read_text())
        assert rec["cleanup_complete"] is True and rec["hbm_verified"] is True
        assert rec["hbm_baseline_kind"] == "pre_campaign" and rec["zygote_empty"] is True

        # 4. Independent cold final rejects purpose='final' and runs separate service PID.
        with lease.acquire("npu-0"):
            with pytest.raises(ValueError, match="purpose"):
                ZygoteCampaignConfig(
                    campaign_dir=session_root / "zygote", device_id="npu-0", purpose="final"
                ).validate()
            final_pid = int(subprocess.run(
                [sys.executable, "-c", "import os; print(os.getpid())"],
                capture_output=True, text=True, check=True,
            ).stdout.strip())
            assert final_pid != pid1
            assert svc_search.cleanup_pending(session_root, allow_idle=False) is False

        # 5. Same control flow with injected HBM cleanup failure blocks final start.
        blocked = tmp_path / "session_cont_blocked"
        blocked.mkdir()
        try:
            with lease.guard("npu-0") as res_b:
                s_b, _ = _boot_search(
                    blocked / "search/round-1", ws, spec=spec, settings=settings,
                    hbm_probe=probe, session_root=blocked, lease=lease, formal=True,
                )
                assert s_b.close() is True
                res_b.confirm_cleanup()
            hbm_val["mb"] = 9999.0
            assert svc_search.retire_idle_resident(blocked) is False
            assert svc_search.cleanup_pending(blocked, allow_idle=False) is True
            with pytest.raises(LeaseError, match="quarantined"):
                lease.acquire("npu-0")
        finally:
            hbm_val["mb"] = 4750.0
            _cleanup_zygote(blocked, probe)
    finally:
        hbm_val["mb"] = 4750.0
        _cleanup_zygote(session_root, probe)


@POSIX_ONLY
def test_env_launch_prefix_sets_and_unsets_inside_real_forked_child(tmp_path: Path):
    ws, out_file = tmp_path / "ws_env", tmp_path / "child_env.json"
    ws.mkdir()
    (ws / "env_probe_worker.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps("
        "{'drop_me': os.environ.get('DROP_ME'), 'custom_flag': os.environ.get('CUSTOM_FLAG')}))\n",
        encoding="utf-8",
    )
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "zygote_env", device_id="npu-0", purpose="round",
            policy=ZygotePreloadPolicy(
                base_modules=("json",), excluded_prefixes=("env_probe_worker",),
                enable_forksafe_npu=False,
            ),
            env={**os.environ, "DROP_ME": "from_zygote_parent"}, startup_timeout_seconds=30.0,
        ),
        hbm_probe=_hbm_const(),
    )
    camp.start()
    try:
        ok, overrides, unsets = box_search._adapt_launch_prefix(
            ["env", "-u", "DROP_ME", "CUSTOM_FLAG=42", "--"]
        )
        assert ok is True
        extra_env: dict[str, str | None] = {**overrides, **{k: None for k in unsets}}

        @contextmanager
        def _forbid_cold(*_a, **_k):
            raise AssertionError("should not fall back to cold launch")
            yield  # pragma: no cover

        launcher = camp.launcher(
            cold_launch=_forbid_cold, changed_files=(), candidate_root=ws,
            candidate_pythonpath=(ws,), cwd=ws, base_env={**os.environ, "DROP_ME": "stale_base"},
            extra_env=extra_env, log_dir=tmp_path / "logs",
        )
        with launcher([sys.executable, "-m", "env_probe_worker", str(out_file)], 1) as (proc, _):
            assert proc.wait(timeout=15.0) == 0
        # 15. Authoritative device mapping: conflicts fail closed & child receives synced env.
        assert json.loads(out_file.read_text(encoding="utf-8")) == {
            "drop_me": None, "custom_flag": "42"
        }
    finally:
        assert camp.close().cleanup_complete is True


@POSIX_ONLY
def test_authoritative_rank_device_mapping_rejects_conflicts_and_syncs_child_env(
    tmp_path: Path,
):
    ws = tmp_path / "ws_dev_map"
    ws.mkdir()
    out_file = tmp_path / "child_visible.json"
    (ws / "visible_probe_worker.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({"
        "'ascend_rt': os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}))\n",
        encoding="utf-8",
    )
    hbm = _hbm_const()

    # Negative 1: equal-length disjoint sets (explicit 0..3 vs env 4..7) fail closed.
    s_conflict = NativeVllmBoxSearch(
        tmp_path / "r_conflict",
        _make_ascend_spec(device="npu-tp4", tp=4, executable="vllm"),
        {
            "sampling": {"stage_timeout_seconds": 10.0},
            "box_zygote": {"enabled": True, "physical_devices": [0, 1, 2, 3]},
        },
        None,
    )
    s_conflict._zygote_hbm_probe = hbm
    with pytest.raises(BoxSearchError, match="conflicts with visible-device env"):
        s_conflict._build_lab(
            ws, {"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"}, {"revision": "r1"}, lambda: None
        )
    assert s_conflict._zygote_state["reason"] == "physical_devices_env_conflict"
    assert s_conflict._zygote_campaign is None

    # Negative 2: equal-length reordered sets (explicit [0,1] vs env "1,0") fail closed.
    s_order = NativeVllmBoxSearch(
        tmp_path / "r_order",
        _make_ascend_spec(device="npu-tp2", tp=2, executable="vllm"),
        {
            "sampling": {"stage_timeout_seconds": 10.0},
            "box_zygote": {"enabled": True, "physical_devices": [0, 1]},
        },
        None,
    )
    s_order._zygote_hbm_probe = hbm
    with pytest.raises(BoxSearchError, match="conflicts with visible-device env"):
        s_order._build_lab(
            ws, {"ASCEND_RT_VISIBLE_DEVICES": "1,0"}, {"revision": "r1"}, lambda: None
        )
    assert s_order._zygote_state["reason"] == "physical_devices_env_conflict"

    # Negative 3: conflicting visible-device env vars fall back (default) / raise (explicit).
    s_env_def = NativeVllmBoxSearch(
        tmp_path / "r_env_def",
        _make_ascend_spec(device="npu-tp2", tp=2, executable="vllm"),
        {"sampling": {"stage_timeout_seconds": 10.0}},
        None,
    )
    s_env_def._zygote_hbm_probe = hbm
    s_env_def._build_lab(
        ws,
        {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "NPU_VISIBLE_DEVICES": "2,3"},
        {"revision": "r1"},
        lambda: None,
    )
    assert s_env_def._zygote_state["reason"] == "conflicting_visible_device_env"

    # Positive: explicit physical_devices=[2,3] with unset visible env syncs child env to "2,3".
    clean_env = {
        k: v for k, v in os.environ.items()
        if k not in {"ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES"}
    }
    clean_env["PYTHONPATH"] = f"{ws}{os.pathsep}{SRC_DIR}"
    s_sync = NativeVllmBoxSearch(
        tmp_path / "r_sync",
        _make_ascend_spec(device="npu-tp2", tp=2, executable="fake-vllm"),
        _zygote_settings(
            physical_devices=[2, 3],
            excluded_prefixes=["visible_probe_worker"],
            executable_module_map={"fake-vllm": "visible_probe_worker"},
        ),
        None,
    )
    s_sync._zygote_hbm_probe = hbm
    try:
        lab = s_sync._build_lab(ws, clean_env, {"revision": "r1"}, lambda: None)
        s_sync._lab = lab
        assert s_sync._zygote_state["active"] is True
        assert s_sync._zygote_state["physical_devices"] == [2, 3]
        assert s_sync._zygote_state["rank_physical_devices"] == {"0": 2, "1": 3}
        with lab.launch(["fake-vllm", str(out_file)], 1) as (proc, _):
            assert proc.wait(timeout=15.0) == 0
        assert json.loads(out_file.read_text(encoding="utf-8")) == {"ascend_rt": "2,3"}
    finally:
        assert s_sync._zygote_campaign is not None
        assert s_sync._zygote_campaign.close().cleanup_complete is True


@POSIX_ONLY
def test_retire_session_zygote_returns_false_on_busy_or_quarantined_lease(tmp_path: Path):
    """retire_session_zygote must return False (not raise LeaseError) under lease contention."""
    session_root = tmp_path / "session_lease_busy"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    hbm = _hbm_const()
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote", device_id="npu-0", purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            use_watchdog_pipe=False, lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=hbm,
    )
    camp.start()
    try:
        # Held lease -> returns False without raising LeaseError.
        with lease.acquire("npu-0"):
            assert retire_session_zygote(session_root, lease=lease, hbm_probe=hbm) is False

        # Quarantined lease -> returns False without raising LeaseError.
        lease.quarantine("npu-0", "pre-existing quarantine")
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=hbm) is False
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True

        # Clearing quarantine allows clean retirement to succeed.
        lease._marker("npu-0").unlink()
        assert retire_session_zygote(session_root, lease=lease, hbm_probe=hbm) is True
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is False
    finally:
        _cleanup_zygote(session_root, hbm, reap_hook=camp._reap_owned_procs)


@POSIX_ONLY
def test_retire_session_zygote_forwards_owner_hbm_timeout_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """retire_session_zygote must forward owner hbm_timeout_seconds to probe_ascend_hbm_mb."""
    import inferrsi.box.repos.vllm_ascend as ascend_pkg

    session_root = tmp_path / "session_hbm_timeout"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    hbm = _hbm_const()
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            use_watchdog_pipe=False,
            lease_dir=str(lease.directory.resolve()),
            hbm_timeout_seconds=42.5,
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=hbm,
    )
    camp.start()
    seen_timeouts: list[float] = []

    def fake_probe(devs: tuple[int, ...], *, timeout_seconds: float = 15.0) -> dict[str, float]:
        seen_timeouts.append(timeout_seconds)
        return {str(d): 4750.0 for d in devs}

    monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", fake_probe)
    try:
        assert retire_session_zygote(session_root, lease=lease) is True
        assert seen_timeouts == [42.5]
    finally:
        _cleanup_zygote(session_root, hbm, reap_hook=camp._reap_owned_procs)


@POSIX_ONLY
@pytest.mark.parametrize("bad_timeout", [10**400, True])
def test_retire_session_zygote_handles_invalid_persisted_hbm_timeout_without_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_timeout: object
):
    """Corrupted oversized integer or bool hbm_timeout_seconds must not raise before lease,
    must not bypass pre-existing quarantine, and must still run fail-closed cleanup when
    unquarantined.
    """
    import inferrsi.box.repos.vllm_ascend as ascend_pkg

    session_root = tmp_path / "session_hbm_timeout_invalid"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases")
    hbm = _hbm_const()
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            use_watchdog_pipe=False,
            lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=hbm,
    )
    camp.start()
    owner_path = session_root / "zygote" / "campaign-owner.json"
    owner_doc = json.loads(owner_path.read_text(encoding="utf-8"))
    owner_doc["hbm_timeout_seconds"] = bad_timeout
    owner_path.write_text(json.dumps(owner_doc), encoding="utf-8")

    probe_calls: list[tuple[tuple[int, ...], float | None]] = []

    def fake_probe(devs: tuple[int, ...], *, timeout_seconds: float | None = None):
        probe_calls.append((devs, timeout_seconds))
        return {str(d): 4750.0 for d in devs}

    monkeypatch.setattr(ascend_pkg, "probe_ascend_hbm_mb", fake_probe)
    try:
        # Pre-existing quarantine must remain intact and return False (no OverflowError).
        lease.quarantine("npu-0", "pre-existing quarantine")
        assert retire_session_zygote(session_root, lease=lease) is False
        assert lease._marker("npu-0").exists()
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True
        assert probe_calls == []

        # Once unquarantined, retirement must enter lease + cleanup (not crash before lease),
        # terminate the Zygote process, fail closed on the invalid timeout, and quarantine lease.
        lease._marker("npu-0").unlink()
        zygote_pid = int(owner_doc["zygote_pid"])
        assert retire_session_zygote(session_root, lease=lease) is False
        assert lease._marker("npu-0").exists()
        assert "hbm_timeout_seconds" in lease._marker("npu-0").read_text("utf-8")
        assert session_zygote_cleanup_pending(session_root, allow_active=False) is True
        assert probe_calls == []
        receipt_doc = json.loads(
            (session_root / "zygote" / "cleanup-receipt.json").read_text("utf-8")
        )
        assert receipt_doc["cleanup_complete"] is False
        # Confirm reconcile_campaign actually ran process cleanup before failing HBM validation.
        camp._reap_owned_procs()
        with pytest.raises(ProcessLookupError):
            os.kill(zygote_pid, 0)
    finally:
        if owner_path.exists():
            fixed_doc = json.loads(owner_path.read_text(encoding="utf-8"))
            fixed_doc["hbm_timeout_seconds"] = 1.0
            owner_path.write_text(json.dumps(fixed_doc), encoding="utf-8")
        lease._marker("npu-0").unlink(missing_ok=True)
        _cleanup_zygote(session_root, hbm, reap_hook=camp._reap_owned_procs)


@POSIX_ONLY
def test_reconcile_resident_cleanup_returns_none_when_zygote_cleaned_and_unquarantined(
    tmp_path: Path,
):
    """Once session Zygote is cleanly retired and no quarantine or owner record exists,
    reconcile_resident_cleanup returns None so session recover --cleanup-receipt can
    proceed to attempt-level cleanup inspection rather than returning early forever.
    """
    session_root = tmp_path / "session_cleaned_zygote"
    session_root.mkdir()
    lease_dir = tmp_path / "leases"
    lease = DeviceLease(lease_dir)
    hbm = _hbm_const()
    camp = ZygoteCampaign(
        ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="screening",
            policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
            use_watchdog_pipe=False,
            lease_dir=str(lease_dir.resolve()),
            startup_timeout_seconds=30.0,
        ),
        hbm_probe=hbm,
    )
    camp.start()
    assert camp.close().cleanup_complete is True
    assert session_zygote_cleanup_pending(session_root, allow_active=False) is False

    # Case 1: quarantine marker exists -> first call verifies Zygote and clears quarantine.
    lease.quarantine("npu-0", "resident check in_doubt")
    resident_proof = tmp_path / "resident-proof.json"
    resident_proof.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "completed",
                "domain_empty": True,
                "device": "npu-0",
                "lease_dir": str(lease_dir.resolve()),
            }
        ),
        encoding="utf-8",
    )
    first = reconcile_resident_cleanup(session_root, resident_proof)
    assert first is not None and first["quarantine_cleared"] is True
    assert not lease._marker("npu-0").exists()

    # Case 2: quarantine is now gone -> subsequent call returns None (even for attempt-only proof).
    assert reconcile_resident_cleanup(session_root, resident_proof) is None
    attempt_only_proof = tmp_path / "attempt-proof.json"
    attempt_only_proof.write_text(
        json.dumps({"attempt_id": "att-123", "cleanup_complete": True, "services": []}),
        encoding="utf-8",
    )
    assert reconcile_resident_cleanup(session_root, attempt_only_proof) is None

    # Case 3: tampered Zygote receipt MUST still fail closed even when no quarantine marker exists,
    # including strict device mismatch that non-strict session_zygote_cleanup_pending overlooks.
    receipt_path = session_root / "zygote" / "cleanup-receipt.json"
    orig_receipt = receipt_path.read_text(encoding="utf-8")
    device_mismatch = json.loads(orig_receipt)
    device_mismatch["device_id"] = "npu-9"
    receipt_path.write_text(json.dumps(device_mismatch), encoding="utf-8")
    with pytest.raises(ValueError, match="Zygote cleanup receipt"):
        reconcile_resident_cleanup(session_root, attempt_only_proof)

    tampered = json.loads(orig_receipt)
    tampered["hbm_baseline_kind"] = "resident_ready"
    receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Zygote cleanup receipt"):
        reconcile_resident_cleanup(session_root, resident_proof)


def test_discover_ascend_container_devices_filters_char_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from inferrsi.box.repos.vllm_ascend import zygote_campaign as zc

    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    char_names = {"davinci7", "davinci2", "davinci_manager"}
    for name in ("davinci7", "davinci2", "davinci_manager", "davinci9"):
        (dev_dir / name).write_text("", encoding="utf-8")
    (dev_dir / "davinci5").mkdir()
    if hasattr(os, "symlink"):
        (dev_dir / "davinci3").symlink_to(dev_dir / "davinci7")

    class _FakeEntry:
        def __init__(self, real_entry: os.DirEntry[str]):
            self._real = real_entry
            self.name = real_entry.name

        def stat(self, *, follow_symlinks: bool = True):
            st = self._real.stat(follow_symlinks=follow_symlinks)
            if self.name in char_names and not stat.S_ISLNK(st.st_mode):
                return SimpleNamespace(st_mode=stat.S_IFCHR | 0o660)
            return st

    real_scandir = os.scandir

    @contextmanager
    def _fake_scandir(path):
        with real_scandir(path) as entries:
            yield [_FakeEntry(e) for e in entries]

    monkeypatch.setattr(zc.os, "scandir", _fake_scandir)
    assert discover_ascend_container_devices(dev_dir) == (2, 7)

    empty_dir = tmp_path / "empty_dev"
    empty_dir.mkdir()
    assert discover_ascend_container_devices(empty_dir) is None
    assert discover_ascend_container_devices(tmp_path / "missing_dev") is None

    monkeypatch.setattr(zc.sys, "platform", "win32")
    assert discover_ascend_container_devices(Path("/dev")) is None


def test_discover_ascend_container_devices_respects_cgroup_open_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import errno

    from inferrsi.box.repos.vllm_ascend import zygote_campaign as zc

    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()
    for idx in range(8):
        (dev_dir / f"davinci{idx}").write_text("", encoding="utf-8")

    class _CharEntry:
        def __init__(self, real_entry: os.DirEntry[str]):
            self._real = real_entry
            self.name = real_entry.name

        def stat(self, *, follow_symlinks: bool = True):
            return SimpleNamespace(st_mode=stat.S_IFCHR | 0o666)

    real_scandir = os.scandir
    real_open = os.open

    @contextmanager
    def _fake_scandir(path):
        with real_scandir(path) as entries:
            yield [_CharEntry(e) for e in entries]

    def _fake_open(path, flags, *args, **kwargs):
        name = Path(path).name
        if name in {"davinci0", "davinci1", "davinci6", "davinci7"}:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        if name == "davinci5":
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(zc.os, "scandir", _fake_scandir)
    monkeypatch.setattr(zc.os, "open", _fake_open)
    discovered = discover_ascend_container_devices(dev_dir)
    assert discovered == (2, 3, 4, 5)
    assert zc.parse_visible_device_env(
        {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3"}, container_devices=discovered
    ) == ((2, 3, 4, 5), None)


def test_resolve_ascend_physical_devices_container_davinci_mapping():
    obs8 = {i: 4750.0 for i in range(8)}
    # Single-card Docker (--device=/dev/davinci7) with host-wide /usr/local/dcmi npu-smi.
    assert (
        resolve_ascend_physical_devices(
            "npu-0", {}, observed_devices=obs8, container_devices=(7,)
        )
        == (7,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "0"},
            observed_devices=obs8,
            container_devices=(7,),
        )
        == (7,)
    )
    # Multi-card Docker subset (--device=/dev/davinci4 --device=/dev/davinci5).
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {},
            observed_devices=obs8,
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
        == (4, 5)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0", {}, observed_devices=obs8, container_devices=(4, 5)
        )
        == (4,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-5", {}, observed_devices=obs8, container_devices=(4, 5)
        )
        == (5,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "0,1"},
            observed_devices=obs8,
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
        == (4, 5)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_VISIBLE_DEVICES": "4,5"},
            observed_devices=obs8,
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
        == (4, 5)
    )
    # Non-zero-based container (1, 2): ASCEND_RT_VISIBLE_DEVICES=1 is logical index 1 -> NPU 2,
    # while ASCEND_VISIBLE_DEVICES=1 refers to mapped physical NPU 1.
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "1"},
            observed_devices=obs8,
            container_devices=(1, 2),
        )
        == (2,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_VISIBLE_DEVICES": "1"},
            observed_devices=obs8,
            container_devices=(1, 2),
        )
        == (1,)
    )
    # Physical-only alt variables must NOT silently reinterpret unmapped IDs as logical indices.
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_VISIBLE_DEVICES": "1"},
            observed_devices=obs8,
            container_devices=(4, 5),
        )
        == (1,)
    )
    # Matching logical ASCEND_RT_VISIBLE_DEVICES + physical ASCEND_VISIBLE_DEVICES agree,
    # while reversed ordering fails closed as a conflict.
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "0,1", "ASCEND_VISIBLE_DEVICES": "4,5"},
            observed_devices=obs8,
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
        == (4, 5)
    )
    with pytest.raises(ValueError, match="conflicting_visible_device_env"):
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "1,0", "ASCEND_VISIBLE_DEVICES": "4,5"},
            observed_devices=obs8,
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
    # Partial DCMI snapshot must not truncate mapped container cards into a topology error.
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {},
            observed_devices={4: 4750.0},
            container_devices=(4, 5),
            tensor_parallel_size=2,
        )
        == (4, 5)
    )
    # Insufficient container cards for TP=2 must return a short tuple (fail closed downstream).
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {},
            observed_devices=obs8,
            container_devices=(7,),
            tensor_parallel_size=2,
        )
        == (7,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_VISIBLE_DEVICES": "5"},
            observed_devices={4: 4750.0},
            container_devices=(4, 5),
        )
        == (5,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_VISIBLE_DEVICES": "4"},
            observed_devices={5: 4750.0},
            container_devices=(4, 5),
        )
        == (4,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"NPU_VISIBLE_DEVICES": "5"},
            observed_devices={4: 4750.0},
            container_devices=(4, 5),
        )
        == (5,)
    )
    assert (
        resolve_ascend_physical_devices(
            "npu-0",
            {"ASCEND_RT_VISIBLE_DEVICES": "1"},
            observed_devices={4: 4750.0},
            container_devices=(4, 5),
        )
        == (5,)
    )
    with pytest.raises(ValueError, match="container_devices"):
        resolve_ascend_physical_devices("npu-0", {}, container_devices=(-1,))
    with pytest.raises(ValueError, match="container_devices"):
        resolve_ascend_physical_devices("npu-0", {}, container_devices=(True,))


@POSIX_ONLY
def test_resolve_zygote_plan_container_single_and_subset_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from inferrsi.box.repos import vllm_ascend as ascend_pkg

    ws = tmp_path / "ws_davinci"
    _write_standin_ws(ws)
    obs8 = {i: 4750.0 + i for i in range(8)}
    monkeypatch.setattr(ascend_pkg, "query_ascend_hbm_snapshot", lambda **_k: dict(obs8))
    monkeypatch.setattr(
        ascend_pkg,
        "probe_ascend_hbm_mb",
        lambda devs, **_k: {str(d): obs8[d] for d in devs if d in obs8},
    )

    def _plan(
        *,
        container_devs: tuple[int, ...],
        tp: int = 1,
        env: dict[str, str] | None = None,
        explicit_physical: list[int] | None = None,
        obs: dict[int, float] | None = None,
    ):
        snap = obs8 if obs is None else obs
        monkeypatch.setattr(ascend_pkg, "query_ascend_hbm_snapshot", lambda **_k: dict(snap))
        monkeypatch.setattr(
            ascend_pkg,
            "probe_ascend_hbm_mb",
            lambda devs, **_k: {str(d): snap[d] for d in devs if d in snap},
        )
        monkeypatch.setattr(ascend_pkg, "discover_ascend_container_devices", lambda: container_devs)
        spec = _standin_spec(ws, tmp_path / f"st_{tp}_{container_devs}", device="npu-0", tp=tp)
        z_extra = {"physical_devices": explicit_physical} if explicit_physical is not None else {}
        search = NativeVllmBoxSearch(
            tmp_path / f"dir_{tp}_{container_devs}",
            spec,
            _zygote_settings(enabled=True, **z_extra),
            None,
            session_root=tmp_path / "sess",
        )
        zcfg = search._zygote_settings
        state = dict(search._zygote_state)
        plan = search._resolve_zygote_plan(
            zcfg, state, ws, dict(env or {}), {}, "fake-vllm", None,
        )
        return plan, state

    def _validate_cfg(plan: dict) -> None:
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "cfg_check",
            device_id="npu-0",
            physical_devices=plan["physical_devices"],
            tensor_parallel_size=plan["tp"],
            env=plan["zygote_env"],
            container_devices=plan["container_devices"],
        ).validate()

    # 1. Single-card Docker (--device=/dev/davinci7) + 8-card host DCMI:
    #    monitor physical NPU 7, do NOT inject ASCEND_RT_VISIBLE_DEVICES=7.
    plan1, _ = _plan(container_devs=(7,))
    assert plan1 is not None
    assert plan1["physical_devices"] == (7,)
    assert plan1["child_device_env"] == {}
    assert "ASCEND_RT_VISIBLE_DEVICES" not in plan1["zygote_env"]
    _validate_cfg(plan1)

    # 2. Multi-card subset Docker (--device=/dev/davinci4 --device=/dev/davinci5), TP=2:
    #    monitor physical (4, 5), inject container-local logical indices "0,1" into RT var
    #    while keeping physical IDs "4,5" in ASCEND_VISIBLE_DEVICES / NPU_VISIBLE_DEVICES.
    plan2, _ = _plan(
        container_devs=(4, 5),
        tp=2,
        env={"ASCEND_VISIBLE_DEVICES": "4,5", "NPU_VISIBLE_DEVICES": "4,5"},
    )
    assert plan2 is not None
    assert plan2["physical_devices"] == (4, 5)
    assert plan2["child_device_env"] == {
        "ASCEND_RT_VISIBLE_DEVICES": "0,1",
        "ASCEND_VISIBLE_DEVICES": "4,5",
        "NPU_VISIBLE_DEVICES": "4,5",
    }
    _validate_cfg(plan2)

    # 3. Non-zero-based subset (1, 2) with explicit ASCEND_RT_VISIBLE_DEVICES=1:
    #    monitor physical (2,) and preserve logical index "1" for the child.
    plan3, _ = _plan(container_devs=(1, 2), env={"ASCEND_RT_VISIBLE_DEVICES": "1"})
    assert plan3 is not None
    assert plan3["physical_devices"] == (2,)
    assert plan3["child_device_env"] == {"ASCEND_RT_VISIBLE_DEVICES": "1"}
    _validate_cfg(plan3)

    # 4. Unmapped physical ASCEND_VISIBLE_DEVICES=1 inside (4, 5) fails closed (no logical remap).
    with pytest.raises(BoxSearchError, match="outside container-mapped /dev/davinci"):
        _plan(container_devs=(4, 5), env={"ASCEND_VISIBLE_DEVICES": "1"})

    # 5. Explicit physical device outside container-mapped /dev/davinci* fails closed.
    with pytest.raises(BoxSearchError, match="outside container-mapped /dev/davinci"):
        _plan(container_devs=(7,), explicit_physical=[0])

    # 6. Partial DCMI snapshot missing one mapped card surfaces HBM probe unavailability,
    #    not container topology under-provisioning.
    with pytest.raises(BoxSearchError, match="Ascend HBM probe"):
        _plan(container_devs=(4, 5), tp=2, obs={4: 4750.0})
    with pytest.raises(BoxSearchError, match="Ascend HBM probe"):
        _plan(container_devs=(4, 5), env={"ASCEND_VISIBLE_DEVICES": "5"}, obs={4: 4750.0})

    # 7. Insufficient container cards for TP=2 fails closed instead of grabbing host cards 0,1.
    with pytest.raises(BoxSearchError, match="at least world_size physical devices"):
        _plan(container_devs=(7,), tp=2)


@POSIX_ONLY
def test_session_zygote_reuses_generation_on_content_identical_ephemeral_parent_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Identical ephemeral resident workspaces reuse the warm Zygote generation without
    calling promote(), while content changes, newly shadowed preloaded modules, symlink
    escapes, missing preload hashes, or a deleted prior parent_root fail closed to promote().
    """
    from inferrsi.box.repos.vllm_ascend import zygote_rpc

    session_root = tmp_path / "sess_reuse"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases_reuse")
    hbm = _hbm_const()

    def _write_checkout(root: Path, base_ver: int, hot_tag: str) -> None:
        pkg = root / "reuse_pkg"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(f"BASE_VER = {base_ver}\n", encoding="utf-8")
        (pkg / "hot_sub.py").write_text(
            f"import json, sys\nimport reuse_pkg\n"
            f"if __name__ == '__main__':\n"
            f"    open(sys.argv[1], 'w', encoding='utf-8').write(\n"
            f"        json.dumps({{'base': reuse_pkg.BASE_VER, 'hot': {hot_tag!r}}})\n"
            f"    )\n",
            encoding="utf-8",
        )

    res_a = tmp_path / "resident-aaa/launch/workspace"
    res_b = tmp_path / "resident-bbb/launch/workspace"
    res_c = tmp_path / "resident-ccc/launch/workspace"
    res_shadow = tmp_path / "resident-shadow/launch/workspace"
    res_symlink_shadow = tmp_path / "resident-symlink-shadow/launch/workspace"
    res_escape = tmp_path / "resident-escape/launch/workspace"
    res_loop = tmp_path / "resident-loop/launch/workspace"
    _write_checkout(res_a, 1, "hot-a")
    _write_checkout(res_b, 1, "hot-b")
    _write_checkout(res_c, 2, "hot-c")
    _write_checkout(res_shadow, 1, "hot-shadow")
    (res_shadow / "colorsys.py").write_text("# shadow\n", encoding="utf-8")
    _write_checkout(res_symlink_shadow, 1, "hot-sym-shadow")
    (res_symlink_shadow / "colorsys.py").symlink_to(
        res_symlink_shadow / "reuse_pkg/__init__.py"
    )

    outside_file = tmp_path / "outside_init.py"
    outside_file.write_text("BASE_VER = 1\n", encoding="utf-8")
    (res_escape / "reuse_pkg").mkdir(parents=True)
    (res_escape / "reuse_pkg/__init__.py").symlink_to(outside_file)
    (res_loop / "reuse_pkg").mkdir(parents=True)
    (res_loop / "reuse_pkg/__init__.py").symlink_to(res_loop / "reuse_pkg/loop_b.py")
    (res_loop / "reuse_pkg/loop_b.py").symlink_to(res_loop / "reuse_pkg/__init__.py")

    def _cfg(parent_root: Path) -> ZygoteCampaignConfig:
        return ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(
                base_modules=("colorsys", "reuse_pkg"),
                excluded_prefixes=("reuse_pkg.hot_sub",),
                enable_forksafe_npu=False,
            ),
            parent_root=parent_root,
            use_watchdog_pipe=False,
            idle_timeout_seconds=120.0,
            lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        )

    promote_calls: list[Path | None] = []
    orig_promote = ZygoteCampaign.promote

    def _spy_promote(self, new_parent_root=None, *args, **kwargs):
        promote_calls.append(new_parent_root)
        return orig_promote(self, new_parent_root, *args, **kwargs)

    monkeypatch.setattr(ZygoteCampaign, "promote", _spy_promote)

    try:
        camp1, reused1 = ZygoteCampaign.attach_or_start(_cfg(res_a), hbm_probe=hbm)
        assert reused1 is False
        assert camp1.has_preloaded_under(res_a) is True
        assert camp1.preloaded_under_matches(res_b) is True

        assert camp1.preloaded_under_matches(res_c) is False
        assert camp1.preloaded_under_matches(res_shadow) is False
        assert camp1.preloaded_under_matches(res_symlink_shadow) is False
        assert camp1.preloaded_under_matches(res_escape) is False
        assert camp1.preloaded_under_matches(res_loop) is False
        assert camp1.needs_promote_for(res_loop) is True
        saved_root, saved_files = camp1._parent_root, camp1._preloaded_files
        prior_root_loop = tmp_path / "prior_root_loop"
        prior_root_loop.symlink_to(tmp_path / "prior_root_loop_b")
        (tmp_path / "prior_root_loop_b").symlink_to(prior_root_loop)
        try:
            camp1._parent_root = prior_root_loop
            assert camp1.has_preloaded_under(prior_root_loop) is True
            assert camp1.preloaded_under_matches(res_b) is False
            assert camp1.needs_promote_for(res_b) is True
            camp1._parent_root = res_loop
            camp1._preloaded_files = (str(res_loop / "reuse_pkg/__init__.py"),)
            assert camp1.has_preloaded_under(res_loop) is True
            assert camp1.preloaded_under_matches(res_b) is False
            assert camp1.needs_promote_for(res_b) is True
        finally:
            camp1._parent_root, camp1._preloaded_files = saved_root, saved_files
        saved_hashes = camp1._preload_summary.pop("preloaded_parent_hashes")
        assert camp1.preloaded_under_matches(res_b) is False
        camp1._preload_summary["preloaded_parent_hashes"] = saved_hashes

        camp2, reused2 = ZygoteCampaign.attach_or_start(_cfg(res_b), hbm_probe=hbm)
        assert reused2 is True
        assert camp2.generation == camp1.generation
        assert promote_calls == []

        out_file = tmp_path / "hot_out.json"
        resp = zygote_rpc(
            camp2.socket_path,
            {
                "cmd": "spawn",
                "entrypoint": "python_module",
                "module": "reuse_pkg.hot_sub",
                "argv": [str(out_file)],
                "cwd": str(res_b),
                "env": {**os.environ, "PYTHONPATH": f"{res_b}{os.pathsep}{SRC_DIR}"},
                "remove_sys_path": [str(camp2.parent_root)],
                "prepend_sys_path": [str(res_b)],
                "stdout_path": str(tmp_path / "hot.stdout"),
                "stderr_path": str(tmp_path / "hot.stderr"),
            },
            timeout_s=15.0,
        )
        assert resp.get("ok") is True
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not out_file.is_file():
            time.sleep(0.05)
        assert out_file.is_file(), (tmp_path / "hot.stderr").read_text(encoding="utf-8")
        assert json.loads(out_file.read_text(encoding="utf-8")) == {"base": 1, "hot": "hot-b"}

        launcher_calls: list[dict[str, object]] = []
        orig_launcher = camp2.launcher

        def _capture_launcher(*args, **kwargs):
            launcher_calls.append(dict(kwargs))
            return orig_launcher(*args, **kwargs)

        monkeypatch.setattr(camp2, "launcher", _capture_launcher)
        spec_b = _standin_spec(res_b, tmp_path / "state_b")
        search_b = NativeVllmBoxSearch(
            tmp_path / "resident-bbb",
            spec_b,
            _zygote_settings(
                enabled=True,
                base_modules=["colorsys", "reuse_pkg"],
                excluded_prefixes=["reuse_pkg.hot_sub"],
                enable_forksafe_npu=False,
            ),
            None,
            session_root=session_root,
            lease_dir=lease.directory,
        )
        search_b._zygote_hbm_probe = hbm
        search_b._zygote_campaign = camp2
        search_b._prepare_zygote_launcher(
            res_b, {}, {}, "fake-vllm", True, {}, lambda *a, **k: None
        )
        assert len(launcher_calls) == 1
        assert launcher_calls[0]["remove_sys_path"] == (res_a.resolve(),)
        assert launcher_calls[0]["candidate_pythonpath"] == (res_b.resolve(),)

        camp_shadow, reused_shadow = ZygoteCampaign.attach_or_start(_cfg(res_shadow), hbm_probe=hbm)
        assert reused_shadow is True
        assert camp_shadow.generation != camp1.generation
        assert len(promote_calls) == 1

        camp_c, reused_c = ZygoteCampaign.attach_or_start(_cfg(res_c), hbm_probe=hbm)
        assert reused_c is True
        assert camp_c.generation != camp_shadow.generation
        assert len(promote_calls) == 2

        res_c_clone = tmp_path / "resident-ccc-clone/launch/workspace"
        _write_checkout(res_c_clone, 2, "hot-c-clone")
        shutil.rmtree(res_c)
        camp_after_del, reused_del = ZygoteCampaign.attach_or_start(
            _cfg(res_c_clone), hbm_probe=hbm
        )
        assert reused_del is True
        assert camp_after_del.generation != camp_c.generation
        assert len(promote_calls) == 3
    finally:
        _cleanup_zygote(session_root, hbm)


@POSIX_ONLY
def test_session_zygote_reuses_src_layout_parent_roots_and_replaces_import_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    session_root = tmp_path / "sess_src_reuse"
    session_root.mkdir()
    lease = DeviceLease(tmp_path / "leases_src_reuse")
    hbm = _hbm_const()

    def _write_src_checkout(root: Path, base_ver: int, hot_tag: str) -> None:
        pkg = root / "src" / "src_reuse_pkg"
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text(f"BASE_VER = {base_ver}\n", encoding="utf-8")
        (pkg / "hot_sub.py").write_text(
            "import json, pathlib, sys\n"
            "import src_reuse_pkg\n"
            "if __name__ == '__main__':\n"
            "    pathlib.Path(sys.argv[1]).write_text(\n"
            f"        json.dumps({{'base': src_reuse_pkg.BASE_VER, 'hot': {hot_tag!r}, "
            "'file': __file__, 'sys_path': list(sys.path)})\n"
            "    )\n",
            encoding="utf-8",
        )

    src_a = tmp_path / "resident-src-a/launch/workspace"
    src_b = tmp_path / "resident-src-b/launch/workspace"
    src_shadow = tmp_path / "resident-src-shadow/launch/workspace"
    _write_src_checkout(src_a, 1, "src-hot-a")
    _write_src_checkout(src_b, 1, "src-hot-b")
    _write_src_checkout(src_shadow, 1, "src-hot-shadow")
    (src_shadow / "src" / "colorsys.py").write_text("# shadow\n", encoding="utf-8")

    def _cfg(parent_root: Path) -> ZygoteCampaignConfig:
        return ZygoteCampaignConfig(
            campaign_dir=session_root / "zygote",
            device_id="npu-0",
            purpose="round",
            policy=ZygotePreloadPolicy(
                base_modules=("colorsys", "src_reuse_pkg"),
                excluded_prefixes=("src_reuse_pkg.hot_sub",),
                enable_forksafe_npu=False,
            ),
            parent_root=parent_root,
            use_watchdog_pipe=False,
            idle_timeout_seconds=120.0,
            lease_dir=str(lease.directory.resolve()),
            startup_timeout_seconds=30.0,
        )

    promote_calls: list[Path | None] = []
    orig_promote = ZygoteCampaign.promote

    def _spy_promote(self, new_parent_root=None, *args, **kwargs):
        promote_calls.append(new_parent_root)
        return orig_promote(self, new_parent_root, *args, **kwargs)

    monkeypatch.setattr(ZygoteCampaign, "promote", _spy_promote)

    try:
        camp1, reused1 = ZygoteCampaign.attach_or_start(_cfg(src_a), hbm_probe=hbm)
        assert reused1 is False
        assert camp1.has_preloaded_under(src_a) is True
        assert camp1.preloaded_under_matches(src_b) is True
        assert camp1.preloaded_under_matches(src_shadow) is False

        camp2, reused2 = ZygoteCampaign.attach_or_start(_cfg(src_b), hbm_probe=hbm)
        assert reused2 is True
        assert camp2.generation == camp1.generation
        assert promote_calls == []

        launcher_calls: list[dict[str, object]] = []
        orig_launcher = camp2.launcher

        def _capture_launcher(*args, **kwargs):
            launcher_calls.append(dict(kwargs))
            return orig_launcher(*args, **kwargs)

        monkeypatch.setattr(camp2, "launcher", _capture_launcher)
        spec_b = _standin_spec(src_b, tmp_path / "state_src_b")
        search_b = NativeVllmBoxSearch(
            tmp_path / "resident-src-b",
            spec_b,
            _zygote_settings(
                enabled=True,
                base_modules=["colorsys", "src_reuse_pkg"],
                excluded_prefixes=["src_reuse_pkg.hot_sub"],
                enable_forksafe_npu=False,
            ),
            None,
            session_root=session_root,
            lease_dir=lease.directory,
        )
        search_b._zygote_hbm_probe = hbm
        search_b._zygote_campaign = camp2
        search_b._prepare_zygote_launcher(
            src_b, {}, {}, "fake-vllm", True, {}, lambda *a, **k: None
        )
        assert len(launcher_calls) == 1
        assert launcher_calls[0]["remove_sys_path"] == (
            src_a.resolve(),
            (src_a / "src").resolve(),
        )
        assert launcher_calls[0]["candidate_pythonpath"] == (
            (src_b / "src").resolve(),
            src_b.resolve(),
        )

        out_file = tmp_path / "src_hot_out.json"
        domain = orig_launcher(
            cold_launch=lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected cold")),
            changed_files=(),
            candidate_pythonpath=launcher_calls[0]["candidate_pythonpath"],
            remove_sys_path=launcher_calls[0]["remove_sys_path"],
            cwd=src_b.resolve(),
            base_env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
        )
        with domain(
            [sys.executable, "-m", "src_reuse_pkg.hot_sub", str(out_file)], 1
        ) as (proc, owner):
            assert owner["zygote_route"]["mode"] == "zygote"
            assert proc.wait(timeout=15.0) == 0

        payload = json.loads(out_file.read_text(encoding="utf-8"))
        assert payload["base"] == 1
        assert payload["hot"] == "src-hot-b"
        assert Path(payload["file"]).resolve() == (
            src_b / "src" / "src_reuse_pkg" / "hot_sub.py"
        ).resolve()
        assert str((src_a / "src").resolve()) not in payload["sys_path"]
        assert str(src_a.resolve()) not in payload["sys_path"]
        assert str((src_b / "src").resolve()) in payload["sys_path"]
    finally:
        _cleanup_zygote(session_root, hbm)
