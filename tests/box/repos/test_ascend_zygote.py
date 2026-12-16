"""Contract, negative-control, and crash-recovery tests for Slice 1 Ascend Zygote."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import inferrsi.box.repos.vllm_ascend.zygote_campaign as zygote_campaign_mod
from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.repos.vllm_ascend import (
    VllmAscendConfig,
    ZygoteCampaign,
    ZygoteCampaignConfig,
    ZygotePreloadPolicy,
    ZygoteProcessDomain,
    assert_npu_uninitialized,
    decide_launch_route,
    install_forksafe_npu_guards,
    reconcile_campaign,
    zygote_rpc,
)
from inferrsi.box.repos.vllm_common import NativeHttpVllmLab
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.local_process import supervised_service

POSIX_ONLY = pytest.mark.skipif(os.name != "posix", reason="Zygote fork/PGID tests require POSIX")

SRC = Path(__file__).resolve().parents[3] / "src"
VLLM_COMMON_TESTS = Path(__file__).resolve().parents[1] / "vllm_common"


def _fake_hbm_probe(devs: tuple[int, ...]) -> dict[str, float]:
    return {str(d): 4750.0 for d in devs}


# ---------------------------------------------------------------------------
# 1. forksafe_npu unit & negative-control tests
# ---------------------------------------------------------------------------


def test_forksafe_npu_guards_serve_probed_properties_and_bypass_after_init():
    calls = {"count": 0, "cur": 0, "props": 0, "name": 0}
    initialized = {"value": False}

    class FakeUtils:
        @staticmethod
        def current_device():
            calls["cur"] += 1
            return 7

    class FakeNpu:
        utils = FakeUtils()

        @staticmethod
        def is_initialized():
            return initialized["value"]

        @staticmethod
        def device_count():
            calls["count"] += 1
            return 8

        @staticmethod
        def current_device():
            calls["cur"] += 1
            return 7

        @staticmethod
        def get_device_properties(device=None):
            calls["props"] += 1
            return SimpleNamespace(name=f"real-{device}", cube_core_num=99)

        @staticmethod
        def get_device_name(device=None):
            calls["name"] += 1
            return f"real-name-{device}"

    fake_npu = FakeNpu()
    probed = {
        "count": 2,
        "props": [
            {"device_name": "Ascend950DT", "cube_core_num": 32, "vector_core_num": 64},
            {"device_name": "Ascend950DT", "cube_core_num": 32, "vector_core_num": 64},
        ],
    }

    handle = install_forksafe_npu_guards(probed=probed, npu_module=fake_npu)
    assert handle.installed is True
    assert os.environ.get("PYTORCH_HAL_BASED_NPU_CHECK") == "1"
    assert fake_npu.device_count() == 2
    assert fake_npu.current_device() == 0
    assert fake_npu.utils.current_device() == 0
    prop0 = fake_npu.get_device_properties(0)
    assert prop0.cube_core_num == 32
    assert fake_npu.get_device_properties("npu:1").vector_core_num == 64
    assert fake_npu.get_device_name("npu:0") == "Ascend950DT"
    assert calls == {"count": 0, "cur": 0, "props": 0, "name": 0}
    assert handle.counts["current_device"] == 2
    assert handle.counts["get_device_properties"] == 2
    assert handle.counts["get_device_name"] == 1

    # Out-of-range device falls back cleanly.
    assert fake_npu.get_device_name("npu:9") == "real-name-npu:9"
    assert handle.counts["fallback"] == 1
    assert calls["name"] == 1

    # Once NPU initializes, guards transparently forward to original implementations.
    initialized["value"] = True
    assert fake_npu.current_device() == 7
    assert fake_npu.device_count() == 8
    assert fake_npu.get_device_properties(0).cube_core_num == 99
    assert calls["cur"] == 1 and calls["count"] == 1 and calls["props"] == 1

    # Deterministic restoration via uninstall().
    initialized["value"] = False
    handle.uninstall()
    assert handle.installed is False
    assert fake_npu.current_device() == 7
    assert fake_npu.utils.current_device() == 7
    assert calls["cur"] == 3


def test_forksafe_npu_fails_closed_if_already_initialized():
    class AlreadyInitNpu:
        @staticmethod
        def is_initialized():
            return True

        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_properties(device=None):
            return SimpleNamespace()

        @staticmethod
        def get_device_name(device=None):
            return "Ascend"

    npu = AlreadyInitNpu()
    with pytest.raises(RuntimeError, match="initialized before fork"):
        assert_npu_uninitialized("unit-test", npu_module=npu)
    with pytest.raises(RuntimeError, match="initialized before fork"):
        install_forksafe_npu_guards(
            probed={"count": 1, "props": [{"device_name": "Ascend"}]},
            npu_module=npu,
        )


# ---------------------------------------------------------------------------
# 2. Policy guards & fail-closed stale-module routing tests
# ---------------------------------------------------------------------------


def test_preload_policy_and_campaign_config_guards(tmp_path: Path):
    bad_policy = ZygotePreloadPolicy(base_modules=("vllm_ascend.models.qwen4",))
    with pytest.raises(ValueError, match="excluded hot-zone"):
        bad_policy.validate()

    ZygoteCampaignConfig(
        campaign_dir=tmp_path / "c_screen",
        device_id="npu-0",
        purpose="screening",
    ).validate()
    ZygoteCampaignConfig(
        campaign_dir=tmp_path / "c_round",
        device_id="npu-0",
        purpose="round",
    ).validate()

    with pytest.raises(ValueError, match="final"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c1",
            device_id="npu-0",
            purpose="formal_round",
        ).validate()

    with pytest.raises(ValueError, match="final"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c2",
            device_id="npu-0",
            purpose="final",
        ).validate()

    # Multi-rank topologies (TP/PP/DP >= 1) are accepted when physical_devices covers world_size.
    ZygoteCampaignConfig(
        campaign_dir=tmp_path / "c_tp4",
        device_id="npu-0",
        tensor_parallel_size=4,
        physical_devices=(0, 1, 2, 3),
    ).validate()
    ZygoteCampaignConfig(
        campaign_dir=tmp_path / "c_tp8",
        device_id="npu-0",
        tensor_parallel_size=8,
        physical_devices=(0, 1, 2, 3, 4, 5, 6, 7),
    ).validate()
    ZygoteCampaignConfig(
        campaign_dir=tmp_path / "c_tp2_pp2",
        device_id="npu-0",
        tensor_parallel_size=2,
        pipeline_parallel_size=2,
        physical_devices=(0, 1, 2, 3),
    ).validate()

    with pytest.raises(ValueError, match="cover every topology rank"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c3",
            device_id="npu-0",
            tensor_parallel_size=4,
            physical_devices=(0,),
        ).validate()

    with pytest.raises(ValueError, match="duplicate"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c3_dup",
            device_id="npu-0",
            tensor_parallel_size=2,
            physical_devices=(0, 0),
        ).validate()

    # Conflicting visible-device env vs physical_devices must be rejected fail-closed.
    with pytest.raises(ValueError, match="conflicts with visible-device env"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "camp_env_conflict",
            device_id="npu-tp4",
            physical_devices=(0, 1, 2, 3),
            tensor_parallel_size=4,
            purpose="round",
            env={"ASCEND_RT_VISIBLE_DEVICES": "4,5,6,7"},
        ).validate()
    with pytest.raises(ValueError, match="conflicting_visible_device_env"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "camp_env_dual_conflict",
            device_id="npu-tp2",
            physical_devices=(0, 1),
            tensor_parallel_size=2,
            purpose="round",
            env={"ASCEND_RT_VISIBLE_DEVICES": "0,1", "NPU_VISIBLE_DEVICES": "2,3"},
        ).validate()
    with pytest.raises(ValueError, match="tensor_parallel_size >= 1"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c3_zero",
            device_id="npu-0",
            tensor_parallel_size=0,
        ).validate()

    with pytest.raises(ValueError, match="single path segment"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c4",
            device_id="../escape",
        ).validate()


def test_decide_launch_route_fail_closed_controls(tmp_path: Path):
    parent_root = tmp_path / "parent"
    cand_root = tmp_path / "candidate"
    (parent_root / "pkg").mkdir(parents=True)
    (cand_root / "pkg").mkdir(parents=True)

    p_base = parent_root / "pkg" / "base.py"
    p_hot = parent_root / "pkg" / "hot.py"
    c_base = cand_root / "pkg" / "base.py"
    c_hot = cand_root / "pkg" / "hot.py"
    for f in (p_base, p_hot, c_base, c_hot):
        f.write_text("X = 1\n", encoding="utf-8")

    preloaded_files = (str(p_base.resolve()),)
    preloaded_modules = ("pkg", "pkg.base")

    # Clean zero-edit parent -> zygote
    d_clean = decide_launch_route((), preloaded_files, preloaded_modules=preloaded_modules)
    assert d_clean.mode == "zygote"

    # Disjoint hot-zone edit in candidate worktree -> zygote
    d_hot = decide_launch_route(
        [c_hot],
        preloaded_files,
        preloaded_modules=preloaded_modules,
        parent_root=parent_root,
        candidate_root=cand_root,
    )
    assert d_hot.mode == "zygote"

    # Negative control A: changed_files=None -> fail closed to cold
    d_none = decide_launch_route(None, preloaded_files)
    assert d_none.mode == "cold" and d_none.reason == "changed_files_unspecified"

    # Negative control B: unidentifiable / non-existent file -> fail closed to cold
    d_missing = decide_launch_route([cand_root / "pkg" / "ghost.py"], preloaded_files)
    assert d_missing.mode == "cold" and d_missing.reason == "unidentifiable_changed_files"

    # Negative control C: relative path without candidate_root -> fail closed to cold
    d_rel = decide_launch_route(["pkg/hot.py"], preloaded_files)
    assert d_rel.mode == "cold" and d_rel.reason == "unidentifiable_changed_files"

    # Negative control D: direct overlap -> fail closed to cold
    d_direct = decide_launch_route([p_base], preloaded_files)
    assert d_direct.mode == "cold" and d_direct.reason == "preloaded_file_overlap"
    assert str(p_base.resolve()) in d_direct.overlap_files

    # Negative control E: separate worktree overlap via parent_root mapping -> fail closed to cold
    d_wt = decide_launch_route(
        [c_base],
        preloaded_files,
        preloaded_modules=(),
        parent_root=parent_root,
        candidate_root=cand_root,
    )
    assert d_wt.mode == "cold" and d_wt.reason == "preloaded_file_overlap"

    # Negative control F: separate worktree overlap via inferred module name -> fail closed to cold
    d_mod = decide_launch_route(
        [c_base],
        preloaded_files=(),
        preloaded_modules=preloaded_modules,
        candidate_root=cand_root,
    )
    assert d_mod.mode == "cold" and d_mod.reason == "preloaded_module_overlap"
    assert "pkg.base" in d_mod.overlap_modules

    # Negative control G: fenced or unhealthy -> fail closed to cold
    assert decide_launch_route((), preloaded_files, fenced=True).reason == "zygote_fenced"
    assert (
        decide_launch_route((), preloaded_files, zygote_healthy=False).reason
        == "zygote_unavailable"
    )


# ---------------------------------------------------------------------------
# 3. Live fork Zygote tests: env preservation, candidate code verification,
#    fail-closed cold fallback, and NativeHttpVllmLab + Box 2PC end-to-end
# ---------------------------------------------------------------------------


def _write_synthetic_package(root: Path, base_tag: str, hot_tag: str) -> tuple[Path, Path, Path]:
    pkg = root / "zyfixture"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    base_py = pkg / "base_mod.py"
    base_py.write_text(
        "import os\n"
        f"BASE_TAG = {base_tag!r}\n"
        "os.environ['INFERRSI_ZYGOTE_IMPORT_MUTATED'] = 'from_base_import'\n",
        encoding="utf-8",
    )
    hot_py = pkg / "hot_mod.py"
    hot_py.write_text(f"HOT_TAG = {hot_tag!r}\n", encoding="utf-8")
    runner_py = pkg / "runner_cli.py"
    runner_py.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "import zyfixture.base_mod as base_mod\n"
        "import zyfixture.hot_mod as hot_mod\n"
        "out_path = Path(sys.argv[1])\n"
        "out_path.write_text(json.dumps({\n"
        "    'pid': os.getpid(),\n"
        "    'pgid': os.getpgrp(),\n"
        "    'base_tag': base_mod.BASE_TAG,\n"
        "    'base_file': str(Path(base_mod.__file__).resolve()),\n"
        "    'hot_tag': hot_mod.HOT_TAG,\n"
        "    'hot_file': str(Path(hot_mod.__file__).resolve()),\n"
        "    'mutated_env': os.environ.get('INFERRSI_ZYGOTE_IMPORT_MUTATED'),\n"
        "    'mp_method': os.environ.get('VLLM_WORKER_MULTIPROC_METHOD'),\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return base_py, hot_py, runner_py


def _make_cold_launch(work_dir: Path, env: dict[str, str]):
    @contextmanager
    def _cold(argv: list[str], launch_number: int):
        run_dir = work_dir / f"cold-{launch_number}-{time.monotonic_ns()}"
        with supervised_service(
            argv,
            work_dir,
            env,
            run_dir,
            {"launch_number": launch_number},
        ) as domain:
            yield domain

    return _cold


@POSIX_ONLY
def test_zygote_fork_preserves_env_loads_candidate_hot_code_and_fails_closed(tmp_path: Path):
    parent_root = tmp_path / "parent_src"
    cand_root = tmp_path / "cand_src"
    p_base, p_hot, _ = _write_synthetic_package(parent_root, "base-parent", "hot-parent")
    c_base, c_hot, _ = _write_synthetic_package(cand_root, "base-cand-v2", "hot-cand-v2")

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = f"{parent_root}{os.pathsep}{SRC}"
    base_env["INFERRSI_ZYGOTE_IMPORT_MUTATED"] = "pre_import_value"

    policy = ZygotePreloadPolicy(
        base_modules=("zyfixture.base_mod",),
        excluded_prefixes=("zyfixture.hot_mod",),
        enable_forksafe_npu=False,
    )
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "campaign",
        device_id="npu-0",
        policy=policy,
        parent_root=parent_root,
        env=base_env,
        startup_timeout_seconds=30.0,
    )

    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        owner_doc = json.loads(campaign.owner_path.read_text(encoding="utf-8"))
        assert owner_doc["state"] == "active"
        assert owner_doc["zygote_pid"] == owner_doc["zygote_pgid"]
        assert str(p_base.resolve()) in campaign.preloaded_files
        assert str(p_hot.resolve()) not in campaign.preloaded_files

        # 1. Clean parent launch -> Zygote fork; preserves import-mutated env!
        out1 = tmp_path / "out1.json"
        l1 = campaign.launcher(
            cold_launch=_make_cold_launch(tmp_path, base_env),
            changed_files=(),
            base_env={"INFERRSI_ZYGOTE_IMPORT_MUTATED": "pre_import_value"},
        )
        with l1([sys.executable, "-m", "zyfixture.runner_cli", str(out1)], 1) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["process_group_id"] == proc.pid
            assert owner["zygote_route"]["mode"] == "zygote"
        assert owner["domain_empty"] is True
        res1 = json.loads(out1.read_text(encoding="utf-8"))
        assert res1["pid"] == res1["pgid"]
        assert res1["base_tag"] == "base-parent"
        assert res1["hot_tag"] == "hot-parent"
        assert res1["mutated_env"] == "from_base_import"
        assert res1["mp_method"] == "fork"

        # 2. Candidate edits hot_mod.py (NOT preloaded) -> Zygote fork loads candidate hot_mod!
        out2 = tmp_path / "out2.json"
        cand_env = {**base_env, "PYTHONPATH": f"{cand_root}{os.pathsep}{SRC}"}
        l2 = campaign.launcher(
            cold_launch=_make_cold_launch(tmp_path, cand_env),
            changed_files=[c_hot],
            candidate_root=cand_root,
            candidate_pythonpath=[cand_root],
        )
        with l2([sys.executable, "-m", "zyfixture.runner_cli", str(out2)], 2) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "zygote"
        res2 = json.loads(out2.read_text(encoding="utf-8"))
        assert res2["hot_tag"] == "hot-cand-v2"
        assert res2["hot_file"] == str(c_hot.resolve())
        assert res2["base_tag"] == "base-parent"

        # 3. Candidate edits preloaded base_mod.py -> FAIL CLOSED to cold & loads candidate base!
        out3 = tmp_path / "out3.json"
        l3 = campaign.launcher(
            cold_launch=_make_cold_launch(tmp_path, cand_env),
            changed_files=[c_base],
            candidate_root=cand_root,
            candidate_pythonpath=[cand_root],
        )
        with l3([sys.executable, "-m", "zyfixture.runner_cli", str(out3)], 3) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "cold"
            assert owner["zygote_route"]["reason"] == "preloaded_file_overlap"
        res3 = json.loads(out3.read_text(encoding="utf-8"))
        assert res3["base_tag"] == "base-cand-v2"
        assert res3["base_file"] == str(c_base.resolve())

        # 4. Unidentifiable changed file -> FAIL CLOSED to cold!
        out4 = tmp_path / "out4.json"
        l4 = campaign.launcher(
            cold_launch=_make_cold_launch(tmp_path, cand_env),
            changed_files=[cand_root / "zyfixture" / "missing_file.py"],
            candidate_root=cand_root,
        )
        with l4([sys.executable, "-m", "zyfixture.runner_cli", str(out4)], 4) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "cold"
            assert owner["zygote_route"]["reason"] == "unidentifiable_changed_files"

    assert campaign.cleanup_receipt is not None
    assert campaign.cleanup_receipt.cleanup_complete is True
    assert campaign.cleanup_receipt.consumers_empty is True
    assert campaign.cleanup_receipt.zygote_empty is True
    assert campaign.cleanup_receipt.sockets_removed is True

    # Fenced/closed campaign refuses any new launch!
    with pytest.raises(RuntimeError, match="fenced or closed"):
        with l1([sys.executable, "-m", "zyfixture.runner_cli", str(out1)], 5):
            pass


@POSIX_ONLY
def test_zygote_process_domain_drives_native_http_vllm_lab_and_box_2pc(tmp_path: Path):
    """Real fork() via ZygoteProcessDomain -> NativeHttpVllmLab -> Box install/check/close."""
    # Helper module that runs the existing test_native_http_lab stand-in when launched via -m.
    shim_dir = tmp_path / "shim"
    shim_dir.mkdir()
    (shim_dir / "zygote_http_standin.py").write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(VLLM_COMMON_TESTS)!r})\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{shim_dir}{os.pathsep}{VLLM_COMMON_TESTS}{os.pathsep}{SRC}"

    policy = ZygotePreloadPolicy(
        base_modules=("json", "http.server"),
        excluded_prefixes=("native_fixture",),
        enable_forksafe_npu=False,
    )
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "box_campaign",
        device_id="npu-0",
        policy=policy,
        env=env,
        startup_timeout_seconds=30.0,
    )

    vllm_cfg = VllmAscendConfig(
        model="fake-model",
        engine_args={
            "tensor_parallel_size": 1,
            "worker_extension_cls": "native_fixture.AscendExtension",
        },
        allowed_modules=("native_fixture",),
        allowed_targets=("native_fixture:render_token",),
        env={
            "PYTHONPATH": f"{VLLM_COMMON_TESTS}{os.pathsep}{SRC}",
            "BOX_HTTP_FIXTURE_FLAGS": json.dumps({"state_dir": str(tmp_path)}),
        },
    )

    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        # Run TWO consecutive NativeHttpVllmLab lifecycles against the same Zygote!
        for run_idx in range(2):
            launcher = campaign.launcher(
                cold_launch=_make_cold_launch(tmp_path, env),
                changed_files=(),
                executable_module_map={"fake-vllm": "zygote_http_standin"},
            )
            lab = NativeHttpVllmLab(
                vllm_cfg,
                lease_id=f"lease-{run_idx}",
                launch=launcher,
                executable="fake-vllm",
            )
            box = Box(lab, timeout=30.0)
            try:
                assert box.identity is not None
                assert lab._owner["zygote_route"]["mode"] == "zygote"
                assert lab._owner["process_group_id"] == lab._process.pid

                base_chk = box.check("generate", {"prompt": "hello", "stream": False})
                assert base_chk["code"] == "ok"
                base_tokens = base_chk["details"]["output"]["token_ids"]

                src_res = box.source("native_fixture")
                assert src_res["code"] == "ok"
                base_hash = src_res["details"]["source_hash"]
                original = src_res["details"]["source"]
                patched = original.replace("return value + 1", "return value + 10", 1)
                assert patched != original

                inst = box.install(
                    PatchSpec(
                        patch_id=f"p-{run_idx}",
                        module="native_fixture",
                        targets=("render_token",),
                        source=patched,
                        base_hash=base_hash,
                        instance_id=box.identity.instance_id,
                        generation=box.identity.generation,
                        role="worker",
                    )
                )
                assert inst["code"] == "ok"

                chk = box.check("generate", {"prompt": "hello", "stream": False})
                assert chk["code"] == "ok"
                assert chk["details"]["output"]["token_ids"] != base_tokens
                assert chk["details"]["witnesses"]["native_fixture:render_token"]["hit"] is True

                uninst = box.uninstall(f"p-{run_idx}")
                assert uninst["code"] == "ok"
                assert box.reset()["code"] == "ok"
                restored_chk = box.check("generate", {"prompt": "hello", "stream": False})
                assert restored_chk["code"] == "ok"
                assert restored_chk["details"]["output"]["token_ids"] == base_tokens
            finally:
                box.close()
            assert lab.cleanup_proof is not None
            assert lab.cleanup_proof["domain_empty"] is True

    assert campaign.cleanup_receipt is not None
    assert campaign.cleanup_receipt.cleanup_complete is True


# ---------------------------------------------------------------------------
# 4. Crash recovery (SIGKILL during resident alloc, active candidate, handoff),
#    DeviceLease quarantine, idempotent double recovery, and campaign isolation
# ---------------------------------------------------------------------------


def _spawn_owner_script(script: str, cwd: Path) -> subprocess.Popen[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{SRC}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return subprocess.Popen(
        [sys.executable, "-c", script],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_json_file(path: Path, timeout_s: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


@POSIX_ONLY
def test_sigkill_crash_recovery_double_reconcile_quarantine_and_isolation(tmp_path: Path):
    lease_dir = tmp_path / "leases"
    lease = DeviceLease(lease_dir)

    # Start an UNRELATED live Campaign B on npu-1 as an isolation control.
    camp_b_cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "campaign_b",
        device_id="npu-1",
        physical_devices=(1,),
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    with lease.guard("npu-1") as proof_b, ZygoteCampaign(
        camp_b_cfg, hbm_probe=_fake_hbm_probe
    ) as camp_b:
        camp_b_pid = camp_b._proc.pid
        assert camp_b.is_healthy()

        # --- Transition A & B: SIGKILL owner holding DeviceLease + active consumer with grandchild
        camp_a_dir = tmp_path / "campaign_a"
        marker_a = tmp_path / "owner_a_ready.json"
        sleeper_dir = tmp_path / "sleeper_mod"
        sleeper_dir.mkdir()
        (sleeper_dir / "hold_consumer.py").write_text(
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)'])\n"
            "time.sleep(300)\n",
            encoding="utf-8",
        )
        owner_script = f"""
import json, os, sys, time
from pathlib import Path
from inferrsi.box.repos.vllm_ascend import (
    ZygoteCampaign, ZygoteCampaignConfig, ZygotePreloadPolicy,
)
from inferrsi.harness.executor.device_lease import DeviceLease

lease = DeviceLease(Path({str(lease_dir)!r}))
env = dict(os.environ)
env['PYTHONPATH'] = {f'{sleeper_dir}{os.pathsep}{SRC}'!r}
cfg = ZygoteCampaignConfig(
    campaign_dir=Path({str(camp_a_dir)!r}),
    device_id='npu-0',
    physical_devices=(0,),
    policy=ZygotePreloadPolicy(base_modules=('json',), enable_forksafe_npu=False),
    env=env,
    use_watchdog_pipe=False,  # Keep resident Zygote alive after owner SIGKILL to test reconcile!
    startup_timeout_seconds=30.0,
)
with lease.guard('npu-0'):
    camp = ZygoteCampaign(cfg, hbm_probe=lambda devs: {{str(devs[0]): 4750.0}})
    camp.start()
    launcher = camp.launcher(cold_launch=lambda *a, **k: None, changed_files=())
    with launcher([sys.executable, '-m', 'hold_consumer'], 1) as (proc, owner):
        Path({str(marker_a)!r}).write_text(json.dumps({{
            'owner_pid': os.getpid(),
            'zygote_pgid': camp._proc.pid,
            'consumer_pgid': proc.pid,
            'socket_path': str(camp.socket_path),
        }}), encoding='utf-8')
        time.sleep(300)
"""
        owner_proc = _spawn_owner_script(owner_script, tmp_path)
        info_a = _wait_json_file(marker_a, timeout_s=25.0)
        # Hard-kill owner while resident Zygote AND consumer+grandchild are live!
        os.kill(owner_proc.pid, signal.SIGKILL)
        owner_proc.wait(timeout=10)

        # Device npu-0 MUST be quarantined and refused for any new acquire!
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")

        # Incomplete HBM evidence keeps device quarantined!
        bad_receipt = reconcile_campaign(
            camp_a_dir,
            hbm_probe=lambda devs: {str(devs[0]): 9999.0},
            hbm_timeout_seconds=0.3,
        )
        assert bad_receipt.cleanup_complete is False
        assert bad_receipt.hbm_verified is False
        assert bad_receipt.quarantine_reason is not None
        assert bad_receipt.consumers_empty is True
        assert bad_receipt.zygote_empty is True
        assert bad_receipt.sockets_removed is True
        with pytest.raises(LeaseError, match="quarantined"):
            lease.acquire("npu-0")

        # Run recovery TWICE with clean HBM -> idempotent & complete!
        good_r1 = reconcile_campaign(camp_a_dir, hbm_probe=lambda devs: {str(devs[0]): 4760.0})
        good_r2 = reconcile_campaign(camp_a_dir, hbm_probe=lambda devs: {str(devs[0]): 4760.0})
        for receipt in (good_r1, good_r2):
            assert receipt.cleanup_complete is True
            assert receipt.fenced is True
            assert receipt.consumers_empty is True
            assert receipt.zygote_empty is True
            assert receipt.sockets_removed is True
            assert receipt.hbm_verified is True

        # Verify old PGIDs are genuinely gone and socket removed.
        for dead_pgid in (info_a["zygote_pgid"], info_a["consumer_pgid"]):
            with pytest.raises(ProcessLookupError):
                os.killpg(dead_pgid, 0)
        assert not Path(info_a["socket_path"]).exists()

        # Release quarantine ONLY after verified receipt, then cold acquire succeeds!
        lease._marker("npu-0").unlink()
        with lease.guard("npu-0") as cold_proof:
            cold_proof.confirm_cleanup()

        # Isolation control: Campaign B on npu-1 is 100% intact and healthy!
        assert camp_b._proc.pid == camp_b_pid
        assert camp_b.is_healthy()
        ping_b = zygote_rpc(camp_b.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping_b["ok"] is True and ping_b["pid"] == camp_b_pid

        b_receipt = camp_b.close()
        assert b_receipt.cleanup_complete is True
        proof_b.confirm_cleanup()


@POSIX_ONLY
def test_sigkill_during_generation_handoff_reaps_both_generations(tmp_path: Path):
    """SIGKILL owner mid-promote() while BOTH G1 and G2 are live -> reconcile cleans both."""
    camp_dir = tmp_path / "handoff_camp"
    marker = tmp_path / "handoff_live.json"
    handoff_script = f"""
import json, os, time
from pathlib import Path
from inferrsi.box.repos.vllm_ascend import (
    ZygoteCampaign, ZygoteCampaignConfig, ZygotePreloadPolicy,
)

cfg = ZygoteCampaignConfig(
    campaign_dir=Path({str(camp_dir)!r}),
    device_id='npu-0',
    policy=ZygotePreloadPolicy(base_modules=('json',), enable_forksafe_npu=False),
    use_watchdog_pipe=False,
    startup_timeout_seconds=30.0,
)
camp = ZygoteCampaign(cfg, hbm_probe=lambda devs: {{str(d): 4750.0 for d in devs}})
camp.start()

def pause_mid_handoff(info):
    Path({str(marker)!r}).write_text(json.dumps(info), encoding='utf-8')
    time.sleep(300)

camp.promote(before_switch_hook=pause_mid_handoff)
"""
    proc = _spawn_owner_script(handoff_script, tmp_path)
    info = _wait_json_file(marker, timeout_s=25.0)
    assert info["old_zygote_pgid"] != info["new_zygote_pgid"]

    # Both G1 and G2 are alive right now; SIGKILL the owner!
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)

    receipt = reconcile_campaign(camp_dir, hbm_probe=_fake_hbm_probe)
    assert receipt.cleanup_complete is True
    assert receipt.zygote_empty is True
    assert receipt.sockets_removed is True
    assert receipt.hbm_verified is True
    for pgid in (info["old_zygote_pgid"], info["new_zygote_pgid"]):
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)


@POSIX_ONLY
def test_watchdog_pipe_auto_reaps_zygote_and_consumer_on_owner_sigkill(tmp_path: Path):
    """Default use_watchdog_pipe=True auto-fences and reaps Zygote+consumer on owner SIGKILL."""
    camp_dir = tmp_path / "watchdog_camp"
    marker = tmp_path / "watchdog_ready.json"
    sleeper_dir = tmp_path / "wd_sleeper"
    sleeper_dir.mkdir()
    (sleeper_dir / "wd_consumer.py").write_text("import time; time.sleep(300)\n", encoding="utf-8")

    wd_script = f"""
import json, os, sys, time
from pathlib import Path
from inferrsi.box.repos.vllm_ascend import (
    ZygoteCampaign, ZygoteCampaignConfig, ZygotePreloadPolicy,
)

env = dict(os.environ)
env['PYTHONPATH'] = {f'{sleeper_dir}{os.pathsep}{SRC}'!r}
cfg = ZygoteCampaignConfig(
    campaign_dir=Path({str(camp_dir)!r}),
    device_id='npu-0',
    policy=ZygotePreloadPolicy(base_modules=('json',), enable_forksafe_npu=False),
    env=env,
    use_watchdog_pipe=True,
    startup_timeout_seconds=30.0,
)
camp = ZygoteCampaign(cfg, hbm_probe=lambda devs: {{str(d): 4750.0 for d in devs}})
camp.start()
launcher = camp.launcher(cold_launch=lambda *a, **k: None, changed_files=())
with launcher([sys.executable, '-m', 'wd_consumer'], 1) as (proc, _owner):
    Path({str(marker)!r}).write_text(json.dumps({{
        'zygote_pgid': camp._proc.pid,
        'consumer_pgid': proc.pid,
        'socket_path': str(camp.socket_path),
    }}), encoding='utf-8')
    time.sleep(300)
"""
    owner = _spawn_owner_script(wd_script, tmp_path)
    info = _wait_json_file(marker, timeout_s=25.0)
    os.kill(owner.pid, signal.SIGKILL)
    owner.wait(timeout=10)

    # Without calling reconcile_campaign yet, watchdog pipe EOF should auto-terminate both!
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        z_dead = False
        c_dead = False
        try:
            os.killpg(info["zygote_pgid"], 0)
        except ProcessLookupError:
            z_dead = True
        try:
            os.killpg(info["consumer_pgid"], 0)
        except ProcessLookupError:
            c_dead = True
        if z_dead and c_dead and not Path(info["socket_path"]).exists():
            break
        time.sleep(0.05)
    else:
        pytest.fail("Watchdog pipe did not auto-reap Zygote and consumer on owner SIGKILL")


# ---------------------------------------------------------------------------
# 5. Targeted regression tests for strict HBM evidence, fail-closed defaults,
#    promote() import rebinding, ownership preservation, PGID-reuse safety,
#    lost spawn ACK reconciliation, child guard uninstall, and Windows import
# ---------------------------------------------------------------------------


def test_vllm_ascend_package_imports_without_fcntl():
    """Importing vllm_ascend must succeed on non-POSIX hosts lacking stdlib fcntl."""
    script = f"""
import sys
sys.path.insert(0, {str(SRC)!r})

class _BlockFcntl:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'fcntl':
            raise ModuleNotFoundError("No module named 'fcntl'")
        return None

sys.modules.pop('fcntl', None)
sys.meta_path.insert(0, _BlockFcntl())

import inferrsi.box.repos.vllm_ascend as mod
import inferrsi.box.repos.vllm_ascend.zygote as zmod
import inferrsi.box.repos.vllm_ascend.zygote_campaign as cmod
assert mod.VllmAscendConfig is not None
assert mod.ZygoteCampaign is cmod.ZygoteCampaign
assert zmod.AscendZygoteServer is not None
assert cmod.fcntl is None
assert zmod.fcntl is None
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@POSIX_ONLY
def test_hbm_probe_required_and_incomplete_hbm_keeps_quarantine(tmp_path: Path):
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "hbm_camp",
        device_id="npu-0",
        physical_devices=(0,),
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    # 1. Missing, empty, or non-finite baseline HBM fails closed before launching.
    with pytest.raises(ValueError, match="requires hbm_probe"):
        ZygoteCampaign(cfg, hbm_probe=None).start()
    with pytest.raises(RuntimeError, match="Pre-campaign HBM baseline check failed"):
        ZygoteCampaign(cfg, hbm_probe=lambda _devs: {}).start()
    with pytest.raises(RuntimeError, match="Pre-campaign HBM baseline check failed"):
        ZygoteCampaign(cfg, hbm_probe=lambda _devs: {"0": float("nan")}).start()

    # 2. Start validly, then omit hbm_probe during reconcile -> stays quarantined!
    camp = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp.start()
    try:
        r_no_probe = reconcile_campaign(
            cfg.campaign_dir, hbm_probe=None, reap_hook=camp._reap_owned_procs
        )
        assert r_no_probe.hbm_verified is False
        assert r_no_probe.cleanup_complete is False
        assert r_no_probe.quarantine_reason is not None
        owner_doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        assert owner_doc["state"] == "quarantined"

        # 3. Non-finite post-cleanup reading keeps quarantine.
        r_inf = reconcile_campaign(
            cfg.campaign_dir,
            hbm_probe=lambda _devs: {"0": float("inf")},
            hbm_timeout_seconds=0.2,
            reap_hook=camp._reap_owned_procs,
        )
        assert r_inf.hbm_verified is False
        assert r_inf.cleanup_complete is False

        # 4. Empty baseline in persisted record fails closed even with a healthy probe.
        saved_baseline = owner_doc["baseline_hbm_mb"]
        owner_doc["baseline_hbm_mb"] = {}
        camp.owner_path.write_text(json.dumps(owner_doc), encoding="utf-8")
        r_empty_base = reconcile_campaign(
            cfg.campaign_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp._reap_owned_procs
        )
        assert r_empty_base.hbm_verified is False
        assert r_empty_base.cleanup_complete is False

        # 5. Restoring valid baseline + finite probe completes cleanup cleanly.
        owner_doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        owner_doc["baseline_hbm_mb"] = saved_baseline
        camp.owner_path.write_text(json.dumps(owner_doc), encoding="utf-8")
        r_ok = reconcile_campaign(
            cfg.campaign_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp._reap_owned_procs
        )
        assert r_ok.hbm_verified is True
        assert r_ok.cleanup_complete is True
    finally:
        camp.close()


@POSIX_ONLY
def test_launcher_defaults_changed_files_none_to_cold_spawn(tmp_path: Path):
    parent_root = tmp_path / "p_src"
    cand_root = tmp_path / "c_src"
    _write_synthetic_package(parent_root, "base-p", "hot-p")
    _write_synthetic_package(cand_root, "base-c", "hot-c")

    env = {**os.environ, "PYTHONPATH": f"{parent_root}{os.pathsep}{SRC}"}
    cand_env = {**os.environ, "PYTHONPATH": f"{cand_root}{os.pathsep}{SRC}"}
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "default_cold",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("zyfixture.base_mod",),
            excluded_prefixes=("zyfixture.hot_mod",),
            enable_forksafe_npu=False,
        ),
        parent_root=parent_root,
        env=env,
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        domain = campaign.launcher(
            cold_launch=_make_cold_launch(tmp_path, cand_env),
            candidate_root=cand_root,
        )
        assert isinstance(domain, ZygoteProcessDomain)
        assert domain.changed_files is None
        out = tmp_path / "out_default_cold.json"
        with domain([sys.executable, "-m", "zyfixture.runner_cli", str(out)], 1) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "cold"
            assert owner["zygote_route"]["reason"] == "changed_files_unspecified"
        res = json.loads(out.read_text(encoding="utf-8"))
        assert res["base_tag"] == "base-c"


@POSIX_ONLY
def test_promote_rebinds_pythonpath_to_new_parent_checkout(tmp_path: Path):
    parent_a = tmp_path / "parent_a"
    parent_b = tmp_path / "parent_b"
    parent_c = tmp_path / "parent_c"
    pa_base, _, _ = _write_synthetic_package(parent_a, "base-A", "hot-A")
    pb_base, _, _ = _write_synthetic_package(parent_b, "base-B", "hot-B")
    pc_base, _, _ = _write_synthetic_package(parent_c, "base-C", "hot-C")

    env = {**os.environ, "PYTHONPATH": f"{parent_a}{os.pathsep}{SRC}"}
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "promote_camp",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("zyfixture.base_mod",),
            excluded_prefixes=("zyfixture.hot_mod",),
            enable_forksafe_npu=False,
        ),
        parent_root=parent_a,
        env=env,
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        assert str(pa_base.resolve()) in campaign.preloaded_files

        out_a = tmp_path / "out_a.json"
        la = campaign.launcher(cold_launch=_make_cold_launch(tmp_path, env), changed_files=())
        with la([sys.executable, "-m", "zyfixture.runner_cli", str(out_a)], 1) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "zygote"
        assert json.loads(out_a.read_text(encoding="utf-8"))["base_tag"] == "base-A"

        # Promote A -> B: new Zygote must preload parent_b, not parent_a!
        campaign.promote(parent_b)
        assert str(pb_base.resolve()) in campaign.preloaded_files
        assert str(pa_base.resolve()) not in campaign.preloaded_files

        out_b = tmp_path / "out_b.json"
        lb = campaign.launcher(cold_launch=_make_cold_launch(tmp_path, env), changed_files=())
        with lb([sys.executable, "-m", "zyfixture.runner_cli", str(out_b)], 2) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "zygote"
        res_b = json.loads(out_b.read_text(encoding="utf-8"))
        assert res_b["base_tag"] == "base-B"
        assert res_b["base_file"] == str(pb_base.resolve())
        assert res_b["hot_tag"] == "hot-B"

        # Promote B -> C: parent_a from initial config.env must stay stripped!
        campaign.promote(parent_c)
        assert str(pc_base.resolve()) in campaign.preloaded_files
        assert str(pb_base.resolve()) not in campaign.preloaded_files
        assert str(pa_base.resolve()) not in campaign.preloaded_files

        out_c = tmp_path / "out_c.json"
        lc = campaign.launcher(cold_launch=_make_cold_launch(tmp_path, env), changed_files=())
        with lc([sys.executable, "-m", "zyfixture.runner_cli", str(out_c)], 3) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "zygote"
        res_c = json.loads(out_c.read_text(encoding="utf-8"))
        assert res_c["base_tag"] == "base-C"
        assert res_c["base_file"] == str(pc_base.resolve())


@POSIX_ONLY
def test_start_refuses_to_clobber_uncleaned_campaign_record(tmp_path: Path):
    camp_dir = tmp_path / "reused_dir"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp1 = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp1.start()
    try:
        orig_record = json.loads(camp1.owner_path.read_text(encoding="utf-8"))
        # Starting a fresh campaign on an active directory must refuse without clobbering!
        camp2 = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
        with pytest.raises(RuntimeError, match="not cleanly reconciled"):
            camp2.start()
        assert json.loads(camp1.owner_path.read_text(encoding="utf-8")) == orig_record

        # Incomplete reconciliation leaves quarantined state; start() must still refuse!
        r_bad = reconcile_campaign(
            camp_dir, hbm_probe=None, reap_hook=camp1._reap_owned_procs
        )
        assert r_bad.cleanup_complete is False
        quarantined_record = json.loads(camp1.owner_path.read_text(encoding="utf-8"))
        assert quarantined_record["state"] == "quarantined"
        camp3 = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
        with pytest.raises(RuntimeError, match="not cleanly reconciled"):
            camp3.start()
        assert json.loads(camp1.owner_path.read_text(encoding="utf-8")) == quarantined_record
    finally:
        r_good = reconcile_campaign(
            camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp1._reap_owned_procs
        )
        assert r_good.cleanup_complete is True

    # After verified cleanup_complete=True, starting a new campaign succeeds cleanly.
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp4:
        assert camp4.is_healthy()
    assert camp4.cleanup_receipt is not None and camp4.cleanup_receipt.cleanup_complete is True


@POSIX_ONLY
def test_reconcile_is_safe_across_pgid_reuse_and_completed_replay(tmp_path: Path):
    camp_dir = tmp_path / "reuse_camp"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp:
        assert camp.is_healthy()
    assert camp.cleanup_receipt is not None and camp.cleanup_receipt.cleanup_complete is True

    # Completed record cleared all live PGIDs; replay short-circuits cleanly.
    cleaned_doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
    assert cleaned_doc["state"] == "cleaned"
    assert cleaned_doc["zygote_pgid"] is None
    assert cleaned_doc["consumer_pgids"] == []
    replay = reconcile_campaign(camp_dir, hbm_probe=None)
    assert replay.cleanup_complete is True

    if sys.platform != "linux":
        return

    # On Linux, simulate an unrelated process reusing an old campaign's recorded PGID
    # with different durable /proc/<pid>/stat start_ticks during incomplete recovery.
    unrelated = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        start_new_session=True,
    )
    try:
        real_ticks = zygote_campaign_mod._read_start_ticks(unrelated.pid)
        assert real_ticks is not None
        stale_ticks = max(1, real_ticks - 100)
        quarantined = dict(cleaned_doc)
        quarantined["state"] = "quarantined"
        quarantined["zygote_pid"] = unrelated.pid
        quarantined["zygote_pgid"] = unrelated.pid
        quarantined["zygote_start_ticks"] = stale_ticks
        quarantined["consumer_pgids"] = [unrelated.pid]
        quarantined["consumer_identities"] = {str(unrelated.pid): stale_ticks}
        quarantined["last_cleanup_receipt"] = None
        camp.owner_path.write_text(json.dumps(quarantined), encoding="utf-8")

        receipt = reconcile_campaign(camp_dir, hbm_probe=_fake_hbm_probe)
        assert receipt.cleanup_complete is True
        assert receipt.zygote_empty is True
        assert receipt.consumers_empty is True
        # The unrelated process with mismatched start_ticks MUST remain alive!
        assert unrelated.poll() is None
        os.kill(unrelated.pid, 0)
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=10)


@POSIX_ONLY
def test_lost_spawn_ack_reconciles_forked_child_or_fences_without_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sleeper_dir = tmp_path / "lost_ack_mod"
    sleeper_dir.mkdir()
    pid_file = tmp_path / "forked_child.json"
    (sleeper_dir / "hold_lost.py").write_text(
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp()}), "
        "encoding='utf-8')\n"
        "time.sleep(120)\n",
        encoding="utf-8",
    )
    (sleeper_dir / "fast_cold.py").write_text("import sys\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": f"{sleeper_dir}{os.pathsep}{SRC}"}

    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "lost_ack_camp",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        startup_timeout_seconds=30.0,
    )
    real_rpc = zygote_campaign_mod.zygote_rpc

    # Case A: Server DID fork, ACK lost -> reconcile queries spawn_status & drains before cold!
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        forked_info: dict[str, int] = {}

        def _drop_spawn_ack(sock, payload, timeout_s=30.0):
            resp = real_rpc(sock, payload, timeout_s=timeout_s)
            if payload.get("cmd") == "spawn":
                forked_info["pid"] = int(resp["pid"])
                forked_info["pgid"] = int(resp["pgid"])
                raise TimeoutError("simulated lost spawn ACK after server forked")
            return resp

        monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", _drop_spawn_ack)

        overlap_observed = {"forked_alive_at_cold_start": None}
        base_cold = _make_cold_launch(tmp_path, env)

        @contextmanager
        def _checking_cold(_argv: list[str], launch_number: int):
            pgid = forked_info["pgid"]
            try:
                os.killpg(pgid, 0)
                overlap_observed["forked_alive_at_cold_start"] = True
            except ProcessLookupError:
                overlap_observed["forked_alive_at_cold_start"] = False
            with base_cold([sys.executable, "-m", "fast_cold"], launch_number) as dom:
                yield dom

        launcher = campaign.launcher(cold_launch=_checking_cold, changed_files=())
        with launcher([sys.executable, "-m", "hold_lost", str(pid_file)], 1) as (proc, owner):
            assert proc.wait(timeout=15) == 0
            assert owner["zygote_route"]["mode"] == "cold"
            assert owner["zygote_route"]["reason"] == "zygote_lost_ack_drained"

        assert "pgid" in forked_info
        assert overlap_observed["forked_alive_at_cold_start"] is False
        monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", real_rpc)
        assert campaign.is_healthy()

    # Case B: Lost ACK AND spawn_status unreachable -> fence & raise, NEVER launch cold!
    cfg_b = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "lost_ack_unreachable",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        startup_timeout_seconds=30.0,
    )
    camp_b = ZygoteCampaign(cfg_b, hbm_probe=_fake_hbm_probe)
    camp_b.start()
    cold_calls = {"count": 0}

    @contextmanager
    def _forbidden_cold(argv: list[str], launch_number: int):
        cold_calls["count"] += 1
        with _make_cold_launch(tmp_path, env)(argv, launch_number) as dom:
            yield dom

    def _fail_spawn_and_status(sock, payload, timeout_s=30.0):
        cmd = payload.get("cmd")
        if cmd == "spawn":
            # Let server fork so we also verify fencing reaps the orphaned child!
            real_rpc(sock, payload, timeout_s=timeout_s)
            raise TimeoutError("simulated lost spawn ACK")
        if cmd == "spawn_status":
            raise ConnectionRefusedError("simulated unreachable server on spawn_status")
        return real_rpc(sock, payload, timeout_s=timeout_s)

    monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", _fail_spawn_and_status)
    try:
        launcher_b = camp_b.launcher(cold_launch=_forbidden_cold, changed_files=())
        with pytest.raises(RuntimeError, match="server unreachable"):
            with launcher_b([sys.executable, "-m", "hold_lost", str(pid_file)], 1):
                pass
        assert cold_calls["count"] == 0
        assert camp_b.is_fenced() is True
        assert camp_b.cleanup_receipt is not None
        assert camp_b.cleanup_receipt.cleanup_complete is True
    finally:
        monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", real_rpc)


@POSIX_ONLY
def test_forked_child_uninstalls_forksafe_guards_while_parent_stays_guarded(tmp_path: Path):
    """Parent keeps forksafe guards during preload; child restores native torch.npu on fork."""
    fake_pkg = tmp_path / "fake_npu_env"
    (fake_pkg / "torch").mkdir(parents=True)
    (fake_pkg / "torch" / "__init__.py").write_text(
        "from types import SimpleNamespace\n"
        "NATIVE_CALLS = {'count': 0, 'cur': 0, 'props': 0, 'name': 0}\n"
        "class _Utils:\n"
        "    @staticmethod\n"
        "    def current_device():\n"
        "        NATIVE_CALLS['cur'] += 1\n"
        "        return 0\n"
        "class _Npu:\n"
        "    utils = _Utils()\n"
        "    @staticmethod\n"
        "    def is_initialized():\n"
        "        return False\n"
        "    @staticmethod\n"
        "    def device_count():\n"
        "        NATIVE_CALLS['count'] += 1\n"
        "        return 1\n"
        "    @staticmethod\n"
        "    def current_device():\n"
        "        NATIVE_CALLS['cur'] += 1\n"
        "        return 0\n"
        "    @staticmethod\n"
        "    def get_device_properties(device=None):\n"
        "        NATIVE_CALLS['props'] += 1\n"
        "        return SimpleNamespace(name='RealNativeNPU', cube_core_num=99)\n"
        "    @staticmethod\n"
        "    def get_device_name(device=None):\n"
        "        NATIVE_CALLS['name'] += 1\n"
        "        return 'RealNativeNPU'\n"
        "npu = _Npu()\n",
        encoding="utf-8",
    )
    (fake_pkg / "fake_preload_base.py").write_text(
        "import torch\n"
        "PRELOAD_NAME = torch.npu.get_device_name(0)\n"
        "PRELOAD_CUR = torch.npu.current_device()\n"
        "PRELOAD_COUNT = torch.npu.device_count()\n",
        encoding="utf-8",
    )
    (fake_pkg / "child_npu_probe.py").write_text(
        "import json, sys, torch\n"
        "from pathlib import Path\n"
        "import fake_preload_base\n"
        "child_name = torch.npu.get_device_name(0)\n"
        "child_cur = torch.npu.current_device()\n"
        "child_prop = torch.npu.get_device_properties(0).name\n"
        "Path(sys.argv[1]).write_text(json.dumps({\n"
        "    'preload_name': fake_preload_base.PRELOAD_NAME,\n"
        "    'child_name': child_name,\n"
        "    'child_cur': child_cur,\n"
        "    'child_prop': child_prop,\n"
        "    'native_calls': dict(torch.NATIVE_CALLS),\n"
        "}), encoding='utf-8')\n",
        encoding="utf-8",
    )

    env = {**os.environ, "PYTHONPATH": f"{fake_pkg}{os.pathsep}{SRC}"}
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "guard_uninstall_camp",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("fake_preload_base",),
            excluded_prefixes=("child_npu_probe",),
            enable_forksafe_npu=True,
        ),
        env=env,
        probed_npu={
            "count": 1,
            "props": [{"device_name": "ProbedNPU", "cube_core_num": 32}],
        },
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as campaign:
        ping1 = zygote_rpc(campaign.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping1["npu_initialized"] is False
        assert ping1["guard_counts"]["get_device_name"] >= 1
        assert ping1["guard_counts"]["current_device"] >= 1

        # Fork two consecutive children: both must call NATIVE torch.npu before NPU init,
        # while the parent keeps its forksafe guards intact across forks!
        for idx in (1, 2):
            out = tmp_path / f"child_guard_{idx}.json"
            launcher = campaign.launcher(
                cold_launch=_make_cold_launch(tmp_path, env),
                changed_files=(),
            )
            with launcher(
                [sys.executable, "-m", "child_npu_probe", str(out)], idx
            ) as (proc, owner):
                assert proc.wait(timeout=15) == 0
                assert owner["zygote_route"]["mode"] == "zygote"
            res = json.loads(out.read_text(encoding="utf-8"))
            assert res["preload_name"] == "ProbedNPU"
            assert res["child_name"] == "RealNativeNPU"
            assert res["child_prop"] == "RealNativeNPU"
            assert res["native_calls"]["name"] == 1
            assert res["native_calls"]["cur"] == 1
            assert res["native_calls"]["props"] == 1

        ping2 = zygote_rpc(campaign.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping2["npu_initialized"] is False
        assert ping2["guard_counts"] == ping1["guard_counts"]


# ---------------------------------------------------------------------------
# 6. Regression tests for tolerance validation, PermissionError PGID safety,
#    lost-ack drain fencing & history eviction, startup/recovery serialization,
#    failed promote drain retention, receipt replay repair, and relative paths
# ---------------------------------------------------------------------------


def test_non_finite_hbm_tolerance_and_timeouts_fail_closed(tmp_path: Path):
    """NaN, +/-inf, negative, or bool tolerances must never pass config or recovery checks."""
    for bad_tol in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(ValueError, match="hbm_tolerance_mb"):
            ZygoteCampaignConfig(
                campaign_dir=tmp_path / "bad_tol",
                device_id="npu-0",
                hbm_tolerance_mb=bad_tol,  # type: ignore[arg-type]
            ).validate()

    for bad_timeout in (float("nan"), float("inf"), 0.0, -5.0, False):
        with pytest.raises(ValueError, match="hbm_timeout_seconds"):
            ZygoteCampaignConfig(
                campaign_dir=tmp_path / "bad_to",
                device_id="npu-0",
                hbm_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            ).validate()

    # Even with a 12 MB baseline and a 7000 MB post reading, non-finite tolerance fails closed!
    for bad_tol in (float("nan"), float("inf"), -10.0):
        post, ok, reason = zygote_campaign_mod._check_hbm_baseline(
            lambda _devs: {"0": 7000.0},
            (0,),
            {"0": 12.0},
            bad_tol,
            1.0,
        )
        assert post is None
        assert ok is False
        assert reason is not None and "hbm_tolerance_mb" in reason

    # reconcile_campaign() rejects non-finite tolerance overrides up front.
    for bad_tol in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="hbm_tolerance_mb"):
            reconcile_campaign(
                tmp_path / "nonexistent",
                hbm_probe=lambda _devs: {"0": 7000.0},
                hbm_tolerance_mb=bad_tol,
            )


@POSIX_ONLY
def test_pgid_probe_permission_error_with_absent_leader_stays_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """PermissionError on killpg must NOT treat absent leader as an empty process group."""
    monkeypatch.setattr(zygote_campaign_mod, "_live_pgid_members_linux", lambda *_a, **_k: None)
    monkeypatch.setattr(zygote_campaign_mod, "_pgid_reused_by_other_linux", lambda *_a, **_k: False)

    def _raise_eperm(_pgid: int, _sig: int) -> None:
        raise PermissionError("EPERM on group probe")

    def _raise_esrch(_pid: int, _sig: int) -> None:
        raise ProcessLookupError("leader gone, descendants unknown")

    monkeypatch.setattr(os, "killpg", _raise_eperm)
    monkeypatch.setattr(os, "kill", _raise_esrch)

    assert zygote_campaign_mod._pgid_is_empty(424242) is None

    # Full reconcile_campaign must keep the group in remaining_consumer_pgids and quarantined!
    camp_dir = tmp_path / "eperm_camp"
    camp_dir.mkdir()
    owner_doc = {
        "schema_version": 2,
        "campaign_id": "zc-eperm",
        "device_id": "npu-0",
        "physical_devices": [0],
        "generation": "gen-eperm",
        "socket_path": None,
        "zygote_pid": None,
        "zygote_pgid": None,
        "zygote_start_ticks": None,
        "consumer_pgids": [424242],
        "consumer_identities": {},
        "shm_paths": [],
        "pending_generation": None,
        "retired_generations": [],
        "baseline_hbm_mb": {"0": 4750.0},
        "hbm_tolerance_mb": 128.0,
        "hbm_timeout_seconds": 1.0,
        "state": "active",
    }
    (camp_dir / zygote_campaign_mod.OWNER_RECORD_FILE).write_text(
        json.dumps(owner_doc), encoding="utf-8"
    )
    receipt = reconcile_campaign(camp_dir, hbm_probe=_fake_hbm_probe, drain_seconds=0.2)
    assert receipt.consumers_empty is False
    assert 424242 in receipt.remaining_consumer_pgids
    assert receipt.cleanup_complete is False
    assert receipt.quarantine_reason is not None


@POSIX_ONLY
def test_lost_spawn_ack_fences_on_drain_failure_and_on_evicted_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    sleeper_dir = tmp_path / "lost_ack_edge_mod"
    sleeper_dir.mkdir()
    (sleeper_dir / "fast_child.py").write_text("import sys\n", encoding="utf-8")
    (sleeper_dir / "hold_child.py").write_text("import time; time.sleep(120)\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": f"{sleeper_dir}{os.pathsep}{SRC}"}
    real_rpc = zygote_campaign_mod.zygote_rpc
    real_drain = zygote_campaign_mod._terminate_and_drain_pgid

    # Case 1: Lost ACK finds child, drain fails -> MUST fence campaign so later launches fail!
    cfg1 = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "lost_drain_fail",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        startup_timeout_seconds=30.0,
    )
    camp1 = ZygoteCampaign(cfg1, hbm_probe=_fake_hbm_probe)
    camp1.start()
    forked_pgid: list[int] = []

    def _drop_ack_once(sock, payload, timeout_s=30.0):
        resp = real_rpc(sock, payload, timeout_s=timeout_s)
        if payload.get("cmd") == "spawn":
            forked_pgid.append(int(resp["pgid"]))
            raise TimeoutError("simulated lost ACK")
        return resp

    drain_calls = {"count": 0}

    def _fail_first_drain(pgid, **kwargs):
        if forked_pgid and pgid == forked_pgid[0] and drain_calls["count"] == 0:
            drain_calls["count"] += 1
            return False
        return real_drain(pgid, **kwargs)

    monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", _drop_ack_once)
    monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", _fail_first_drain)
    cold_calls = {"count": 0}

    @contextmanager
    def _count_cold(argv: list[str], launch_number: int):
        cold_calls["count"] += 1
        with _make_cold_launch(tmp_path, env)(argv, launch_number) as dom:
            yield dom

    try:
        launcher1 = camp1.launcher(cold_launch=_count_cold, changed_files=())
        with pytest.raises(RuntimeError, match="drain failed; fenced campaign"):
            with launcher1([sys.executable, "-m", "hold_child"], 1):
                pass
        assert cold_calls["count"] == 0
        assert camp1.is_fenced() is True
        owner_after = json.loads(camp1.owner_path.read_text(encoding="utf-8"))
        assert owner_after["state"] in {"fenced", "cleaned", "quarantined"}
        # Subsequent launch on the fenced campaign MUST be refused!
        with pytest.raises(RuntimeError, match="fenced or closed"):
            with launcher1([sys.executable, "-m", "fast_child"], 2):
                pass
    finally:
        monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", real_rpc)
        monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", real_drain)
        camp1.close()

    # Case 2: Evicted spawn history vs confirmed unstarted request!
    cfg2 = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "lost_evicted",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        env=env,
        max_spawn_history=2,
        startup_timeout_seconds=30.0,
    )
    camp2 = ZygoteCampaign(cfg2, hbm_probe=_fake_hbm_probe)
    camp2.start()
    try:
        # Execute 3 real launches so seq=1 is evicted (max_spawn_history=2 keeps seq 2, 3).
        launcher2 = camp2.launcher(cold_launch=_make_cold_launch(tmp_path, env), changed_files=())
        for idx in (1, 2, 3):
            with launcher2([sys.executable, "-m", "fast_child"], idx) as (proc, _owner):
                assert proc.wait(timeout=15) == 0

        # Querying an evicted sequence (seq=1) reports evicted_unknown; newer unstarted (seq=99)
        # reports confirmed not_found!
        st_evicted = real_rpc(
            camp2.socket_path,
            {"cmd": "spawn_status", "request_id": "stale-evicted-req", "spawn_seq": 1},
            timeout_s=5.0,
        )
        assert st_evicted["ok"] is True
        assert st_evicted["found"] is False
        assert st_evicted["evicted"] is True
        assert st_evicted["status"] == "evicted_unknown"

        st_unstarted = real_rpc(
            camp2.socket_path,
            {"cmd": "spawn_status", "request_id": "never-started-req", "spawn_seq": 99},
            timeout_s=5.0,
        )
        assert st_unstarted["ok"] is True
        assert st_unstarted["found"] is False
        assert st_unstarted["evicted"] is False
        assert st_unstarted["status"] == "not_found"

        # Lost-ack reconciliation on an evicted outcome MUST fence & raise, never run cold!
        with pytest.raises(RuntimeError, match="evicted spawn history"):
            launcher2._reconcile_lost_spawn_ack(camp2.socket_path, "stale-evicted-req", 1)
        assert camp2.is_fenced() is True
    finally:
        camp2.close()


@POSIX_ONLY
def test_startup_rechecks_state_and_never_reactivates_reconciled_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If reconcile_campaign cleans a starting generation, start() must not transition to active."""
    camp_dir = tmp_path / "race_start_camp"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    orig_wait = camp._wait_zygote_ready

    def _wait_then_interleave_reconcile(proc, socket_path, ready_file, generation):
        # Verify PID/PGID were ALREADY persisted under lock before wait began!
        doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        assert doc["state"] == "starting"
        assert doc["zygote_pid"] == proc.pid
        assert doc["zygote_pgid"] == proc.pid
        ping = orig_wait(proc, socket_path, ready_file, generation)
        # Interleave recovery right before start() publishes state="active".
        rec = reconcile_campaign(
            camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp._reap_owned_procs
        )
        assert rec.cleanup_complete is True
        return ping

    monkeypatch.setattr(camp, "_wait_zygote_ready", _wait_then_interleave_reconcile)
    with pytest.raises(RuntimeError, match="fenced or reconciled during startup"):
        camp.start()

    # Owner record MUST stay cleaned (never flipped back to active) alongside its receipt!
    final_doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
    assert final_doc["state"] == "cleaned"
    assert final_doc["last_cleanup_receipt"]["cleanup_complete"] is True
    assert (camp_dir / zygote_campaign_mod.CLEANUP_RECEIPT_FILE).is_file()
    assert camp.is_fenced() is True


@POSIX_ONLY
def test_failed_promote_with_undrained_pending_keeps_record_and_fences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Readiness failure + failed drain in promote() must keep pending_generation and fence."""
    camp_dir = tmp_path / "promote_drain_fail"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp.start()
    real_drain = zygote_campaign_mod._terminate_and_drain_pgid
    pending_procs: list[subprocess.Popen[bytes]] = []

    def _timeout_wait(proc, _socket_path, _ready_file, _generation):
        pending_procs.append(proc)
        raise TimeoutError("simulated promote readiness timeout")

    def _fail_pending_drain(pgid, **kwargs):
        if pending_procs and pgid == pending_procs[0].pid:
            return False
        return real_drain(pgid, **kwargs)

    monkeypatch.setattr(camp, "_wait_zygote_ready", _timeout_wait)
    monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", _fail_pending_drain)
    try:
        with pytest.raises(TimeoutError, match="simulated promote readiness timeout"):
            camp.promote()

        assert camp.is_fenced() is True
        doc = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        assert doc["state"] == "fenced"
        assert isinstance(doc["pending_generation"], dict)
        assert doc["pending_generation"]["zygote_pgid"] == pending_procs[0].pid
    finally:
        monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", real_drain)
        receipt = reconcile_campaign(
            camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp._reap_owned_procs
        )
        assert receipt.cleanup_complete is True
        assert receipt.zygote_empty is True
        assert receipt.sockets_removed is True
        # Reap the dead direct child of this test process, then confirm PGID is gone.
        pending_procs[0].wait(timeout=5)
        if camp._proc is not None:
            camp._proc.wait(timeout=5)
        with pytest.raises(ProcessLookupError):
            os.killpg(pending_procs[0].pid, 0)


@POSIX_ONLY
def test_reconcile_replay_repairs_missing_cleanup_receipt_without_signaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If cleanup-receipt.json is missing/corrupt on a cleaned record, replay restores it."""
    camp_dir = tmp_path / "receipt_repair"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp:
        assert camp.is_healthy()

    receipt_path = camp_dir / zygote_campaign_mod.CLEANUP_RECEIPT_FILE
    assert receipt_path.is_file()
    expected = json.loads(receipt_path.read_text(encoding="utf-8"))

    # Simulate missing standalone receipt file after owner record marked cleaned.
    receipt_path.unlink()
    assert not receipt_path.exists()

    def _forbid_signal(*_a, **_k):
        raise AssertionError("replay must not signal historical process groups")

    monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", _forbid_signal)
    replayed = reconcile_campaign(camp_dir, hbm_probe=None)
    assert replayed.cleanup_complete is True
    assert receipt_path.is_file()
    assert json.loads(receipt_path.read_text(encoding="utf-8")) == expected


@POSIX_ONLY
def test_relative_campaign_and_socket_paths_with_separate_parent_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Relative campaign_dir/socket_dir must resolve before spawning Zygote in parent_root."""
    checkout_root = tmp_path / "separate_checkout"
    p_base, _, _ = _write_synthetic_package(checkout_root, "rel-base", "rel-hot")

    # Use a short temporary cwd so explicit relative socket_dir stays below macOS's
    # 104-byte AF_UNIX sun_path limit as well as Linux's 108-byte limit.
    tmp_base = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="irz-", dir=tmp_base) as short_dir:
        caller_cwd = Path(short_dir)
        monkeypatch.chdir(caller_cwd)
        cfg = ZygoteCampaignConfig(
            campaign_dir=Path("runs/example"),
            socket_dir=Path("socks/s1"),
            device_id="npu-0",
            policy=ZygotePreloadPolicy(
                base_modules=("zyfixture.base_mod",),
                excluded_prefixes=("zyfixture.hot_mod",),
                enable_forksafe_npu=False,
            ),
            parent_root=checkout_root,
            startup_timeout_seconds=30.0,
        )
        with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp:
            assert camp.campaign_dir == (caller_cwd / "runs" / "example").resolve()
            assert camp.socket_path is not None and camp.socket_path.is_absolute()
            assert str(p_base.resolve()) in camp.preloaded_files

            out = tmp_path / "rel_out.json"
            launcher = camp.launcher(
                cold_launch=_make_cold_launch(tmp_path, dict(os.environ)),
                changed_files=(),
            )
            with launcher([sys.executable, "-m", "zyfixture.runner_cli", str(out)], 1) as (
                proc,
                owner,
            ):
                assert proc.wait(timeout=15) == 0
                assert owner["zygote_route"]["mode"] == "zygote"
            assert json.loads(out.read_text(encoding="utf-8"))["base_tag"] == "rel-base"

        assert camp.cleanup_receipt is not None and camp.cleanup_receipt.cleanup_complete is True
        receipt_file = caller_cwd / "runs" / "example" / zygote_campaign_mod.CLEANUP_RECEIPT_FILE
        assert receipt_file.is_file()


@POSIX_ONLY
def test_stale_campaign_close_does_not_affect_replacement_in_reused_dir(tmp_path: Path):
    """Repeated or stale A.close() after B reuses campaign_dir must leave B active and untouched."""
    camp_dir = tmp_path / "reuse_owner_bound"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        campaign_id="shared-campaign-id",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )

    # Case 1: A completes close(), B reuses camp_dir, A.close() is called again.
    camp_a = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp_a.start()
    receipt_a = camp_a.close()
    assert receipt_a.cleanup_complete is True

    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp_b:
        assert camp_b.is_healthy()
        b_pid = camp_b._proc.pid
        b_owner_before = json.loads(camp_b.owner_path.read_text(encoding="utf-8"))
        assert b_owner_before["state"] == "active"

        repeated = camp_a.close()
        assert repeated == receipt_a
        assert camp_b.is_healthy()
        assert camp_b._proc.pid == b_pid
        assert json.loads(camp_b.owner_path.read_text(encoding="utf-8")) == b_owner_before
        ping_b = zygote_rpc(camp_b.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping_b["ok"] is True and ping_b["pid"] == b_pid

    # Case 2: C was reconciled externally (no cached receipt on C), D reuses camp_dir,
    # then stale C.close() is invoked -> must refuse to touch D!
    camp_c = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp_c.start()
    ext_rec = reconcile_campaign(
        camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp_c._reap_owned_procs
    )
    assert ext_rec.cleanup_complete is True
    assert camp_c.cleanup_receipt is None

    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp_d:
        assert camp_d.is_healthy()
        d_owner_before = json.loads(camp_d.owner_path.read_text(encoding="utf-8"))
        with pytest.raises(RuntimeError, match="different campaign instance"):
            camp_c.close()
        assert camp_d.is_healthy()
        assert json.loads(camp_d.owner_path.read_text(encoding="utf-8")) == d_owner_before


@POSIX_ONLY
def test_overlapping_promote_rejected_and_preserves_first_pending_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A second promote() while pending_generation is live must fail without overwriting it."""
    camp_dir = tmp_path / "overlap_promote"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp.start()
    seen: dict[str, object] = {}

    def _pause_and_overlap(proc, _socket_path, _ready_file, generation):
        doc_before = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        assert doc_before["pending_generation"]["generation"] == generation
        assert doc_before["pending_generation"]["zygote_pgid"] == proc.pid
        seen["first_pending"] = dict(doc_before["pending_generation"])

        # Overlapping second promote() MUST be rejected without replacing pending_generation!
        with pytest.raises(RuntimeError, match="Another promotion is already in progress"):
            camp.promote()

        doc_after = json.loads(camp.owner_path.read_text(encoding="utf-8"))
        assert doc_after["pending_generation"] == seen["first_pending"]

        # Simulate crash/recovery while first promotion is paused: reconciler still sees it!
        rec = reconcile_campaign(
            camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp._reap_owned_procs
        )
        seen["reconcile_receipt"] = rec
        raise RuntimeError("paused promotion reconciled")

    monkeypatch.setattr(camp, "_wait_zygote_ready", _pause_and_overlap)
    with pytest.raises(RuntimeError, match="paused promotion reconciled"):
        camp.promote()

    rec = seen["reconcile_receipt"]
    assert rec.cleanup_complete is True
    assert rec.zygote_empty is True
    assert rec.sockets_removed is True
    first_pgid = seen["first_pending"]["zygote_pgid"]
    with pytest.raises(ProcessLookupError):
        os.killpg(first_pgid, 0)


@POSIX_ONLY
def test_close_reaps_owned_zygote_during_killpg_drain_without_linux_proc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """On POSIX hosts without /proc (e.g. macOS), drain must reap owned child before certifying."""
    camp_dir = tmp_path / "posix_reap_drain"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp.start()
    assert camp._proc is not None

    # Force _pgid_is_empty onto the POSIX os.killpg(pgid, 0) probe path (same as macOS).
    monkeypatch.setattr(zygote_campaign_mod, "_live_pgid_members_linux", lambda *_a, **_k: None)

    receipt = camp.close()
    assert receipt.cleanup_complete is True
    assert receipt.zygote_empty is True
    assert receipt.remaining_zygote_pgids == ()
    assert camp._proc.returncode is not None


@POSIX_ONLY
def test_zygote_server_unlinks_socket_when_child_drain_hits_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Watchdog/shutdown must still close and unlink the socket if child draining errors."""
    import inferrsi.box.repos.vllm_ascend.zygote as zygote_mod

    # 1. _terminate_pgid_best_effort retries transient PermissionError without raising.
    calls = {"killpg": 0}

    def _eperm_killpg(_pgid: int, _sig: int) -> None:
        calls["killpg"] += 1
        raise PermissionError("transient macOS EPERM")

    monkeypatch.setattr(os, "killpg", _eperm_killpg)
    monkeypatch.setattr(os, "kill", lambda *_a: (_ for _ in ()).throw(PermissionError("EPERM")))
    assert zygote_mod._terminate_pgid_best_effort(999998, grace_s=0.1) is False
    assert calls["killpg"] >= 2

    # 2. serve_forever() finally block unlinks socket even if _terminate_all_children raises.
    tmp_base = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="irz-", dir=tmp_base) as short_dir:
        sock_path = Path(short_dir) / "srv.sock"
        ready_path = Path(short_dir) / "ready.json"
        r_fd, w_fd = os.pipe()
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(SRC)!r})
import inferrsi.box.repos.vllm_ascend.zygote as zmod
from inferrsi.box.repos.vllm_ascend import ZygotePreloadPolicy

server = zmod.AscendZygoteServer(
    Path({str(sock_path)!r}),
    generation='gen-wd',
    policy=ZygotePreloadPolicy(base_modules=('json',), enable_forksafe_npu=False),
    parent_fd={r_fd},
    ready_file=Path({str(ready_path)!r}),
)
def _boom(grace_s: float = 2.0) -> None:
    raise PermissionError('simulated drain PermissionError')
server._terminate_all_children = _boom
server.serve_forever()
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            pass_fds=(r_fd,),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.close(r_fd)
        try:
            _wait_json_file(ready_path, timeout_s=15.0)
            assert sock_path.exists()
            # Trigger parent watchdog EOF; even though _terminate_all_children raises,
            # the server must close and unlink sock_path cleanly.
            os.close(w_fd)
            w_fd = -1
            proc.wait(timeout=15.0)
            assert not sock_path.exists()
        finally:
            if w_fd >= 0:
                os.close(w_fd)
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


@POSIX_ONLY
def test_zygote_child_poll_preserves_pending_status_until_exit_receipt_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """poll() must not cache -1 while server can still publish; reports unavailable separately."""
    exit_json = tmp_path / "exit.json"
    sock = tmp_path / "fake.sock"
    handle = zygote_campaign_mod._ZygoteChildProcess(999999, 999999, sock, exit_json)

    monkeypatch.setattr(zygote_campaign_mod, "_pid_is_alive", lambda *_a: False)
    monkeypatch.setattr(
        zygote_campaign_mod,
        "zygote_rpc",
        lambda *_a, **_k: {"ok": True, "pid": 999999, "exited": False, "returncode": None},
    )

    # Poll 1: child exited, server alive but has not written receipt yet -> pending (None).
    assert handle.poll() is None
    assert handle.returncode is None
    assert handle.status_unavailable is False
    with pytest.raises(subprocess.TimeoutExpired):
        handle.wait(timeout=0.1)

    # Deliver receipt between two polls -> Poll 2 returns real exit code 0!
    exit_json.write_text(json.dumps({"pid": 999999, "returncode": 0}), encoding="utf-8")
    assert handle.poll() == 0
    assert handle.returncode == 0
    assert handle.wait(timeout=1.0) == 0

    # Server unreachable with no receipt -> status_unavailable=True, returncode stays None.
    exit_json2 = tmp_path / "exit2.json"
    handle2 = zygote_campaign_mod._ZygoteChildProcess(999998, 999998, sock, exit_json2)

    def _dead_rpc(*_a, **_k):
        raise ConnectionRefusedError("zygote gone")

    monkeypatch.setattr(zygote_campaign_mod, "zygote_rpc", _dead_rpc)
    assert handle2.poll() is None
    assert handle2.returncode is None
    assert handle2.status_unavailable is True
    with pytest.raises(RuntimeError, match="Exit status unavailable"):
        handle2.wait(timeout=0.2)

    # Late durable receipt can still be picked up by a later poll().
    exit_json2.write_text(json.dumps({"pid": 999998, "returncode": 7}), encoding="utf-8")
    assert handle2.poll() == 7
    assert handle2.status_unavailable is False


@POSIX_ONLY
def test_owner_mismatch_close_never_signals_historical_pgid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """After ownership changes, stale close() must not signal historical numeric PGIDs."""
    camp_dir = tmp_path / "mismatch_no_signal"
    cfg = ZygoteCampaignConfig(
        campaign_dir=camp_dir,
        device_id="npu-0",
        policy=ZygotePreloadPolicy(base_modules=("json",), enable_forksafe_npu=False),
        startup_timeout_seconds=30.0,
    )
    camp_old = ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe)
    camp_old.start()
    ext = reconcile_campaign(
        camp_dir, hbm_probe=_fake_hbm_probe, reap_hook=camp_old._reap_owned_procs
    )
    assert ext.cleanup_complete is True

    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp_new:
        assert camp_new.is_healthy()
        new_owner_before = json.loads(camp_new.owner_path.read_text(encoding="utf-8"))

        def _forbid(*_a, **_k):
            raise AssertionError("stale close() must not signal historical PGIDs")

        monkeypatch.setattr(zygote_campaign_mod, "_terminate_and_drain_pgid", _forbid)
        monkeypatch.setattr(os, "killpg", _forbid)
        with pytest.raises(RuntimeError, match="different campaign instance"):
            camp_old.close()
        monkeypatch.undo()

        assert camp_new.is_healthy()
        assert json.loads(camp_new.owner_path.read_text(encoding="utf-8")) == new_owner_before


@POSIX_ONLY
def test_reconcile_without_owner_handle_does_not_steal_unrelated_child_wait_status(
    tmp_path: Path,
):
    """Reconciling an unknown PID without an owning handle must leave other children's status."""
    other = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(42)"],
        start_new_session=True,
    )
    # Wait briefly for the unrelated child to exit as a zombie WITHOUT reaping it via Popen.
    if sys.platform == "linux":
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            stat = zygote_campaign_mod._read_proc_stat_linux(other.pid)
            if stat is not None and stat[0] == "Z":
                break
            time.sleep(0.02)
    else:
        time.sleep(0.4)

    real_ticks = zygote_campaign_mod._read_start_ticks(other.pid)
    stale_ticks = max(1, real_ticks - 100) if real_ticks is not None else None

    camp_dir = tmp_path / "no_steal_waitpid"
    camp_dir.mkdir()
    owner_doc = {
        "schema_version": 2,
        "campaign_id": "zc-nosteal",
        "owner_token": "tok-nosteal",
        "device_id": "npu-0",
        "physical_devices": [0],
        "generation": "gen-nosteal",
        "socket_path": None,
        "zygote_pid": other.pid,
        "zygote_pgid": other.pid,
        "zygote_start_ticks": stale_ticks,
        "consumer_pgids": [],
        "consumer_identities": {},
        "shm_paths": [],
        "pending_generation": None,
        "retired_generations": [],
        "baseline_hbm_mb": {"0": 4750.0},
        "hbm_tolerance_mb": 128.0,
        "hbm_timeout_seconds": 1.0,
        "state": "quarantined",
    }
    (camp_dir / zygote_campaign_mod.OWNER_RECORD_FILE).write_text(
        json.dumps(owner_doc), encoding="utf-8"
    )
    reconcile_campaign(camp_dir, hbm_probe=_fake_hbm_probe, drain_seconds=0.2)
    # The unrelated child's real exit status (42) must still be intact for its own supervisor!
    assert other.wait(timeout=5) == 42


def test_default_frozen_base_modules_excludes_worker_and_hot_zones():
    """DEFAULT_FROZEN_BASE_MODULES must exclude vllm_ascend.worker.worker and hot zones."""
    from inferrsi.box.repos.vllm_ascend.zygote_protocol import (
        DEFAULT_FROZEN_BASE_MODULES,
        DEFAULT_HOT_ZONE_PREFIXES,
    )

    assert "vllm_ascend.worker.worker" not in DEFAULT_FROZEN_BASE_MODULES
    policy = ZygotePreloadPolicy(
        base_modules=DEFAULT_FROZEN_BASE_MODULES,
        excluded_prefixes=DEFAULT_HOT_ZONE_PREFIXES,
    )
    policy.validate()
    assert not any(policy.is_excluded(mod) for mod in DEFAULT_FROZEN_BASE_MODULES)


def test_preload_reports_excluded_prefix_leaks_and_preserves_fail_closed_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import gc

    from inferrsi.box.repos.vllm_ascend import zygote as zygote_mod
    from inferrsi.box.repos.vllm_ascend.zygote import AscendZygoteServer

    # Prevent in-process preload() from calling gc.freeze() on the shared pytest worker heap,
    # which would disable CPython nested-object enumeration in subsequent Box tests.
    freeze_before = gc.get_freeze_count() if hasattr(gc, "get_freeze_count") else 0
    monkeypatch.setattr(zygote_mod.gc, "freeze", lambda: None)

    pkg = tmp_path / "zleak_pkg"
    (pkg / "ops").mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "platform.py").write_text("PLATFORM = 'ascend'\n", encoding="utf-8")
    (pkg / "ops" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "ops" / "kernel.py").write_text("KERNEL = 1\n", encoding="utf-8")
    (pkg / "leaky_worker.py").write_text("import zleak_pkg.ops.kernel\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        clean_srv = AscendZygoteServer(
            tmp_path / "clean.sock",
            generation="gen-clean",
            policy=ZygotePreloadPolicy(
                base_modules=("zleak_pkg", "zleak_pkg.platform"),
                excluded_prefixes=("zleak_pkg.ops.",),
                enable_forksafe_npu=False,
            ),
        )
        clean_summary = clean_srv.preload()
        assert clean_summary["excluded_prefix_leaks"] == []
        assert clean_summary["excluded_prefix_leak_count"] == 0
        clean_route = decide_launch_route(
            ["zleak_pkg/ops/kernel.py"],
            clean_srv._preloaded_files,
            preloaded_modules=clean_srv._preloaded_modules,
            parent_root=tmp_path,
            candidate_root=tmp_path,
        )
        assert clean_route.mode == "zygote"
        assert clean_route.reason == "disjoint_from_preloaded"

        leaky_srv = AscendZygoteServer(
            tmp_path / "leaky.sock",
            generation="gen-leaky",
            policy=ZygotePreloadPolicy(
                base_modules=("zleak_pkg", "zleak_pkg.platform", "zleak_pkg.leaky_worker"),
                excluded_prefixes=("zleak_pkg.ops.",),
                enable_forksafe_npu=False,
            ),
        )
        leaky_summary = leaky_srv.preload()
        assert "zleak_pkg.ops.kernel" in leaky_summary["excluded_prefix_leaks"]
        assert leaky_summary["excluded_prefix_leak_count"] >= 2
        leaky_route = decide_launch_route(
            ["zleak_pkg/ops/kernel.py"],
            leaky_srv._preloaded_files,
            preloaded_modules=leaky_srv._preloaded_modules,
            parent_root=tmp_path,
            candidate_root=tmp_path,
        )
        assert leaky_route.mode == "cold"
        assert leaky_route.reason in {"preloaded_file_overlap", "preloaded_module_overlap"}
    finally:
        for mod in list(sys.modules):
            if mod == "zleak_pkg" or mod.startswith("zleak_pkg."):
                sys.modules.pop(mod, None)
        if hasattr(gc, "get_freeze_count"):
            assert gc.get_freeze_count() == freeze_before


@POSIX_ONLY
def test_zygote_child_ignores_proxy_module_custom_getattr_path(tmp_path: Path):
    """Zygote child remove/prepend_sys_path must not crash on torch.classes-style proxies."""
    parent_root = tmp_path / "parent"
    cand_root = tmp_path / "candidate"
    for root, tag in ((parent_root, "parent"), (cand_root, "candidate")):
        pkg = root / "proxy_demo"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "base.py").write_text(
            "import sys, types\n"
            "class _FakeClassNamespace:\n"
            "    pass\n"
            "class _FakeClassesModule(types.ModuleType):\n"
            "    def __getattr__(self, name):\n"
            "        return _FakeClassNamespace()\n"
            "sys.modules['fake_torch.classes'] = _FakeClassesModule('fake_torch.classes')\n",
            encoding="utf-8",
        )
        (pkg / "hot_worker.py").write_text(
            f"import json, sys\n"
            f"from pathlib import Path\n"
            f"Path(sys.argv[1]).write_text(json.dumps({{'tag': {tag!r}}}), encoding='utf-8')\n",
            encoding="utf-8",
        )

    out_file = tmp_path / "child_out.json"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{parent_root}{os.pathsep}{SRC}"
    cfg = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "zygote_proxy",
        device_id="npu-0",
        physical_devices=(0,),
        policy=ZygotePreloadPolicy(
            base_modules=("proxy_demo.base",),
            excluded_prefixes=("proxy_demo.hot_worker",),
            enable_forksafe_npu=False,
        ),
        parent_root=parent_root,
        env=env,
        use_watchdog_pipe=False,
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg, hbm_probe=_fake_hbm_probe) as camp:
        resp = zygote_rpc(
            camp.socket_path,
            {
                "cmd": "spawn",
                "entrypoint": "python_module",
                "module": "proxy_demo.hot_worker",
                "argv": [str(out_file)],
                "cwd": str(cand_root),
                "env": {**env, "PYTHONPATH": f"{cand_root}{os.pathsep}{SRC}"},
                "remove_sys_path": [str(parent_root)],
                "prepend_sys_path": [str(cand_root)],
                "stdout_path": str(tmp_path / "child.stdout"),
                "stderr_path": str(tmp_path / "child.stderr"),
            },
            timeout_s=15.0,
        )
        assert resp.get("ok") is True
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not out_file.is_file():
            time.sleep(0.05)
        assert out_file.is_file(), (tmp_path / "child.stderr").read_text(encoding="utf-8")
        assert json.loads(out_file.read_text(encoding="utf-8")) == {"tag": "candidate"}


def test_default_hbm_tolerance_is_2048_and_fails_closed_above_threshold(tmp_path: Path):
    """Default hbm_tolerance_mb is 2048.0 MB; larger leaks and explicit tighter bounds fail."""
    from inferrsi.box.repos.vllm_ascend import zygote_campaign as zygote_campaign_mod

    cfg = ZygoteCampaignConfig(campaign_dir=tmp_path / "camp", device_id="npu-0")
    assert cfg.hbm_tolerance_mb == 2048.0
    assert zygote_campaign_mod.DEFAULT_HBM_TOLERANCE_MB == 2048.0

    # Idle OS-in-HBM drift (e.g. +850 MB on zero-DDR cards) passes under the 2048 MB default.
    post_ok, ok, reason = zygote_campaign_mod._check_hbm_baseline(
        lambda _devs: {"0": 5143.0},
        (0,),
        {"0": 4293.0},
        cfg.hbm_tolerance_mb,
        0.2,
    )
    assert ok is True and reason is None and post_ok == {"0": 5143.0}

    # Exceeding baseline + 2048.0 MB still fails closed.
    _, over_ok, over_reason = zygote_campaign_mod._check_hbm_baseline(
        lambda _devs: {"0": 6342.0},
        (0,),
        {"0": 4293.0},
        cfg.hbm_tolerance_mb,
        0.2,
    )
    assert over_ok is False and over_reason is not None and "2048.0 MB" in over_reason

    # Callers opting into a tighter tolerance still enforce it strictly.
    _, tight_ok, tight_reason = zygote_campaign_mod._check_hbm_baseline(
        lambda _devs: {"0": 4500.0},
        (0,),
        {"0": 4293.0},
        128.0,
        0.2,
    )
    assert tight_ok is False and tight_reason is not None and "128.0 MB" in tight_reason


@POSIX_ONLY
def test_zygote_prefork_thread_hygiene_observability_and_python_thread_guard(tmp_path: Path):
    """Preload clamps thread-pool env defaults without leaking them into children,
    reports python/OS thread telemetry, and fails closed before os.fork() if live
    Python background threads exist in the Zygote process.
    """
    mod_root = tmp_path / "thread_mods"
    mod_root.mkdir()
    (mod_root / "clean_preload_mod.py").write_text(
        "import os\n"
        "SEEN_DEFAULTS = {\n"
        "    k: os.environ.get(k)\n"
        "    for k in (\n"
        "        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',\n"
        "        'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM',\n"
        "    )\n"
        "}\n",
        encoding="utf-8",
    )
    (mod_root / "child_env_probe.py").write_text(
        "import json, os, sys\n"
        "import clean_preload_mod\n"
        "keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',\n"
        "        'NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM')\n"
        "payload = {\n"
        "    'preload': clean_preload_mod.SEEN_DEFAULTS,\n"
        "    'child': {k: os.environ.get(k) for k in keys},\n"
        "}\n"
        "temporary = sys.argv[1] + '.tmp'\n"
        "with open(temporary, 'w', encoding='utf-8') as output:\n"
        "    json.dump(payload, output)\n"
        "os.replace(temporary, sys.argv[1])\n",
        encoding="utf-8",
    )
    (mod_root / "spawns_py_thread.py").write_text(
        "import threading, time\n"
        "t = threading.Thread(target=lambda: time.sleep(60), name='leaked-bg', daemon=True)\n"
        "t.start()\n",
        encoding="utf-8",
    )

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "TOKENIZERS_PARALLELISM",
        }
    }
    clean_env["PYTHONPATH"] = f"{mod_root}{os.pathsep}{SRC}"

    # 1. Clean single-Python-thread Zygote: preload sees clamps, child does not inherit
    #    unset preload clamps, and ping/spawn report thread telemetry cleanly.
    out_file = tmp_path / "env_probe.json"
    cfg_ok = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "camp_clean_threads",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("clean_preload_mod",),
            enable_forksafe_npu=False,
        ),
        env=clean_env,
        use_watchdog_pipe=False,
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg_ok, hbm_probe=_fake_hbm_probe) as camp:
        ping = zygote_rpc(camp.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping["python_threads"] == 1
        assert ping["preload"]["python_threads"] == 1
        assert isinstance(ping["os_thread_names"], list)
        assert "TOKENIZERS_PARALLELISM" not in ping["preload"]["import_mutated_env"]

        resp = zygote_rpc(
            camp.socket_path,
            {
                "cmd": "spawn",
                "entrypoint": "python_module",
                "module": "child_env_probe",
                "argv": [str(out_file)],
                "cwd": str(mod_root),
                "env": clean_env,
                "stdout_path": str(tmp_path / "clean.stdout"),
                "stderr_path": str(tmp_path / "clean.stderr"),
            },
            timeout_s=15.0,
        )
        assert resp.get("ok") is True
        assert resp["python_threads_before_fork"] == 1
        assert isinstance(resp["threads_before_fork"], int)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not out_file.is_file():
            time.sleep(0.05)
        assert out_file.is_file(), (tmp_path / "clean.stderr").read_text(encoding="utf-8")
        probe = json.loads(out_file.read_text(encoding="utf-8"))
        assert probe["preload"] == {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        assert all(val is None for val in probe["child"].values())

        # Explicit child override for a preload-clamped key is preserved in the child.
        override_out = tmp_path / "env_override.json"
        resp_ov = zygote_rpc(
            camp.socket_path,
            {
                "cmd": "spawn",
                "entrypoint": "python_module",
                "module": "child_env_probe",
                "argv": [str(override_out)],
                "cwd": str(mod_root),
                "env": {**clean_env, "TOKENIZERS_PARALLELISM": "true", "MKL_NUM_THREADS": "4"},
                "stdout_path": str(tmp_path / "ov.stdout"),
                "stderr_path": str(tmp_path / "ov.stderr"),
            },
            timeout_s=15.0,
        )
        assert resp_ov.get("ok") is True
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not override_out.is_file():
            time.sleep(0.05)
        assert override_out.is_file(), (tmp_path / "ov.stderr").read_text(encoding="utf-8")
        ov_probe = json.loads(override_out.read_text(encoding="utf-8"))
        assert ov_probe["child"]["TOKENIZERS_PARALLELISM"] == "true"
        assert ov_probe["child"]["MKL_NUM_THREADS"] == "4"
        assert ov_probe["child"]["OMP_NUM_THREADS"] is None

    # 2. Zygote with a live Python background thread refuses os.fork() fail-closed
    #    and ZygoteProcessDomain falls back cleanly to cold launch.
    cfg_bad = ZygoteCampaignConfig(
        campaign_dir=tmp_path / "camp_py_thread",
        device_id="npu-0",
        policy=ZygotePreloadPolicy(
            base_modules=("spawns_py_thread",),
            enable_forksafe_npu=False,
        ),
        env=clean_env,
        use_watchdog_pipe=False,
        startup_timeout_seconds=30.0,
    )
    with ZygoteCampaign(cfg_bad, hbm_probe=_fake_hbm_probe) as camp:
        ping = zygote_rpc(camp.socket_path, {"cmd": "ping"}, timeout_s=5.0)
        assert ping["python_threads"] >= 2
        refused = zygote_rpc(
            camp.socket_path,
            {
                "cmd": "spawn",
                "entrypoint": "python_module",
                "module": "child_env_probe",
                "argv": [str(tmp_path / "should_not_exist.json")],
                "cwd": str(mod_root),
                "env": clean_env,
            },
            timeout_s=10.0,
        )
        assert refused["ok"] is False
        assert refused["error"] == "python_threads_active_before_fork"
        assert refused["python_threads"] >= 2
        assert "leaked-bg" in refused["python_thread_names"]
        assert not (tmp_path / "should_not_exist.json").exists()

        from contextlib import contextmanager

        cold_calls: list[list[str]] = []

        @contextmanager
        def _cold(argv, _launch_num):
            cold_calls.append(list(argv))
            yield None, {}

        launcher = camp.launcher(cold_launch=_cold, changed_files=())
        with launcher([sys.executable, "-m", "child_env_probe", "x"], 1) as (_proc, owner):
            assert owner["zygote_route"]["mode"] == "cold"
            assert (
                owner["zygote_route"]["reason"]
                == "zygote_spawn_rejected:python_threads_active_before_fork"
            )
        assert len(cold_calls) == 1
