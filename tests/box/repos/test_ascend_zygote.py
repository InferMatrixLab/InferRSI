"""Contract, negative-control, and crash-recovery tests for Slice 1 Ascend Zygote."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.repos.vllm_ascend import (
    VllmAscendConfig,
    ZygoteCampaign,
    ZygoteCampaignConfig,
    ZygotePreloadPolicy,
    assert_npu_uninitialized,
    decide_launch_route,
    install_forksafe_npu_guards,
    reconcile_campaign,
    zygote_rpc,
)
from inferrsi.box.repos.vllm_common import NativeHttpVllmLab
from inferrsi.harness.executor.device_lease import DeviceLease, LeaseError
from inferrsi.harness.executor.local_process import supervised_service

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Zygote fork/PGID tests require POSIX")

SRC = Path(__file__).resolve().parents[3] / "src"
VLLM_COMMON_TESTS = Path(__file__).resolve().parents[1] / "vllm_common"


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

    with pytest.raises(ValueError, match="screening-only"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c1",
            device_id="npu-0",
            purpose="formal_round",
        ).validate()

    with pytest.raises(ValueError, match="screening-only"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c2",
            device_id="npu-0",
            purpose="final",
        ).validate()

    with pytest.raises(ValueError, match="TP=1"):
        ZygoteCampaignConfig(
            campaign_dir=tmp_path / "c3",
            device_id="npu-0",
            tensor_parallel_size=4,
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

    with ZygoteCampaign(cfg) as campaign:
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

    with ZygoteCampaign(cfg) as campaign:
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
    with lease.guard("npu-1") as proof_b, ZygoteCampaign(camp_b_cfg) as camp_b:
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
camp = ZygoteCampaign(cfg)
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

    receipt = reconcile_campaign(camp_dir)
    assert receipt.cleanup_complete is True
    assert receipt.zygote_empty is True
    assert receipt.sockets_removed is True
    for pgid in (info["old_zygote_pgid"], info["new_zygote_pgid"]):
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)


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
camp = ZygoteCampaign(cfg)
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
