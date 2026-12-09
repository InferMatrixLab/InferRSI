from __future__ import annotations

import importlib
import sys
from collections import OrderedDict
from contextlib import nullcontext
from time import monotonic
from types import ModuleType, SimpleNamespace

import pytest

from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity, decode, source_hash
from inferrsi.box.repos.vllm_common.graph_guard import StaleGraphReplayError
from inferrsi.box.repos.vllm_omni import (
    PINNED_VLLM_OMNI_REVISION,
    AscendDenoiseGraphOps,
    AscendDiffusionBackend,
    CudaDiffusionBackend,
    DenoiseGraphDeviceOps,
    DitDenoiseGraphController,
    DitGraphBucket,
    DitGraphProfile,
    VllmOmniConfig,
    detect_diffusion_graph_mode,
    evaluate_dit_replay_witness,
    inspect_denoise_graph_load_state,
    validate_eager_diffusion_worker,
)
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerService


class _FakeGraph:
    def __init__(self, tag: str, fn):
        self.tag = tag
        self._fn = fn
        self.reset_calls = 0
        self.replay_calls = 0

    def replay(self):
        self.replay_calls += 1
        return self._fn()

    def reset(self):
        self.reset_calls += 1


class _FakeGraphedForward:
    """Stand-in mirroring vllm_omni/diffusion/cuda_graph.py:GraphedForward."""

    def __init__(self, *, enabled: bool = True, pool: object | None = None):
        self.enabled = enabled
        self._entries: OrderedDict[object, SimpleNamespace] = OrderedDict()
        self._pool = pool
        self.captures = 0
        self.replays = 0
        self.eager_calls = 0
        self.clear_calls = 0

    @property
    def num_graphs(self) -> int:
        return len(self._entries)

    def capture(self, key: object, tag: str, fn) -> _FakeGraph:
        graph = _FakeGraph(tag, fn)
        self._entries[key] = SimpleNamespace(graph=graph)
        self.captures += 1
        return graph

    def replay_step(self, key: object):
        entry = self._entries[key]
        result = entry.graph.replay()
        self.replays += 1
        return result

    def eager_step(self, fn):
        self.eager_calls += 1
        return fn()

    def clear(self) -> None:
        # Mirrors upstream GraphedForward.clear(): clears _entries only, leaves _pool intact.
        self.clear_calls += 1
        self._entries.clear()


class _FakeNpuDeviceOps:
    device_prefix = "npu"

    def __init__(self, *, reuse_pool: object | None = None):
        self._serial = 10
        self._reuse_pool = reuse_pool
        self.empty_cache_calls = 0
        self.sync_calls = 0
        self.capturing = False
        self.allocated_bytes = 512

    def allocate_pool(self, worker):
        if self._reuse_pool is not None:
            return self._reuse_pool
        self._serial += 1
        return (0, self._serial)

    def synchronize(self, worker) -> None:
        self.sync_calls += 1

    def empty_cache(self, worker) -> None:
        self.empty_cache_calls += 1
        self.allocated_bytes = 256

    def memory_snapshot(self, worker) -> dict[str, int]:
        return {"allocated": self.allocated_bytes, "reserved": self.allocated_bytes * 2}

    def is_capturing(self, worker) -> bool:
        return self.capturing


def _z_image_profile() -> DitGraphProfile:
    return DitGraphProfile(
        pipeline_kind="z_image",
        bucket=DitGraphBucket(height=512, width=512, num_frames=1, num_inference_steps=4),
    )


def _wan22_profile(expert: str = "transformer") -> DitGraphProfile:
    return DitGraphProfile(
        pipeline_kind="wan2_2",
        bucket=DitGraphBucket(
            height=480, width=832, num_frames=17, num_inference_steps=4, expert=expert
        ),
    )


def _graph_worker(
    runner: _FakeGraphedForward | None,
    *,
    enforce_eager: bool = False,
    diffusion_use_graph: bool = True,
    release_after_denoise: bool = False,
    enable_cuda_graph: bool = False,
    step_execution: bool = False,
    enable_cuda_graph_decode: bool = False,
    num_gpus: int = 1,
    device_type: str = "npu",
):
    parallel = SimpleNamespace(
        data_parallel_size=1,
        tensor_parallel_size=num_gpus,
        pipeline_parallel_size=1,
        sequence_parallel_size=1,
        ulysses_degree=1,
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
        use_hsdp=False,
    )
    od_config = SimpleNamespace(
        stage_id=0,
        num_gpus=num_gpus,
        enforce_eager=enforce_eager,
        diffusion_use_graph=diffusion_use_graph,
        diffusion_graph_release_after_denoise=release_after_denoise,
        enable_cuda_graph=enable_cuda_graph,
        step_execution=step_execution,
        parallel_config=parallel,
    )
    pipeline = SimpleNamespace(
        enable_cuda_graph_decode=enable_cuda_graph_decode,
        transformer=None,
        _denoise_graph_runner=runner,
    )
    model_runner = SimpleNamespace(pipeline=pipeline)
    return SimpleNamespace(
        rank=0,
        stage_id=0,
        od_config=od_config,
        device=SimpleNamespace(type=device_type, index=0),
        model_runner=model_runner,
        synchronize_device=lambda: None,
    )


def _install_fake_upstream_graph_module(monkeypatch, runners: list[object]):
    module = ModuleType("vllm_omni.diffusion.graph")
    events: list[tuple[str, object]] = []
    module._RUNNERS = set(runners)

    def invalidate_denoise_graphs(reason: str = "") -> None:
        events.append(("invalidate_denoise_graphs", reason))
        for item in tuple(module._RUNNERS):
            item.clear()

    def release_denoise_graphs_after_denoise(od_config, runner) -> None:
        events.append(("release_denoise_graphs_after_denoise", runner))
        runner.clear()

    module.invalidate_denoise_graphs = invalidate_denoise_graphs
    module.release_denoise_graphs_after_denoise = release_denoise_graphs_after_denoise
    for name in ("vllm_omni", "vllm_omni.diffusion"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", module)
    return module, events


def test_profile_validation_and_config_roundtrip():
    z_profile = _z_image_profile()
    wan_profile = _wan22_profile("transformer_2")
    assert z_profile.vllm_omni_revision == PINNED_VLLM_OMNI_REVISION
    assert wan_profile.bucket.bucket_id == "480x832x17@4:transformer_2"

    cfg = VllmOmniConfig(model="demo-z", dit_graph_profile=z_profile)
    restored = VllmOmniConfig.from_dict(cfg.to_dict())
    assert restored == cfg
    args = restored.effective_engine_args("npu")
    assert args["enforce_eager"] is False
    assert args["diffusion_use_graph"] is True

    # release_captured_graphs() pipelines are not admitted denoise-graph profiles.
    for non_denoise in ("qwen_image_21", "sensenova_u1"):
        with pytest.raises(ValueError, match="release_captured_graphs"):
            DitGraphProfile(pipeline_kind=non_denoise, bucket=z_profile.bucket)

    # Wan2.2 must name its expert.
    with pytest.raises(ValueError, match="expert"):
        DitGraphProfile(
            pipeline_kind="wan2_2",
            bucket=DitGraphBucket(height=480, width=832, num_frames=17, num_inference_steps=4),
        )

    # Non-pinned revision and CUDA Graph are refused (interface only for CUDA).
    with pytest.raises(ValueError, match="pinned vllm-omni revision"):
        DitGraphProfile(
            pipeline_kind="z_image", bucket=z_profile.bucket, vllm_omni_revision="deadbeef"
        )
    with pytest.raises(ValueError, match="device_prefix='npu'"):
        DitGraphProfile(pipeline_kind="z_image", bucket=z_profile.bucket, device_prefix="cuda")

    assert isinstance(_FakeNpuDeviceOps(), DenoiseGraphDeviceOps)
    assert isinstance(AscendDenoiseGraphOps(AscendDiffusionBackend()), DenoiseGraphDeviceOps)


def test_graph_mode_guard_admits_single_declared_profile_and_refuses_outside_scope(monkeypatch):
    profile = _z_image_profile()
    runner = _FakeGraphedForward(enabled=True, pool=(0, 1))
    runner.capture(profile.bucket.bucket_id, "g0", lambda: 1)
    worker = _graph_worker(runner)
    module, _ = _install_fake_upstream_graph_module(monkeypatch, [runner])

    assert detect_diffusion_graph_mode(worker, admitted_profile=profile) is None
    validate_eager_diffusion_worker(worker, visible_device_count=1, admitted_profile=profile)

    # Extra unmanaged runner in _RUNNERS fails closed.
    stray = _FakeGraphedForward(enabled=True, pool=(0, 99))
    stray.capture("stray", "s0", lambda: 2)
    module._RUNNERS.add(stray)
    reason = detect_diffusion_graph_mode(worker, admitted_profile=profile)
    assert reason is not None and "unmanaged runner" in reason
    module._RUNNERS.remove(stray)

    # Non-profile modes keep failing closed.
    for bad_kwargs in (
        {"enforce_eager": True},
        {"diffusion_use_graph": False},
        {"enable_cuda_graph": True},
        {"step_execution": True},
        {"enable_cuda_graph_decode": True},
    ):
        bad = _graph_worker(runner, **bad_kwargs)
        with pytest.raises(BoxError) as exc_info:
            validate_eager_diffusion_worker(bad, visible_device_count=1, admitted_profile=profile)
        assert exc_info.value.code == "restart_required"

    # Single-card profile refuses multi-card.
    with pytest.raises(BoxError) as multi_exc:
        validate_eager_diffusion_worker(
            _graph_worker(runner, num_gpus=2),
            expected_num_gpus=2,
            visible_device_count=2,
            admitted_profile=profile,
        )
    assert multi_exc.value.code == "restart_required"

    # CUDA backend refuses DiT graph profile (interface only).
    cuda_backend = CudaDiffusionBackend(cuda=SimpleNamespace(device_count=lambda: 1))
    fake_dw_mod = ModuleType("vllm_omni.diffusion.worker.diffusion_worker")
    fake_dw_mod.DiffusionWorker = SimpleNamespace
    for name in ("vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.worker"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.worker.diffusion_worker", fake_dw_mod)
    with pytest.raises(BoxError) as cuda_exc:
        cuda_backend.validate_worker(
            worker, VllmOmniConfig(model="demo", dit_graph_profile=profile)
        )
    assert cuda_exc.value.code == "restart_required"
    assert "CUDA Graph" in str(cuda_exc.value)


def test_controller_refuses_reuse_graph_pool_and_prepare_keeps_live_graph(monkeypatch):
    profile = _z_image_profile()
    pool0 = (0, 1)
    runner = _FakeGraphedForward(enabled=True, pool=pool0)
    g0 = runner.capture(profile.bucket.bucket_id, "g0", lambda: 42)
    worker = _graph_worker(runner)
    ops = _FakeNpuDeviceOps()
    _install_fake_upstream_graph_module(monkeypatch, [runner])

    with pytest.raises(BoxError) as reuse_exc:
        DitDenoiseGraphController(worker, profile, ops, allow_reuse_graph_pool=True)
    assert reuse_exc.value.code == "invalid_request"

    controller = DitDenoiseGraphController(worker, profile, ops)
    prep = controller.prepare()
    assert prep["live_pool_id"] == [0, 1]
    assert prep["live_graphs"] == 1
    assert runner._pool == pool0
    assert runner._entries[profile.bucket.bucket_id].graph is g0
    assert runner.clear_calls == 0


def test_upstream_release_surfaces_fresh_pool_vs_contaminated_pool(monkeypatch):
    profile = _z_image_profile()
    pool0 = (0, 1)
    runner = _FakeGraphedForward(enabled=True, pool=pool0)
    g0 = runner.capture(profile.bucket.bucket_id, "g0", lambda: 1)
    worker = _graph_worker(runner)
    _, events = _install_fake_upstream_graph_module(monkeypatch, [runner])
    ops = _FakeNpuDeviceOps()

    def recapture_ok(w, prof):
        ops.capturing = True
        try:
            w.model_runner.pipeline._denoise_graph_runner.capture(
                prof.bucket.bucket_id, "g1", lambda: 2
            )
        finally:
            ops.capturing = False

    def verify_ok(w, prof):
        w.model_runner.pipeline._denoise_graph_runner.replay_step(prof.bucket.bucket_id)

    controller = DitDenoiseGraphController(
        worker, profile, ops, recapture_bucket=recapture_ok, verify_replay=verify_ok
    )
    _, proof = controller.release_and_recapture(targets=(), swap_code=lambda: "swapped")
    assert proof["release_surface"] == "invalidate_denoise_graphs"
    assert events == [("invalidate_denoise_graphs", "box_install")]
    assert g0.reset_calls == 1
    assert proof["old_pool_id"] == [0, 1]
    assert proof["new_pool_id"] == [0, 11]
    assert proof["fresh_pool_allocated"] is True
    assert proof["deferred_release_count"] == 0
    assert proof["replay_verification"]["state"] == "graph_replayed"
    assert proof["replay_verification"]["passed"] is True
    assert controller.finalize()["deferred_release_count"] == 0

    # Old torn-down graph cannot replay without raising StaleGraphReplayError.
    with pytest.raises(StaleGraphReplayError):
        g0.replay()

    # Release-after-denoise flag routes to release_denoise_graphs_after_denoise.
    worker.od_config.diffusion_graph_release_after_denoise = True
    _, proof2 = controller.release_and_recapture(targets=(), swap_code=lambda: "swapped2")
    assert proof2["release_surface"] == "release_denoise_graphs_after_denoise"
    assert proof2["old_pool_id"] == [0, 11]
    assert proof2["new_pool_id"] == [0, 12]

    # Contaminated pool reuse is refused with in_doubt.
    contaminated_ops = _FakeNpuDeviceOps(reuse_pool=pool0)
    runner2 = _FakeGraphedForward(enabled=True, pool=pool0)
    runner2.capture(profile.bucket.bucket_id, "g0", lambda: 1)
    worker2 = _graph_worker(runner2)
    bad_ctrl = DitDenoiseGraphController(
        worker2, profile, contaminated_ops, recapture_bucket=recapture_ok
    )
    with pytest.raises(BoxError) as contam_exc:
        bad_ctrl.release_and_recapture(targets=(), swap_code=lambda: None)
    assert contam_exc.value.code == "in_doubt"
    assert "retired or contaminated" in str(contam_exc.value)


def test_three_state_replay_witness_negative_and_positive_controls(monkeypatch):
    profile = _z_image_profile()

    # 1a. Load-time negative control: diffusion_use_graph=True but runner missing.
    worker_no_runner = _graph_worker(None, enforce_eager=False, diffusion_use_graph=True)
    load = inspect_denoise_graph_load_state(worker_no_runner, profile)
    assert load["state"] == "flag_requested_no_runner"
    w_no_runner = evaluate_dit_replay_witness(worker_no_runner, profile)
    assert w_no_runner.state == "flag_requested_no_runner"
    assert w_no_runner.passed is False

    # 1b. Load-time negative control: runner present but disabled.
    disabled_runner = _FakeGraphedForward(enabled=False, pool=(0, 1))
    worker_disabled = _graph_worker(disabled_runner, enforce_eager=False, diffusion_use_graph=True)
    w_disabled = evaluate_dit_replay_witness(worker_disabled, profile)
    assert w_disabled.state == "flag_requested_runner_disabled"
    assert w_disabled.passed is False

    # 2. Step-time negative control: runner enabled, identical output, but ran eager.
    runner = _FakeGraphedForward(enabled=True, pool=(0, 5))
    runner.capture(profile.bucket.bucket_id, "g0", lambda: "identical-output")
    worker = _graph_worker(runner)
    ops = _FakeNpuDeviceOps()
    _install_fake_upstream_graph_module(monkeypatch, [runner])
    ctrl = DitDenoiseGraphController(worker, profile, ops)

    win_eager = ctrl.begin_replay_window()
    out_eager = runner.eager_step(lambda: "identical-output")
    w_eager = ctrl.finish_replay_window(win_eager)
    assert out_eager == "identical-output"
    assert w_eager.state == "eager_fallback"
    assert w_eager.passed is False

    # Zero-replay negative control.
    win_zero = ctrl.begin_replay_window()
    w_zero = ctrl.finish_replay_window(win_zero)
    assert w_zero.state == "no_graph_replay"
    assert w_zero.passed is False

    # 3. Positive control: real graph replay on active pool.
    win_replay = ctrl.begin_replay_window()
    out_replay = runner.replay_step(profile.bucket.bucket_id)
    w_replay = ctrl.finish_replay_window(win_replay)
    assert out_replay == "identical-output"
    assert w_replay.state == "graph_replayed"
    assert w_replay.passed is True
    assert w_replay.replays == 1
    assert w_replay.eager_calls == 0


def test_worker_service_dit_graph_lifecycle_rollback_and_isolation(tmp_path, monkeypatch):
    pkg = "omni_dit_graph_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base = "def denoise_step(x):\n    return x + 1\n"
    (pkg_dir / "step.py").write_text(base, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    step_mod = importlib.import_module(f"{pkg}.step")

    try:
        profile = _z_image_profile()
        runner = _FakeGraphedForward(enabled=True, pool=(0, 1))
        runner.capture(profile.bucket.bucket_id, "g0", lambda: step_mod.denoise_step(10))
        worker = _graph_worker(runner)
        ops = _FakeNpuDeviceOps()
        _install_fake_upstream_graph_module(monkeypatch, [runner])

        fail_recapture = {"mode": None}

        def recapture_bucket(w, prof):
            if fail_recapture["mode"] == "always":
                raise RuntimeError("injected recapture failure")
            if fail_recapture["mode"] == "once":
                fail_recapture["mode"] = None
                raise RuntimeError("injected single recapture failure")
            ops.capturing = True
            try:
                # Execute the target during capture so capture witness records it.
                step_mod.denoise_step(10)
                w.model_runner.pipeline._denoise_graph_runner.capture(
                    prof.bucket.bucket_id,
                    f"g-{runner.captures + 1}",
                    lambda: step_mod.denoise_step(10),
                )
            finally:
                ops.capturing = False

        def verify_replay(w, prof):
            w.model_runner.pipeline._denoise_graph_runner.replay_step(prof.bucket.bucket_id)

        ctrl = DitDenoiseGraphController(
            worker,
            profile,
            ops,
            recapture_bucket=recapture_bucket,
            verify_replay=verify_replay,
        )
        cfg = VllmOmniConfig(
            model="demo",
            module_prefixes=(f"{pkg}.",),
            dit_graph_profile=profile,
        )
        backend = SimpleNamespace(
            validate_worker=lambda w, c: None,
            device_context=lambda w: nullcontext(),
            synchronize=lambda w: None,
        )
        identity = Identity("inst", "lease-dit", "stage0-rank0", 0, "act-0")
        service = DiffusionWorkerService(worker, backend, cfg, identity, dit_graphs=ctrl)

        # Edits without rebuild=['recapture'] or with sizes are refused.
        patch1 = PatchSpec(
            patch_id="p-dit-1",
            module=f"{pkg}.step",
            instance_id=identity.instance_id,
            generation=identity.generation,
            base_hash=source_hash(base),
            targets=("denoise_step",),
            source=base.replace("+ 1", "+ 5"),
        )
        no_rebuild = Command(
            "install", "tx-noreb", "tx-noreb", monotonic() + 30.0, identity, patch1.payload()
        )
        assert decode(service.prepare(no_rebuild)["rejection"])["code"] == "restart_required"

        with_sizes = Command(
            "install",
            "tx-sizes",
            "tx-sizes",
            monotonic() + 30.0,
            identity,
            {**patch1.payload(), "rebuild": ["recapture"], "sizes": [1]},
        )
        assert decode(service.prepare(with_sizes)["rejection"])["code"] == "invalid_request"

        # Successful install + fresh-pool recapture + finalize (0 deferred releases).
        cmd1 = Command(
            "install",
            "tx-1",
            "tx-1",
            monotonic() + 30.0,
            identity,
            {**patch1.payload(), "rebuild": ["recapture"]},
        )
        prep1 = service.prepare(cmd1)
        assert prep1["authorized"] == "tx-1"
        assert prep1["dit_graph"]["live_pool_id"] == [0, 1]
        reply1 = decode(service.group_commit(cmd1))
        assert reply1["code"] == "ok"
        dit1 = reply1["details"]["dit_graph"]
        assert dit1["fresh_pool_allocated"] is True
        assert dit1["old_pool_id"] == [0, 1]
        assert dit1["new_pool_id"] == [0, 11]
        assert dit1["deferred_release_count"] == 0
        assert service.group_finalize(cmd1) is True
        assert step_mod.denoise_step(10) == 15

        # Check window observes real graph replay witness.
        chk_cmd = Command(
            "check",
            "tx-chk",
            "tx-chk",
            monotonic() + 30.0,
            service.endpoint.identity,
            {"workload": "video_sync", "input": {"prompt": "a cat"}},
        )
        armed = service.arm(chk_cmd, external_id="ext-1")
        assert armed["external_id"] == "ext-1"
        assert runner.replay_step(profile.bucket.bucket_id) == 15
        chk_reply = decode(
            service.finish(
                chk_cmd,
                {
                    "external_id": "ext-1",
                    "status": 200,
                    "request_id": "req-1",
                    "content_type": "video/mp4",
                    "bytes_len": 128,
                    "sha256": "a" * 64,
                    "artifact_path": None,
                    "inference_time_s": 0.1,
                },
            )
        )
        assert chk_reply["code"] == "ok"
        assert chk_reply["details"]["dit_graph_witness"]["state"] == "graph_replayed"
        assert chk_reply["details"]["dit_graph_witness"]["passed"] is True

        # Recoverable rollback: commit recapture fails -> rollback restores code & fresh pool.
        current = service.endpoint.identity
        patch2 = PatchSpec(
            patch_id="p-dit-2",
            module=f"{pkg}.step",
            instance_id=current.instance_id,
            generation=current.generation,
            base_hash=source_hash(base.replace("+ 1", "+ 5")),
            targets=("denoise_step",),
            source=base.replace("+ 1", "+ 9"),
        )
        cmd2 = Command(
            "install",
            "tx-2",
            "tx-2",
            monotonic() + 30.0,
            current,
            {**patch2.payload(), "rebuild": ["recapture"]},
        )
        assert service.prepare(cmd2)["authorized"] == "tx-2"
        fail_recapture["mode"] = "once"
        with pytest.raises(BoxError) as commit_exc:
            service.group_commit(cmd2)
        assert commit_exc.value.code == "rebuild_failed"

        rb_reply = decode(service.group_rollback(cmd2))
        assert rb_reply["code"] == "rolled_back"
        assert rb_reply["details"]["dit_graph"]["rollback_fresh_pool_recaptured"] is True
        assert rb_reply["details"]["dit_graph"]["fresh_pool_allocated"] is True
        assert step_mod.denoise_step(10) == 15
        assert service.endpoint._isolated is False

        # Unrecoverable rollback: recapture also fails during rollback -> in_doubt + isolated.
        current3 = service.endpoint.identity
        cmd3 = Command(
            "uninstall",
            "tx-3",
            "tx-3",
            monotonic() + 30.0,
            current3,
            {"patch_id": "p-dit-1", "rebuild": ["recapture"]},
        )
        assert service.prepare(cmd3)["authorized"] == "tx-3"
        fail_recapture["mode"] = "always"
        with pytest.raises(BoxError) as commit3_exc:
            service.group_commit(cmd3)
        assert commit3_exc.value.code == "rebuild_failed"
        with pytest.raises(BoxError) as rb3_exc:
            service.group_rollback(cmd3)
        assert rb3_exc.value.code == "in_doubt"
        assert service.endpoint._isolated is True
        assert ctrl.torn_down is True
    finally:
        for name in (pkg, f"{pkg}.step"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()
