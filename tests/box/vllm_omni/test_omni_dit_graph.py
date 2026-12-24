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
from inferrsi.box.repos.vllm_omni.worker import DiffusionWorkerService, group_frame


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

    # Non-pinned revision, single_card_only=False, and CUDA Graph are refused.
    with pytest.raises(ValueError, match="pinned vllm-omni revision"):
        DitGraphProfile(
            pipeline_kind="z_image", bucket=z_profile.bucket, vllm_omni_revision="deadbeef"
        )
    with pytest.raises(ValueError, match="single_card_only=True"):
        DitGraphProfile(pipeline_kind="z_image", bucket=z_profile.bucket, single_card_only=False)
    with pytest.raises(BoxError) as single_card_exc:
        DitGraphProfile.from_dict({**z_profile.to_dict(), "single_card_only": False})
    assert single_card_exc.value.code == "invalid_request"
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

    def _noop_cb(_w, _prof):
        return None

    with pytest.raises(BoxError) as reuse_exc:
        DitDenoiseGraphController(
            worker,
            profile,
            ops,
            recapture_bucket=_noop_cb,
            verify_replay=_noop_cb,
            allow_reuse_graph_pool=True,
        )
    assert reuse_exc.value.code == "invalid_request"

    # Missing recapture or verify callback fails closed at construction.
    for kwargs in (
        {},
        {"recapture_bucket": _noop_cb},
        {"verify_replay": _noop_cb},
    ):
        with pytest.raises(BoxError) as cb_exc:
            DitDenoiseGraphController(worker, profile, ops, **kwargs)
        assert cb_exc.value.code == "restart_required"

    controller = DitDenoiseGraphController(
        worker, profile, ops, recapture_bucket=_noop_cb, verify_replay=_noop_cb
    )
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
        worker2,
        profile,
        contaminated_ops,
        recapture_bucket=recapture_ok,
        verify_replay=verify_ok,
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
    ctrl = DitDenoiseGraphController(
        worker,
        profile,
        ops,
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: None,
    )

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

    # Non-denoise control window (e.g. GET /v1/models): must NOT report graph_replayed.
    win_ctrl = ctrl.begin_replay_window()
    w_ctrl = ctrl.finish_replay_window(win_ctrl, require_replay=False)
    assert w_ctrl.state == "no_denoise_window"
    assert w_ctrl.passed is False
    assert w_ctrl.replays == 0

    # Direct exported helper on an idle/control window must also return no_denoise_window.
    w_helper_ctrl = evaluate_dit_replay_witness(
        worker,
        profile,
        before={
            "replays": runner.replays,
            "captures": runner.captures,
            "eager_calls": runner.eager_calls,
        },
        require_replay=False,
    )
    assert w_helper_ctrl.state == "no_denoise_window"
    assert w_helper_ctrl.passed is False
    assert w_helper_ctrl.replays == 0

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

        with_release_old = Command(
            "install",
            "tx-ro",
            "tx-ro",
            monotonic() + 30.0,
            identity,
            {**patch1.payload(), "rebuild": ["recapture"], "release_old": True},
        )
        assert decode(service.prepare(with_release_old)["rejection"])["code"] == "invalid_request"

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

        rb_base_id = service.endpoint.identity
        patch_rb_receipt = PatchSpec(
            patch_id="p-dit-rb-receipt",
            module=f"{pkg}.step",
            instance_id=rb_base_id.instance_id,
            generation=rb_base_id.generation,
            base_hash=source_hash(base.replace("+ 1", "+ 5")),
            targets=("denoise_step",),
            source=base.replace("+ 1", "+ 8"),
        )
        cmd_rb_receipt = Command(
            "install",
            "tx-rb-receipt",
            "tx-rb-receipt",
            monotonic() + 30.0,
            rb_base_id,
            {**patch_rb_receipt.payload(), "rebuild": ["recapture"]},
        )
        assert service.prepare(cmd_rb_receipt)["authorized"] == "tx-rb-receipt"
        orig_apply = service.endpoint.apply_prepared
        captures_before = runner.captures

        def _apply_returning_rolled_back(cmd, plan, *, checkpoint):
            from inferrsi.box.protocol import encode
            from inferrsi.box.protocol import receipt as make_receipt

            return encode(
                make_receipt(
                    cmd,
                    service.endpoint.identity,
                    "rolled_back",
                    phase="rolled_back",
                    details={"reason": "injected post-apply rollback"},
                )
            )

        service.endpoint.apply_prepared = _apply_returning_rolled_back
        try:
            with pytest.raises(BoxError) as rb_commit_exc:
                service.group_commit(cmd_rb_receipt)
        finally:
            service.endpoint.apply_prepared = orig_apply
        assert rb_commit_exc.value.code == "rebuild_failed"
        assert runner.captures == captures_before
        assert ctrl.torn_down is True
        assert service.endpoint._isolated is False

        rb_receipt_reply = decode(service.group_rollback(cmd_rb_receipt))
        assert rb_receipt_reply["code"] == "rolled_back"
        assert rb_receipt_reply["details"]["dit_graph"]["rollback_fresh_pool_recaptured"] is True
        assert rb_receipt_reply["details"]["dit_graph"]["fresh_pool_allocated"] is True
        assert runner.captures == captures_before + 1
        assert ctrl.torn_down is False
        assert service.endpoint._isolated is False
        service.verify_runtime()
        assert step_mod.denoise_step(10) == 15
        assert runner.replay_step(profile.bucket.bucket_id) == 15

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


def test_wan22_expert_key_binding_rejects_opposite_expert_mismatch_and_replay(monkeypatch):
    profile_t1 = _wan22_profile("transformer")
    profile_t2 = _wan22_profile("transformer_2")
    ops = _FakeNpuDeviceOps()

    # 1. Opposite-expert string bucket is refused.
    runner_only_t2 = _FakeGraphedForward(enabled=True, pool=(0, 1))
    runner_only_t2.capture(profile_t2.bucket.bucket_id, "g-t2", lambda: "t2")
    worker_only_t2 = _graph_worker(runner_only_t2)
    _install_fake_upstream_graph_module(monkeypatch, [runner_only_t2])
    with pytest.raises(BoxError) as mismatch_exc:
        DitDenoiseGraphController(
            worker_only_t2,
            profile_t1,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
        )
    assert mismatch_exc.value.code == "restart_required"

    # 2. Same-expert, different-width string bucket (1664 vs 832) is refused.
    runner_wrong_width = _FakeGraphedForward(enabled=True, pool=(0, 2))
    runner_wrong_width.capture("480x1664x17@4:transformer", "g-wide", lambda: "wide")
    worker_wrong_width = _graph_worker(runner_wrong_width)
    _install_fake_upstream_graph_module(monkeypatch, [runner_wrong_width])
    with pytest.raises(BoxError) as width_exc:
        DitDenoiseGraphController(
            worker_wrong_width,
            profile_t1,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
        )
    assert width_exc.value.code == "restart_required"

    # 3. Upstream GraphedForward kwargs_signature key shape:
    #    key = (kwargs_signature(variant), kwargs_signature(kwargs))
    def _sig(val):
        if isinstance(val, dict):
            return ("dict", tuple((str(k), _sig(v)) for k, v in sorted(val.items())))
        if isinstance(val, tuple):
            return ("tuple", tuple(_sig(v) for v in val))
        return ("value", type(val).__name__, val)

    key_t1 = (
        _sig(None),
        _sig(
            {
                "component": "transformer",
                "height": 480,
                "width": 832,
                "num_frames": 17,
                "num_inference_steps": 4,
            }
        ),
    )
    key_t2 = (
        _sig(None),
        _sig(
            {
                "component": "transformer_2",
                "height": 480,
                "width": 832,
                "num_frames": 17,
                "num_inference_steps": 4,
            }
        ),
    )
    key_t1_wrong_width = (
        _sig(None),
        _sig(
            {
                "component": "transformer",
                "height": 480,
                "width": 1664,
                "num_frames": 17,
                "num_inference_steps": 4,
            }
        ),
    )

    # Upstream-shaped wrong-width entry is refused.
    runner_sig_wide = _FakeGraphedForward(enabled=True, pool=(0, 3))
    runner_sig_wide.capture(key_t1_wrong_width, "g-wide", lambda: "wide")
    worker_sig_wide = _graph_worker(runner_sig_wide)
    _install_fake_upstream_graph_module(monkeypatch, [runner_sig_wide])
    with pytest.raises(BoxError) as sig_wide_exc:
        DitDenoiseGraphController(
            worker_sig_wide,
            profile_t1,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
        )
    assert sig_wide_exc.value.code == "restart_required"

    # Upstream-shaped matching key enrolls cleanly; replaying transformer_2 yields 0 replays.
    runner_both = _FakeGraphedForward(enabled=True, pool=(0, 4))
    runner_both.capture(key_t1, "g-t1", lambda: "t1")
    runner_both.capture(key_t2, "g-t2", lambda: "t2")
    worker_both = _graph_worker(runner_both)
    _install_fake_upstream_graph_module(monkeypatch, [runner_both])
    ctrl = DitDenoiseGraphController(
        worker_both,
        profile_t1,
        ops,
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: None,
    )
    ctrl.verify_runtime()

    win_wrong = ctrl.begin_replay_window()
    assert runner_both.replay_step(key_t2) == "t2"
    w_wrong = ctrl.finish_replay_window(win_wrong)
    assert w_wrong.state == "no_graph_replay"
    assert w_wrong.passed is False
    assert w_wrong.replays == 0

    win_right = ctrl.begin_replay_window()
    assert runner_both.replay_step(key_t1) == "t1"
    w_right = ctrl.finish_replay_window(win_right)
    assert w_right.state == "graph_replayed"
    assert w_right.passed is True
    assert w_right.replays == 1

    # Direct helper: capturing both experts at the same shape and replaying only
    # transformer_2 must NOT pass for transformer (both with and without controller).
    raw_both = _FakeGraphedForward(enabled=True, pool=(0, 51))
    raw_both.capture(key_t1, "g-raw-t1", lambda: "t1-out")
    raw_both.capture(key_t2, "g-raw-t2", lambda: "t2-out")
    worker_raw_both = _graph_worker(raw_both)
    raw_before = {
        "replays": raw_both.replays,
        "captures": raw_both.captures,
        "eager_calls": raw_both.eager_calls,
    }
    assert raw_both.replay_step(key_t2) == "t2-out"
    w_raw_other = evaluate_dit_replay_witness(
        worker_raw_both, profile_t1, before=raw_before
    )
    assert w_raw_other.state == "no_graph_replay"
    assert w_raw_other.passed is False
    assert w_raw_other.replays == 0

    # With an enrolled controller, direct helper rejects opposite-expert replay and
    # passes when the enrolled expert itself replays with a bound guard baseline.
    ctrl_before = {
        "replays": runner_both.replays,
        "captures": runner_both.captures,
        "eager_calls": runner_both.eager_calls,
        "guard_replays": ctrl.guard.replay_buckets.get(profile_t1.bucket.bucket_id, 0),
        "pool_id": ctrl.active_pool_id,
        "guard_id": id(ctrl.guard),
    }
    assert runner_both.replay_step(key_t2) == "t2"
    w_ctrl_other = evaluate_dit_replay_witness(
        worker_both, profile_t1, before=ctrl_before
    )
    assert w_ctrl_other.state == "no_graph_replay"
    assert w_ctrl_other.passed is False
    assert w_ctrl_other.replays == 0
    assert runner_both.replay_step(key_t1) == "t1"
    w_ctrl_own = evaluate_dit_replay_witness(
        worker_both, profile_t1, before=ctrl_before
    )
    assert w_ctrl_own.state == "graph_replayed"
    assert w_ctrl_own.passed is True
    assert w_ctrl_own.replays == 1

    # 4. Read-only (pybind-like __slots__=()) graph handle still gets guarded via entry proxy.
    class _ReadOnlyGraph:
        __slots__ = ("_fn",)

        def __init__(self, fn):
            self._fn = fn

        def replay(self):
            return self._fn()

    runner_ro = _FakeGraphedForward(enabled=True, pool=(0, 5))
    runner_ro._entries[key_t1] = SimpleNamespace(graph=_ReadOnlyGraph(lambda: "ro-ok"))
    worker_ro = _graph_worker(runner_ro)
    _install_fake_upstream_graph_module(monkeypatch, [runner_ro])
    ctrl_ro = DitDenoiseGraphController(
        worker_ro,
        profile_t1,
        ops,
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: None,
    )
    win_ro = ctrl_ro.begin_replay_window()
    assert runner_ro.replay_step(key_t1) == "ro-ok"
    w_ro = ctrl_ro.finish_replay_window(win_ro)
    assert w_ro.state == "graph_replayed"
    assert w_ro.passed is True
    assert w_ro.replays == 1


def test_real_wan22_predict_noise_forward_kwargs_and_lru_eviction_witness(monkeypatch):
    """Real vllm-omni 06a28821 Wan2.2 predict_noise keys lack height/width/num_frames/steps."""
    from inferrsi.box.repos.vllm_omni import bind_dit_profile_cache_key, capture_dit_profile_key

    profile_t1 = _wan22_profile("transformer")
    ops = _FakeNpuDeviceOps()

    def _sig(val):
        if isinstance(val, dict):
            return ("dict", tuple((str(k), _sig(v)) for k, v in sorted(val.items())))
        if isinstance(val, tuple):
            return ("tuple", tuple(_sig(v) for v in val))
        return ("value", type(val).__name__, val)

    # Exact shape of GraphedForward.__call__ key from pipeline_wan2_2.py:1625-1636:
    # variant=None, kwargs={attention_kwargs, component, current_model, encoder_hidden_states,
    # hidden_states, return_dict, timestep}.
    real_t1_key = (
        _sig(None),
        _sig(
            {
                "attention_kwargs": None,
                "component": "transformer",
                "current_model": "high_noise",
                "encoder_hidden_states": ("tensor", (1, 512, 4096), "bfloat16", "npu:0"),
                "hidden_states": ("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),
                "return_dict": False,
                "timestep": ("tensor", (1,), "int64", "npu:0"),
            }
        ),
    )
    real_t2_key = (
        _sig(None),
        _sig(
            {
                "attention_kwargs": None,
                "component": "transformer_2",
                "current_model": "low_noise",
                "encoder_hidden_states": ("tensor", (1, 512, 4096), "bfloat16", "npu:0"),
                "hidden_states": ("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),
                "return_dict": False,
                "timestep": ("tensor", (1,), "int64", "npu:0"),
            }
        ),
    )
    real_t1_other_shape = (
        _sig(None),
        _sig(
            {
                "attention_kwargs": None,
                "component": "transformer",
                "current_model": "high_noise",
                "encoder_hidden_states": ("tensor", (1, 512, 4096), "bfloat16", "npu:0"),
                "hidden_states": ("tensor", (1, 16, 5, 60, 208), "bfloat16", "npu:0"),
                "return_dict": False,
                "timestep": ("tensor", (1,), "int64", "npu:0"),
            }
        ),
    )

    # Without capture-time key binding, real Wan2.2 forward-kwargs keys still fail closed.
    runner_unbound = _FakeGraphedForward(enabled=True, pool=(0, 70))
    runner_unbound.capture(real_t1_key, "g-real-t1", lambda: "t1-real")
    worker_unbound = _graph_worker(runner_unbound)
    _install_fake_upstream_graph_module(monkeypatch, [runner_unbound])
    with pytest.raises(BoxError) as unbound_exc:
        DitDenoiseGraphController(
            worker_unbound,
            profile_t1,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
        )
    assert unbound_exc.value.code == "restart_required"

    # Binding opposite expert is rejected even when explicitly passed.
    runner_opp = _FakeGraphedForward(enabled=True, pool=(0, 71))
    runner_opp.capture(real_t2_key, "g-real-t2", lambda: "t2-real")
    with pytest.raises(BoxError) as opp_exc:
        bind_dit_profile_cache_key(runner_opp, profile_t1, real_t2_key)
    assert opp_exc.value.code == "restart_required"

    # Binding wrong-width canonical string or 5-element flat tuple key is rejected,
    # while matching canonical string and 5-element flat tuple keys bind cleanly.
    wrong_str_key = "480x1664x17@4:transformer"
    right_str_key = "480x832x17@4:transformer"
    wrong_flat_key = (480, 1664, 17, 4, "transformer")
    right_flat_key = (480, 832, 17, 4, "transformer")
    runner_canon = _FakeGraphedForward(enabled=True, pool=(0, 71))
    runner_canon.capture(wrong_str_key, "g-w-str", lambda: "w-str")
    runner_canon.capture(right_str_key, "g-r-str", lambda: "r-str")
    runner_canon.capture(wrong_flat_key, "g-w-flat", lambda: "w-flat")
    runner_canon.capture(right_flat_key, "g-r-flat", lambda: "r-flat")
    for bad_key in (wrong_str_key, wrong_flat_key):
        with pytest.raises(BoxError) as dim_exc:
            bind_dit_profile_cache_key(runner_canon, profile_t1, bad_key)
        assert dim_exc.value.code == "restart_required"
        with pytest.raises(BoxError) as ctrl_dim_exc:
            DitDenoiseGraphController(
                _graph_worker(runner_canon),
                profile_t1,
                ops,
                recapture_bucket=lambda _w, _p: None,
                verify_replay=lambda _w, _p: None,
                expected_cache_key=bad_key,
            )
        assert ctrl_dim_exc.value.code == "restart_required"
    assert bind_dit_profile_cache_key(runner_canon, profile_t1, right_str_key) == right_str_key
    assert bind_dit_profile_cache_key(runner_canon, profile_t1, right_flat_key) == right_flat_key

    # Capture-time binding enrolls the real Wan2.2 key, rejects other-shape replays,
    # and recaptures on a fresh pool.
    runner_real = _FakeGraphedForward(enabled=True, pool=(0, 72))
    worker_real = _graph_worker(runner_real)
    _install_fake_upstream_graph_module(monkeypatch, [runner_real])

    def _capture_t1(w, _p):
        w.model_runner.pipeline._denoise_graph_runner.capture(
            real_t1_key, f"g-real-{runner_real.captures + 1}", lambda: "t1-real"
        )

    bound = capture_dit_profile_key(worker_real, profile_t1, _capture_t1)
    assert bound == real_t1_key
    runner_real.capture(real_t2_key, "g-real-t2", lambda: "t2-real")
    runner_real.capture(real_t1_other_shape, "g-real-wide", lambda: "t1-wide")

    def _recapture_real(w, _p):
        ops.capturing = True
        try:
            _capture_t1(w, _p)
        finally:
            ops.capturing = False

    ctrl = DitDenoiseGraphController(
        worker_real,
        profile_t1,
        ops,
        recapture_bucket=_recapture_real,
        verify_replay=lambda w, _p: w.model_runner.pipeline._denoise_graph_runner.replay_step(
            real_t1_key
        ),
    )
    ctrl.verify_runtime()

    win_other_shape = ctrl.begin_replay_window()
    assert runner_real.replay_step(real_t1_other_shape) == "t1-wide"
    assert runner_real.replay_step(real_t2_key) == "t2-real"
    w_other = ctrl.finish_replay_window(win_other_shape)
    assert w_other.state == "no_graph_replay"
    assert w_other.passed is False
    assert w_other.replays == 0

    win_exact = ctrl.begin_replay_window()
    assert runner_real.replay_step(real_t1_key) == "t1-real"
    w_exact = ctrl.finish_replay_window(win_exact)
    assert w_exact.state == "graph_replayed"
    assert w_exact.passed is True
    assert w_exact.replays == 1

    # Fresh-pool recapture re-resolves the bound real Wan2.2 key cleanly.
    _, proof = ctrl.release_and_recapture(targets=(), swap_code=lambda: None)
    assert proof["fresh_pool_allocated"] is True
    assert ctrl.pool_epoch == 1

    # 1-slot LRU eviction negative control: an unattributed runner with 1 entry whose
    # cumulative runner.replays increased via an evicted other key must NOT pass.
    lru_runner = _FakeGraphedForward(enabled=True, pool=(0, 80))
    lru_runner.capture(real_t1_key, "g-lru-t1", lambda: "t1")
    # This block asserts replay attribution, not provenance: treat the binding as
    # capture-established so the witness may attest, as a real capture would.
    bind_dit_profile_cache_key(lru_runner, profile_t1, real_t1_key)
    lru_runner._inferrsi_bound_key_sources[profile_t1.bucket.bucket_id] = "capture"
    lru_worker = _graph_worker(lru_runner)
    before_lru = {
        "replays": lru_runner.replays,
        "captures": lru_runner.captures,
        "eager_calls": lru_runner.eager_calls,
    }
    # Simulate 1-slot LRU eviction: evict t1, capture+replay t2, then re-capture t1 without replay.
    lru_runner._entries.clear()
    lru_runner.capture(real_t2_key, "g-lru-t2", lambda: "t2")
    assert lru_runner.replay_step(real_t2_key) == "t2"
    lru_runner._entries.clear()
    lru_runner.capture(real_t1_key, "g-lru-t1-new", lambda: "t1-new")
    assert len(lru_runner._entries) == 1
    assert lru_runner.replays - before_lru["replays"] == 1
    w_lru = evaluate_dit_replay_witness(
        lru_worker, profile_t1, before=before_lru, expected_cache_key=real_t1_key
    )
    assert w_lru.state == "no_graph_replay"
    assert w_lru.passed is False
    assert w_lru.replays == 0

    # Also test enrolled controller with missing guard_replays baseline under 1-slot runner:
    # must refuse unattributed runner-wide fallback instead of passing on evicted replays.
    w_missing_base = evaluate_dit_replay_witness(
        worker_real,
        profile_t1,
        before={"replays": 0, "captures": 0, "eager_calls": 0},
        expected_cache_key=real_t1_key,
    )
    assert w_missing_base.state == "no_graph_replay"
    assert w_missing_base.passed is False
    assert w_missing_base.replays == 0

    # Unbaselined lifetime replay count (before=None) must NOT pass an idle observation window
    # for either an enrolled guard or a per-entry counter.
    pre_count = ctrl.guard.replay_buckets.get(profile_t1.bucket.bucket_id, 0)
    assert pre_count >= 1
    w_unbaselined_guard = evaluate_dit_replay_witness(
        worker_real, profile_t1, before=None, expected_cache_key=real_t1_key
    )
    assert w_unbaselined_guard.state == "no_graph_replay"
    assert w_unbaselined_guard.passed is False
    assert w_unbaselined_guard.replays == 0

    # Same-window idle control with bound baseline -> no_graph_replay; +1 replay -> graph_replayed.
    bound_before = {
        "guard_replays": pre_count,
        "guard_id": id(ctrl.guard),
        "pool_id": ctrl.active_pool_id,
        "captures": runner_real.captures,
        "eager_calls": runner_real.eager_calls,
    }
    w_idle_bound = evaluate_dit_replay_witness(
        worker_real, profile_t1, before=bound_before, expected_cache_key=real_t1_key
    )
    assert w_idle_bound.state == "no_graph_replay"
    assert w_idle_bound.passed is False
    assert w_idle_bound.replays == 0

    assert runner_real.replay_step(real_t1_key) == "t1-real"
    w_pos_bound = evaluate_dit_replay_witness(
        worker_real, profile_t1, before=bound_before, expected_cache_key=real_t1_key
    )
    assert w_pos_bound.state == "graph_replayed"
    assert w_pos_bound.passed is True
    assert w_pos_bound.replays == 1

    # Pool identity mismatch fails closed even when replay delta is positive.
    w_pool_mismatch = evaluate_dit_replay_witness(
        worker_real,
        profile_t1,
        before={**bound_before, "pool_id": [999, 999]},
        expected_cache_key=real_t1_key,
    )
    assert w_pool_mismatch.state == "no_graph_replay"
    assert w_pool_mismatch.passed is False
    assert w_pool_mismatch.replays == 0

    # Per-entry counter without enrolled guard: 3 prior replays with before=None must NOT pass;
    # with start=3 (idle) -> no_graph_replay; with start=2 (+1 in window) -> graph_replayed.
    entry_runner = _FakeGraphedForward(enabled=True, pool=(0, 81))
    entry_runner.capture(real_t1_key, "g-entry-t1", lambda: "t1")
    entry_obj = entry_runner._entries[real_t1_key]
    entry_obj.replays = 3
    # Same as above: attribution assertions, not provenance.
    bind_dit_profile_cache_key(entry_runner, profile_t1, real_t1_key)
    entry_runner._inferrsi_bound_key_sources[profile_t1.bucket.bucket_id] = "capture"
    entry_worker = _graph_worker(entry_runner)

    w_entry_unbaselined = evaluate_dit_replay_witness(
        entry_worker, profile_t1, before=None, expected_cache_key=real_t1_key
    )
    assert w_entry_unbaselined.state == "no_graph_replay"
    assert w_entry_unbaselined.passed is False
    assert w_entry_unbaselined.replays == 0

    w_entry_idle = evaluate_dit_replay_witness(
        entry_worker,
        profile_t1,
        before={"bucket_replays": 3, "entry_id": id(entry_obj), "pool_id": [0, 81]},
        expected_cache_key=real_t1_key,
    )
    assert w_entry_idle.state == "no_graph_replay"
    assert w_entry_idle.passed is False
    assert w_entry_idle.replays == 0

    w_entry_pos = evaluate_dit_replay_witness(
        entry_worker,
        profile_t1,
        before={"bucket_replays": 2, "entry_id": id(entry_obj), "pool_id": [0, 81]},
        expected_cache_key=real_t1_key,
    )
    assert w_entry_pos.state == "graph_replayed"
    assert w_entry_pos.passed is True
    assert w_entry_pos.replays == 1

    # Missing start pool_id or entry_id/guard_id must fail closed even when counter delta > 0.
    for incomplete_entry_before in (
        {"bucket_replays": 1},
        {"bucket_replays": 2, "entry_id": id(entry_obj)},
        {"bucket_replays": 2, "pool_id": [0, 81]},
    ):
        w_inc_entry = evaluate_dit_replay_witness(
            entry_worker,
            profile_t1,
            before=incomplete_entry_before,
            expected_cache_key=real_t1_key,
        )
        assert w_inc_entry.state == "no_graph_replay"
        assert w_inc_entry.passed is False
        assert w_inc_entry.replays == 0

    for incomplete_guard_before in (
        {"guard_replays": pre_count},
        {"guard_replays": pre_count, "guard_id": id(ctrl.guard)},
        {"guard_replays": pre_count, "pool_id": ctrl.active_pool_id},
    ):
        w_inc_guard = evaluate_dit_replay_witness(
            worker_real,
            profile_t1,
            before=incomplete_guard_before,
            expected_cache_key=real_t1_key,
        )
        assert w_inc_guard.state == "no_graph_replay"
        assert w_inc_guard.passed is False
        assert w_inc_guard.replays == 0

    # Controller DitReplayWindowStart snapshot works directly with evaluate_dit_replay_witness.
    snap_start = ctrl.begin_replay_window()
    w_snap_idle = evaluate_dit_replay_witness(
        worker_real, profile_t1, before=snap_start, expected_cache_key=real_t1_key
    )
    assert w_snap_idle.state == "no_graph_replay"
    assert w_snap_idle.passed is False
    assert w_snap_idle.replays == 0
    assert runner_real.replay_step(real_t1_key) == "t1-real"
    w_snap_pos = evaluate_dit_replay_witness(
        worker_real, profile_t1, before=snap_start, expected_cache_key=real_t1_key
    )
    assert w_snap_pos.state == "graph_replayed"
    assert w_snap_pos.passed is True
    assert w_snap_pos.replays == 1


def test_ascend_worker_extension_boot_install_rollback_and_missing_hooks(tmp_path, monkeypatch):
    from inferrsi.box.repos.vllm_omni import AscendDiffusionWorkerExtension

    pkg = "omni_dit_ext_pkg"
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
        runner.capture(profile.bucket.bucket_id, "g0", lambda: step_mod.denoise_step(2))
        ops = _FakeNpuDeviceOps()
        _install_fake_upstream_graph_module(monkeypatch, [runner])

        fake_dw_mod = ModuleType("vllm_omni.diffusion.worker.diffusion_worker")
        fake_npu = SimpleNamespace(
            device_count=lambda: 1,
            device=lambda _dev: nullcontext(),
            current_device=lambda: 0,
            set_device=lambda _idx: None,
            synchronize=lambda: None,
            graph_pool_handle=lambda: ops.allocate_pool(None),
            empty_cache=lambda: ops.empty_cache(None),
            memory_allocated=lambda _dev: ops.allocated_bytes,
            memory_reserved=lambda _dev: ops.allocated_bytes * 2,
            is_current_stream_capturing=lambda: ops.capturing,
        )
        backend = AscendDiffusionBackend(npu=fake_npu)

        class _FakeWorker(AscendDiffusionWorkerExtension):
            box_backend = backend

            def __init__(self, *, with_hooks: bool):
                w = _graph_worker(runner)
                self.rank = w.rank
                self.stage_id = w.stage_id
                self.od_config = w.od_config
                self.device = w.device
                self.model_runner = w.model_runner
                self.synchronize_device = w.synchronize_device
                if with_hooks:
                    self.box_recapture_dit_bucket = self._recapture
                    self.box_verify_dit_replay = self._verify

            def _recapture(self, worker, prof):
                ops.capturing = True
                try:
                    step_mod.denoise_step(2)
                    worker.model_runner.pipeline._denoise_graph_runner.capture(
                        prof.bucket.bucket_id,
                        f"g-{runner.captures + 1}",
                        lambda: step_mod.denoise_step(2),
                    )
                finally:
                    ops.capturing = False

            def _verify(self, worker, prof):
                worker.model_runner.pipeline._denoise_graph_runner.replay_step(
                    prof.bucket.bucket_id
                )

        fake_dw_mod.DiffusionWorker = _FakeWorker
        for name in ("vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.worker"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.worker.diffusion_worker", fake_dw_mod)

        cfg = VllmOmniConfig(
            model="demo",
            module_prefixes=(f"{pkg}.",),
            dit_graph_profile=profile,
        )
        ident = {
            "instance_id": "inst-ext",
            "lease_id": "lease-ext",
            "participant": "stage0-rank0",
            "generation": 0,
            "activation_id": "act-0",
        }

        # Without callbacks, box_verify_boot refuses the profile before admitting it.
        missing_hooks_worker = _FakeWorker(with_hooks=False)
        with pytest.raises(BoxError) as boot_exc:
            missing_hooks_worker.box_verify_boot(ident, cfg.to_dict())
        assert boot_exc.value.code == "restart_required"

        # With callbacks wired on the extension, boot -> install -> rollback all pass.
        ext_worker = _FakeWorker(with_hooks=True)
        boot = ext_worker.box_verify_boot(ident, cfg.to_dict())
        assert boot["dit_graph"]["bucket_id"] == profile.bucket.bucket_id
        svc = ext_worker.box_service
        patch = PatchSpec(
            patch_id="p-ext",
            module=f"{pkg}.step",
            instance_id="inst-ext",
            generation=0,
            base_hash=source_hash(base),
            targets=("denoise_step",),
            source=base.replace("+ 1", "+ 4"),
        )
        cmd = Command(
            "install",
            "tx-ext-1",
            "tx-ext-1",
            monotonic() + 30.0,
            svc.endpoint.identity,
            {**patch.payload(), "rebuild": ["recapture"]},
        )
        assert svc.prepare(cmd)["authorized"] == "tx-ext-1"
        commit_reply = decode(svc.group_commit(cmd))
        assert commit_reply["code"] == "ok"
        assert step_mod.denoise_step(2) == 6
        rb_reply = decode(svc.group_rollback(cmd))
        assert rb_reply["code"] == "rolled_back"
        assert rb_reply["details"]["dit_graph"]["rollback_fresh_pool_recaptured"] is True
        assert step_mod.denoise_step(2) == 3
    finally:
        for name in (pkg, f"{pkg}.step"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def _z_image_call_key(latents_shape: tuple[int, ...], prompt_tokens: int):
    """Exact shape of the Z-Image GraphedForward.__call__ key observed on device.

    ``kwargs_signature`` renders the denoise kwargs as ``('dict', ((name, sig), ...))``
    with no height/width/num_frames/steps field: the only bucket-size evidence inside
    the key is the ``latents`` tensor shape.
    """
    return (
        ("value", "NoneType", None),
        (
            "dict",
            (
                (
                    "latents",
                    ("list", (("tensor", latents_shape, "torch.bfloat16", "npu"),)),
                ),
                (
                    "prompt_embeds",
                    ("list", (("tensor", (prompt_tokens, 2560), "torch.bfloat16", "npu"),)),
                ),
                ("timestep", ("tensor", (1,), "torch.float32", "npu")),
            ),
        ),
    )


def test_controller_refuses_expected_key_outside_declared_bucket_shapes(monkeypatch):
    """#1139 PR-2: an expected cache key from another bucket must not enroll."""
    from inferrsi.box.repos.vllm_omni import DitGraphKeyShape

    key_512 = _z_image_call_key((16, 1, 64, 64), 10)
    key_256 = _z_image_call_key((16, 1, 32, 32), 25)

    declared = DitGraphProfile(
        pipeline_kind="z_image",
        bucket=DitGraphBucket(height=256, width=256, num_frames=1, num_inference_steps=4),
        key_shapes=(DitGraphKeyShape(field="latents", shape=(16, 1, 32, 32)),),
    )

    # Profile round-trips the declared key shapes through the Box config.
    cfg = VllmOmniConfig(model="demo-z", dit_graph_profile=declared)
    assert VllmOmniConfig.from_dict(cfg.to_dict()) == cfg
    assert declared.to_dict()["key_shapes"] == [{"field": "latents", "shape": [16, 1, 32, 32]}]
    assert "key_shapes" not in _z_image_profile().to_dict()

    # Malformed declarations are refused at profile construction.
    with pytest.raises(ValueError, match="key_shapes"):
        DitGraphProfile(
            pipeline_kind="z_image", bucket=declared.bucket, key_shapes=[declared.key_shapes[0]]
        )
    with pytest.raises(ValueError, match="same field twice"):
        DitGraphProfile(
            pipeline_kind="z_image",
            bucket=declared.bucket,
            key_shapes=(declared.key_shapes[0], declared.key_shapes[0]),
        )
    with pytest.raises(ValueError, match="positive integers"):
        DitGraphKeyShape(field="latents", shape=(16, 0, 32, 32))

    # Both entries are live: the engine-startup 512x512 profile graph (least recently
    # used, first in iteration order) and the real 256x256 denoise graph (most recent).
    runner = _FakeGraphedForward(enabled=True, pool=(1, 0))
    runner.capture(key_512, "g-512", lambda: "512")
    runner.capture(key_256, "g-256", lambda: "256")
    worker = _graph_worker(runner)
    _install_fake_upstream_graph_module(monkeypatch, [runner])
    ops = _FakeNpuDeviceOps()

    with pytest.raises(BoxError) as wrong_exc:
        DitDenoiseGraphController(
            worker,
            declared,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key=key_512,
        )
    assert wrong_exc.value.code == "restart_required"
    assert "latents" in str(wrong_exc.value)
    # A refused key leaves no enrollment side effects on the runner.
    assert not hasattr(runner, "_inferrsi_bound_keys")
    assert not hasattr(runner, "_inferrsi_dit_guards")

    # A declared field the key does not carry at all is refused too.
    with pytest.raises(BoxError) as missing_exc:
        DitDenoiseGraphController(
            worker,
            DitGraphProfile(
                pipeline_kind="z_image",
                bucket=declared.bucket,
                key_shapes=(DitGraphKeyShape(field="hidden_states", shape=(1, 16, 5, 60, 104)),),
            ),
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key=key_256,
        )
    assert missing_exc.value.code == "restart_required"

    # Without a declared shape contract an unprovenanced shape-less key cannot enroll.
    with pytest.raises(BoxError) as unprovenanced_exc:
        DitDenoiseGraphController(
            worker,
            DitGraphProfile(pipeline_kind="z_image", bucket=declared.bucket),
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key=key_256,
        )
    assert unprovenanced_exc.value.code == "restart_required"
    assert "key_shapes" in str(unprovenanced_exc.value)

    # The most-recently-used key for the declared bucket enrolls and replays.
    ctrl = DitDenoiseGraphController(
        worker,
        declared,
        ops,
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: runner.replay_step(key_256),
        expected_cache_key=key_256,
    )
    assert ctrl.describe()["bucket_id"] == "256x256x1@4"
    assert runner._inferrsi_bound_keys == {"256x256x1@4": key_256}
    window = ctrl.begin_replay_window()
    assert runner.replay_step(key_256) == "256"
    witness = ctrl.finish_replay_window(window)
    assert witness.state == "graph_replayed"
    assert witness.passed is True
    assert witness.replays == 1

    # Canonical keys keep their existing behaviour: dimensions are still compared.
    with pytest.raises(BoxError) as canonical_exc:
        DitDenoiseGraphController(
            worker,
            declared,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key="512x512x1@4",
        )
    assert canonical_exc.value.code == "restart_required"


def test_controller_rebind_does_not_upgrade_a_caller_binding():
    """Re-binding a caller's key must not launder its provenance into trusted.

    ``_enroll_live_runner`` and ``_recapture_on_fresh_pool`` bind the key
    ``_resolve_profile_entry`` returned, and that key can be the one a caller bound. Since
    the controller resolved it *from* that binding, the second bind adds no bucket evidence.
    """
    from inferrsi.box.repos.vllm_omni import bind_dit_profile_cache_key
    from inferrsi.box.repos.vllm_omni.dit_graph import _bind_profile_cache_key

    profile = _wan22_profile("transformer")
    key = (
        ("value", "NoneType", None),
        (
            "dict",
            (
                ("component", ("value", "str", "transformer")),
                ("current_model", ("value", "str", "high_noise")),
                (
                    "hidden_states",
                    ("list", (("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),)),
                ),
            ),
        ),
    )
    runner = _FakeGraphedForward(enabled=True, pool=(0, 91))
    runner.capture(key, "g-caller-91", lambda: "t1")
    runner._entries[key].replays = 3
    bind_dit_profile_cache_key(runner, profile, key)
    bucket_id = profile.bucket.bucket_id
    assert runner._inferrsi_bound_key_sources[bucket_id] == "caller"

    # What the controller does on enroll and on recapture.
    _bind_profile_cache_key(runner, profile, key, source="controller")
    assert runner._inferrsi_bound_key_sources[bucket_id] == "caller"

    worker = _graph_worker(runner)
    witness = evaluate_dit_replay_witness(
        worker,
        profile,
        before={"bucket_replays": 2, "entry_id": id(runner._entries[key]), "pool_id": [0, 91]},
    )
    assert witness.state == "unverified"
    assert witness.passed is False

    # A capture of the same key does carry new evidence and may upgrade it.
    _bind_profile_cache_key(runner, profile, key, source="capture")
    assert runner._inferrsi_bound_key_sources[bucket_id] == "capture"


def test_controller_enrollment_keeps_a_caller_binding_untrusted(monkeypatch):
    """Enrolling without an expected key must not launder a caller-bound key.

    ``_enroll_live_runner`` resolves the key from the caller's own binding when
    ``expected_cache_key`` is ``None``, so this drives the whole construction path rather
    than the shared binder alone.
    """
    from inferrsi.box.repos.vllm_omni import bind_dit_profile_cache_key

    profile = _wan22_profile("transformer")
    key = (
        ("value", "NoneType", None),
        (
            "dict",
            (
                ("component", ("value", "str", "transformer")),
                ("current_model", ("value", "str", "high_noise")),
                (
                    "hidden_states",
                    ("list", (("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),)),
                ),
            ),
        ),
    )
    runner = _FakeGraphedForward(enabled=True, pool=(0, 92))
    runner.capture(key, "g-caller-92", lambda: "t1")
    runner._entries[key].replays = 3
    bind_dit_profile_cache_key(runner, profile, key)
    bucket_id = profile.bucket.bucket_id
    assert runner._inferrsi_bound_key_sources[bucket_id] == "caller"

    worker = _graph_worker(runner)
    _install_fake_upstream_graph_module(monkeypatch, [runner])
    ctrl = DitDenoiseGraphController(
        worker,
        profile,
        _FakeNpuDeviceOps(),
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: None,
    )
    # Enrollment resolved the caller's own binding and re-bound it: provenance is unchanged.
    assert ctrl._active_key == key
    assert runner._inferrsi_bound_key_sources[bucket_id] == "caller"

    # The controller's own window witness must not attest it either.
    window = ctrl.begin_replay_window()
    assert runner.replay_step(key) == "t1"
    witness = ctrl.finish_replay_window(window)
    assert witness.state == "unverified"
    assert witness.passed is False

    helper_witness = evaluate_dit_replay_witness(
        worker,
        profile,
        before={"guard_replays": 0, "pool_id": [0, 92], "guard_id": id(ctrl.guard)},
    )
    assert helper_witness.state == "unverified"
    assert helper_witness.passed is False


def test_caller_bound_dimension_free_key_reports_unverified():
    """A caller-bound key that proves no bucket evidence may not attest a replay.

    The replays are real, so the honest answer is "unverified" rather than "no replay":
    the key that maps them to this bucket came from a caller, not from a capture.
    """
    from inferrsi.box.repos.vllm_omni import bind_dit_profile_cache_key

    profile = _wan22_profile("transformer")
    key = (
        ("value", "NoneType", None),
        (
            "dict",
            (
                ("component", ("value", "str", "transformer")),
                ("current_model", ("value", "str", "high_noise")),
                (
                    "hidden_states",
                    ("list", (("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),)),
                ),
            ),
        ),
    )
    runner = _FakeGraphedForward(enabled=True, pool=(0, 90))
    runner.capture(key, "g-caller-t1", lambda: "t1")
    runner._entries[key].replays = 3
    bind_dit_profile_cache_key(runner, profile, key)
    worker = _graph_worker(runner)
    before = {"bucket_replays": 2, "entry_id": id(runner._entries[key]), "pool_id": [0, 90]}

    witness = evaluate_dit_replay_witness(worker, profile, before=before)
    assert witness.state == "unverified"
    assert witness.passed is False
    assert witness.replays == 1
    assert "caller" in witness.reason
    assert "key_shapes" in witness.reason
    assert "capture_dit_profile_key" in witness.reason

    explicit = evaluate_dit_replay_witness(
        worker, profile, before=before, expected_cache_key=key
    )
    assert explicit.state == "unverified"
    assert explicit.passed is False

    # Same key, same counts, capture-established provenance: the witness may attest.
    runner._inferrsi_bound_key_sources[profile.bucket.bucket_id] = "capture"
    trusted = evaluate_dit_replay_witness(worker, profile, before=before)
    assert trusted.state == "graph_replayed"
    assert trusted.passed is True


def test_controller_refuses_partial_bucket_dimensions_with_signature_mismatch(monkeypatch):
    """#1381 review: partial bucket dimensions must not skip the declared key shapes."""
    from inferrsi.box.repos.vllm_omni import DitGraphKeyShape

    def _partial_dim_key(latents_shape: tuple[int, ...], prompt_tokens: int):
        """A Z-Image call key that additionally states only one bucket dimension."""
        variant, kwargs = _z_image_call_key(latents_shape, prompt_tokens)
        return (variant, ("dict", (*kwargs[1], ("num_frames", ("int", 1)))))

    declared = DitGraphProfile(
        pipeline_kind="z_image",
        bucket=DitGraphBucket(height=256, width=256, num_frames=1, num_inference_steps=4),
        key_shapes=(DitGraphKeyShape(field="latents", shape=(16, 1, 32, 32)),),
    )
    key_512 = _partial_dim_key((16, 1, 64, 64), 10)
    key_256 = _partial_dim_key((16, 1, 32, 32), 25)

    runner = _FakeGraphedForward(enabled=True, pool=(1, 0))
    runner.capture(key_512, "g-512", lambda: "512")
    runner.capture(key_256, "g-256", lambda: "256")
    worker = _graph_worker(runner)
    _install_fake_upstream_graph_module(monkeypatch, [runner])
    ops = _FakeNpuDeviceOps()

    # Partial dimensions plus a tensor signature from another bucket must fail closed.
    with pytest.raises(BoxError) as wrong_exc:
        DitDenoiseGraphController(
            worker,
            declared,
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key=key_512,
        )
    assert wrong_exc.value.code == "restart_required"
    assert "latents" in str(wrong_exc.value)
    assert not hasattr(runner, "_inferrsi_bound_keys")
    assert not hasattr(runner, "_inferrsi_dit_guards")

    # Partial dimensions with no declared shape contract cannot prove the bucket either.
    with pytest.raises(BoxError) as unprovenanced_exc:
        DitDenoiseGraphController(
            worker,
            DitGraphProfile(pipeline_kind="z_image", bucket=declared.bucket),
            ops,
            recapture_bucket=lambda _w, _p: None,
            verify_replay=lambda _w, _p: None,
            expected_cache_key=key_256,
        )
    assert unprovenanced_exc.value.code == "restart_required"
    assert "key_shapes" in str(unprovenanced_exc.value)

    # Partial dimensions plus a matching declared signature still enroll and replay.
    ctrl = DitDenoiseGraphController(
        worker,
        declared,
        ops,
        recapture_bucket=lambda _w, _p: None,
        verify_replay=lambda _w, _p: runner.replay_step(key_256),
        expected_cache_key=key_256,
    )
    assert runner._inferrsi_bound_keys == {"256x256x1@4": key_256}
    window = ctrl.begin_replay_window()
    assert runner.replay_step(key_256) == "256"
    assert ctrl.finish_replay_window(window).passed is True


def _partial_dim_z_image_key(latents_shape: tuple[int, ...], prompt_tokens: int):
    """A Z-Image call key that states only one of the four bucket dimensions."""
    variant, kwargs = _z_image_call_key(latents_shape, prompt_tokens)
    return (variant, ("dict", (*kwargs[1], ("num_frames", ("int", 1)))))


def test_replay_witness_refuses_partial_dim_key_from_another_bucket(monkeypatch):
    """#1381 review: a caller-supplied witness key must prove the declared bucket."""
    from inferrsi.box.repos.vllm_omni import DitGraphKeyShape

    declared = DitGraphProfile(
        pipeline_kind="z_image",
        bucket=DitGraphBucket(height=256, width=256, num_frames=1, num_inference_steps=4),
        key_shapes=(DitGraphKeyShape(field="latents", shape=(16, 1, 32, 32)),),
    )
    key_512 = _partial_dim_z_image_key((16, 1, 64, 64), 10)
    key_256 = _partial_dim_z_image_key((16, 1, 32, 32), 25)

    runner = _FakeGraphedForward(enabled=True, pool=(1, 0))
    runner.capture(key_512, "g-512", lambda: "512")
    runner.capture(key_256, "g-256", lambda: "256")
    worker = _graph_worker(runner)
    _install_fake_upstream_graph_module(monkeypatch, [runner])

    def _window(key):
        entry = runner._entries[key]
        entry.replays = 0
        return {"bucket_replays": 0, "entry_id": id(entry), "pool_id": [1, 0]}

    # The 512x512 entry really replayed inside the window, but it states only num_frames,
    # so under the 256x256 profile it must not attest that graph.
    before_512 = _window(key_512)
    assert runner.replay_step(key_512) == "512"
    runner._entries[key_512].replays = 1
    wrong = evaluate_dit_replay_witness(
        worker, declared, before=before_512, expected_cache_key=key_512
    )
    assert wrong.state == "no_graph_replay"
    assert wrong.passed is False
    assert wrong.replays == 0
    assert wrong.bucket_id == "256x256x1@4"
    assert "latents" in (wrong.reason or "")

    # The same kind of key for the declared bucket still attests a real replay.
    before_256 = _window(key_256)
    assert runner.replay_step(key_256) == "256"
    runner._entries[key_256].replays = 1
    right = evaluate_dit_replay_witness(
        worker, declared, before=before_256, expected_cache_key=key_256
    )
    assert right.state == "graph_replayed"
    assert right.passed is True
    assert right.replays == 1


def test_caller_bound_partial_dim_key_is_refused_while_capture_binds(monkeypatch):
    """#1381 review: only a capture this adapter ran may bind an unprovenanced key."""
    from inferrsi.box.repos.vllm_omni import (
        DitGraphKeyShape,
        bind_dit_profile_cache_key,
        capture_dit_profile_key,
    )

    declared = DitGraphProfile(
        pipeline_kind="z_image",
        bucket=DitGraphBucket(height=256, width=256, num_frames=1, num_inference_steps=4),
        key_shapes=(DitGraphKeyShape(field="latents", shape=(16, 1, 32, 32)),),
    )
    undeclared = DitGraphProfile(pipeline_kind="z_image", bucket=declared.bucket)
    key_512 = _partial_dim_z_image_key((16, 1, 64, 64), 10)
    key_256 = _partial_dim_z_image_key((16, 1, 32, 32), 25)
    plain_key = _z_image_call_key((16, 1, 32, 32), 25)
    canonical_key = "256x256x1@4"

    runner = _FakeGraphedForward(enabled=True, pool=(1, 0))
    runner.capture(key_512, "g-512", lambda: "512")
    runner.capture(key_256, "g-256", lambda: "256")
    runner.capture(plain_key, "g-plain", lambda: "plain")
    runner.capture(canonical_key, "g-canonical", lambda: "canonical")
    _install_fake_upstream_graph_module(monkeypatch, [runner])

    # A caller-bound key from another bucket is refused and binds nothing.
    with pytest.raises(BoxError) as wrong_exc:
        bind_dit_profile_cache_key(runner, declared, key_512)
    assert wrong_exc.value.code == "restart_required"
    assert "latents" in str(wrong_exc.value)
    assert not hasattr(runner, "_inferrsi_bound_keys")

    # Without a declared shape contract a partial-dimension key proves nothing either.
    with pytest.raises(BoxError) as unprovenanced_exc:
        bind_dit_profile_cache_key(runner, undeclared, key_256)
    assert unprovenanced_exc.value.code == "restart_required"
    assert "key_shapes" in str(unprovenanced_exc.value)
    # The caller is already inside bind_dit_profile_cache_key, so the only migration this
    # refusal can offer is the capture path.
    assert "capture_dit_profile_key" in str(unprovenanced_exc.value)
    assert "bind_dit_profile_cache_key" not in str(unprovenanced_exc.value)
    assert not hasattr(runner, "_inferrsi_bound_keys")

    # Dimension-free and complete keys keep their existing caller-bound behaviour.
    assert bind_dit_profile_cache_key(runner, undeclared, plain_key) == plain_key
    assert runner._inferrsi_bound_keys == {"256x256x1@4": plain_key}
    assert bind_dit_profile_cache_key(runner, declared, canonical_key) == canonical_key
    assert runner._inferrsi_bound_keys == {"256x256x1@4": canonical_key}

    # The same partial-dimension key under the same contract-less profile binds when it
    # came from a capture this adapter ran for the declared frozen request.
    cap_runner = _FakeGraphedForward(enabled=True, pool=(2, 0))
    cap_worker = _graph_worker(cap_runner)
    _install_fake_upstream_graph_module(monkeypatch, [cap_runner])

    def _capture_256(w, _p):
        w.model_runner.pipeline._denoise_graph_runner.capture(key_256, "g-cap", lambda: "256")

    assert capture_dit_profile_key(cap_worker, undeclared, _capture_256) == key_256
    assert cap_runner._inferrsi_bound_keys == {"256x256x1@4": key_256}


def _dit_worker_fixture(tmp_path, monkeypatch, pkg: str):
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base = "def denoise_step(x):\n    return x + 1\n"
    (pkg_dir / "step.py").write_text(base, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    step_mod = importlib.import_module(f"{pkg}.step")

    profile = _z_image_profile()
    runner = _FakeGraphedForward(enabled=True, pool=(0, 1))
    runner.capture(profile.bucket.bucket_id, "g0", lambda: step_mod.denoise_step(10))
    worker = _graph_worker(runner)
    ops = _FakeNpuDeviceOps()
    _install_fake_upstream_graph_module(monkeypatch, [runner])

    state = {"fail_recapture_once": False, "recapture_calls": 0}

    def recapture_bucket(w, prof):
        state["recapture_calls"] += 1
        if state["fail_recapture_once"]:
            state["fail_recapture_once"] = False
            raise RuntimeError("injected recapture failure")
        ops.capturing = True
        try:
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
    return base, step_mod, profile, runner, ctrl, service, state


def _install_dit_command(
    service: DiffusionWorkerService,
    module_name: str,
    base_source: str,
    new_source: str,
    tx_id: str,
    patch_id: str,
) -> Command:
    ident = service.endpoint.identity
    patch = PatchSpec(
        patch_id=patch_id,
        module=module_name,
        instance_id=ident.instance_id,
        generation=ident.generation,
        base_hash=source_hash(base_source),
        targets=("denoise_step",),
        source=new_source,
    )
    return Command.parse(
        Command(
            "install",
            tx_id,
            tx_id,
            monotonic() + 30.0,
            ident,
            {**patch.payload(), "rebuild": ["recapture"]},
        ).wire()
    )


def test_dit_graph_verified_rollback_restores_code_and_graphs(tmp_path, monkeypatch):
    pkg = "omni_dit_verified_rb_pkg"
    base, step_mod, profile, runner, ctrl, service, state = _dit_worker_fixture(
        tmp_path, monkeypatch, pkg
    )
    try:
        cmd = _install_dit_command(
            service, f"{pkg}.step", base, base.replace("+ 1", "+ 7"), "tx-rb-1", "p-rb-1"
        )
        assert service.prepare(cmd)["authorized"] == "tx-rb-1"
        state["fail_recapture_once"] = True
        commit_frame = group_frame(service, "commit", cmd.wire())
        assert commit_frame["error"] == "rebuild_failed"
        assert commit_frame["result"] is None
        assert step_mod.denoise_step(10) == 17
        assert ctrl.torn_down is True
        assert service.endpoint._isolated is False

        rb_frame = group_frame(service, "rollback", cmd.wire())
        assert rb_frame["error"] is None
        rb_reply = decode(rb_frame["result"])
        assert rb_reply["code"] == "rolled_back"
        assert rb_reply["phase"] == "rolled_back"
        assert rb_reply["details"]["restored_request_state"] is True
        assert rb_reply["details"]["dit_graph"]["rollback_fresh_pool_recaptured"] is True
        assert rb_reply["details"]["dit_graph"]["fresh_pool_allocated"] is True
        assert ctrl.torn_down is False
        assert service.endpoint._isolated is False
        service.verify_runtime()
        assert step_mod.denoise_step(10) == 11
        assert runner.replay_step(profile.bucket.bucket_id) == 11

        follow_cmd = _install_dit_command(
            service, f"{pkg}.step", base, base.replace("+ 1", "+ 3"), "tx-rb-2", "p-rb-2"
        )
        assert service.prepare(follow_cmd)["authorized"] == "tx-rb-2"
        assert decode(service.group_commit(follow_cmd))["code"] == "ok"
        assert service.group_finalize(follow_cmd) is True
        assert step_mod.denoise_step(10) == 13
        assert runner.replay_step(profile.bucket.bucket_id) == 13
    finally:
        for name in (pkg, f"{pkg}.step"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_dit_graph_in_doubt_preserves_isolation_across_rollback_and_prepare(tmp_path, monkeypatch):
    pkg = "omni_dit_in_doubt_iso_pkg"
    base, step_mod, _profile, _runner, ctrl, service, state = _dit_worker_fixture(
        tmp_path, monkeypatch, pkg
    )
    try:
        cmd = _install_dit_command(
            service, f"{pkg}.step", base, base.replace("+ 1", "+ 6"), "tx-iso-1", "p-iso-1"
        )
        assert service.prepare(cmd)["authorized"] == "tx-iso-1"

        def _fail_in_doubt():
            raise BoxError("in_doubt", "injected in_doubt during swap")

        monkeypatch.setattr(service.state, "reset", _fail_in_doubt)
        commit_frame = group_frame(service, "commit", cmd.wire())
        assert commit_frame["error"] == "in_doubt"
        assert commit_frame["result"] is None
        assert service.endpoint._isolated is True
        assert ctrl.torn_down is True
        assert state["recapture_calls"] == 0

        rb_frame = group_frame(service, "rollback", cmd.wire())
        assert rb_frame["error"] == "in_doubt"
        assert rb_frame["result"] is None
        assert service.endpoint._isolated is True
        assert ctrl.torn_down is True
        assert state["recapture_calls"] == 0

        with pytest.raises(BoxError) as direct_rb_exc:
            service.group_rollback(cmd)
        assert direct_rb_exc.value.code == "in_doubt"
        assert service.endpoint._isolated is True

        next_cmd = _install_dit_command(
            service, f"{pkg}.step", base, base.replace("+ 1", "+ 2"), "tx-iso-2", "p-iso-2"
        )
        prep_reply = service.prepare(next_cmd)
        assert "rejection" in prep_reply
        prep_receipt = decode(prep_reply["rejection"])
        assert prep_receipt["code"] == "in_doubt"
        assert prep_receipt["phase"] == "in_doubt"
        assert service.endpoint._isolated is True

        before_identity = service.endpoint.identity
        with pytest.raises(BoxError) as settle_exc:
            service.endpoint.settle_reversal(cmd, {"reason": "bypass"})
        assert settle_exc.value.code == "in_doubt"
        assert service.endpoint._isolated is True
        assert service.endpoint.identity == before_identity
        assert step_mod.denoise_step(10) == 11
    finally:
        for name in (pkg, f"{pkg}.step"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_dit_graph_rolled_back_swap_skips_commit_recapture_and_recovers_via_rollback(
    tmp_path, monkeypatch
):
    pkg = "omni_dit_rolled_back_swap_pkg"
    base, step_mod, profile, runner, ctrl, service, state = _dit_worker_fixture(
        tmp_path, monkeypatch, pkg
    )
    try:
        cmd = _install_dit_command(
            service, f"{pkg}.step", base, base.replace("+ 1", "+ 8"), "tx-rbs-1", "p-rbs-1"
        )
        assert service.prepare(cmd)["authorized"] == "tx-rbs-1"

        orig_reset = service.state.reset
        failed_once = {"done": False}

        def _fail_reset_once():
            if not failed_once["done"]:
                failed_once["done"] = True
                raise RuntimeError("injected recoverable reset failure")
            return orig_reset()

        monkeypatch.setattr(service.state, "reset", _fail_reset_once)
        captures_before = runner.captures

        commit_frame = group_frame(service, "commit", cmd.wire())
        assert commit_frame["error"] == "rebuild_failed"
        assert commit_frame["result"] is None
        assert state["recapture_calls"] == 0
        assert runner.captures == captures_before
        assert ctrl.torn_down is True
        assert service.endpoint._isolated is False
        assert step_mod.denoise_step(10) == 11

        rb_frame = group_frame(service, "rollback", cmd.wire())
        assert rb_frame["error"] is None
        rb_reply = decode(rb_frame["result"])
        assert rb_reply["code"] == "rolled_back"
        assert rb_reply["phase"] == "rolled_back"
        assert rb_reply["details"]["restored_request_state"] is True
        assert rb_reply["details"]["dit_graph"]["rollback_fresh_pool_recaptured"] is True
        assert rb_reply["details"]["dit_graph"]["fresh_pool_allocated"] is True
        assert state["recapture_calls"] == 1
        assert runner.captures == captures_before + 1
        assert ctrl.torn_down is False
        assert service.endpoint._isolated is False
        service.verify_runtime()
        assert step_mod.denoise_step(10) == 11
        assert runner.replay_step(profile.bucket.bucket_id) == 11
    finally:
        for name in (pkg, f"{pkg}.step"):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_recapture_over_a_caller_binding_binds_the_new_capture(monkeypatch):
    """A fresh-pool recapture attests the graph it captured despite a caller binding.

    Teardown force-clears every runner entry, so the graph the recapture resolves can only be
    the one this adapter just captured for the profile. Binding it as "controller" would keep
    the caller provenance and fail the verification window; it must bind as a capture.
    """
    from inferrsi.box.repos.vllm_omni import bind_dit_profile_cache_key

    profile = _wan22_profile("transformer")
    key = (
        ("value", "NoneType", None),
        (
            "dict",
            (
                ("component", ("value", "str", "transformer")),
                ("current_model", ("value", "str", "high_noise")),
                (
                    "hidden_states",
                    ("list", (("tensor", (1, 16, 5, 60, 104), "bfloat16", "npu:0"),)),
                ),
            ),
        ),
    )
    pool0 = (0, 93)
    runner = _FakeGraphedForward(enabled=True, pool=pool0)
    runner.capture(key, "g-caller-93", lambda: 1)
    bind_dit_profile_cache_key(runner, profile, key)
    worker = _graph_worker(runner)
    _install_fake_upstream_graph_module(monkeypatch, [runner])
    ops = _FakeNpuDeviceOps()

    def recapture_ok(w, prof):
        ops.capturing = True
        try:
            w.model_runner.pipeline._denoise_graph_runner.capture(key, "g1", lambda: 2)
        finally:
            ops.capturing = False

    def verify_ok(w, prof):
        w.model_runner.pipeline._denoise_graph_runner.replay_step(key)

    ctrl = DitDenoiseGraphController(
        worker, profile, ops, recapture_bucket=recapture_ok, verify_replay=verify_ok
    )
    _, proof = ctrl.release_and_recapture(targets=(), swap_code=lambda: "swapped")
    assert proof["replay_verification"]["state"] == "graph_replayed"
    assert proof["replay_verification"]["passed"] is True
    assert runner._inferrsi_bound_key_sources[profile.bucket.bucket_id] == "capture"
