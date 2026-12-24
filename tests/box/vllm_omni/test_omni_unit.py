"""Unit tests for vLLM-Omni config, eager/graph guard, multipart encoding, and media parity."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
from media_parity import (
    DecodedMedia,
    compare_decoded_media,
    derive_parity_rule,
    evaluate_parity,
)

from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError, Command, Identity, decode, source_hash
from inferrsi.box.repos.vllm_omni import (
    NativeOmniServeLab,
    VllmOmniConfig,
    detect_diffusion_graph_mode,
    diffusion_parallel_dimensions,
    encode_multipart_form,
    validate_eager_diffusion_worker,
)
from inferrsi.box.repos.vllm_omni.admission import OmniBoxAdmissionMiddleware
from inferrsi.box.repos.vllm_omni.engine_hook import SOCKET_ENV
from inferrsi.box.repos.vllm_omni.worker import (
    DiffusionWorkerExtension,
    DiffusionWorkerService,
)


def _worker(**overrides):
    num_gpus = overrides.pop("num_gpus", 1)
    tensor_size = overrides.pop("tp", 1)
    pipeline_size = overrides.pop("pp", 1)
    ulysses = overrides.pop("usp", 1)
    ring = overrides.pop("ring", 1)
    allgather = overrides.pop("allgather", 1)
    sequence_size = overrides.pop("sp", 1)
    resolved_sp = ulysses * ring * allgather if sequence_size is None else sequence_size
    cfg = overrides.pop("cfg", 1)
    parallel = SimpleNamespace(
        data_parallel_size=overrides.pop(
            "dp", max(1, num_gpus // (pipeline_size * tensor_size * resolved_sp * cfg))
        ),
        tensor_parallel_size=tensor_size,
        pipeline_parallel_size=pipeline_size,
        sequence_parallel_size=sequence_size,
        ulysses_degree=ulysses,
        ring_degree=ring,
        allgather_degree=allgather,
        cfg_parallel_size=cfg,
        use_hsdp=overrides.pop("hsdp", False),
        hsdp_shard_size=overrides.pop("shard", -1),
        hsdp_replicate_size=overrides.pop("replicate", 1),
        world_size=overrides.pop("world_size", None),
    )
    od_config = SimpleNamespace(
        stage_id=overrides.pop("stage_id", 0),
        num_gpus=num_gpus,
        enforce_eager=overrides.pop("enforce_eager", True),
        diffusion_use_graph=overrides.pop("diffusion_use_graph", False),
        enable_cuda_graph=overrides.pop("enable_cuda_graph", False),
        step_execution=overrides.pop("step_execution", False),
        parallel_config=parallel,
    )
    pipeline = SimpleNamespace(
        enable_cuda_graph_decode=overrides.pop("enable_cuda_graph_decode", False),
        transformer=overrides.pop("transformer", None),
    )
    runner = SimpleNamespace(
        pipeline=pipeline,
        denoise_graph_runner=overrides.pop("denoise_graph_runner", None),
    )
    device = SimpleNamespace(type=overrides.pop("device_type", "npu"), index=0)
    return SimpleNamespace(
        stage_id=od_config.stage_id,
        od_config=od_config,
        device=device,
        model_runner=runner,
    )


def test_config_roundtrip_and_policy():
    cfg = VllmOmniConfig(
        model="/models/MiniMax-H3",
        engine_args={"task_type": "fl2va", "diffusion_attention_backend": "FLASH_ATTN"},
        default_request_fields={"seed": 1101, "num_inference_steps": 4},
        allowed_modules=("vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral",),
        allowed_targets=(
            "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral:minimax_h3_rf_v_to_x0",
        ),
    )
    restored = VllmOmniConfig.from_dict(cfg.to_dict())
    assert restored == cfg
    args = restored.effective_engine_args()
    assert args["enforce_eager"] is True
    assert args["num_gpus"] == 1
    assert args["distributed_executor_backend"] == "mp"
    assert restored.reset_items == ("requests",)
    assert restored.is_module_allowed(
        "vllm_omni.diffusion.models.minimax_h3.scheduling_minimax_h3_euler_ancestral"
    )
    assert not restored.is_module_allowed("vllm_omni.other")


def test_diffusion_worker_uses_default_module_prefixes():
    service = DiffusionWorkerService(
        _worker(),
        SimpleNamespace(),
        VllmOmniConfig(model="demo"),
        Identity("inst", "lease-1", "stage0-rank0", 0, "act-0"),
    )
    assert service.endpoint.log.allowed_import is None
    assert service.config.is_module_allowed("vllm_omni.diffusion")
    assert service.config.is_module_allowed("vllm_ascend.worker")
    assert service.config.is_module_allowed("vllm.worker")
    assert not service.config.is_module_allowed("vllm_other.worker")


def test_eager_diffusion_guard_accepts_single_npu_eager_and_refuses_graphs_or_parallel():
    worker = _worker()
    assert detect_diffusion_graph_mode(worker) is None
    validate_eager_diffusion_worker(worker, visible_device_count=1)

    for bad_kwargs in (
        {"enforce_eager": False},
        {"diffusion_use_graph": True},
        {"enable_cuda_graph": True},
        {"step_execution": True},
        {"enable_cuda_graph_decode": True},
        {"denoise_graph_runner": SimpleNamespace(graphs={"1x1": object()})},
        {"transformer": SimpleNamespace(_orig_mod=object())},
    ):
        bad = _worker(**bad_kwargs)
        assert detect_diffusion_graph_mode(bad) is not None
        with pytest.raises(BoxError) as exc_info:
            validate_eager_diffusion_worker(bad, visible_device_count=1)
        assert exc_info.value.code == "restart_required"

    for bad_topo in (
        {"num_gpus": 2},
        {"usp": 4},
        {"tp": 2},
        {"device_type": "cuda"},
        {"stage_id": 1},
    ):
        with pytest.raises(BoxError) as exc_info:
            validate_eager_diffusion_worker(_worker(**bad_topo), visible_device_count=4)
        assert exc_info.value.code == "restart_required"


def test_topology_guard_admits_single_replica_multi_rank():
    layouts = (
        {"num_gpus": 1},
        {"num_gpus": 2, "tp": 2},
        {"num_gpus": 2, "usp": 2, "sp": 2},
        {"num_gpus": 2, "usp": 2, "sp": None},
        {"num_gpus": 4, "tp": 2, "usp": 2, "sp": 2},
        {"num_gpus": 4, "usp": 4, "sp": 4},
        {"num_gpus": 4, "ring": 2, "usp": 2, "sp": 4},
        {"num_gpus": 4, "allgather": 4, "sp": 4},
        {"num_gpus": 4, "usp": 2, "allgather": 2, "sp": 4},
        {"num_gpus": 4, "usp": 2, "allgather": 2, "sp": None},
        {"num_gpus": 8, "tp": 8},
        {"num_gpus": 8, "tp": 4, "usp": 2, "sp": 2},
        {"num_gpus": 8, "pp": 2, "tp": 4},
    )
    for layout in layouts:
        worker = _worker(**layout)
        validate_eager_diffusion_worker(
            worker,
            expected_num_gpus=layout["num_gpus"],
            visible_device_count=8,
        )
        dimensions = diffusion_parallel_dimensions(worker.od_config)
        assert dimensions["data_parallel_size"] == 1
        world_size = dimensions["pipeline_parallel_size"] * dimensions["tensor_parallel_size"]
        world_size *= dimensions["sequence_parallel_size"] * dimensions["cfg_parallel_size"]
        assert world_size == layout["num_gpus"]


def test_topology_guard_refuses_layouts_outside_single_replica_scope():
    cases = (
        ({"num_gpus": 2, "tp": 3}, "is not a multiple"),
        ({"num_gpus": 4, "tp": 2}, "data_parallel_size 2 is not admitted"),
        ({"num_gpus": 8, "usp": 2, "sp": 2}, "data_parallel_size 4 is not admitted"),
        ({"num_gpus": 2, "usp": 2, "sp": 1}, "sequence_parallel_size 1 disagrees"),
        ({"num_gpus": 4, "ring": 2, "allgather": 2, "sp": 4}, "cannot be composed with ring"),
        (
            {"num_gpus": 8, "usp": 2, "ring": 2, "allgather": 2, "sp": 8},
            "cannot be composed with ring",
        ),
        ({"num_gpus": 2, "hsdp": True, "dp": 1}, "HSDP shards weights"),
        ({"num_gpus": 4, "dp": 1}, "does not match num_gpus"),
    )
    for layout, reason in cases:
        with pytest.raises(BoxError) as exc_info:
            validate_eager_diffusion_worker(
                _worker(**layout),
                expected_num_gpus=layout["num_gpus"],
                visible_device_count=8,
            )
        assert exc_info.value.code == "restart_required"
        assert reason in str(exc_info.value)


def test_topology_guard_refuses_when_devices_are_missing():
    with pytest.raises(BoxError) as exc_info:
        validate_eager_diffusion_worker(
            _worker(num_gpus=2, tp=2), expected_num_gpus=2, visible_device_count=1
        )
    assert exc_info.value.code == "restart_required"
    assert "visible devices" in str(exc_info.value)


def test_multipart_encoding_serializes_nested_json():
    body, content_type = encode_multipart_form(
        {
            "prompt": "Ori walks",
            "seed": 1101,
            "extra_params": {"task": "t2va", "duration": 2.0},
            "ignored": None,
        }
    )
    assert content_type.startswith("multipart/form-data; boundary=inferrsi-box-")
    text = body.decode("utf-8")
    assert 'name="prompt"\r\n\r\nOri walks' in text
    assert 'name="seed"\r\n\r\n1101' in text
    assert '{"task":"t2va","duration":2.0}' in text
    assert "ignored" not in text


def _media(frame_bytes: bytes, audio: tuple[float, ...], duration: float = 2.0) -> DecodedMedia:
    return DecodedMedia(
        video_frames=(frame_bytes, frame_bytes),
        width=2,
        height=2,
        video_timestamps_s=(0.0, 0.0416667),
        video_duration_s=duration,
        audio_samples=audio,
        audio_sample_rate=24000,
        audio_channels=1,
        audio_duration_s=duration,
    )


def test_parity_rule_exact_when_cold_runs_match():
    cold1 = _media(bytes([10, 20, 30] * 4), (0.1, -0.2, 0.3))
    cold2 = _media(bytes([10, 20, 30] * 4), (0.1, -0.2, 0.3))
    rule = derive_parity_rule([cold1, cold2])
    assert rule.mode == "exact"
    assert rule.video_max_abs_diff == 0
    assert rule.audio_max_abs_diff == 0.0

    ok, reasons = evaluate_parity(compare_decoded_media(cold1, cold2), rule)
    assert ok and not reasons

    perturbed = _media(bytes([11, 20, 30] * 4), (0.1, -0.2, 0.3))
    ok2, reasons2 = evaluate_parity(compare_decoded_media(cold1, perturbed), rule)
    assert not ok2
    assert any("video_max_abs_diff" in r for r in reasons2)


def test_parity_rule_derives_tolerance_from_cold_spread():
    cold1 = _media(bytes([10, 20, 30] * 4), (0.100, -0.200, 0.300))
    cold2 = _media(bytes([11, 20, 30] * 4), (0.102, -0.200, 0.300))
    rule = derive_parity_rule([cold1, cold2], margin_factor=1.5)
    assert rule.mode == "tolerance"
    assert rule.video_max_abs_diff == 2
    assert rule.audio_max_abs_diff == pytest.approx(0.003)

    within = _media(bytes([11, 20, 30] * 4), (0.101, -0.200, 0.300))
    ok, reasons = evaluate_parity(compare_decoded_media(cold1, within), rule)
    assert ok and not reasons

    exceeded = _media(bytes([15, 20, 30] * 4), (0.150, -0.200, 0.300))
    ok2, reasons2 = evaluate_parity(compare_decoded_media(cold1, exceeded), rule)
    assert not ok2
    assert any("video_max_abs_diff" in r for r in reasons2)
    assert any("audio_max_abs_diff" in r for r in reasons2)


def test_parity_rule_requires_at_least_two_cold_runs():
    cold1 = _media(bytes([10, 20, 30] * 4), (0.1,))
    with pytest.raises(ValueError, match="at least two"):
        derive_parity_rule([cold1])


def test_parity_rejects_missing_audio_track_and_non_finite_samples():
    silent = DecodedMedia(
        video_frames=(bytes([10, 20, 30] * 4),),
        width=2,
        height=2,
        video_timestamps_s=(0.0,),
        video_duration_s=1.0,
        audio_samples=(),
        audio_sample_rate=None,
        audio_channels=0,
        audio_duration_s=None,
    )
    with pytest.raises(ValueError, match="missing decoded audio"):
        derive_parity_rule([silent, silent])

    valid_cold1 = _media(bytes([10, 20, 30] * 4), (0.5, -0.2, 0.3))
    valid_cold2 = _media(bytes([10, 20, 30] * 4), (0.5, -0.2, 0.3))
    rule = derive_parity_rule([valid_cold1, valid_cold2])

    # Comparing missing-audio artifacts against an exact rule must fail.
    silent_metrics = compare_decoded_media(silent, silent)
    assert silent_metrics.has_audio is False
    ok_silent, reasons_silent = evaluate_parity(silent_metrics, rule)
    assert not ok_silent
    assert any("missing decoded audio" in r for r in reasons_silent)

    # Replacing a single finite audio sample with NaN or Inf must fail, never pass as bit-exact.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_cand = _media(bytes([10, 20, 30] * 4), (bad_val, -0.2, 0.3))
        metrics = compare_decoded_media(valid_cold1, bad_cand)
        assert metrics.audio_bit_exact is False
        assert metrics.all_values_finite is False
        ok_bad, reasons_bad = evaluate_parity(metrics, rule)
        assert not ok_bad
        assert any("non-finite" in r for r in reasons_bad)

    # Cold baselines containing NaN must also be rejected when deriving a rule.
    nan_cold = _media(bytes([10, 20, 30] * 4), (float("nan"), -0.2, 0.3))
    with pytest.raises(ValueError, match="non-finite audio sample"):
        derive_parity_rule([valid_cold1, nan_cold])


def test_parity_tolerance_mode_rejects_non_positive_video_or_audio_durations():
    # Two valid cold baselines with 1.0 s and 2.0 s produce a 1.5 s tolerance rule.
    cold_1s = _media(bytes([10, 20, 30] * 4), (0.5, -0.2, 0.3), duration=1.0)
    cold_2s = _media(bytes([10, 20, 30] * 4), (0.5, -0.2, 0.3), duration=2.0)
    rule = derive_parity_rule([cold_1s, cold_2s], margin_factor=1.5)
    assert rule.mode == "tolerance"
    assert rule.video_duration_abs_diff_s == pytest.approx(1.5)
    assert rule.audio_duration_abs_diff_s == pytest.approx(1.5)

    # A valid 1.5 s candidate passes within the 1.5 s tolerance.
    valid_cand = _media(bytes([10, 20, 30] * 4), (0.5, -0.2, 0.3), duration=1.5)
    ok_valid, reasons_valid = evaluate_parity(compare_decoded_media(cold_1s, valid_cand), rule)
    assert ok_valid and not reasons_valid

    # Zero or negative video duration must be rejected even though |1.0 - 0.0| <= 1.5.
    for bad_video_dur in (0.0, -0.2):
        bad_vid = DecodedMedia(
            video_frames=cold_1s.video_frames,
            width=cold_1s.width,
            height=cold_1s.height,
            video_timestamps_s=cold_1s.video_timestamps_s,
            video_duration_s=bad_video_dur,
            audio_samples=cold_1s.audio_samples,
            audio_sample_rate=cold_1s.audio_sample_rate,
            audio_channels=cold_1s.audio_channels,
            audio_duration_s=1.0,
        )
        ok_v, reasons_v = evaluate_parity(compare_decoded_media(cold_1s, bad_vid), rule)
        assert not ok_v
        assert any("non-positive video duration" in r for r in reasons_v)

    # Zero or negative audio duration must be rejected even though |1.0 - 0.0| <= 1.5.
    for bad_audio_dur in (0.0, -0.2):
        bad_aud = DecodedMedia(
            video_frames=cold_1s.video_frames,
            width=cold_1s.width,
            height=cold_1s.height,
            video_timestamps_s=cold_1s.video_timestamps_s,
            video_duration_s=1.0,
            audio_samples=cold_1s.audio_samples,
            audio_sample_rate=cold_1s.audio_sample_rate,
            audio_channels=cold_1s.audio_channels,
            audio_duration_s=bad_audio_dur,
        )
        ok_a, reasons_a = evaluate_parity(compare_decoded_media(cold_1s, bad_aud), rule)
        assert not ok_a
        assert any("non-positive audio duration" in r for r in reasons_a)


def test_server_lab_domain_pid_validation_for_inline_host_vs_worker():
    from inferrsi.box.protocol import Identity
    from inferrsi.box.repos.vllm_omni import NativeOmniServeLab

    cfg = VllmOmniConfig(model="/models/MiniMax-H3")
    lab = NativeOmniServeLab(cfg, "lease-1", lambda argv, n: None)
    lab._process = SimpleNamespace(pid=100, poll=lambda: None)
    lab._owner = {"process_group_id": 100}
    lab._verify_domain = lambda pids, *, distinct=True: True
    lab._healthy = lambda deadline: True

    expected = Identity("inst", "lease-1", "stage0-rank0", 0, "act-0")

    def _worker_boot(pid: int) -> dict:
        return {
            "identity": {
                "instance_id": "inst",
                "lease_id": "lease-1",
                "participant": "stage0-rank0",
                "generation": 0,
                "activation_id": "act-0",
            },
            "stage_id": 0,
            "rank": 0,
            "pid": pid,
            "device": "npu:0",
            "device_prefix": "npu",
            "device_sync_sequence": 1,
            "enforce_eager": True,
            "diffusion_use_graph": False,
        }

    # Inline single-stage mode: host pid == APIServer pid (100), distinct worker pid (200) -> OK.
    assert lab._validate_readiness_pids(100, (200,)) is True
    # Separate StageDiffusionProc host pid (150), distinct worker pid (200) -> OK.
    assert lab._validate_readiness_pids(150, (200,)) is True
    # Worker pid colliding with APIServer or host pid, or duplicated worker pid -> rejected.
    assert lab._validate_readiness_pids(100, (100,)) is False
    assert lab._validate_readiness_pids(150, (150,)) is False
    assert lab._validate_readiness_pids(150, (200, 200)) is False
    assert lab._verify_diffusion_worker(_worker_boot(200), expected, rank=0) is True


def test_omni_admission_middleware_closes_websockets_and_passes_lifespan(tmp_path, monkeypatch):
    monkeypatch.setenv(SOCKET_ENV, str(tmp_path / "box.sock"))
    reached: list[tuple[str, str]] = []

    async def app(scope, receive, send):
        reached.append((scope["type"], scope.get("path", "")))
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

    middleware = OmniBoxAdmissionMiddleware(app)
    middleware.gate.initialize()

    async def run_scope(scope: dict) -> list[dict]:
        sent: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: dict):
            sent.append(message)

        await middleware(scope, receive, send)
        return sent

    for transition in (
        lambda: None,
        lambda: middleware.gate.set_mode(b"closed"),
        middleware.gate.isolate,
    ):
        transition()
        reached.clear()
        for ws_path in ("/v1/realtime", "/health"):
            sent = asyncio.run(run_scope({"type": "websocket", "path": ws_path, "headers": []}))
            assert sent == [{"type": "websocket.close", "code": 1008}]
        assert reached == []

        lifespan_sent = asyncio.run(run_scope({"type": "lifespan"}))
        assert lifespan_sent == []
        health_sent = asyncio.run(
            run_scope({"type": "http", "method": "GET", "path": "/health", "headers": []})
        )
        assert health_sent[0]["status"] == 200
        assert reached == [("lifespan", ""), ("http", "/health")]


@pytest.mark.skipif(
    os.name != "posix", reason="native Omni bootstrap exec and admission flock require POSIX"
)
def test_omni_startup_wiring_attaches_admission_middleware_to_empty_asgi_app(tmp_path):
    cfg = VllmOmniConfig(model="empty-asgi-app")
    with pytest.raises(ValueError, match="Box-managed"):
        NativeOmniServeLab(
            cfg,
            "lease-wiring",
            lambda argv, n: None,
            serve_args=("--middleware", "custom.BypassMiddleware"),
        )
    bad_cfg = VllmOmniConfig(
        model="empty-asgi-app",
        engine_args={"middleware": "custom.BypassMiddleware"},
    )
    launch_config = tmp_path / "launch.json"
    launch_config.write_text(json.dumps({"env": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Box-managed"):
        NativeOmniServeLab(bad_cfg, "lease-wiring", lambda argv, n: None)._argv(
            launch_config, 18080
        )

    lab = NativeOmniServeLab(
        cfg,
        "lease-wiring",
        lambda argv, n: None,
        executable=sys.executable,
    )
    argv = lab._argv(launch_config, 18080)
    assert argv[:4] == [
        sys.executable,
        "-m",
        "inferrsi.box.repos.vllm_omni.bootstrap",
        str(launch_config),
    ]
    mw_index = argv.index("--middleware")
    assert argv[mw_index + 1] == (
        "inferrsi.box.repos.vllm_omni.admission.OmniBoxAdmissionMiddleware"
    )

    stub_script = "\n".join(
        [
            "import asyncio, importlib, json, os, sys",
            "from pathlib import Path",
            "from inferrsi.box.repos.vllm_omni.admission import WINDOW_HEADER, Admission",
            "from inferrsi.box.repos.vllm_omni.admission import ADMITTED_HEADER",
            "from inferrsi.box.repos.vllm_omni.engine_hook import SOCKET_ENV",
            "",
            "mw_spec = sys.argv[sys.argv.index('--middleware') + 1]",
            "mod_name, _, cls_name = mw_spec.rpartition('.')",
            "mw_cls = getattr(importlib.import_module(mod_name), cls_name)",
            "reached = []",
            "seen_headers = []",
            "",
            "async def empty_asgi_app(scope, receive, send):",
            "    reached.append([scope['type'], scope.get('path', '')])",
            "    if scope['type'] == 'http':",
            "        seen_headers.append(list(scope['headers']))",
            "        await send({'type': 'http.response.start', 'status': 200, 'headers': []})",
            "        await send({'type': 'http.response.body', 'body': b'ok'})",
            "",
            "wired = mw_cls(empty_asgi_app)",
            "gate = Admission(Path(os.environ[SOCKET_ENV]).parent)",
            "gate.initialize()",
            "",
            "async def dispatch(scope):",
            "    sent = []",
            "    async def receive():",
            "        return {'type': 'http.request', 'body': b'', 'more_body': False}",
            "    async def send(msg):",
            "        sent.append(msg)",
            "    await wired(scope, receive, send)",
            "    return sent",
            "",
            "async def http(method, path, headers=()):",
            "    return await dispatch(",
            "        {'type': 'http', 'method': method, 'path': path, 'headers': list(headers)}",
            "    )",
            "",
            "async def ws(path, headers=()):",
            "    return await dispatch(",
            "        {'type': 'websocket', 'path': path, 'headers': list(headers)}",
            "    )",
            "",
            "async def run_all():",
            "    token = b'a' * 32",
            "    w_hdr = [(WINDOW_HEADER, token)]",
            "    lifespan = await dispatch({'type': 'lifespan'})",
            "    h_open = await http('GET', '/health')",
            "    ws_open = [await ws('/v1/realtime'), await ws('/health')]",
            "    s_open = await http('POST', '/v1/videos/sync')",
            "    a_open = await http('POST', '/v1/videos')",
            "    gate.set_mode(b'closed')",
            "    ws_closed = await ws('/v1/realtime')",
            "    s_closed = await http('POST', '/v1/videos/sync')",
            "    h_closed = await http('GET', '/health')",
            "    gate.set_mode(token)",
            "    s_win = await http('POST', '/v1/videos/sync', w_hdr)",
            "    ws_win = await ws('/v1/videos/sync', w_hdr)",
            "    gate.isolate()",
            "    ws_iso = await ws('/v1/realtime')",
            "    s_iso = await http('POST', '/v1/videos/sync', w_hdr)",
            "    h_iso = await http('GET', '/health')",
            "    return {",
            "        'socket_env': os.environ[SOCKET_ENV],",
            "        'dev_mode': os.environ['VLLM_SERVER_DEV_MODE'],",
            "        'lora_update': os.environ['VLLM_ALLOW_RUNTIME_LORA_UPDATING'],",
            "        'middleware_class': f'{type(wired).__module__}.{type(wired).__name__}',",
            "        'hook_installed': any(",
            "            type(f).__name__ == '_AfterImport' for f in sys.meta_path",
            "        ),",
            "        'lifespan_sent': lifespan,",
            "        'health_statuses': [",
            "            h_open[0]['status'],",
            "            h_closed[0]['status'],",
            "            h_iso[0]['status'],",
            "        ],",
            "        'ws_open': ws_open,",
            "        'ws_closed': ws_closed,",
            "        'ws_window': ws_win,",
            "        'ws_isolated': ws_iso,",
            "        'sync_open_status': s_open[0]['status'],",
            "        'sync_open_admitted_header': any(",
            "            k == ADMITTED_HEADER for k, _ in s_open[0]['headers']",
            "        ),",
            "        'async_open_status': a_open[0]['status'],",
            "        'sync_closed_status': s_closed[0]['status'],",
            "        'sync_window_status': s_win[0]['status'],",
            "        'window_header_leaked': any(",
            "            k == WINDOW_HEADER for hdrs in seen_headers for k, _ in hdrs",
            "        ),",
            "        'sync_isolated_status': s_iso[0]['status'],",
            "        'reached': reached,",
            "    }",
            "",
            "print(json.dumps(asyncio.run(run_all())))",
        ]
    )
    (tmp_path / "serve").write_text(stub_script + "\n", encoding="utf-8")

    src_dir = Path(__file__).resolve().parents[3] / "src"
    env = dict(os.environ)
    pythonpath = [str(src_dir)] if src_dir.is_dir() else []
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    if pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)

    proc = subprocess.run(
        argv,
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    report = json.loads(proc.stdout)
    expected_close = [{"type": "websocket.close", "code": 1008}]
    assert report["socket_env"] == str(launch_config.with_name("control.sock"))
    assert report["dev_mode"] == "0"
    assert report["lora_update"] == "0"
    assert (
        report["middleware_class"]
        == "inferrsi.box.repos.vllm_omni.admission.OmniBoxAdmissionMiddleware"
    )
    assert report["hook_installed"] is True
    assert report["lifespan_sent"] == []
    assert report["health_statuses"] == [200, 200, 200]
    assert report["ws_open"] == [expected_close, expected_close]
    assert report["ws_closed"] == expected_close
    assert report["ws_window"] == expected_close
    assert report["ws_isolated"] == expected_close
    assert report["sync_open_status"] == 200
    assert report["sync_open_admitted_header"] is True
    assert report["async_open_status"] == 404
    assert report["sync_closed_status"] == 503
    assert report["sync_window_status"] == 200
    assert report["window_header_leaked"] is False
    assert report["sync_isolated_status"] == 503
    assert report["reached"] == [
        ["lifespan", ""],
        ["http", "/health"],
        ["http", "/v1/videos/sync"],
        ["http", "/health"],
        ["http", "/v1/videos/sync"],
        ["http", "/health"],
    ]


def test_diffusion_worker_enforces_allowed_targets_on_created_modules(tmp_path, monkeypatch):
    pkg = "omni_policy_test_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "sched.py").write_text("def allowed_fn(x):\n    return x + 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        importlib.invalidate_caches()
        importlib.import_module(pkg)
        importlib.import_module(f"{pkg}.sched")

        cfg = VllmOmniConfig(
            model="demo",
            module_prefixes=(f"{pkg}.",),
            allowed_targets=(f"{pkg}.sched:allowed_fn", f"{pkg}.created_ok:permitted_fn"),
        )
        backend = SimpleNamespace(
            validate_worker=lambda worker, config: None,
            device_context=lambda worker: nullcontext(),
            synchronize=lambda worker: None,
        )
        identity = Identity("inst", "lease-1", "stage0-rank0", 0, "act-0")
        service = DiffusionWorkerService(_worker(), backend, cfg, identity)

        def install_cmd(tx_id: str, patch: PatchSpec) -> Command:
            current = service.endpoint.identity
            return Command("install", tx_id, tx_id, monotonic() + 30.0, current, patch.payload())

        disallowed_create = PatchSpec(
            patch_id="p-bad-create",
            module=f"{pkg}.created_bad",
            instance_id=identity.instance_id,
            generation=identity.generation,
            base_hash=None,
            targets=(),
            source="def forbidden():\n    return 42\n",
            action="create",
        )
        bad_reply = service.prepare(install_cmd("tx-bad", disallowed_create))
        assert "rejection" in bad_reply
        bad_receipt = decode(bad_reply["rejection"])
        assert bad_receipt["code"] == "restart_required"
        assert bad_receipt["phase"] == "rejected"
        assert "target" in bad_receipt["details"]["reason"]
        assert f"{pkg}.created_bad" not in sys.modules

        ok_source = "def permitted_fn(x):\n    return x + 2\n"
        allowed_create = PatchSpec(
            patch_id="p-ok-create",
            module=f"{pkg}.created_ok",
            instance_id=identity.instance_id,
            generation=identity.generation,
            base_hash=None,
            targets=(),
            source=ok_source,
            action="create",
        )
        ok_cmd = install_cmd("tx-ok", allowed_create)
        assert service.prepare(ok_cmd) == {"authorized": "tx-ok"}
        commit_receipt = decode(service.group_commit(ok_cmd))
        assert commit_receipt["code"] == "ok"
        assert service.group_finalize(ok_cmd) is True
        assert sys.modules[f"{pkg}.created_ok"].permitted_fn(5) == 7

        current = service.endpoint.identity
        disallowed_edit = PatchSpec(
            patch_id="p-bad-edit",
            module=f"{pkg}.created_ok",
            instance_id=current.instance_id,
            generation=current.generation,
            base_hash=source_hash(ok_source),
            targets=(),
            source=ok_source + "\ndef extra_forbidden():\n    return 99\n",
            action="edit",
        )
        edit_reply = service.prepare(install_cmd("tx-edit", disallowed_edit))
        assert "rejection" in edit_reply
        edit_receipt = decode(edit_reply["rejection"])
        assert edit_receipt["code"] == "restart_required"
        assert edit_receipt["phase"] == "rejected"
        assert "target" in edit_receipt["details"]["reason"]
        assert not hasattr(sys.modules[f"{pkg}.created_ok"], "extra_forbidden")

        release_old_payload = {
            **PatchSpec(
                patch_id="p-release-old",
                module=f"{pkg}.created_ok",
                instance_id=current.instance_id,
                generation=current.generation,
                base_hash=source_hash(ok_source),
                targets=("permitted_fn",),
                source=ok_source.replace("+ 2", "+ 3"),
            ).payload(),
            "rebuild": ["recapture"],
            "release_old": True,
        }
        ro_cmd = Command(
            "install", "tx-ro", "tx-ro", monotonic() + 30.0, current, release_old_payload
        )
        ro_receipt = decode(service.prepare(ro_cmd)["rejection"])
        assert ro_receipt["code"] == "restart_required"

        undo_recap_cmd = Command(
            "uninstall",
            "tx-undo-recap",
            "tx-undo-recap",
            monotonic() + 30.0,
            current,
            {"patch_id": "p-ok-create", "rebuild": ["recapture"], "sizes": [1]},
        )
        undo_receipt = decode(service.prepare(undo_recap_cmd)["rejection"])
        assert undo_receipt["code"] == "restart_required"
    finally:
        for name in list(sys.modules):
            if name == pkg or name.startswith(f"{pkg}."):
                sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_topology_guard_admits_hsdp_with_dp_one_and_resolved_world_size():
    for layout in (
        {"num_gpus": 4, "hsdp": True, "world_size": 4, "dp": 1, "shard": 4},
        {"num_gpus": 8, "hsdp": True, "world_size": 8, "dp": 1, "shard": 4, "replicate": 2},
        {"num_gpus": 4, "hsdp": True, "world_size": 4, "dp": 1, "usp": 4, "sp": 4, "shard": 2},
    ):
        worker = _worker(**layout, device_type="cuda")
        validate_eager_diffusion_worker(
            worker,
            expected_num_gpus=layout["num_gpus"],
            visible_device_count=8,
            expected_device_prefix="cuda",
            hsdp_admitted=True,
        )
        dimensions = diffusion_parallel_dimensions(worker.od_config)
        assert dimensions["data_parallel_size"] == 1


def test_topology_guard_refuses_hsdp_outside_the_single_replica_rule():
    cases = (
        (
            {"num_gpus": 4, "hsdp": True, "world_size": 4, "dp": 1, "cfg": 2, "shard": 4},
            "cfg_parallel_size 1",
        ),
        (
            {"num_gpus": 4, "hsdp": True, "world_size": 4, "dp": 2, "shard": 4},
            "data_parallel_size 1",
        ),
        (
            {"num_gpus": 4, "hsdp": True, "world_size": 2, "dp": 1, "shard": 4},
            "does not match num_gpus",
        ),
        (
            {"num_gpus": 4, "hsdp": True, "world_size": "auto", "dp": 1, "shard": 4},
            "resolved parallel world_size",
        ),
    )
    for layout, reason in cases:
        with pytest.raises(BoxError) as exc_info:
            validate_eager_diffusion_worker(
                _worker(**layout, device_type="cuda"),
                expected_num_gpus=layout["num_gpus"],
                visible_device_count=8,
                expected_device_prefix="cuda",
                hsdp_admitted=True,
            )
        assert exc_info.value.code == "restart_required"
        assert reason in str(exc_info.value)


def test_hsdp_scope_follows_the_backend_not_the_device_name():
    """The same HSDP topology is admitted for a sharding backend and refused otherwise."""
    from inferrsi.box.repos.vllm_omni import (
        AscendDiffusionBackend,
        CudaDiffusionBackend,
        hsdp_rank_groups,
        verify_hsdp_rank_groups,
    )

    layout = {"num_gpus": 4, "hsdp": True, "world_size": 4, "dp": 1, "shard": 2, "replicate": 2}
    assert CudaDiffusionBackend.hsdp_admitted is True
    assert AscendDiffusionBackend.hsdp_admitted is False
    with pytest.raises(BoxError) as exc_info:
        validate_eager_diffusion_worker(
            _worker(**layout), expected_num_gpus=4, visible_device_count=8
        )
    assert exc_info.value.code == "restart_required"
    assert "HSDP shards weights" in str(exc_info.value)

    parallel = _worker(**layout, device_type="cuda").od_config.parallel_config
    mapping = [hsdp_rank_groups(parallel, rank) for rank in range(4)]
    assert mapping == [(0, 0), (0, 1), (1, 0), (1, 1)]
    for rank, groups in enumerate(mapping):
        verify_hsdp_rank_groups(parallel, rank, groups)
    with pytest.raises(BoxError) as wrong:
        verify_hsdp_rank_groups(parallel, 2, (0, 1))
    assert wrong.value.code == "binding_mismatch"
    assert "rank 2" in str(wrong.value)

    for bad in ({"hsdp": True, "shard": -1, "world_size": 4}, {"hsdp": True, "shard": 3}):
        with pytest.raises(BoxError) as unresolved:
            hsdp_rank_groups(_worker(num_gpus=4, **bad).od_config.parallel_config, 0)
        assert unresolved.value.code == "restart_required"
    with pytest.raises(BoxError) as outside:
        hsdp_rank_groups(parallel, 4)
    assert outside.value.code == "invalid_request"
    with pytest.raises(BoxError) as eager:
        hsdp_rank_groups(_worker().od_config.parallel_config, 0)
    assert eager.value.code == "invalid_request"


class _StubDiffusionBackend:
    """Backend stand-in: boot evidence is produced without a device."""

    device_prefix = "npu"

    def validate_worker(self, worker, config) -> None:
        return None

    def device_context(self, worker):
        return nullcontext()

    def synchronize(self, worker) -> None:
        return None


class _StubWorkerExtension(DiffusionWorkerExtension):
    box_backend = _StubDiffusionBackend()

    def __init__(self, *, rank: int, parallel):
        self.rank = rank
        self.stage_id = 0
        self.od_config = SimpleNamespace(
            stage_id=0,
            enforce_eager=True,
            diffusion_use_graph=False,
            parallel_config=parallel,
        )
        self.device = SimpleNamespace(type="npu", index=rank)
        self.model_runner = SimpleNamespace(
            pipeline=SimpleNamespace(enable_cuda_graph_decode=False)
        )


def _boot_identity() -> dict:
    return {
        "instance_id": "inst-boot",
        "lease_id": "lease-boot",
        "participant": "stage0-rank0",
        "generation": 0,
        "activation_id": "act-0",
    }


def test_worker_boot_reports_its_own_hsdp_rank_groups():
    """The receipt group identity comes from this rank's resolved parallel config."""
    parallel = SimpleNamespace(use_hsdp=True, hsdp_shard_size=2, world_size=4)
    cfg = VllmOmniConfig(model="demo").to_dict()
    reported = [
        _StubWorkerExtension(rank=rank, parallel=parallel).box_verify_boot(
            _boot_identity(), cfg
        )["hsdp_groups"]
        for rank in range(4)
    ]
    assert reported == [[0, 0], [0, 1], [1, 0], [1, 1]]


def test_worker_boot_reports_no_hsdp_groups_explicitly():
    for parallel in (
        SimpleNamespace(use_hsdp=False, hsdp_shard_size=-1, world_size=None),
        None,
    ):
        boot = _StubWorkerExtension(rank=0, parallel=parallel).box_verify_boot(
            _boot_identity(), VllmOmniConfig(model="demo").to_dict()
        )
        assert "hsdp_groups" in boot
        assert boot["hsdp_groups"] is None


def test_worker_boot_refuses_an_unresolved_hsdp_world_size():
    parallel = SimpleNamespace(use_hsdp=True, hsdp_shard_size=2, world_size=None)
    with pytest.raises(BoxError) as exc_info:
        _StubWorkerExtension(rank=0, parallel=parallel).box_verify_boot(
            _boot_identity(), VllmOmniConfig(model="demo").to_dict()
        )
    assert exc_info.value.code == "restart_required"
    assert "world_size" in str(exc_info.value)


def test_participant_evidence_binds_each_rank_to_its_own_hsdp_groups():
    from inferrsi.box.repos.vllm_omni.host import DiffusionParticipants

    participants = DiffusionParticipants.__new__(DiffusionParticipants)
    participants.boot = {
        0: {"hsdp_groups": [0, 0]},
        1: {"hsdp_groups": [0, 1]},
    }
    frames = {
        f"stage0/rank{rank}": {
            "stage_id": 0,
            "rank": rank,
            "pid": 500 + rank,
            "role": "worker",
            "device": f"npu:{rank}",
            "operation_id": "op-1",
            "transaction_id": "tx-1",
            "identity": _boot_identity(),
            "error": None,
            "phase": "finish",
        }
        for rank in (0, 1)
    }
    evidence = participants._evidence(frames, {})
    assert evidence["stage0/rank0"]["hsdp_groups"] == [0, 0]
    assert evidence["stage0/rank1"]["hsdp_groups"] == [0, 1]


def test_effective_engine_args_select_the_extension_for_one_device():
    from inferrsi.box.repos.vllm_omni import (
        AscendDiffusionWorkerExtension,
        CudaDiffusionWorkerExtension,
    )

    cuda = f"{CudaDiffusionWorkerExtension.__module__}.{CudaDiffusionWorkerExtension.__name__}"
    ascend = (
        f"{AscendDiffusionWorkerExtension.__module__}.{AscendDiffusionWorkerExtension.__name__}"
    )
    cfg = VllmOmniConfig(model="demo")
    assert cfg.effective_engine_args("cuda")["worker_extension_cls"] == cuda
    assert cfg.effective_engine_args("npu")["worker_extension_cls"] == ascend
    assert cfg.effective_engine_args()["worker_extension_cls"] == ascend
    with pytest.raises(BoxError) as unknown:
        cfg.effective_engine_args("xpu")
    assert unknown.value.code == "restart_required"


def test_launch_contract_selects_the_extension_and_refuses_an_unrecorded_device(
    tmp_path, monkeypatch
):
    """The prefix the lab writes is the prefix the engine injects: no silent Ascend fallback."""
    from types import ModuleType

    from inferrsi.box.repos.vllm_omni import (
        AscendDiffusionWorkerExtension,
        CudaDiffusionWorkerExtension,
        engine_hook,
    )

    cfg = VllmOmniConfig(model="demo")

    def prepare_launch(device_prefix):
        """Write the launch file the way the lab writes it, so the whole contract is exercised."""
        lab = NativeOmniServeLab(
            cfg, "lease-launch", lambda argv, n: None, device_prefix=device_prefix
        )
        _, path = lab._prepare(
            "stage0-rank0", env={}, deadline=monotonic() + 30.0, device_prefix=device_prefix
        )
        assert json.loads(path.read_text(encoding="utf-8"))["device_prefix"] == device_prefix
        return lab, path

    def prepare_unrecorded_launch():
        directory = tmp_path / "unrecorded"
        directory.mkdir()
        payload = {
            "identity": {
                "instance_id": "inst",
                "lease_id": "lease-launch",
                "participant": "stage0-rank0",
                "generation": 0,
                "activation_id": "act-0",
            },
            "config": cfg.to_dict(),
            "env": {},
            "deadline": monotonic() + 30.0,
        }
        path = directory / "launch.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def build_engine(launch):
        module = ModuleType("vllm_omni.diffusion.diffusion_engine")
        seen = {}

        class DiffusionEngine:
            def __init__(self, od_config):
                seen["od_config"] = od_config

            def close(self):
                pass

        module.DiffusionEngine = DiffusionEngine
        for name in ("vllm_omni", "vllm_omni.diffusion"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.diffusion_engine", module)
        monkeypatch.setenv(SOCKET_ENV, str(launch.with_name("control.sock")))
        engine_hook.install()
        return DiffusionEngine, seen

    def clear_modules():
        for name in list(sys.modules):
            if name.startswith("vllm_omni"):
                sys.modules.pop(name, None)

    # stage_id 7 does not match the launched stage 0, so the hook skips hosting a control socket
    # and the assertion stays on the engine args it injects.
    for prefix, expected in (
        ("cuda", CudaDiffusionWorkerExtension),
        ("npu", AscendDiffusionWorkerExtension),
    ):
        lab, launch = prepare_launch(prefix)
        engine_cls, seen = build_engine(launch)
        engine_cls(SimpleNamespace(stage_id=7, worker_extension_cls=None))
        od_config = seen["od_config"]
        assert od_config.worker_extension_cls == (
            f"{expected.__module__}.{expected.__name__}"
        )
        assert od_config.distributed_executor_backend == "mp"
        assert lab.device_prefix == prefix
        clear_modules()

    engine_cls, _ = build_engine(prepare_unrecorded_launch())
    with pytest.raises(BoxError) as unrecorded:
        engine_cls(SimpleNamespace(stage_id=7, worker_extension_cls=None))
    assert unrecorded.value.code == "restart_required"
    assert "device" in str(unrecorded.value)
    clear_modules()


def test_backend_selection_resolves_cuda_and_refuses_unknown_prefix():
    from inferrsi.box.repos.vllm_omni.backend import (
        AscendDiffusionBackend,
        CudaDiffusionBackend,
        resolve_diffusion_backend,
    )

    assert isinstance(resolve_diffusion_backend("npu"), AscendDiffusionBackend)
    assert isinstance(resolve_diffusion_backend("cuda"), CudaDiffusionBackend)
    assert resolve_diffusion_backend("cuda").device_prefix == "cuda"
    assert resolve_diffusion_backend("cuda").extension_cls.endswith(
        "CudaDiffusionWorkerExtension"
    )
    assert resolve_diffusion_backend("npu").extension_cls.endswith(
        "AscendDiffusionWorkerExtension"
    )
    with pytest.raises(BoxError) as exc_info:
        resolve_diffusion_backend("xpu")
    assert exc_info.value.code == "restart_required"


def test_cuda_backend_validates_worker_and_refuses_npu_device(monkeypatch):
    from types import ModuleType

    from inferrsi.box.repos.vllm_omni.backend import CudaDiffusionBackend

    module = ModuleType("vllm_omni.diffusion.worker.diffusion_worker")

    class DiffusionWorker:
        pass

    module.DiffusionWorker = DiffusionWorker
    for name in ("vllm_omni", "vllm_omni.diffusion", "vllm_omni.diffusion.worker"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.worker.diffusion_worker", module)

    class _Cuda:
        @staticmethod
        def device_count():
            return 4

    config = VllmOmniConfig(model="demo")

    good = DiffusionWorker()
    good.__dict__.update(_worker(device_type="cuda").__dict__)
    CudaDiffusionBackend(cuda=_Cuda).validate_worker(good, config)

    bad = DiffusionWorker()
    bad.__dict__.update(_worker().__dict__)
    with pytest.raises(BoxError) as exc_info:
        CudaDiffusionBackend(cuda=_Cuda).validate_worker(bad, config)
    assert exc_info.value.code == "restart_required"



def test_patch_keeps_wrapped_module_instance_state(tmp_path, monkeypatch):
    """Box replaces a declared method inside a wrapped module; it never reproxies the instance.

    A real FSDP2 ``fully_shard`` run needs torch, which is not a CI dependency of this suite, so the
    wrapper is modelled structurally: instance attributes and a registered pre-forward callback must
    survive install, commit, uninstall and rollback untouched.
    """
    pkg = "omni_wrapped_policy_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base = chr(10).join(
        [
            "class Block:",
            "    def forward_step(self, x):",
            "        return x + 1",
            "",
        ]
    )
    (pkg_dir / "block.py").write_text(base, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    block = importlib.import_module(f"{pkg}.block")

    instance = block.Block()
    instance._fsdp_wrapped = True
    instance._fsdp_params = {"shard": 4, "replicate": 1}
    calls = []
    instance._pre_forward_hooks = [lambda value: calls.append(value)]
    before_attrs = dict(instance.__dict__)
    before_id = id(instance)

    cfg = VllmOmniConfig(model="demo", module_prefixes=(f"{pkg}.",))
    backend = SimpleNamespace(
        validate_worker=lambda worker, config: None,
        device_context=lambda worker: nullcontext(),
        synchronize=lambda worker: None,
    )
    identity = Identity("inst", "lease-1", "stage0-rank0", 0, "act-0")
    service = DiffusionWorkerService(_worker(), backend, cfg, identity)
    current = service.endpoint.identity
    patched = PatchSpec(
        patch_id="p-wrapped",
        module=f"{pkg}.block",
        instance_id=current.instance_id,
        generation=current.generation,
        base_hash=source_hash(base),
        targets=("Block.forward_step",),
        source=base.replace("+ 1", "+ 7"),
    )
    cmd = Command(
        "install", "tx-wrapped", "tx-wrapped", monotonic() + 30.0, current, patched.payload()
    )
    assert service.prepare(cmd) == {"authorized": "tx-wrapped"}
    assert decode(service.group_commit(cmd))["code"] == "ok"
    assert service.group_finalize(cmd) is True

    assert id(instance) == before_id
    assert instance.__dict__ == before_attrs
    assert instance._fsdp_wrapped is True
    assert instance._fsdp_params == {"shard": 4, "replicate": 1}
    assert instance.forward_step(2) == 9
    for hook in instance._pre_forward_hooks:
        hook(instance.forward_step(0))
    assert calls == [7]

    undo = Command(
        "uninstall",
        "tx-wrapped-undo",
        "tx-wrapped-undo",
        monotonic() + 30.0,
        service.endpoint.identity,
        {"patch_id": "p-wrapped"},
    )
    assert service.prepare(undo) == {"authorized": "tx-wrapped-undo"}
    assert decode(service.group_commit(undo))["code"] == "ok"
    assert service.group_finalize(undo) is True
    assert id(instance) == before_id
    assert instance.__dict__ == before_attrs
    assert instance.forward_step(2) == 3

    # Pending install rolled back before finalization must restore the base method without
    # rewrapping the instance or dropping the registered pre-forward hook list.
    pending_current = service.endpoint.identity
    pending_patch = PatchSpec(
        patch_id="p-wrapped-rollback",
        module=f"{pkg}.block",
        instance_id=pending_current.instance_id,
        generation=pending_current.generation,
        base_hash=source_hash(base),
        targets=("Block.forward_step",),
        source=base.replace("+ 1", "+ 11"),
    )
    pending_cmd = Command(
        "install",
        "tx-wrapped-rollback",
        "tx-wrapped-rollback",
        monotonic() + 30.0,
        pending_current,
        pending_patch.payload(),
    )
    before_hooks = instance._pre_forward_hooks
    assert service.prepare(pending_cmd) == {"authorized": "tx-wrapped-rollback"}
    assert decode(service.group_commit(pending_cmd))["code"] == "ok"
    assert instance.forward_step(2) == 13
    rollback_reply = decode(service.group_rollback(pending_cmd))
    assert rollback_reply["code"] == "rolled_back"
    assert id(instance) == before_id
    assert instance.__dict__ == before_attrs
    assert instance._fsdp_wrapped is True
    assert instance._fsdp_params == {"shard": 4, "replicate": 1}
    assert instance._pre_forward_hooks is before_hooks
    assert instance.forward_step(2) == 3
    for hook in instance._pre_forward_hooks:
        hook(instance.forward_step(0))
    assert calls == [7, 1]

    for name in (pkg, f"{pkg}.block"):
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def test_failed_install_leaves_no_mixed_binding(tmp_path, monkeypatch):
    """A commit-time rejection rolls back every target, not only the one that failed.

    The fault is the target disappearing between preflight and commit, which is the concurrent
    wrapper rebuild this contract exists to survive. The first target's replacement is valid, so a
    partial apply would leave ``forward_step`` patched while ``other`` stayed at base.
    """
    pkg = "omni_mixed_binding_pkg"
    pkg_dir = tmp_path / pkg
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    base = chr(10).join(
        [
            "class Block:",
            "    def forward_step(self, x):",
            "        return x + 1",
            "",
            "    def other(self, x):",
            "        return x + 2",
            "",
        ]
    )
    (pkg_dir / "block.py").write_text(base, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.invalidate_caches()
    importlib.import_module(pkg)
    block = importlib.import_module(f"{pkg}.block")

    cfg = VllmOmniConfig(model="demo", module_prefixes=(f"{pkg}.",))
    backend = SimpleNamespace(
        validate_worker=lambda worker, config: None,
        device_context=lambda worker: nullcontext(),
        synchronize=lambda worker: None,
    )
    identity = Identity("inst", "lease-mixed", "stage0-rank0", 0, "act-0")
    service = DiffusionWorkerService(_worker(), backend, cfg, identity)
    current = service.endpoint.identity
    patched = PatchSpec(
        patch_id="p-mixed",
        module=f"{pkg}.block",
        instance_id=current.instance_id,
        generation=current.generation,
        base_hash=source_hash(base),
        targets=("Block.forward_step", "Block.other"),
        source=base.replace("+ 1", "+ 7").replace("+ 2", "+ 9"),
    )
    cmd = Command(
        "install", "tx-mixed", "tx-mixed", monotonic() + 30.0, current, patched.payload()
    )
    assert service.prepare(cmd) == {"authorized": "tx-mixed"}

    del block.Block.other
    reply = decode(service.group_commit(cmd))
    assert reply["code"] == "binding_mismatch"
    assert reply["phase"] == "rejected"
    assert service.endpoint.log.stack == []
    assert block.Block().forward_step(2) == 3

    for name in (pkg, f"{pkg}.block"):
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def test_graph_detection_sees_the_pipeline_denoise_runner():
    class _Runner:
        num_graphs = 2

    worker = _worker()
    worker.model_runner.pipeline._denoise_graph_runner = _Runner()
    reason = detect_diffusion_graph_mode(worker)
    assert reason is not None
    assert "_denoise_graph_runner" in reason

    worker.model_runner.pipeline._denoise_graph_runner = type("_Empty", (), {"num_graphs": 0})()
    assert detect_diffusion_graph_mode(worker) is None


def test_graph_detection_sees_process_denoise_runners(monkeypatch):
    from types import ModuleType

    module = ModuleType("vllm_omni.diffusion.graph")

    class _Runner:
        num_graphs = 1

    module._RUNNERS = {_Runner()}
    for name in ("vllm_omni", "vllm_omni.diffusion"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.graph", module)

    reason = detect_diffusion_graph_mode(_worker())
    assert reason is not None
    assert "_RUNNERS" in reason

    module._RUNNERS = {type("_Empty", (), {"num_graphs": 0})()}
    assert detect_diffusion_graph_mode(_worker()) is None
