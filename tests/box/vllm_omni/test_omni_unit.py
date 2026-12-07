"""Unit tests for vLLM-Omni config, eager/graph guard, multipart encoding, and media parity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from media_parity import (
    DecodedMedia,
    compare_decoded_media,
    derive_parity_rule,
    evaluate_parity,
)

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_omni import (
    VllmOmniConfig,
    detect_diffusion_graph_mode,
    diffusion_parallel_dimensions,
    encode_multipart_form,
    validate_eager_diffusion_worker,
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
        ({"num_gpus": 2, "hsdp": True}, "HSDP shards weights"),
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
