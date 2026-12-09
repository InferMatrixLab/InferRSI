from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import pytest

from inferrsi.benchmark.validators.seed_tts import _quality, _timing, compare


@pytest.fixture
def timing():
    return {
        "num_prompts": 3,
        "request_count": 3,
        "completed": 3,
        "successful_audio_requests": 3,
        "failed": 0,
        "max_concurrency": 2,
        "timed_out_requests": 0,
        "cancelled_after_timeout_requests": 0,
        "errors": ["", "", ""],
        "start_times": [1, 1, 2],
        "request_latencies_s": [1, 2, 3],
        "request_audio_metrics": [
            {"audio_duration_s": 2, "audio_latency_s": 1},
            {"audio_duration_s": 1, "audio_latency_s": 2},
            {"audio_duration_s": 3, "audio_latency_s": 3},
        ],
        "audio_stream_details": [
            {
                "chunk_sizes_bytes": [n],
                "sample_rate": 1,
                "channels": 1,
                "sample_width": 1,
                "chunk_arrival_times_s": [arrival],
            }
            for n, arrival in ((2, 1), (1, 2), (3, 3))
        ],
        "mean_audio_rtf": 3.5 / 3,
        "backend": "openai-chat-omni",
        "endpoint_type": "chat",
        "model_id": "test",
        "tokenizer_id": "test",
        "request_rate": "inf",
        "burstiness": 1,
    }


def test_request_mean_and_simultaneous_release(timing):
    assert _timing(timing, 3, 2) == pytest.approx(3.5 / 3)
    timing["start_times"][2] = 1.9
    with pytest.raises(ValueError, match="overlapping"):
        _timing(timing, 3, 2)


@pytest.mark.parametrize(
    "field,value",
    [("failed", 1), ("mean_audio_rtf", 1.0), ("request_latencies_s", [1, float("nan"), 1])],
)
def test_rejects_incomplete_or_inconsistent_timing(timing, field, value):
    timing[field] = value
    with pytest.raises(ValueError):
        _timing(timing, 3, 2)


def test_last_packet_must_arrive_within_request(timing):
    timing["request_latencies_s"][0] -= 0.0000005
    assert _timing(timing, 3, 2) == pytest.approx(3.5 / 3)
    timing["request_latencies_s"][0] -= 0.01
    with pytest.raises(ValueError, match="last audio packet"):
        _timing(timing, 3, 2)


def scored(timing):
    run = deepcopy(timing)
    for key in (
        "asr_failed",
        "request_failed",
        "sim_failed",
        "no_pcm",
        "empty_audio",
        "sim_skipped_no_ref",
    ):
        run["seed_tts_" + key] = 0
    run.update(
        seed_tts_content_metric="wer",
        seed_tts_content_evaluated=3,
        seed_tts_sim_evaluated=3,
        seed_tts_content_error_mean=0,
        seed_tts_sim_mean=0.9,
        seed_tts_wer_eval_items=[
            {"utterance_id": u, "locale": "en", "wer": 0, "sim": 0.9} for u in "abc"
        ],
    )
    return run


def test_quality_checks_manifest_and_finiteness(timing):
    run = scored(timing)
    assert _quality(run, list("abc"), "en")["sim"] == pytest.approx(0.9)
    with pytest.raises(ValueError, match="manifest"):
        _quality(run, list("acb"), "en")
    run["seed_tts_wer_eval_items"][0]["sim"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        _quality(run, list("abc"), "en")


def test_quality_only_report_and_reported_serving_errors(timing):
    run = {key: value for key, value in scored(timing).items() if key.startswith("seed_tts_")}
    assert _quality(run, list("abc"), "en") == {"wer": 0, "sim": 0.9}
    run["timed_out_requests"] = 1
    with pytest.raises(ValueError, match="timed_out_requests"):
        _quality(run, list("abc"), "en")


def test_independent_repetitions_and_quality(tmp_path, timing):
    import json

    def write(name, run):
        p = tmp_path / name
        p.write_text(json.dumps({**run, "date": name}))
        return p

    manifest: Path = tmp_path / "meta.lst"
    manifest.write_text("a|reference\nb|reference\nc|reference\n")
    args = Namespace(
        manifest=manifest,
        count=3,
        concurrency=2,
        locale="en",
        min_reduction=0.2,
        max_wer=0.05,
        min_sim=0.8,
    )
    for arm, factor in (("baseline", 1.0), ("candidate", 0.75)):
        run = deepcopy(timing)
        for row in run["request_audio_metrics"]:
            row["audio_latency_s"] *= factor
        for stream in run["audio_stream_details"]:
            stream["chunk_arrival_times_s"][0] *= factor
        run["mean_audio_rtf"] *= factor
        setattr(args, arm, [write(f"{arm}{i}", run) for i in range(2)])
        quality = scored(timing)
        quality["max_concurrency"] = 1
        quality["request_rate"] = 1
        for key in (
            "start_times",
            "request_latencies_s",
            "request_audio_metrics",
            "audio_stream_details",
            "mean_audio_rtf",
        ):
            del quality[key]
        setattr(args, arm + "_quality", write(arm + "-quality", quality))
    result = compare(args)
    assert result["relative_rtf_reduction"] == pytest.approx(0.25)
    assert result["observed_gates_met"]
    for arm, factor in (("baseline", 1.0), ("candidate", 1.05)):
        run = deepcopy(timing)
        run["start_times"] = [start * factor for start in run["start_times"]]
        run["request_latencies_s"] = [latency * factor for latency in run["request_latencies_s"]]
        for row, stream in zip(
            run["request_audio_metrics"], run["audio_stream_details"], strict=True
        ):
            row["audio_latency_s"] *= factor
            stream["chunk_arrival_times_s"][0] *= factor
        run["mean_audio_rtf"] *= factor
        getattr(args, arm).extend(write(f"{arm}-reverse-{i}", run) for i in range(2))
    args.min_reduction = 0.05
    assert compare(args)["observed_gates_met"]
    args.timing_block_size = 2
    report = compare(args)
    assert not report["observed_gates_met"]
    assert [r["relative_rtf_reduction"] for r in report["timing_blocks"]] == pytest.approx(
        [0.25, -0.05]
    )
    assert [r["rtf_gate_met"] for r in report["timing_blocks"]] == [True, False]
    for size in (0, -1, 3):
        args.timing_block_size = size
        with pytest.raises(ValueError, match="block size"):
            compare(args)
    args.timing_block_size = None
    args.min_sim = 0.95
    assert not compare(args)["observed_gates_met"]
    original_quality = args.candidate_quality
    args.candidate_quality = write("wrong-model-quality", {**scored(timing), "model_id": "other"})
    with pytest.raises(ValueError, match="workload differs"):
        compare(args)
    args.candidate_quality = args.baseline_quality
    with pytest.raises(ValueError, match="reused"):
        compare(args)
    args.candidate_quality = original_quality
    args.candidate[0] = args.baseline[0]
    with pytest.raises(ValueError, match="reused"):
        compare(args)


def test_rejects_audio_duration_inconsistent_with_pcm(timing):
    timing["audio_stream_details"][0]["chunk_sizes_bytes"] = [1]
    with pytest.raises(ValueError, match="PCM length"):
        _timing(timing, 3, 2)
