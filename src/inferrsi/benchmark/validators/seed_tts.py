"""Compare detailed vLLM-Omni streaming runs using a pinned Seed-TTS manifest."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def _mean(values, reported):
    mean = statistics.fmean(values)
    if not math.isclose(mean, _number(reported), rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("reported mean differs from its per-request observations")
    return mean


def _audio_rtf(row, stream, request_latency):
    arrival = [_number(t) for t in stream["chunk_arrival_times_s"]]
    sizes = stream["chunk_sizes_bytes"]
    if not arrival or len(sizes) != len(arrival) or arrival[0] <= 0 or arrival != sorted(arrival):
        raise ValueError("missing or invalid audio chunk timings")
    fmt = [stream[k] for k in ("sample_rate", "channels", "sample_width")]
    if any(type(n) is not int or n <= 0 for n in (*fmt, *sizes)):
        raise ValueError("invalid PCM stream format or chunk size")
    if any(size % (fmt[1] * fmt[2]) for size in sizes):
        raise ValueError("incomplete PCM frame")
    duration = sum(sizes) / math.prod(fmt)
    if not math.isclose(duration, _number(row["audio_duration_s"]), rel_tol=1e-6):
        raise ValueError("audio duration differs from the received PCM length")
    if not math.isclose(arrival[-1], _number(row["audio_latency_s"]), rel_tol=1e-6):
        raise ValueError("audio latency differs from the last received packet")
    if arrival[-1] > request_latency + 1e-6:
        raise ValueError("last audio packet arrives after the request ends")
    return arrival[-1] / duration


def _check_completion(run, count, *, required):
    expected = {
        "num_prompts": count,
        "completed": count,
        "request_count": count,
        "successful_audio_requests": count,
        "failed": 0,
        "timed_out_requests": 0,
        "cancelled_after_timeout_requests": 0,
    }
    for key, value in expected.items():
        if (required or key in run) and run.get(key) != value:
            raise ValueError(f"missing or inconsistent serving count: {key}")
    if required or "errors" in run:
        if len(run["errors"]) != count or any(run["errors"]):
            raise ValueError("missing or failed request results")


def _timing(run, count, concurrency):
    _check_completion(run, count, required=True)
    if run["max_concurrency"] != concurrency:
        raise ValueError("configured concurrency differs from the workload")
    starts, durations = run["start_times"], run["request_latencies_s"]
    audio = run["request_audio_metrics"]
    streams = run["audio_stream_details"]
    if any(len(rows) != count for rows in (starts, durations, audio, streams)):
        raise ValueError("incomplete timings")
    events, rtfs = [], []
    for start, duration, row, stream in zip(starts, durations, audio, streams, strict=True):
        start, duration = _number(start), _number(duration)
        if duration <= 0:
            raise ValueError("nonpositive request or audio timing")
        events.extend(((start, 1), (_number(start + duration), -1)))
        rtfs.append(_audio_rtf(row, stream, duration))
    active = peak = 0
    for _, delta in sorted(events):
        active += delta
        peak = max(peak, active)
    if peak != concurrency:
        raise ValueError(f"expected {concurrency} overlapping requests, observed {peak}")
    return _mean(rtfs, run["mean_audio_rtf"])


def _quality(run, ids, locale):
    _check_completion(run, len(ids), required=False)
    if run["seed_tts_content_metric"] != "wer":
        raise ValueError("expected a WER scoring run")
    for key in ("content_evaluated", "sim_evaluated"):
        if run[f"seed_tts_{key}"] != len(ids):
            raise ValueError("incomplete quality evaluation")
    for key in (
        "request_failed",
        "no_pcm",
        "asr_failed",
        "sim_failed",
        "empty_audio",
        "sim_skipped_no_ref",
    ):
        if run[f"seed_tts_{key}"]:
            raise ValueError(f"quality error: {key}")
    rows = run["seed_tts_wer_eval_items"]
    if [row["utterance_id"] for row in rows] != ids or any(row["locale"] != locale for row in rows):
        raise ValueError("quality rows differ from the ordered locale manifest")
    wers = [_number(row["wer"]) for row in rows]
    sims = [_number(row["sim"]) for row in rows]
    if min(wers) < 0 or min(sims) < -1 or max(sims) > 1:
        raise ValueError("invalid WER or similarity")
    return {
        "wer": _mean(wers, run["seed_tts_content_error_mean"]),
        "sim": _mean(sims, run["seed_tts_sim_mean"]),
    }


def compare(args):
    ids = [line.split("|", 1)[0] for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    if len(ids) != args.count or not all(ids) or len(set(ids)) != args.count:
        raise ValueError("manifest must contain the expected number of unique utterances")
    if not 1 <= args.concurrency <= args.count:
        raise ValueError("invalid concurrency")
    if not 0 <= _number(args.min_reduction) < 1:
        raise ValueError("invalid reduction gate")
    if _number(args.max_wer) < 0:
        raise ValueError("invalid WER gate")
    if not -1 <= _number(args.min_sim) <= 1:
        raise ValueError("invalid similarity gate")
    if len(args.baseline) != len(args.candidate) or len(args.baseline) < 2:
        raise ValueError("supply an equal number of repeated timing runs for both arms")
    block_size = getattr(args, "timing_block_size", None)
    if block_size is not None and (block_size <= 0 or len(args.baseline) % block_size):
        raise ValueError("timing block size must be positive and divide the number of timing runs")
    digests = set()
    workload = None

    def read_result(path):
        nonlocal workload
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in digests:
            raise ValueError("a result file was reused in the comparison")
        digests.add(digest)
        run = json.loads(raw)
        identity = tuple(run[k] for k in ("backend", "endpoint_type", "model_id", "tokenizer_id"))
        if workload is None:
            workload = identity
        elif identity != workload:
            raise ValueError("benchmark workload differs between runs")
        return run

    result = {}
    quality_ok = True
    traffic = None
    for arm in ("baseline", "candidate"):
        timings = []
        for path in getattr(args, arm):
            run = read_result(path)
            load = (run["request_rate"], run["burstiness"])
            if traffic is None:
                traffic = load
            elif traffic != load:
                raise ValueError("request traffic differs between timing runs")
            timings.append(_timing(run, args.count, args.concurrency))
        quality = _quality(read_result(getattr(args, arm + "_quality")), ids, args.locale)
        quality_ok &= quality["wer"] <= args.max_wer and quality["sim"] >= args.min_sim
        result[arm] = {
            "timing_rtfs": timings,
            "mean_rtf": statistics.fmean(timings),
            **quality,
        }
    if block_size is not None:
        blocks = []
        for start in range(0, len(args.baseline), block_size):
            stop = start + block_size
            baseline = statistics.fmean(result["baseline"]["timing_rtfs"][start:stop])
            candidate = statistics.fmean(result["candidate"]["timing_rtfs"][start:stop])
            met = candidate <= baseline * (1 - args.min_reduction)
            blocks.append(
                {
                    "baseline_mean_rtf": baseline,
                    "candidate_mean_rtf": candidate,
                    "relative_rtf_reduction": 1 - candidate / baseline,
                    "rtf_gate_met": met,
                }
            )
        result["timing_blocks"] = blocks
    gain = 1 - result["candidate"]["mean_rtf"] / result["baseline"]["mean_rtf"]
    return {
        **result,
        "relative_rtf_reduction": gain,
        "observed_gates_met": quality_ok
        and all(block["rtf_gate_met"] for block in result.get("timing_blocks", ()))
        and result["candidate"]["mean_rtf"]
        <= result["baseline"]["mean_rtf"] * (1 - args.min_reduction),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="ordered Seed-TTS meta.lst")
    for arm in ("baseline", "candidate"):
        parser.add_argument(f"--{arm}", type=Path, nargs="+", required=True)
        parser.add_argument(f"--{arm}-quality", type=Path, required=True)
    parser.add_argument("--locale", required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--max-wer", type=float, required=True)
    parser.add_argument("--min-sim", type=float, required=True)
    parser.add_argument("--min-reduction", type=float, required=True)
    parser.add_argument(
        "--timing-block-size",
        type=int,
        help="require the RTF gate for each matched block of consecutive timings",
    )
    args = parser.parse_args()
    try:
        result = compare(args)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        parser.exit(2, f"incomplete or invalid benchmark evidence: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["observed_gates_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
