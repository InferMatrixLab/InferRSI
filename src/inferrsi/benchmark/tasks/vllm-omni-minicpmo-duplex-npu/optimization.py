"""Device-free protocol and offline event replay for the MiniCPM duplex task."""

import argparse
import ast
import base64
import hashlib
import json
import re
import statistics
from pathlib import Path

MANIFEST = Path(__file__).with_name("task.json")
SPEC = json.loads(MANIFEST.read_bytes())
MEASURE = SPEC["measurement"]
RUNTIME_PACKAGES = ("torch", "torch-npu", "vllm", "vllm-ascend", "transformers", "websockets")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_patch(path):
    try:
        value = ast.literal_eval(path.read_text(encoding="utf-8"))
        if isinstance(value, str) and (not value or value.startswith("diff --git ")):
            return value.encode()
    except (SyntaxError, ValueError, RecursionError):
        pass
    raise ValueError("Expected a Git patch encoded as one string literal")


def parser(*, require_reference=True):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, required=True, help="Clean pinned vLLM-Omni source")
    cli.add_argument("--model", type=Path, required=True, help="Local MiniCPM-o 4.5 checkpoint")
    cli.add_argument("--reference", type=Path, required=require_reference,
                     help="Fresh clean baseline output directory")
    return cli


def validate_arguments(arguments):
    args = parser().parse_args(arguments)
    if not (args.model / "config.json").is_file() or not (args.repo / SPEC["fixture"]).is_file():
        raise ValueError("Missing local model or speech fixture")
    reference = args.reference / "run.json"
    inspect_run(reference, b"")
    return {**{k: str(v.resolve(strict=True)) for k, v in vars(args).items()},
            "baseline_sha256": sha(reference)}


def arguments(candidate, output, settings):
    return ["--candidate", str(candidate), "--output-dir", str(output),
            "--repo", settings["repo"], "--model", settings["model"],
            "--reference", settings["reference"]]


def session_metrics(events, *, warmup=False):
    def rows(kind):
        return [row for row in events if row["type"] == kind]

    def one(kind):
        found = rows(kind)
        if len(found) != 1:
            raise ValueError(f"Expected exactly one {kind}")
        return found[0]

    if any(row["type"] in {"error", "input.cancelled", "audio.cancelled"} for row in events):
        raise ValueError("Failed duplex session")
    times = [row["ns"] for row in events]
    if any(type(t) is not int or t < 0 for t in times) or times != sorted(times):
        raise ValueError("Invalid client clock")
    sends = rows("append")
    step = MEASURE["chunk_ms"]
    if len(sends) != MEASURE["stream_ms"] // step:
        raise ValueError("Incomplete input stream")
    start = one("input.start")["ns"]
    drift = max(abs((row["ns"] - start) / 1e6 - i * step)
                for i, row in enumerate(sends, start=1))
    if drift >= step:
        raise ValueError("Input clock slipped by a full chunk")
    created = one("response.created")
    done = one("response.done")
    rid = created["id"]
    if (not isinstance(rid, str) or not rid or done["status"] != "completed" or
            any(row["id"] != rid for row in events if row["type"].startswith("response.")
                and row["type"] != "response.listen")):
        raise ValueError("Incorrect response identity or completion")
    audio = rows("response.output_audio.delta")
    if not audio or not (one("session.created")["ns"] <= one("session.updated")["ns"] <= start
                         < sends[0]["ns"] < created["ns"] <= one("response.speak")["ns"]
                         <= audio[0]["ns"] and sends[-1]["ns"] <= one("close")["ns"]
                         < one("session.closed")["ns"]):
        raise ValueError("Incomplete duplex event sequence")
    first = audio[0]["ns"]
    speech_end = start + MEASURE["speech_end_ms"] * 1_000_000
    last_speech_chunk = sends[(MEASURE["speech_end_ms"] - 1) // step]
    if first <= max(speech_end, last_speech_chunk["ns"]):
        raise ValueError("Reply preceded the end of speech or its final input chunk")
    # Backpressure cannot extend the overlap window beyond the planned final send.
    last_due = start + MEASURE["stream_ms"] * 1_000_000
    if not warmup and first >= min(sends[-1]["ns"], last_due):
        raise ValueError("Missing full-duplex input and output overlap")
    audio_done = one("response.output_audio.done")["ns"]
    if not (audio[-1]["ns"] <= audio_done
            <= done["ns"] <= one("close")["ns"] and events[-1]["type"] == "session.closed"):
        raise ValueError("Incomplete response or session")
    parts = rows("response.output_audio_transcript.delta")
    transcript = one("response.output_audio_transcript.done")
    text = "".join(row["delta"] for row in parts)
    if (not text.strip() or text != transcript["transcript"]
            or not created["ns"] <= parts[0]["ns"] <= parts[-1]["ns"]
            <= transcript["ns"] <= done["ns"]):
        raise ValueError("Inconsistent response transcript")
    if len(audio) < 2 or audio[-1]["ns"] <= first:
        raise ValueError("Sustained RTF needs at least two packets and a positive interval")
    sizes = []
    for row in audio:
        pcm = base64.b64decode(row["delta"], validate=True)
        if row["rate"] != 24000 or not pcm or len(pcm) % 2:
            raise ValueError("Expected 24 kHz PCM16 output")
        if not sizes and not any(pcm):
            raise ValueError("Silent first audio packet")
        sizes.append(len(pcm))
    # At first receipt the first packet is already available. Only later PCM
    # (24 kHz mono, two bytes per sample) belongs to the timed generation window.
    sustained_ms = sum(sizes[1:]) / 48
    return {"ttfp_ms": (first - speech_end) / 1e6,
            "rtf": (audio[-1]["ns"] - first) / 1e6 / sustained_ms,
            "last_append_ms": (sends[-1]["ns"] - start) / 1e6,
            "audio_done_ms": (audio_done - start) / 1e6, "max_input_drift_ms": drift,
            "audio_ms": sum(sizes) / 48, "audio_chunks": len(audio),
            "first_packet_ms": sizes[0] / 48, "sustained_audio_ms": sustained_ms,
            "input_chunks_after_audio": sum(row["ns"] > first for row in sends),
            "transcript": text}


def inspect_run(path, patch):
    data = json.loads(path.read_bytes())
    versions = data.get("versions")
    if not isinstance(versions, dict) or any(
        not isinstance(versions.get(name), str) or not versions[name].strip()
        for name in RUNTIME_PACKAGES
    ):
        raise ValueError("Incomplete runtime versions")
    if (data["protocol"] != sha(MANIFEST)
            or data["patch_sha256"] != hashlib.sha256(patch).hexdigest()
            or not re.fullmatch("[0-9a-f]{40}", data["tree"])
            or (data["tree"] == SPEC["engine_tree"]) != (not patch)
            or not data["device"].startswith("Ascend910")):
        raise ValueError("Unexpected model, engine, patch or environment")
    if len(data["sessions"]) != MEASURE["warmups"] + MEASURE["requests"]:
        raise ValueError("Missing or extra duplex sessions")
    sessions = [session_metrics(events, warmup=i < MEASURE["warmups"])
                for i, events in enumerate(data["sessions"])]
    measured = sessions[MEASURE["warmups"]:]
    rtf = statistics.median(row["rtf"] for row in measured)
    return {"device": data["device"], "versions": data["versions"], "requests": measured,
            "median_ttfp_ms": statistics.median(row["ttfp_ms"] for row in measured),
            "median_rtf": rtf, "rtf_target_met": rtf < MEASURE["median_rtf_lt"],
            "overlap_passed": True}


def evaluate(output, candidate):
    patch = read_patch(candidate)
    before = inspect_run(output / "baseline.json", b"")
    after = inspect_run(output / "run.json", patch)
    if sha(output / "baseline.json") == sha(output / "run.json"):
        raise ValueError("A retest must be a fresh capture")
    if any(before[key] != after[key] for key in ("versions", "device")):
        raise ValueError("Changed runtime or device")
    base = before[MEASURE["metric"]]
    actual = after[MEASURE["metric"]]
    speedup = base / actual if patch else 1.0
    passed = speedup > 1 and after["rtf_target_met"]
    return {"metric": MEASURE["metric"], "baseline_ms": base, "candidate_ms": actual,
            "speedup": speedup, "baseline_rtf": before["median_rtf"],
            "candidate_rtf": after["median_rtf"], "rtf_target_met": after["rtf_target_met"],
            "overlap_passed": after["overlap_passed"],
            "candidate_sha256": sha(candidate), "quality_passed": True,
            "device": after["device"], "verdict": "PASS" if passed else "FAIL"}


def assess(directory, settings, execution):
    output = directory / "measurement"
    if execution["status"] == "failed" and execution["returncode"] == 2:
        try:
            read_patch(directory / "candidate.py")
        except ValueError:
            return {"status": "candidate_failure", "verdict": "FAIL",
                    "candidate_sha256": sha(directory / "candidate.py"),
                    "reason": "invalid_patch_encoding", "eligible": False, "score": None}
    incomplete = {"status": "infrastructure_failure", "verdict": "INCONCLUSIVE",
                  "reason": "incomplete_duplex_run", "eligible": False, "score": None}
    if execution["status"] != "completed" or execution["returncode"] != 0:
        return incomplete
    if not (output / "baseline.json").is_file():
        return incomplete
    if sha(output / "baseline.json") != settings["baseline_sha256"]:
        raise ValueError("Baseline changed after freeze")
    try:
        data = evaluate(output, directory / "candidate.py")
        reported = json.loads((output / "result.json").read_bytes())
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return incomplete
    if data != reported:
        raise ValueError("Duplex result differs from the recorded events")
    eligible = data["verdict"] == "PASS"
    reason = "ttfp_improved" if eligible else "no_improvement"
    if not data["rtf_target_met"]:
        reason = "rtf_target_missed"
    return {**data, "status": "completed", "eligible": eligible, "score": data["speedup"],
            "reason": reason,
            "evidence_files": {"measurement/" + f: sha(output / f)
                               for f in ("baseline.json", "run.json", "result.json")}}
