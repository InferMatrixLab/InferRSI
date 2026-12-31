"""Qwen3-TTS streaming service task: CLI, streaming observations and offline assessment."""

import argparse
import array
import base64
import concurrent.futures
import hashlib
import http.client
import io
import json
import math
import os
import runpy
import statistics
import sys
import time
import urllib.request
import wave
from fractions import Fraction
from pathlib import Path

TASK_FILES = (
    "task.json",
    "workload.jsonl",
    "baseline.py",
    "inference.py",
    "service.py",
    "model-assets.json",
    "TASK.md",
    "sources.json",
    "LICENSE",
    "benchmark.py",
)


def task_resources():
    return Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def prepare(output, *, concurrencies, warmups, gates, scorer_id):
    """Freeze task, original texts and caller-selected gates before candidate search."""
    if (
        not concurrencies
        or any(type(c) is not int or c < 1 for c in concurrencies)
        or len(set(concurrencies)) != len(concurrencies)
    ):
        raise ValueError("Concurrencies must be distinct positive integers")
    if type(warmups) is not int or warmups < 1:
        raise ValueError("At least one explicit warmup is required")
    if not scorer_id.strip():
        raise ValueError("An immutable audio scorer identity is required")
    required = {
        "min_improvement_pct",
        "max_error_rate_increase",
        "max_speaker_drop",
        "max_duration_change_pct",
        "max_ttfa_regression_pct",
    }
    if set(gates) != required or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in gates.values()
    ):
        raise ValueError("All five finite nonnegative campaign gates are required")
    if gates["max_duration_change_pct"] >= 100:
        raise ValueError("The duration gate must reject empty or nearly empty responses")
    workload_bytes = task_resources().joinpath("workload.jsonl").read_bytes()
    request_count = len([line for line in workload_bytes.splitlines() if line.strip()])
    if max(concurrencies) > request_count:
        raise ValueError("Concurrency exceeds the number of requests in the workload")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in TASK_FILES:
        (output / name).write_bytes(task_resources().joinpath(name).read_bytes())
    policy = {
        "schema_version": 1,
        "task_sha256": sha((output / "task.json").read_bytes()),
        "workload_sha256": sha((output / "workload.jsonl").read_bytes()),
        "concurrencies": concurrencies,
        "warmups": warmups,
        "quality_scorer_id": scorer_id,
        "gates": gates,
        "grader_sha256": sha(Path(__file__).read_bytes()),
        "baseline_launcher_sha256": sha((output / "baseline.py").read_bytes()),
        "runtime_sha256": {name: sha((output / name).read_bytes()) for name in TASK_FILES},
    }
    write(output / "policy.json", policy)
    return policy


def load_prepared(root):
    root = Path(root)
    policy = read(root / "policy.json")
    if policy["grader_sha256"] != sha(Path(__file__).read_bytes()) or policy[
        "baseline_launcher_sha256"
    ] != sha((root / "baseline.py").read_bytes()):
        raise ValueError("Prepared grader or baseline launcher changed")
    for name, key in (("task.json", "task_sha256"), ("workload.jsonl", "workload_sha256")):
        if sha((root / name).read_bytes()) != policy[key]:
            raise ValueError("Prepared evaluation bytes changed")
    for name in TASK_FILES:
        if policy["runtime_sha256"][name] != sha((root / name).read_bytes()):
            raise ValueError("Prepared task runtime changed: " + name)
    workload = [
        json.loads(line)
        for line in (root / "workload.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return policy, workload, sha((root / "policy.json").read_bytes())


def _remaining(deadline):
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError("Request deadline exceeded")
    return remaining


class _DeadlineReader(io.RawIOBase):
    """Bound each socket read, including partial headers, SSE lines and HTTP chunks."""

    def __init__(self, raw, sock, deadline):
        self.raw, self.sock, self.deadline = raw, sock, deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        self.sock.settimeout(_remaining(self.deadline))
        count = self.raw.readinto(buffer)
        _remaining(self.deadline)
        return count

    def close(self):
        try:
            self.raw.close()
        finally:
            super().close()


class _DeadlineHandler(urllib.request.HTTPHandler, urllib.request.HTTPSHandler):
    """Keep urllib routing and TLS verification; wrap its response before parsing."""

    def __init__(self, deadline):
        urllib.request.HTTPSHandler.__init__(self)
        self.deadline = deadline

    def do_open(self, connection_type, request, **kwargs):
        def response(sock, **options):
            result = http.client.HTTPResponse(sock, **options)
            result.fp = io.BufferedReader(
                _DeadlineReader(result.fp.detach(), sock, self.deadline)
            )
            return result

        def connection(host, **options):
            result = connection_type(host, **options)
            result.response_class = response
            return result

        request.timeout = _remaining(self.deadline)
        return super().do_open(connection, request, **kwargs)


def _natural_completion(event):
    return event.get("finish_reason") == "stop"


def _request(endpoint, payload, output, request_id, timeout):
    """One attempt, including failed partial audio. SSE chunks may split PCM samples."""
    started = time.perf_counter()
    deadline = started + timeout
    pcm = bytearray()
    record = {
        "id": request_id,
        "payload_sha256": sha(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()),
        "success": False,
        "ttfa_seconds": None,
        "terminal": None,
        "chunks": [],
    }
    try:
        request = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(_DeadlineHandler(deadline))
        with opener.open(request, timeout=_remaining(deadline)) as response:
            if response.status != 200 or "text/event-stream" not in response.headers.get(
                "Content-Type", ""
            ):
                raise ValueError("A successful SSE response is required")
            for raw in response:
                _remaining(deadline)
                if not raw.startswith(b"data:"):
                    continue
                event = json.loads(raw[5:])
                kind = event.get("type")
                if record["terminal"] is not None:
                    raise ValueError("Data after terminal event")
                if kind == "speech.audio.delta":
                    if event.get("sample_rate", 24000) != 24000 or event.get("channels", 1) != 1:
                        raise ValueError("Expected 24 kHz mono PCM16")
                    block = base64.b64decode(event["audio"], validate=True)
                    pcm.extend(block)
                    elapsed = time.perf_counter() - started
                    if len(pcm) >= 2 and record["ttfa_seconds"] is None:
                        record["ttfa_seconds"] = elapsed
                    record["chunks"].append({"seconds": elapsed, "bytes": len(block)})
                elif kind == "speech.audio.done":
                    if not _natural_completion(event):
                        raise ValueError("Unsuccessful generation termination")
                    record["terminal"] = event
                else:
                    raise ValueError("Unexpected SSE event or server error")
                if len(pcm) > 24000 * 2 * 600:
                    raise ValueError("Response exceeds ten minutes of PCM")
            _remaining(deadline)
        if record["terminal"] is None or not pcm or len(pcm) % 2:
            raise ValueError("Missing terminal, empty PCM or incomplete sample")
        samples = array.array("h", pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        if min(samples) == max(samples):
            raise ValueError("Constant or silent audio")
        record["success"] = True
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
        # Preserve the error class without storing private endpoint/HTTP error bodies.
        record["error"] = type(error).__name__
    record.update(
        elapsed_seconds=time.perf_counter() - started,
        pcm_sha256=sha(pcm),
        pcm_bytes=len(pcm),
        audio_seconds=len(pcm) / 48000,
    )
    with wave.open(str(output / (request_id + ".wav")), "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)
    write(output / (request_id + ".json"), record)
    return record


def summarize(records, wall_seconds):
    if not records or not positive(wall_seconds) or not all(r["success"] for r in records):
        return None
    return {
        "rtf": statistics.mean(r["elapsed_seconds"] / r["audio_seconds"] for r in records),
        "ttfa_median_ms": statistics.median(r["ttfa_seconds"] for r in records) * 1000,
        "audio_seconds_per_second": sum(r["audio_seconds"] for r in records) / wall_seconds,
    }


def collect(prepared, output, *, endpoint, model, timeout):
    """Observe a caller-managed service. Its lifecycle is owned by the outer Harness."""
    if not positive(timeout):
        raise ValueError("Socket/request timeout must be positive and finite")
    policy, workload, policy_hash = load_prepared(prepared)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = {
        "schema_version": 1,
        "policy_sha256": policy_hash,
        "model": model,
        "cohorts": [],
        "status": "running",
        "quality": "NOT_EVALUATED",
    }
    write(output / "result.json", records)
    payloads = [
        {**row, "model": model, "stream": True, "stream_format": "sse", "response_format": "pcm"}
        for row in workload
    ]
    for concurrency in policy["concurrencies"]:
        cohort = {"concurrency": concurrency, "warmups": [], "requests": []}
        records["cohorts"].append(cohort)
        for index in range(policy["warmups"]):
            record = _request(
                endpoint,
                payloads[index % len(payloads)],
                output,
                f"c{concurrency}-w{index}",
                timeout,
            )
            cohort["warmups"].append(record)
            if not record["success"]:
                records["status"] = "request_failure"
                write(output / "result.json", records)
                return records
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(
                    _request, endpoint, payload, output, f"c{concurrency}-r{index}", timeout
                )
                for index, payload in enumerate(payloads)
            ]
            cohort["requests"] = [future.result() for future in futures]
        cohort["wall_seconds"] = time.perf_counter() - started
        cohort["metrics"] = summarize(cohort["requests"], cohort["wall_seconds"])
        write(output / "result.json", records)
        if cohort["metrics"] is None:
            records["status"] = "request_failure"
            write(output / "result.json", records)
            return records
    records["status"] = "collected"
    write(output / "result.json", records)
    return records


class _TimingError(ValueError):
    """Safe diagnostic using the trial side, cohort, request ID and field names."""


def _verify_timing(row, pcm_bytes, side):
    request = f"{side} {row['id']}"
    elapsed = row.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not 0 < elapsed <= sys.float_info.max:
        raise _TimingError(f"{request}: invalid elapsed_seconds")
    chunks = row.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise _TimingError(f"{request}: missing or invalid chunks")
    total = 0
    previous = 0
    first_sample = None
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise _TimingError(f"{request}: invalid chunks[{index}]")
        size = chunk.get("bytes")
        seconds = chunk.get("seconds")
        if type(size) is not int or size < 0:
            raise _TimingError(f"{request}: invalid chunks[{index}].bytes")
        if type(seconds) not in (int, float) or not previous <= seconds <= elapsed:
            raise _TimingError(f"{request}: invalid chunks[{index}].seconds")
        previous = seconds
        total += size
        if first_sample is None and total >= 2:
            first_sample = seconds
    if total != pcm_bytes:
        raise _TimingError(f"{request}: chunks byte total differs from PCM length")
    # The collector records the same clock reading in both fields, even for split PCM16.
    ttfa = row.get("ttfa_seconds")
    if ttfa != first_sample or not positive(ttfa):
        raise _TimingError(f"{request}: ttfa_seconds inconsistent with first sample in chunks")


def _verify_cohort_timing(cohort, side):
    # The timed pool starts after warmups and runs at most this many requests at once.
    concurrency = cohort["concurrency"]
    label = f"{side} concurrency {concurrency}"
    wall = cohort.get("wall_seconds")
    if type(wall) not in (int, float) or not 0 < wall <= sys.float_info.max:
        raise _TimingError(f"{label}: invalid wall_seconds")
    requests = cohort["requests"]
    for row in requests:
        if row["elapsed_seconds"] > wall:
            raise _TimingError(f"{label}: {row['id']} elapsed_seconds exceeds wall_seconds")
    capacity = concurrency * wall
    if not 0 < capacity <= sys.float_info.max:
        raise _TimingError(f"{label}: invalid concurrency * wall_seconds")
    try:
        total = math.fsum(row["elapsed_seconds"] for row in requests)
    except OverflowError as error:
        raise _TimingError(f"{label}: sum(elapsed_seconds) overflow") from error
    # Allow one ULP at the capacity for independent rounding, e.g. fsum([0.1]*3) vs 0.3.
    if not math.isfinite(total) or total > math.nextafter(capacity, math.inf):
        raise _TimingError(f"{label}: sum(elapsed_seconds) exceeds concurrency * wall_seconds")


def _verify_trial(directory, policy, workload, policy_hash, *, side):
    document = read(Path(directory) / "result.json")
    if document["policy_sha256"] != policy_hash or document["status"] != "collected":
        raise ValueError("Trial is incomplete or belongs to another prepared evaluation")
    if [c["concurrency"] for c in document["cohorts"]] != policy["concurrencies"]:
        raise ValueError("Missing, reordered or duplicated concurrency cohort")
    retained = {}
    for cohort in document["cohorts"]:
        concurrency = cohort["concurrency"]
        for phase, count, marker in (
            ("warmups", policy["warmups"], "w"),
            ("requests", len(workload), "r"),
        ):
            rows = cohort[phase]
            if [r["id"] for r in rows] != [f"c{concurrency}-{marker}{i}" for i in range(count)]:
                raise ValueError("Missing, duplicated or reordered request")
            for index, row in enumerate(rows):
                payload = {
                    **workload[index % len(workload)],
                    "model": document["model"],
                    "stream": True,
                    "stream_format": "sse",
                    "response_format": "pcm",
                }
                expected_hash = sha(
                    json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
                )
                if not row["success"] or row["payload_sha256"] != expected_hash:
                    raise ValueError("Failed request or changed payload")
                with wave.open(str(Path(directory) / (row["id"] + ".wav")), "rb") as audio:
                    if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                        1,
                        2,
                        24000,
                    ):
                        raise ValueError("Changed audio format")
                    pcm = audio.readframes(audio.getnframes())
                if (
                    not pcm
                    or sha(pcm) != row["pcm_sha256"]
                    or len(pcm) != row["pcm_bytes"]
                    or len(pcm) / 48000 != row["audio_seconds"]
                    or not isinstance(row["terminal"], dict)
                    or row["terminal"].get("type") != "speech.audio.done"
                    or not _natural_completion(row["terminal"])
                ):
                    raise ValueError("Missing or inconsistent retained audio/timing evidence")
                samples = array.array("h", pcm)
                if sys.byteorder != "little":
                    samples.byteswap()
                if min(samples) == max(samples):
                    raise ValueError("Constant audio")
                _verify_timing(row, len(pcm), side)
                retained[row["id"]] = row
        _verify_cohort_timing(cohort, side)
        if summarize(cohort["requests"], cohort["wall_seconds"]) != cohort["metrics"]:
            raise ValueError("Metrics do not match retained requests")
    return document, retained


def _exceeds(value, limit):
    """Allow roundoff only at an inclusive floating-point boundary."""
    return value > limit and not math.isclose(value, limit, rel_tol=1e-12)


def assess(prepared, baseline, candidate, quality):
    """Read retained bytes only. Supplied ASR/speaker scores have a frozen scorer ID."""
    result = {
        "scope": "retained streaming audio and supplied independent quality scores",
        "verdict": "INCONCLUSIVE",
        "reasons": [],
        "speedup": None,
        "policy_sha256": None,
        "cases": [],
    }
    try:
        policy, workload, policy_hash = load_prepared(prepared)
        result["policy_sha256"] = policy_hash
        before, base_rows = _verify_trial(baseline, policy, workload, policy_hash, side="baseline")
        after, cand_rows = _verify_trial(candidate, policy, workload, policy_hash, side="candidate")
        if before["model"] != after["model"]:
            raise ValueError("Served model identities differ")
        scores = read(quality)
        if scores["scorer_id"] != policy["quality_scorer_id"]:
            raise ValueError("Quality scorer identity changed")
        by_side = {}
        for side, rows in (("baseline", base_rows), ("candidate", cand_rows)):
            values = scores[side]
            if len(values) != len(rows) or {s["id"] for s in values} != set(rows):
                raise ValueError("Audio scoring coverage is incomplete")
            by_side[side] = {s["id"]: s for s in values}
            for score in values:
                if score["pcm_sha256"] != rows[score["id"]]["pcm_sha256"]:
                    raise ValueError("Audio scores refer to different PCM bytes")
                if (
                    type(score["error_rate"]) not in (float, int)
                    or not math.isfinite(score["error_rate"])
                    or score["error_rate"] < 0
                    or type(score["speaker_similarity"]) not in (float, int)
                    or not math.isfinite(score["speaker_similarity"])
                    or not -1 <= score["speaker_similarity"] <= 1
                ):
                    raise ValueError("Invalid audio score")
        failed = []
        gates = policy["gates"]
        # The format is fixed, so the duration ratio is exactly the PCM byte ratio.
        duration_limit = Fraction(str(gates["max_duration_change_pct"])) / 100
        for request_id, base in base_rows.items():
            cand = cand_rows[request_id]
            bs, cs = by_side["baseline"][request_id], by_side["candidate"][request_id]
            max_error = bs["error_rate"] + gates["max_error_rate_increase"]
            min_similarity = bs["speaker_similarity"] - gates["max_speaker_drop"]
            byte_delta = abs(cand["pcm_bytes"] - base["pcm_bytes"])
            if (
                _exceeds(cs["error_rate"], max_error)
                or _exceeds(min_similarity, cs["speaker_similarity"])
                or byte_delta * duration_limit.denominator
                > base["pcm_bytes"] * duration_limit.numerator
            ):
                failed.append("Audio quality/duration gate failed for " + request_id)
        for bc, cc in zip(before["cohorts"], after["cohorts"]):
            bm, cm = bc["metrics"], cc["metrics"]
            speedup = bm["rtf"] / cm["rtf"]
            result["cases"].append(
                {
                    "concurrency": bc["concurrency"],
                    "baseline": bm,
                    "candidate": cm,
                    "observed_speedup": speedup,
                }
            )
            gain = (1 - cm["rtf"] / bm["rtf"]) * 100
            minimum = gates["min_improvement_pct"]
            # Subtracting a ratio near 1 can lose precision for small gains.
            # Below a target of 1e-12 percentage points, any positive gain passes.
            if gain <= 0 or (
                gain < minimum and not math.isclose(gain, minimum, rel_tol=1e-12, abs_tol=1e-12)
            ):
                failed.append("RTF gain gate failed at concurrency " + str(bc["concurrency"]))
            max_ttfa = bm["ttfa_median_ms"] * (1 + gates["max_ttfa_regression_pct"] / 100)
            if _exceeds(cm["ttfa_median_ms"], max_ttfa):
                failed.append("First-audio gate failed at concurrency " + str(bc["concurrency"]))
        result.update(verdict="FAIL" if failed else "PASS", reasons=failed)
        if not failed:
            result["speedup"] = math.exp(
                statistics.mean(math.log(c["observed_speedup"]) for c in result["cases"])
            )
    except _TimingError as error:
        result["reasons"].append(str(error))
    except (
        OSError, ValueError, KeyError, TypeError, wave.Error, EOFError, ZeroDivisionError
    ) as error:
        result["reasons"].append(type(error).__name__ + ": incomplete or inconsistent evidence")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    serve = commands.add_parser("serve", help="Run the bundled engine-independent reference")
    serve.add_argument("--prepared", type=Path, required=True)
    serve.add_argument("--model-path", type=Path, required=True)
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument("--identity-output", type=Path, required=True)
    prepare_command = commands.add_parser(
        "prepare", help="Freeze task, texts and explicit campaign gates")
    prepare_command.add_argument("--output-dir", type=Path, required=True)
    prepare_command.add_argument("--concurrency", type=int, nargs="+", required=True)
    prepare_command.add_argument("--warmups", type=int, required=True)
    prepare_command.add_argument("--quality-scorer-id", required=True)
    for name in (
        "min-improvement-pct",
        "max-error-rate-increase",
        "max-speaker-drop",
        "max-duration-change-pct",
        "max-ttfa-regression-pct",
    ):
        prepare_command.add_argument("--" + name, type=float, required=True)
    collect_command = commands.add_parser(
        "collect", help="Collect a caller-managed service's SSE audio")
    collect_command.add_argument("--prepared", type=Path, required=True)
    collect_command.add_argument("--output-dir", type=Path, required=True)
    collect_command.add_argument("--endpoint", required=True)
    collect_command.add_argument("--model", required=True)
    collect_command.add_argument("--timeout-seconds", type=float, required=True)
    assess_command = commands.add_parser(
        "assess", help="Assess retained audio and external quality scores")
    assess_command.add_argument("--prepared", type=Path, required=True)
    assess_command.add_argument("--baseline", type=Path, required=True)
    assess_command.add_argument("--candidate", type=Path, required=True)
    assess_command.add_argument("--quality", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "serve":
        load_prepared(args.prepared)
        command = [
            sys.executable,
            str((args.prepared / "baseline.py").resolve()),
            "--model-path",
            str(args.model_path.resolve()),
            "--port",
            str(args.port),
            "--identity-output",
            str(args.identity_output.resolve()),
        ]
        os.execv(sys.executable, command)
    elif args.action == "prepare":
        gates = {
            name: getattr(args, name)
            for name in (
                "min_improvement_pct",
                "max_error_rate_increase",
                "max_speaker_drop",
                "max_duration_change_pct",
                "max_ttfa_regression_pct",
            )
        }
        result = prepare(
            args.output_dir,
            concurrencies=args.concurrency,
            warmups=args.warmups,
            gates=gates,
            scorer_id=args.quality_scorer_id,
        )
    elif args.action == "collect":
        result = collect(
            args.prepared,
            args.output_dir,
            endpoint=args.endpoint,
            model=args.model,
            timeout=args.timeout_seconds,
        )
    else:
        result = assess(args.prepared, args.baseline, args.candidate, args.quality)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if args.action == "assess":
        return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[result["verdict"]]
    return 0 if args.action == "prepare" or result["status"] == "collected" else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["iterate"]:
        protocol = runpy.run_path(str(Path(__file__).with_name("optimization.py")))
        raise SystemExit(protocol["run"](sys.argv[2:]))
    raise SystemExit(main())
