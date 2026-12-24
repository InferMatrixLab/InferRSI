"""CPU transport/assessment controls use synthetic audio and synthetic scorer values."""

import base64
import contextlib
import io
import json
import math
import shutil
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from tests.benchmark.engineering_task_support import load_task_module

tts = load_task_module("qwen3-tts-npu", "benchmark")
main = tts.main


@contextlib.contextmanager
def service(events, *, chunked=False):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in events:
                data = b"data: " + json.dumps(event).encode() + b"\n\n"
                if chunked:
                    data = f"{len(data):x}\r\n".encode() + data + b"\r\n"
                self.wfile.write(data)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/audio/speech"
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def events(pcm=None, terminal="stop"):
    pcm = pcm if pcm is not None else struct.pack("<240h", *([1000, -1000] * 120))
    # Splitting a sample across deltas is valid. First-byte timing would be wrong.
    result = [
        {"type": "speech.audio.delta", "audio": base64.b64encode(b).decode()}
        for b in (pcm[:1], pcm[1:])
    ]
    if terminal is not None:
        result.append({"type": "speech.audio.done", "finish_reason": terminal})
    return result


def prepared(tmp_path, concurrencies=(1,), **gate_overrides):
    root = tmp_path / "prepared"
    tts.prepare(
        root,
        concurrencies=list(concurrencies),
        warmups=1,
        scorer_id="synthetic-fixture-v1",
        gates={
            "min_improvement_pct": 10,
            "max_error_rate_increase": 0.01,
            "max_speaker_drop": 0.02,
            "max_duration_change_pct": 5,
            "max_ttfa_regression_pct": 10,
            **gate_overrides,
        },
    )
    return root


@pytest.mark.parametrize("terminal", [None, "length", "abort", "error", "cancelled", "timeout"])
def test_incomplete_or_truncated_audio_is_rejected(tmp_path, terminal):
    with service(events(terminal=terminal)) as url:
        result = tts._request(url, {"input": "fixture"}, tmp_path, "request", 2)
    assert not result["success"]
    assert (tmp_path / "request.wav").is_file()


@pytest.mark.parametrize("chunked", [False, True])
def test_pcm_sample_split_and_terminal_are_accepted(tmp_path, chunked):
    with service(events(), chunked=chunked) as url:
        result = tts._request(url, {"input": "fixture"}, tmp_path, "request", 2)
    assert result["success"]
    assert result["ttfa_seconds"] == result["chunks"][1]["seconds"]
    assert result["pcm_bytes"] == 480


@pytest.fixture(
    params=[{}, {"finish_reason": None}, {"finish_reason": "timeout"}, {"finish_reason": "other"}],
    ids=["missing", "null", "timeout", "unknown"],
)
def invalid_done(request):
    return {"type": "speech.audio.done", **request.param}


def test_done_requires_natural_completion(tmp_path, invalid_done):
    stream = events(terminal=None)
    stream.append(invalid_done)
    with service(stream) as url:
        doc = tts.collect(
            prepared(tmp_path), tmp_path / "trial", endpoint=url, model="synthetic-model", timeout=2
        )
    assert doc["status"] == "request_failure"
    row = doc["cohorts"][0]["warmups"][0]
    assert not row["success"] and row["error"] == "ValueError"
    assert row["pcm_bytes"] > 0


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("phase", ["warmups", "requests"])
def test_replay_requires_natural_completion(comparison, capsys, side, phase, invalid_done):
    directory = comparison[1] if side == "baseline" else comparison[2]
    doc = tts.read(directory / "result.json")
    row = doc["cohorts"][0][phase][-1]
    # Keep both copies consistent so replay checks the terminal event itself.
    row["terminal"] = invalid_done
    tts.write(directory / (row["id"] + ".json"), row)
    tts.write(directory / "result.json", doc)

    report = tts.assess(*comparison)
    assert (report["verdict"], report["speedup"]) == ("INCONCLUSIVE", None)
    assert_cli_assessment(comparison, capsys, report, 2)


def test_silent_audio_is_rejected(tmp_path):
    with service(events(pcm=b"\0" * 480)) as url:
        result = tts._request(url, {"input": "fixture"}, tmp_path, "request", 2)
    assert not result["success"]


def test_deadline_reader_reuses_absolute_deadline(monkeypatch):
    now = 0.0
    budgets = []
    monkeypatch.setattr(tts, "time", SimpleNamespace(perf_counter=lambda: now))

    class SlowRaw(io.BytesIO):
        def readinto(self, buffer):
            nonlocal now
            now += 0.13
            return super().readinto(buffer)

    sock = SimpleNamespace(settimeout=budgets.append)
    with tts._DeadlineReader(SlowRaw(b"abcde"), sock, 0.4) as reader:
        for _ in range(3):
            assert reader.readinto(bytearray(1)) == 1
        # A byte returned after the deadline is late even if the socket didn't time out.
        with pytest.raises(TimeoutError):
            reader.readinto(bytearray(1))
        # Once expired, a further read must fail before touching the socket.
        with pytest.raises(TimeoutError):
            reader.readinto(bytearray(1))
    assert budgets == pytest.approx([0.4, 0.27, 0.14, 0.01])
    assert now == pytest.approx(0.52)


@pytest.mark.parametrize("stream", ["heartbeats", "partial_line", "headers", "chunked", "stall"])
def test_absolute_deadline_covers_all_response_reads(tmp_path, stream, monkeypatch):
    last_read = None
    raw_read = tts._DeadlineReader.readinto

    def timed_read(self, buffer):
        nonlocal last_read
        try:
            return raw_read(self, buffer)
        finally:
            last_read = time.perf_counter()

    monkeypatch.setattr(tts._DeadlineReader, "readinto", timed_read)

    stop = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            header = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            if stream == "headers":
                chunk = b"X-Heartbeat: alive\r\n"
            elif stream == "chunked":
                header += b"Transfer-Encoding: chunked\r\n\r\n"
                # A chunk-size line that never ends also must respect the deadline.
                chunk = b"0"
            else:
                header += b"\r\n"
                chunk = b": heartbeat\n\n" if stream == "heartbeats" else b":"
            try:
                self.wfile.write(header)
                self.wfile.flush()
                if stream == "stall":
                    if stop.wait(0.3):
                        return
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    stop.wait(1)
                else:
                    for _ in range(60):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if stop.wait(0.02):
                            break
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    worker.start()
    try:
        started = time.perf_counter()
        result = tts._request(
            f"http://127.0.0.1:{server.server_port}/v1/audio/speech",
            {"input": "fixture"}, tmp_path, "deadline", 0.4,
        )
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        worker.join()
    assert result.get("error") == "TimeoutError", result
    assert not result["success"]
    assert 0.35 <= result["elapsed_seconds"] < 0.6
    assert result["elapsed_seconds"] <= elapsed
    # The outer call includes WAV and JSON writes after the request clock stops.
    assert last_read is not None
    assert last_read - started < 0.6
    assert (tmp_path / "deadline.wav").is_file()
    assert tts.read(tmp_path / "deadline.json") == result


@pytest.fixture
def comparison(tmp_path):
    return make_comparison(tmp_path, [1])


def make_comparison(tmp_path, concurrencies):
    plan = prepared(tmp_path, concurrencies)
    before, after = tmp_path / "baseline", tmp_path / "candidate"
    with service(events()) as url:
        tts.collect(plan, before, endpoint=url, model="synthetic-model", timeout=2)
    shutil.copytree(before, after)
    document = tts.read(after / "result.json")
    # Hand-authored 2x timing fixture isolates the offline arithmetic from wall noise.
    for cohort in document["cohorts"]:
        for row in cohort["requests"] + cohort["warmups"]:
            row["elapsed_seconds"] *= 0.5
            row["ttfa_seconds"] *= 0.5
            for chunk in row["chunks"]:
                chunk["seconds"] *= 0.5
            tts.write(after / (row["id"] + ".json"), row)
        cohort["wall_seconds"] *= 0.5
        cohort["metrics"] = tts.summarize(cohort["requests"], cohort["wall_seconds"])
    tts.write(after / "result.json", document)
    return scored_comparison(tmp_path, plan, before, after)


def scored_comparison(tmp_path, plan, before, after):
    quality = {"scorer_id": "synthetic-fixture-v1"}
    for side, directory in (("baseline", before), ("candidate", after)):
        quality[side] = [
            {
                "id": row["id"],
                "pcm_sha256": row["pcm_sha256"],
                "error_rate": 0.01,
                "speaker_similarity": 0.8,
            }
            for cohort in tts.read(directory / "result.json")["cohorts"]
            for row in cohort["warmups"] + cohort["requests"]
        ]
    path = tmp_path / "quality.json"
    tts.write(path, quality)
    return plan, before, after, path


def _audio_trial(plan, directory, frames, elapsed, ttfa):
    # Collect real WAV files, then set deterministic client timings.
    pcm = (struct.pack("<hh", 1000, -1000) * ((frames + 1) // 2))[: 2 * frames]
    with service(events(pcm)) as url:
        doc = tts.collect(plan, directory, endpoint=url, model="synthetic-model", timeout=2)
    assert doc["status"] == "collected"
    cohort, = doc["cohorts"]
    for row in cohort["warmups"] + cohort["requests"]:
        row["elapsed_seconds"] = elapsed
        row["chunks"][0]["seconds"] = 0.01
        row["chunks"][1]["seconds"] = row["ttfa_seconds"] = ttfa
        tts.write(directory / (row["id"] + ".json"), row)
    cohort["wall_seconds"] = len(cohort["requests"]) * (elapsed + 0.01)
    cohort["metrics"] = tts.summarize(cohort["requests"], cohort["wall_seconds"])
    tts.write(directory / "result.json", doc)


@pytest.mark.parametrize(
    ("frames", "elapsed", "minimum", "expected"),
    [
        # A 5% duration limit permits 22,800 through 25,200 samples.
        (22799, 0.5, 10, "FAIL"),
        (22800, 0.5, 10, "PASS"),
        (22801, 0.5, 10, "PASS"),
        (25199, 0.5, 10, "PASS"),
        (25200, 0.5, 10, "PASS"),
        (25201, 0.5, 10, "FAIL"),
        # One second of audio keeps RTF numerically equal to elapsed time.
        (24000, 0.899999999, 10, "PASS"),
        (24000, 0.9, 10, "PASS"),
        (24000, 0.900000001, 10, "FAIL"),
        (24000, 0.999989999, 0.001, "PASS"),
        (24000, 0.999990000, 0.001, "PASS"),
        (24000, 0.999990001, 0.001, "FAIL"),
        (24000, math.nextafter(1.0, 0.0), 1e-13, "PASS"),
        (24000, 1.0, 1e-13, "FAIL"),
        (24000, 1.0, 0, "FAIL"),
    ],
)
def test_duration_and_rtf_limits(tmp_path, capsys, frames, elapsed, minimum, expected):
    plan = prepared(tmp_path, min_improvement_pct=minimum)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _audio_trial(plan, base, 24000, 1.0, 0.04)
    _audio_trial(plan, cand, frames, elapsed, 0.04)
    trials = scored_comparison(tmp_path, plan, base, cand)
    result = tts.assess(*trials)
    assert result["verdict"] == expected, result["reasons"]
    assert (result["speedup"] is None) == (expected == "FAIL")
    assert_cli_assessment(trials, capsys, result, 0 if expected == "PASS" else 1)


@pytest.mark.parametrize("gate", ["error_rate", "speaker_similarity", "ttfa"])
@pytest.mark.parametrize("outside", [False, True])
def test_quality_and_first_audio_limits(tmp_path, capsys, gate, outside):
    plan = prepared(
        tmp_path, max_error_rate_increase=0.076, max_speaker_drop=0.174, max_ttfa_regression_pct=20
    )
    base, cand = tmp_path / "base", tmp_path / "cand"
    # In milliseconds, 12 * 1.2 rounds below the exact 14.4 ms limit.
    _audio_trial(plan, base, 24000, 1.0, 0.012)
    ttfa = 0.0144 if gate == "ttfa" else 0.012
    if outside and gate == "ttfa":
        ttfa += 1e-9
    _audio_trial(plan, cand, 24000, 0.5, ttfa)
    trials = scored_comparison(tmp_path, plan, base, cand)
    if gate != "ttfa":
        scores = tts.read(trials[-1])
        delta = 1e-9 if outside else 0
        before, after = (0.141, 0.217 + delta) if gate == "error_rate" else (0.325, 0.151 - delta)
        scores["baseline"][0][gate] = before
        scores["candidate"][0][gate] = after
        tts.write(trials[-1], scores)
    result = tts.assess(*trials)
    assert result["verdict"] == ("FAIL" if outside else "PASS"), result["reasons"]
    assert_cli_assessment(trials, capsys, result, 1 if outside else 0)


def test_offline_assessment_recomputes_ratio(comparison):
    result = tts.assess(*comparison)
    assert result["verdict"] == "PASS"
    assert result["speedup"] == pytest.approx(2)


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("name", ["c1-r0.wav", "c1-w0.wav"])
def test_truncated_wav_is_inconclusive(comparison, capsys, side, name):
    directory = comparison[1] if side == "baseline" else comparison[2]
    wav = directory / name
    original = wav.read_bytes()
    # Cover the RIFF header, the fmt chunk and the start of the PCM body.
    for size in range(49):
        wav.write_bytes(original[:size])
        report = tts.assess(*comparison)
        assert (report["verdict"], report["speedup"]) == ("INCONCLUSIVE", None), size
        assert_cli_assessment(comparison, capsys, report, 2)

    wav.write_bytes(original)
    report = tts.assess(*comparison)
    assert report["verdict"] == "PASS"
    assert_cli_assessment(comparison, capsys, report, 0)


def test_missing_audio_quality_is_inconclusive(comparison):
    plan, before, after, quality = comparison
    quality.unlink()
    result = tts.assess(plan, before, after, quality)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["speedup"] is None


@pytest.mark.parametrize("field,value", [("error_rate", 0.5), ("speaker_similarity", 0.1)])
def test_faster_candidate_with_quality_loss_fails(comparison, field, value):
    quality = tts.read(comparison[-1])
    quality["candidate"][0][field] = value
    tts.write(comparison[-1], quality)
    result = tts.assess(*comparison)
    assert result["verdict"] == "FAIL"
    assert result["speedup"] is None


@pytest.mark.parametrize("change", ["audio", "missing_score", "wrong_pcm", "wrong_payload"])
def test_evidence_mismatch_has_no_usable_score(comparison, change):
    _, _, after, path = comparison
    if change == "audio":
        with (after / "c1-r0.wav").open("ab") as output:
            output.write(b"unused trailing bytes")
        # Change a byte in actual sample data, not merely container padding.
        audio = bytearray((after / "c1-r0.wav").read_bytes())
        audio[44] ^= 1
        (after / "c1-r0.wav").write_bytes(audio)
    elif change == "wrong_payload":
        document = tts.read(after / "result.json")
        document["cohorts"][0]["requests"][0]["payload_sha256"] = "wrong"
        tts.write(after / "result.json", document)
    else:
        quality = tts.read(path)
        if change == "missing_score":
            quality["candidate"].pop()
        else:
            quality["candidate"][0]["pcm_sha256"] = "wrong"
        tts.write(path, quality)
    result = tts.assess(*comparison)
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["speedup"] is None


def test_prepared_launcher_drift_is_rejected(tmp_path):
    plan = prepared(tmp_path)
    (plan / "baseline.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="launcher changed"):
        tts.load_prepared(plan)
    assert (
        tts.assess(plan, tmp_path / "base", tmp_path / "candidate", tmp_path / "quality")["verdict"]
        == "INCONCLUSIVE"
    )


@pytest.mark.parametrize(
    "arrival,reported,verdict,code",
    [(0.08, 0.08, "PASS", 0), (0.20, 0.20, "FAIL", 1), (0.20, 0.08, "INCONCLUSIVE", 2)],
)
def test_cli_assess_exit_code_and_packaged_resource(
    comparison, capsys, arrival, reported, verdict, code
):
    assert tts.task_resources().joinpath("baseline.py").is_file()
    _, before, after, _ = comparison
    trials = [(before, 1.0, 0.1, 0.1), (after, 0.5, arrival, reported)]
    for directory, elapsed, actual, ttfa in trials:
        document = tts.read(directory / "result.json")
        for cohort in document["cohorts"]:
            for row in cohort["requests"]:
                row.update(elapsed_seconds=elapsed, ttfa_seconds=ttfa)
                # Empty deltas at the same time as the first byte do not complete a sample.
                first, rest = row["chunks"]
                assert first["bytes"] == 1
                first["seconds"] = 0.04
                rest["seconds"] = actual
                row["chunks"].insert(1, {"bytes": 0, "seconds": 0.04})
                row["chunks"].append({"bytes": 0, "seconds": elapsed})
                tts.write(directory / (row["id"] + ".json"), row)
            cohort["wall_seconds"] = (elapsed + 0.01) * len(cohort["requests"])
            cohort["metrics"] = tts.summarize(cohort["requests"], cohort["wall_seconds"])
        tts.write(directory / "result.json", document)
    result = tts.assess(*comparison)
    assert result["verdict"] == verdict
    assert result["speedup"] == (pytest.approx(2) if verdict == "PASS" else None)
    if verdict == "INCONCLUSIVE":
        assert "candidate c1-r0" in result["reasons"][0]
        assert "ttfa_seconds" in result["reasons"][0]
    assert_cli_assessment(comparison, capsys, result, code)


def assert_cli_assessment(comparison, capsys, result, code):
    plan, before, after, quality = comparison
    assert (
        main(
            [
                "assess",
                "--prepared",
                str(plan),
                "--baseline",
                str(before),
                "--candidate",
                str(after),
                "--quality",
                str(quality),
            ]
        )
        == code
    )
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize("side", ["baseline", "candidate"])
@pytest.mark.parametrize("bound", ["request", "capacity"])
def test_impossible_cohort_timing_prevents_scoring(tmp_path, capsys, side, bound):
    trials = make_comparison(tmp_path, [1, 2])
    assert tts.assess(*trials)["verdict"] == "PASS"
    directory = trials[1] if side == "baseline" else trials[2]
    document = tts.read(directory / "result.json")
    cohort = document["cohorts"][1]
    wall = cohort["wall_seconds"]
    rows = cohort["requests"]
    if bound == "request":
        rows[0]["elapsed_seconds"] = math.nextafter(wall, math.inf)
        reason = "c2-r0 elapsed_seconds exceeds wall_seconds"
    else:
        for row in rows:
            row["elapsed_seconds"] = wall
        reason = "sum(elapsed_seconds) exceeds concurrency * wall_seconds"
    for row in rows:
        tts.write(directory / (row["id"] + ".json"), row)
    cohort["metrics"] = tts.summarize(rows, wall)
    tts.write(directory / "result.json", document)
    result = tts.assess(*trials)
    assert (result["verdict"], result["speedup"]) == ("INCONCLUSIVE", None)
    assert result["reasons"] == [f"{side} concurrency 2: {reason}"]
    assert_cli_assessment(trials, capsys, result, 2)


@pytest.mark.parametrize(
    "workers,wall,durations",
    [(1, 0.3, [0.1] * 3), (2, 1, [1, 1]), (2, 1, [0.8, 0.8])],
)
def test_cohort_timing_allows_rounding_and_overlap_but_excludes_warmups(workers, wall, durations):
    tts._verify_cohort_timing({
        "concurrency": workers,
        "wall_seconds": wall,
        "requests": [{"elapsed_seconds": d} for d in durations],
        "warmups": [{"elapsed_seconds": 2}],
    }, "candidate")


@pytest.mark.parametrize(
    "workers,wall,durations,reason",
    [
        (1, 1, [0.5, 0.5 + 2 * math.ulp(1.0)], "exceeds concurrency"),
        (1, 1e308, [1e308, 1e308], "sum(elapsed_seconds)"),
        (2, 1e308, [0.5, 0.5], "concurrency * wall_seconds"),
        (1, math.inf, [0.5], "wall_seconds"),
    ],
)
def test_cohort_timing_rejects_excess_or_nonfinite_capacity(workers, wall, durations, reason):
    with pytest.raises(tts._TimingError) as error:
        tts._verify_cohort_timing({
            "concurrency": workers,
            "wall_seconds": wall,
            "requests": [{"elapsed_seconds": d} for d in durations],
        }, "baseline")
    assert f"baseline concurrency {workers}" in str(error.value)
    assert reason in str(error.value)


@pytest.mark.parametrize(
    "field,value",
    [
        ("bytes", -1), ("bytes", True), ("bytes", 1.0), ("bytes", None),
        ("seconds", -1), ("seconds", True), ("seconds", math.nan), ("seconds", math.inf),
        ("seconds", None),
    ],
)
def test_invalid_warmup_chunk(comparison, field, value):
    path = comparison[1] / "result.json"
    document = tts.read(path)
    chunk = document["cohorts"][0]["warmups"][0]["chunks"][0]
    if value is None:
        del chunk[field]
    else:
        chunk[field] = value
    path.write_text(json.dumps(document), encoding="utf-8")
    result = tts.assess(*comparison)
    assert (result["verdict"], result["speedup"]) == ("INCONCLUSIVE", None)
    assert "baseline c1-w0" in result["reasons"][0]
    assert f"chunks[0].{field}" in result["reasons"][0]


@pytest.mark.parametrize("change", ["earlier", "late", "ttfa", "missing"])
def test_check_full_chunk_history_even_for_warmups(comparison, change):
    path = comparison[2] / "result.json"
    document = tts.read(path)
    row = document["cohorts"][0]["warmups"][0]
    if change == "missing":
        del row["chunks"]
    elif change == "ttfa":
        row["ttfa_seconds"] = math.nextafter(row["ttfa_seconds"], 0.0)
    else:
        seconds = 0.0 if change == "earlier" else row["elapsed_seconds"] + 1
        row["chunks"].append({"bytes": 0, "seconds": seconds})
    tts.write(path, document)
    result = tts.assess(*comparison)
    assert (result["verdict"], result["speedup"]) == ("INCONCLUSIVE", None)
    field = "ttfa_seconds" if change == "ttfa" else "chunks"
    assert "candidate c1-w0" in result["reasons"][0] and field in result["reasons"][0]


def test_concurrency_cannot_exceed_actual_request_count(tmp_path):
    policy = tts.read(prepared(tmp_path) / "policy.json")
    with pytest.raises(ValueError, match="Concurrency exceeds"):
        tts.prepare(
            tmp_path / "too-wide",
            concurrencies=[16],
            warmups=1,
            gates=policy["gates"],
            scorer_id="synthetic-fixture-v1",
        )
