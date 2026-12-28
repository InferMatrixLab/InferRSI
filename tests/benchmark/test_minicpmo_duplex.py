"""CPU contracts for the native MiniCPM-o full-duplex measurement and grader."""

import asyncio
import base64
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.apps.cli import main
from inferrsi.harness.executor import run_task_protocol

NAME = "vllm-omni-minicpmo-duplex-npu"
TASK = Path(__file__).resolve().parents[2] / "src/inferrsi/benchmark/tasks" / NAME
PROTOCOL = runpy.run_path(str(TASK / "optimization.py"))
SPEC = PROTOCOL["SPEC"]
PATCH = "diff --git a/vllm_omni/a.py b/vllm_omni/a.py\n"


def audio_packet(ms):
    return base64.b64encode(b"\x01\x02" * (24 * ms)).decode()


def session(ttfp=3000, interval=100):
    def event(ms, kind, **values):
        row = {"ns": ms * 1_000_000, "type": kind, **values}
        if kind.startswith("response."):
            row["id"] = "reply"
        return row

    first = 2 + 5190 + ttfp
    events = [
        event(0, "session.created"), event(1, "session.updated"),
        event(2, "input.start"), event(220, "response.listen"), event(500, "response.created"),
        event(600, "response.speak"),
        event(first, "response.output_audio.delta", rate=24000, delta=audio_packet(100)),
        event(first + 1, "response.output_audio_transcript.delta", delta="Hello"),
        event(first + interval, "response.output_audio.delta", rate=24000, delta=audio_packet(200)),
        event(first + 300, "response.output_audio.done"),
        event(first + 301, "response.output_audio_transcript.done", transcript="Hello"),
        event(first + 302, "response.done", status="completed"),
        event(15000, "close"), event(15001, "session.closed"),
        *(event(i + 2, "append") for i in range(200, 14001, 200)),
    ]
    return sorted(events, key=lambda row: row["ns"])


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def capture(path, latency=3000, patch="", interval=100):
    put(path, {"sessions": [session(1000), session(latency, interval),
                            session(latency - 100, interval - 10), session(latency + 500, 250)],
               "device": "Ascend910B2",
               "protocol": PROTOCOL["sha"](TASK / "task.json"),
               "versions": dict.fromkeys(PROTOCOL["RUNTIME_PACKAGES"], "0.31.0"),
               "tree": "2" * 40 if patch else SPEC["engine_tree"],
               "patch_sha256": hashlib.sha256(patch.encode()).hexdigest()})


@pytest.fixture
def prepared(tmp_path):
    for file in ("config.json", SPEC["fixture"]):
        put(tmp_path / file, {})
    capture(tmp_path / "run.json")
    return ["--repo", str(tmp_path), "--model", str(tmp_path), "--reference", str(tmp_path)]


def test_comparison_and_frozen_replay(tmp_path, prepared, capsys):
    args = " ".join("'" + arg + "'" for arg in prepared)
    assert main(["benchmarks", "compare", "--focus", "inferrsi", "--task", NAME,
                 "--evaluation-args", NAME + "=" + args]) == 0
    assert json.loads(capsys.readouterr().out)["resolved_config"]["rounds"] == 2
    digest = PROTOCOL["sha"](TASK / "optimization.py")
    settings = run_task_protocol(TASK, digest, "validate_arguments", arguments=prepared)
    output = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(PATCH))
    argv = run_task_protocol(TASK, digest, "arguments", candidate=candidate, output=output,
                             settings=settings)
    assert argv[:4] == ["--candidate", str(candidate), "--output-dir", str(output)]
    capture(output / "run.json", latency=2000, patch=PATCH)
    shutil.copyfile(tmp_path / "run.json", output / "baseline.json")
    result = PROTOCOL["evaluate"](output, candidate)
    put(output / "result.json", result)
    assessment = run_task_protocol(TASK, digest, "assess", directory=tmp_path, settings=settings,
                                   execution={"status": "completed", "returncode": 0})
    assert assessment["eligible"] and assessment["score"] == 1.5
    assert assessment["baseline_ms"] == 3000 and assessment["candidate_ms"] == 2000
    assert assessment["metric"] == "median_ttfp_ms" and assessment["rtf_target_met"]
    assert assessment["baseline_rtf"] == assessment["candidate_rtf"] == 0.5
    assert assessment["overlap_passed"]
    assert assessment["evidence_files"]["measurement/run.json"] == (
        PROTOCOL["sha"](output / "run.json"))
    put(output / "result.json", {**result, "candidate_rtf": 0.1})
    with pytest.raises(ValueError, match="recorded events"):
        PROTOCOL["assess"](tmp_path, settings, {"status": "completed", "returncode": 0})
    capture(output / "baseline.json", latency=4000)
    with pytest.raises(ValueError, match="Baseline changed"):
        PROTOCOL["assess"](tmp_path, settings, {"status": "completed", "returncode": 0})


@pytest.mark.parametrize("interval,eligible", [(199, True), (200, False), (201, False)])
def test_ttfp_improvement_also_needs_sustained_rtf_below_one(tmp_path, interval, eligible):
    out = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(PATCH))
    capture(out / "baseline.json", interval=220)
    capture(out / "run.json", latency=2000, patch=PATCH, interval=interval)
    put(out / "result.json", PROTOCOL["evaluate"](out, candidate))
    settings = {"baseline_sha256": PROTOCOL["sha"](out / "baseline.json")}
    result = PROTOCOL["assess"](tmp_path, settings, {"status": "completed", "returncode": 0})
    assert result["status"] == "completed" and result["quality_passed"]
    assert result["baseline_rtf"] == 1.1 and result["candidate_rtf"] == interval / 200
    assert result["eligible"] is result["rtf_target_met"] is eligible
    assert result["verdict"] == ("PASS" if eligible else "FAIL")
    assert result["reason"] == ("ttfp_improved" if eligible else "rtf_target_missed")


def test_rtf_alone_cannot_win(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(PATCH))
    capture(tmp_path / "baseline.json", interval=220)
    capture(tmp_path / "run.json", patch=PATCH)
    result = PROTOCOL["evaluate"](tmp_path, candidate)
    assert result["rtf_target_met"] and result["verdict"] == "FAIL"


def test_pre_ttfp_reference_cannot_be_reused(tmp_path, prepared):
    path = tmp_path / "run.json"
    data = json.loads(path.read_bytes())
    data["protocol"] = hashlib.sha256(b"old TTFA protocol").hexdigest()
    put(path, data)
    with pytest.raises(ValueError, match="Unexpected"):
        PROTOCOL["validate_arguments"](prepared)


def test_control_does_not_score_noise_or_allow_reused_receipts(tmp_path):
    candidate = TASK / "baseline.py"
    capture(tmp_path / "baseline.json")
    capture(tmp_path / "run.json", latency=2000)
    assert PROTOCOL["evaluate"](tmp_path, candidate)["speedup"] == 1
    capture(tmp_path / "run.json")
    with pytest.raises(ValueError, match="fresh capture"):
        PROTOCOL["evaluate"](tmp_path, candidate)


@pytest.mark.parametrize("core", [None, "", "0.32.0"])
def test_vllm_core_is_required_and_must_match(tmp_path, core):
    out = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(PATCH))
    capture(out / "baseline.json")
    capture(out / "run.json", latency=2000, patch=PATCH)
    put(out / "result.json", PROTOCOL["evaluate"](out, candidate))
    data = json.loads((out / "run.json").read_bytes())
    if core is None:
        del data["versions"]["vllm"]
    else:
        data["versions"]["vllm"] = core
    put(out / "run.json", data)
    with pytest.raises(ValueError, match="runtime"):
        PROTOCOL["evaluate"](out, candidate)
    settings = {"baseline_sha256": PROTOCOL["sha"](out / "baseline.json")}
    result = PROTOCOL["assess"](tmp_path, settings, {"status": "completed", "returncode": 0})
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["score"] is None and not result["eligible"]


def test_invalid_candidate_and_worker_failure_are_distinct(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("raise RuntimeError('never run a submission')")
    failed = {"status": "failed", "returncode": 2}
    result = PROTOCOL["assess"](tmp_path, {}, failed)
    assert result["status"] == "candidate_failure" and not result["eligible"]
    candidate.write_text(repr(PATCH))
    assert PROTOCOL["assess"](tmp_path, {}, failed)["verdict"] == "INCONCLUSIVE"


def test_session_freezes_reference_and_starts_with_empty_patch(tmp_path, prepared):
    target = tmp_path / "managed"
    assert main(["session", "start", "benchmark", NAME, "--session", str(target),
                 "--evaluation-args", " ".join("'" + arg + "'" for arg in prepared),
                 "--condition", "smoke", "--max-minutes", "10", "--rounds", "1",
                 "--evaluation-timeout-seconds", "60"]) == 0
    plan = json.loads((target / "plan.json").read_bytes())
    assert plan["evaluation_settings"]["baseline_sha256"] == PROTOCOL["sha"](tmp_path / "run.json")
    assert PROTOCOL["read_patch"](target / "work/candidate.py") == b""
    assert plan["selection"]["metric"] == "speedup"


@pytest.mark.parametrize("kind,fields", [
    ("append", {"ns": -1}),
    ("response.created", {"id": "other"}),
    ("response.done", {"status": "cancelled"}),
    ("response.output_audio.delta", {"delta": "not base64!"}),
    ("response.output_audio.delta", {"delta": "AA=="}),
    ("response.output_audio.delta", {"delta": "AAAAAA=="}),
    ("response.output_audio.delta", {"rate": 16000}),
    ("response.output_audio_transcript.done", {"transcript": "different"}),
    ("session.closed", {"type": "error"}),
])
def test_rejects_corrupt_or_incomplete_session(kind, fields):
    rows = session()
    next(row for row in rows if row["type"] == kind).update(fields)
    with pytest.raises(ValueError):
        PROTOCOL["session_metrics"](rows)


def test_replay_tracks_both_ends_and_rejects_turn_based_reply():
    metrics = PROTOCOL["session_metrics"](session())
    assert metrics["ttfp_ms"] == 3000
    assert metrics["last_append_ms"] == 14000
    assert metrics["audio_done_ms"] == 8490
    assert metrics["first_packet_ms"] == 100 and metrics["sustained_audio_ms"] == 200
    assert metrics["rtf"] == 0.5
    assert metrics["max_input_drift_ms"] == 0
    assert metrics["input_chunks_after_audio"] == 30
    with pytest.raises(ValueError, match="overlap"):
        PROTOCOL["session_metrics"](session(8810))


def test_ttfp_includes_capture_and_send_delay_at_end_of_speech():
    rows = session(53)
    tail = [row for row in rows if row["type"] == "append"][25]
    tail["ns"] += 40_000_000
    assert PROTOCOL["session_metrics"](rows)["ttfp_ms"] == 53
    tail["ns"] += 5_000_000
    rows.sort(key=lambda row: row["ns"])
    with pytest.raises(ValueError, match="final input chunk"):
        PROTOCOL["session_metrics"](rows)
    with pytest.raises(ValueError, match="end of speech"):
        PROTOCOL["session_metrics"](session(0))


def test_rtf_uses_all_later_pcm_and_excludes_first_packet_and_done():
    rows = session()
    last = next(row for row in reversed(rows) if row["type"] == "response.output_audio.delta")
    rows.insert(rows.index(last), {**last, "ns": last["ns"] - 1, "delta": audio_packet(50)})
    metrics = PROTOCOL["session_metrics"](rows)
    assert metrics["sustained_audio_ms"] == 250 and metrics["rtf"] == 0.4


@pytest.mark.parametrize("single", [True, False])
def test_rejects_undefined_rtf(single):
    rows = session(interval=0)
    if single:
        rows.remove(next(row for row in rows if row["type"] == "response.output_audio.delta"))
    with pytest.raises(ValueError, match="Sustained RTF"):
        PROTOCOL["session_metrics"](rows)


@pytest.mark.parametrize("slip_ms,reason", [(-100, "overlap"), (100, "overlap"),
                                            (200, "clock slipped")])
def test_actual_and_planned_last_send_both_limit_overlap(slip_ms, reason):
    rows = session(8760 if slip_ms < 0 else 8860)
    last = next(row for row in reversed(rows) if row["type"] == "append")
    last["ns"] += slip_ms * 1_000_000
    rows.sort(key=lambda row: row["ns"])
    with pytest.raises(ValueError, match=reason):
        PROTOCOL["session_metrics"](rows)


@pytest.mark.parametrize("missing", ["input.start", "append", "response.output_audio.done",
                                     "session.closed"])
def test_missing_boundary_is_inconclusive_even_with_a_report(tmp_path, missing):
    out = tmp_path / "measurement"
    candidate = tmp_path / "candidate.py"
    candidate.write_text(repr(PATCH))
    capture(out / "baseline.json")
    capture(out / "run.json", latency=2000, patch=PATCH)
    put(out / "result.json", PROTOCOL["evaluate"](out, candidate))
    data = json.loads((out / "run.json").read_bytes())
    rows = data["sessions"][-1]
    rows.remove(next(row for row in reversed(rows) if row["type"] == missing))
    put(out / "run.json", data)
    settings = {"baseline_sha256": PROTOCOL["sha"](out / "baseline.json")}
    result = PROTOCOL["assess"](tmp_path, settings, {"status": "completed", "returncode": 0})
    assert result["verdict"] == "INCONCLUSIVE"
    assert result["score"] is None and not result["eligible"]


def test_only_warmup_may_finish_graph_capture_after_input(tmp_path):
    path = tmp_path / "run.json"
    capture(path)
    data = json.loads(path.read_bytes())
    data["sessions"][0] = session(9000, interval=240)
    put(path, data)
    result = PROTOCOL["inspect_run"](path, b"")
    assert result["median_ttfp_ms"] == 3000 and result["median_rtf"] == 0.5
    data["sessions"][1] = session(9000)
    put(path, data)
    with pytest.raises(ValueError, match="overlap"):
        PROTOCOL["inspect_run"](path, b"")


@pytest.fixture
def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(TASK))
    for name in ("client", "optimization"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    try:
        yield runpy.run_path(str(TASK / "benchmark.py"))
    finally:
        for name in ("client", "optimization"):
            sys.modules.pop(name, None)


def test_checkout_binds_source_and_restricts_edits(entry, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    source = repo / "vllm_omni/a.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"old\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "-f", "."], cwd=repo, check=True)
    tree = subprocess.check_output(["git", "write-tree", "--prefix=vllm_omni/"], cwd=repo)
    monkeypatch.setitem(entry["SPEC"], "engine_tree", tree.decode().strip())
    body = "--- a/vllm_omni/a.py\n+++ b/vllm_omni/a.py\n@@ -1 +1 @@\n-old\n+new\n"
    patch = (PATCH + body).encode()
    checkout = entry["checkout"]
    assert checkout(repo, tmp_path / "copy", patch) != tree.decode().strip()
    assert source.read_bytes() == b"old\n"
    foreign = b"diff --git a/b.py b/b.py\nnew file mode 100644\n--- /dev/null\n+++ b/b.py\n"
    with pytest.raises(ValueError, match="Only Python"):
        checkout(repo, tmp_path / "bad", foreign + b"@@ -0,0 +1 @@\n+bad\n")
    source.write_bytes(b"unexpected\n")
    with pytest.raises(ValueError, match="unmodified"):
        checkout(repo, tmp_path / "dirty", b"")


def test_day_zero_deploy_allows_execution_changes_only(entry, tmp_path):
    extra = dict.fromkeys(("enable_hift_graph", "enable_cfm_graph",
                           "enable_code2wav_encoder_graph", "cfm_fused_body",
                           "cfm_cross_bucket_merge", "cfm_npu_cross_reference_batching",
                           "cfm_graph_precapture_at_init"), False)
    stages = [{"stage_id": i, "enforce_eager": True,
               "compilation_config": {"cudagraph_mode": "NONE"}} for i in range(2)]
    stages[0]["additional_config"] = {"encoder_enable_npu_graph": False}
    stages.append({"stage_id": 2, "additional_config": {"code2wav_enable_npu_graph": False}})
    npu = {"stages": stages, "connectors": {"connector_of_shared_memory": {"extra": extra}}}
    deploy = {"platforms": {"npu": npu}, "session_mode": "duplex"}
    path = tmp_path / "profile.yaml"
    put(path, deploy)
    frozen = entry["fixed_deployment"](path)
    extra["enable_hift_graph"] = True
    stages[1]["enforce_eager"] = False
    stages[1]["compilation_config"]["cudagraph_mode"] = "FULL_DECODE_ONLY"
    stages[1]["speculative_config"] = {"method": "ngram", "num_speculative_tokens": 7,
                                       "prompt_lookup_min": 1, "prompt_lookup_max": 1}
    put(path, deploy)
    assert entry["fixed_deployment"](path) == frozen
    extra["token2wav_n_timesteps"] = 1
    put(path, deploy)
    assert entry["fixed_deployment"](path) != frozen
    stages[1]["speculative_config"]["num_speculative_tokens"] = 3
    put(path, deploy)
    with pytest.raises(ValueError, match="ngram"):
        entry["fixed_deployment"](path)


def test_reader_runs_during_input_and_excludes_credentials(entry, monkeypatch):
    client = sys.modules["client"]
    monkeypatch.setitem(client.MEASURE, "chunk_ms", 1)

    class Socket:
        def __init__(self):
            self.messages = asyncio.Queue()
            self.sent = []

        def __aiter__(self):
            return self

        async def __anext__(self):
            return json.dumps(await self.messages.get())

        async def send(self, raw):
            kind = json.loads(raw)["type"]
            self.sent.append(kind)
            if kind == "session.update":
                self.messages.put_nowait({"type": "session.created", "resume_token": "private"})
                self.messages.put_nowait({"type": "session.updated"})
            elif kind == "input_audio_buffer.append" and len(self.sent) == 2:
                self.messages.put_nowait({"type": "response.output_audio.delta",
                                          "delta": "AAECBA==", "sample_rate_hz": 24000})
                self.messages.put_nowait({"type": "response.done",
                                          "response": {"status": "completed"}})
            elif kind == "session.close":
                self.messages.put_nowait({"type": "session.closed"})

    socket = Socket()
    events = asyncio.run(client.exchange(socket, ["first", "second"], "voice"))
    assert [row["type"] for row in events] == [
        "session.created", "session.updated", "input.start", "append",
        "response.output_audio.delta", "response.done", "append", "close", "session.closed"]
    assert "private" not in json.dumps(events)
    assert socket.sent[-2:] == ["input_audio_buffer.commit", "session.close"]
