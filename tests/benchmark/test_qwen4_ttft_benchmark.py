"""Offline CPU tests for qwen4-35b-ttft-npu CLI, SSE collector, launcher, and assessor.

Synthetic HTTP SSE fixtures and whitespace tokenization here verify task mechanics only;
they do not qualify real Ascend NPU execution or Qwen4 model accuracy.
"""

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.benchmark.engineering_task_support import load_task_module

qwen4 = load_task_module("qwen4-35b-ttft-npu", "benchmark")
launcher = load_task_module("qwen4-35b-ttft-npu", "baseline")
main = qwen4.main

_TEST_IMAGE_DIGEST = "sha256:" + "a" * 64
_TEST_BASE_COMMIT = "b" * 40


def _prepare_synthetic(tmp_path, name="prepared", **overrides):
    root = tmp_path / name
    params = dict(
        concurrencies=[1],
        warmups=1,
        profile="a2",
        image_digest=_TEST_IMAGE_DIGEST,
        baseline_vllm_ascend_commit=_TEST_BASE_COMMIT,
        target_prompt_tokens=256,
        prompt_token_tolerance=32,
        max_cached_prefix_tokens=0,
        tokenizer_mode="whitespace",
        gates={
            "min_improvement_pct": 10.0,
            "max_tpot_regression_pct": 10.0,
            "min_needle_recall": 1.0,
        },
    )
    params.update(overrides)
    qwen4.prepare(root, **params)
    return root


def _make_vllm_ascend_dir(tmp_path, name="vllm-ascend", content="# base\n"):
    repo = tmp_path / name
    pkg = repo / "vllm_ascend"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(content, encoding="utf-8")
    return repo


def _url_port(url: str) -> int:
    port = urllib.parse.urlsplit(url).port
    assert port is not None
    return port


def _write_identity(
    plan,
    tmp_path,
    filename,
    *,
    profile="a2",
    port=18100,
    base_env=None,
    vllm_ascend_dir=None,
    git_head=_TEST_BASE_COMMIT,
    git_dirty=False,
    max_model_len=None,
    extra_serve_args=None,
    allow_unverified_profile=False,
    dry_run=False,
):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    src_dir = vllm_ascend_dir or _make_vllm_ascend_dir(tmp_path)
    default_env = {"ASCEND_VISIBLE_DEVICES": "2" if profile == "a5" else "6,7"}
    _, _, ident = launcher.build_launch_spec(
        task_root=plan,
        model_path=str(model),
        port=port,
        host="127.0.0.1",
        profile_name=profile,
        vllm_ascend_dir=src_dir,
        verify_mode="none",
        allow_remote_model=False,
        extra_serve_args=extra_serve_args or [],
        base_env=base_env or default_env,
        image_digest=_TEST_IMAGE_DIGEST,
        max_model_len=max_model_len,
        allow_unverified_profile=allow_unverified_profile,
        dry_run=dry_run,
    )
    ident["vllm_ascend_source"]["git_head"] = git_head
    ident["vllm_ascend_source"]["git_dirty"] = git_dirty
    manifest = qwen4.read(plan / "model-assets.json")
    asset_count = len(manifest["files"])
    ident["model_source"] = "local_directory"
    ident["model_assets"] = {
        "mode": "full",
        "model": manifest["model"],
        "revision": manifest["revision"],
        "verified_files": asset_count,
        "hashed_files": asset_count,
    }
    if not dry_run:
        reported_len = ident["resolved_max_model_len"]
        ident["launch_mode"] = "live"
        ident["launch_session_id"] = secrets.token_hex(16)
        ident["session_attestation_url"] = f"http://127.0.0.1:{port}/session"
        ident["launch_pid"] = 42424
        ident["launch_started_utc"] = "2026-12-15T16:00:00Z"
        ident["ready_at_utc"] = "2026-12-15T16:01:00Z"
        ident["readiness"] = {
            "models_url": f"http://127.0.0.1:{port}/v1/models",
            "http_status": 200,
            "served_model_id": ident["served_model_name"],
            "reported_max_model_len": reported_len,
            "models_response_sha256": qwen4.sha(
                f"{ident['served_model_name']}:{port}:{reported_len}".encode("utf-8")
            ),
        }
    out = tmp_path / filename
    qwen4.write(out, ident)
    return out


@contextlib.contextmanager
def _live_session_for(ident_path):
    ident = qwen4.read(ident_path)
    sid = ident["launch_session_id"]
    pid = ident["launch_pid"]
    bind_port = ident["bind_port"]
    bind_host = ident["bind_host"]

    class SessionHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            if parsed.path != "/session":
                self.send_response(404)
                self.end_headers()
                return
            challenge = urllib.parse.parse_qs(parsed.query).get("challenge", [""])[0]
            body = json.dumps(
                {
                    "launch_session_id": sid,
                    "launch_pid": pid,
                    "bind_host": bind_host,
                    "bind_port": bind_port,
                    "child_alive": True,
                    "challenge": challenge,
                    "observed_utc": "2026-12-15T16:05:00Z",
                    "attestation_sha256": qwen4._session_attestation_digest(
                        sid, pid, bind_port, challenge
                    ),
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *a):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), SessionHandler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    ident["session_attestation_url"] = f"http://127.0.0.1:{server.server_address[1]}/session"
    qwen4.write(ident_path, ident)
    try:
        yield ident_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _collect_live(plan, output, *, service_identity, **kwargs):
    with _live_session_for(service_identity):
        return qwen4.collect(plan, output, service_identity=service_identity, **kwargs)


@contextlib.contextmanager
def sse_service(
    *,
    chunked=False,
    single_delta=False,
    finish_reason="stop",
    extra_finish=None,
    finish_peers=(),
    omit_done=False,
    omit_usage=False,
    prompt_tokens_override=None,
    completion_tokens_override=None,
    cached_tokens=0,
    ttft_delay_s=0.01,
    itl_delay_s=0.005,
    corrupt_needle=False,
    format_needle=None,
    use_reasoning_first=False,
    empty_output=False,
    served_model_id="qwen4-35B",
    reported_max_model_len=524288,
):
    """Loopback OpenAI-compatible SSE mock returning Needle codes from the request prompt."""
    received_headers = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                resp = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": served_model_id,
                                "object": "model",
                                "max_model_len": reported_max_model_len,
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/tokenize":
                text = " ".join(m["content"] for m in body["messages"])
                resp = json.dumps({"count": len(text.split()) + 16}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return

            user_content = body["messages"][0]["content"]
            received_headers.append(user_content[:160])
            prompt_tokens = (
                prompt_tokens_override
                if prompt_tokens_override is not None
                else len(user_content.split()) + 16
            )
            match = re.search(
                r"(?:confirmation code |确认码为 )([A-Z]+-\d+-[A-Z]+)",
                user_content,
            )
            needle = match.group(1) if match else "UNKNOWN-0000-NONE"
            if corrupt_needle:
                needle = "WRONG-0000-CODE"
            if format_needle is not None:
                needle = format_needle(needle)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(raw_bytes: bytes):
                if chunked:
                    raw_bytes = f"{len(raw_bytes):x}\r\n".encode("ascii") + raw_bytes + b"\r\n"
                self.wfile.write(raw_bytes)
                self.wfile.flush()

            emit(
                b"data: "
                + json.dumps({"choices": [{"index": 0, "delta": {"role": "assistant"}}]}).encode()
                + b"\n\n"
            )
            time.sleep(ttft_delay_s)

            chunks = []
            if use_reasoning_first:
                chunks.append({"reasoning_content": "Checking archive. "})
            if not empty_output:
                chunks.extend(
                    [
                        {"content": "The confirmation code is "},
                        {"content": needle},
                        {"content": "."},
                    ]
                )

            if single_delta:
                chunks = [{"content": "The"}]
            for idx, delta in enumerate(chunks):
                if idx > 0 and itl_delay_s > 0:
                    time.sleep(itl_delay_s)
                emit(
                    b"data: "
                    + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode()
                    + b"\n\n"
                )

            choice = {"index": 0, "delta": {}, "finish_reason": finish_reason}
            finish_chunk = json.dumps({"choices": [choice, *finish_peers]}).encode()
            emit(b"data: " + finish_chunk + b"\n\n")
            if extra_finish is not None:
                index, reason = extra_finish
                choice = {"index": index, "delta": {}, "finish_reason": reason}
                emit(b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n")
            if not omit_usage:
                completion_tokens = max(1, len(chunks) * 3)
                if completion_tokens_override is not None:
                    completion_tokens = completion_tokens_override
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                if cached_tokens is not None:
                    usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                emit(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            if not omit_done:
                emit(b"data: [DONE]\n\n")
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions", received_headers
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def _scale_trial_timings(trial_dir, *, ttft_scale=1.0, tpot_scale=1.0):
    doc = qwen4.read(trial_dir / "result.json")
    for cohort in doc["cohorts"]:
        for phase in ("warmups", "requests"):
            for row in cohort[phase]:
                orig_ttft_ns = row["first_token_ns"] - row["dispatch_ns"]
                orig_decode_ns = row["last_token_ns"] - row["first_token_ns"]
                new_ttft_ns = max(1_000, int(round(orig_ttft_ns * ttft_scale)))
                new_decode_ns = max(1_000, int(round(orig_decode_ns * tpot_scale)))
                row["first_token_ns"] = row["dispatch_ns"] + new_ttft_ns
                row["last_token_ns"] = row["first_token_ns"] + new_decode_ns
                row["ttft_ms"] = new_ttft_ns / 1e6
                comp = row["usage"]["completion_tokens"]
                row["tpot_ms"] = (new_decode_ns / 1e6) / (comp - 1) if comp > 1 else 0.0
                row["chunk_itl_median_ms"] *= tpot_scale
                row["e2e_ms"] = (new_ttft_ns + new_decode_ns) / 1e6 + 1.0
                qwen4.write(trial_dir / (row["id"] + ".json"), row)
        cohort["metrics"] = qwen4.summarize(cohort["requests"], cohort["wall_seconds"])
    qwen4.write(trial_dir / "result.json", doc)


def _set_trial_timings(trial_dir, *, ttft_ms, tpot_ms):
    doc = qwen4.read(trial_dir / "result.json")
    for cohort in doc["cohorts"]:
        for phase in ("warmups", "requests"):
            for row in cohort[phase]:
                comp = row["usage"]["completion_tokens"]
                ttft_ns = int(round(ttft_ms * 1e6))
                decode_ns = int(round(tpot_ms * max(0, comp - 1) * 1e6))
                row["first_token_ns"] = row["dispatch_ns"] + ttft_ns
                row["last_token_ns"] = row["first_token_ns"] + decode_ns
                row["ttft_ms"] = ttft_ns / 1e6
                row["tpot_ms"] = (decode_ns / 1e6) / (comp - 1) if comp > 1 else 0.0
                row["chunk_itl_median_ms"] = tpot_ms * 3.0
                row["e2e_ms"] = (ttft_ns + decode_ns) / 1e6 + 1.0
                qwen4.write(trial_dir / (row["id"] + ".json"), row)
        cohort["metrics"] = qwen4.summarize(cohort["requests"], cohort["wall_seconds"])
    qwen4.write(trial_dir / "result.json", doc)


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("use_reasoning_first", [False, True])
def test_collect_measures_sse_ttft_and_unique_prefixes(tmp_path, chunked, use_reasoning_first):
    plan = _prepare_synthetic(tmp_path)
    out = tmp_path / "trial"
    with sse_service(chunked=chunked, use_reasoning_first=use_reasoning_first) as (url, headers):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url))
        result = _collect_live(
            plan,
            out,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=ident,
            trial_nonce="unit-trial-a",
        )
    assert result["status"] == "collected"
    assert result["service_identity_sha256"] == qwen4.sha(ident.read_bytes())
    assert result["endpoint_readiness"]["served_model_id"] == "qwen4-35B"
    assert (
        result["session_continuity"]["before"]["launch_session_id"]
        == qwen4.read(ident)["launch_session_id"]
    )
    assert (
        result["session_continuity"]["before"]["challenge"]
        != result["session_continuity"]["after"]["challenge"]
    )
    cohort = result["cohorts"][0]
    assert cohort["metrics"]["needle_recall"] == 1.0
    assert cohort["metrics"]["request_count"] == 6
    assert cohort["metrics"]["ttft_median_ms"] >= 8.0
    assert len(headers) == 7
    assert len(set(headers)) == 7
    assert all(h.startswith("PREFIX_NONCE::c1-") for h in headers)


@pytest.mark.parametrize(
    "host",
    ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1", "localhost", "localhost.", "LOCALHOST"],
)
def test_loopback_proxy_hosts(host):
    assert qwen4._is_loopback_host(host)


@pytest.mark.parametrize("host", ["10.0.0.1", "::2", "::ffff:192.0.2.1", "localhost.example", None])
def test_other_proxy_hosts(host):
    assert not qwen4._is_loopback_host(host)


@pytest.fixture
def recording_proxy(monkeypatch):
    paths = []

    class Proxy(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            body = json.dumps({"data": [{"id": "qwen4-35B"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            monkeypatch.delenv(key)
    with ThreadingHTTPServer(("127.0.0.1", 0), Proxy) as proxy:
        monkeypatch.setenv("http_proxy", f"http://127.0.0.1:{proxy.server_port}")
        worker = threading.Thread(target=proxy.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield paths
        finally:
            proxy.shutdown()
            worker.join()


@pytest.mark.parametrize("mode", ["server", "whitespace"])
@pytest.mark.parametrize("explicit_bypass", [False, True])
def test_loopback_collection(tmp_path, recording_proxy, monkeypatch, mode, explicit_bypass):
    if explicit_bypass:
        monkeypatch.setenv("no_proxy", "127.0.0.1")
    plan = _prepare_synthetic(tmp_path, tokenizer_mode=mode)
    with sse_service() as (url, requests):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url))
        doc = _collect_live(
            plan, tmp_path / "trial", endpoint=url, model="qwen4-35B",
            timeout=5, service_identity=ident,
        )
    assert recording_proxy == []
    assert doc["status"] == "collected"
    assert len(requests) == 7


def test_remote_endpoint_still_uses_proxy(recording_proxy):
    endpoint = "http://example.invalid:8000/v1/chat/completions"
    result = qwen4._probe_models_endpoint(endpoint, "qwen4-35B", timeout=5)
    assert result["served_model_id"] == "qwen4-35B"
    assert recording_proxy == ["http://example.invalid:8000/v1/models"]


def test_server_tokenize_mode_calibrates_via_tokenize_endpoint(tmp_path):
    plan = _prepare_synthetic(tmp_path, tokenizer_mode="server")
    out = tmp_path / "trial"
    with sse_service() as (url, _):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url))
        result = _collect_live(
            plan,
            out,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=ident,
            trial_nonce="server-tok-trial",
        )
    assert result["status"] == "collected"
    assert result["cohorts"][0]["metrics"]["needle_recall"] == 1.0


def test_identical_length_response_is_admitted_only_for_diagnostics(tmp_path):
    plan = _prepare_synthetic(tmp_path, profile="a2-box")
    with sse_service(single_delta=True, finish_reason="length", completion_tokens_override=1) as (
        url, received,
    ):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url), profile="a2-box")
        args = dict(endpoint=url, model="qwen4-35B", timeout=5, service_identity=ident)
        diagnostic = _collect_live(
            plan, tmp_path / "diagnostic", profile_capture=contextlib.nullcontext(), **args,
        )
        assert diagnostic == {"status": "profiled"}
        assert len(received) == 1 and not (tmp_path / "diagnostic/result.json").exists()
        trial = _collect_live(plan, tmp_path / "scored", **args)
    assert trial["status"] == "request_failure"
    assert "Expected finish_reason='stop'" in trial["cohorts"][0]["warmups"][0]["error_detail"]


def _collect_finish_stream(tmp_path, **stream):
    plan = _prepare_synthetic(tmp_path)
    with sse_service(**stream) as (url, _):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url))
        return _collect_live(
            plan, tmp_path / "trial", endpoint=url, model="qwen4-35B",
            timeout=5, service_identity=ident,
        )


@pytest.mark.parametrize(
    ("first", "second", "index", "expected"),
    [
        ("length", "stop", 0, "request_failure"),
        ("stop", "length", 0, "request_failure"),
        ("stop", "stop", 0, "collected"),
        ("stop", "length", 1, "collected"),
    ],
)
def test_stream_finish_reasons(tmp_path, first, second, index, expected):
    doc = _collect_finish_stream(tmp_path, finish_reason=first, extra_finish=(index, second))
    assert doc["status"] == expected
    if expected == "request_failure":
        row = doc["cohorts"][0]["warmups"][0]
        assert row["error"] == "ValueError"
        assert row["error_detail"] == f"Conflicting finish_reason: {first!r} then {second!r}"


@pytest.mark.parametrize(
    ("peer", "error"),
    [
        (None, "SSE choice must be a JSON object"),
        ({"index": "0"}, "SSE choice index must be an integer"),
        ({"index": None}, "SSE choice index must be an integer"),
    ],
)
def test_malformed_finish_choice(tmp_path, peer, error):
    doc = _collect_finish_stream(tmp_path, finish_peers=[peer])
    assert doc["status"] == "request_failure"
    row = doc["cohorts"][0]["warmups"][0]
    assert row["error"] == "ValueError"
    assert row["error_detail"] == error


@pytest.mark.parametrize(
    "kwargs",
    [
        {"finish_reason": "length"},
        {"omit_done": True},
        {"omit_usage": True},
        {"prompt_tokens_override": 64},
        {"completion_tokens_override": 129},
        {"cached_tokens": 1},
        {"cached_tokens": None},
        {"empty_output": True},
    ],
)
def test_collect_rejects_invalid_or_cheating_sse_responses(tmp_path, kwargs):
    plan = _prepare_synthetic(tmp_path)
    out = tmp_path / "trial"
    with sse_service(**kwargs) as (url, _):
        ident = _write_identity(plan, tmp_path, "ident.json", port=_url_port(url))
        result = _collect_live(
            plan,
            out,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=ident,
        )
    assert result["status"] == "request_failure"
    row = result["cohorts"][0]["warmups"][0]
    assert not row["success"]
    if "completion_tokens_override" in kwargs:
        assert row["error"] == "ValueError"
        assert "completion_tokens=129 exceeds max_tokens=128" in row["error_detail"]


@pytest.mark.parametrize("stream", ["heartbeats", "partial_line", "headers", "chunked", "stall"])
def test_absolute_deadline_covers_all_sse_reads(tmp_path, stream):
    stop = threading.Event()
    plan = _prepare_synthetic(tmp_path)
    policy, workload, _ = qwen4.load_prepared(plan)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            header = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            if stream == "headers":
                chunk = b"X-Heartbeat: alive\r\n"
            elif stream == "chunked":
                header += b"Transfer-Encoding: chunked\r\n\r\n"
                chunk = b"0"
            else:
                header += b"\r\n"
                chunk = b": heartbeat\n\n" if stream == "heartbeats" else b":"
            try:
                self.wfile.write(header)
                self.wfile.flush()
                if stream == "stall":
                    if stop.wait(0.25):
                        return
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    stop.wait(1.0)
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
        rec = qwen4._request(
            f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
            {"model": "qwen4-35B", "messages": [{"role": "user", "content": "x"}], "stream": True},
            output=tmp_path,
            request_id="deadline",
            case_row=workload[0],
            phase="measured",
            prompt_meta={
                "prefix_nonce": "n0",
                "prompt_head_preview": "PREFIX_NONCE::n0\n",
                "prompt_head_sha256": qwen4.sha(b"n0"),
                "prompt_chars": 1,
                "local_prompt_tokens": 256,
                "paragraph_count": 8,
                "needle_paragraph_index": 1,
            },
            policy=policy,
            timeout=0.35,
        )
        elapsed = time.perf_counter() - started
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        worker.join()

    assert rec.get("error") == "TimeoutError", rec
    assert not rec["success"]
    assert 0.30 <= elapsed < 0.7


def _write_identity_pair(
    plan,
    tmp_path,
    *,
    base_port=18100,
    cand_port=18101,
    base_env=None,
    cand_env=None,
    name_prefix="",
):
    base_src = _make_vllm_ascend_dir(tmp_path, f"{name_prefix}vllm-base", "# base\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, f"{name_prefix}vllm-cand", "# optimized\n")
    bi = _write_identity(
        plan,
        tmp_path,
        f"{name_prefix}base-ident.json",
        port=base_port,
        base_env=base_env,
        vllm_ascend_dir=base_src,
        git_head=_TEST_BASE_COMMIT,
        git_dirty=False,
    )
    ci = _write_identity(
        plan,
        tmp_path,
        f"{name_prefix}cand-ident.json",
        port=cand_port,
        base_env=cand_env,
        vllm_ascend_dir=cand_src,
        git_head=_TEST_BASE_COMMIT,
        git_dirty=True,
    )
    return bi, ci


@pytest.fixture
def comparison(tmp_path):
    return _comparison(tmp_path)


def _comparison(tmp_path, **overrides):
    plan = _prepare_synthetic(tmp_path, **overrides)
    base, cand = tmp_path / "baseline", tmp_path / "candidate"
    with sse_service() as (url, _):
        port = _url_port(url)
        bi, ci = _write_identity_pair(plan, tmp_path, base_port=port, cand_port=port)
        _collect_live(
            plan,
            base,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=bi,
            trial_nonce="base-1",
        )
    _scale_trial_timings(base, ttft_scale=1.0, tpot_scale=1.0)
    shutil.copytree(base, cand)
    doc = qwen4.read(cand / "result.json")
    cand_ident = qwen4.read(ci)
    doc["trial_nonce"] = "cand-1"
    doc["service_identity_sha256"] = qwen4.sha(ci.read_bytes())
    for phase in ("before", "after"):
        att = doc["session_continuity"][phase]
        att["launch_session_id"] = cand_ident["launch_session_id"]
        att["launch_pid"] = cand_ident["launch_pid"]
        att["bind_port"] = cand_ident["bind_port"]
        att["challenge"] = secrets.token_hex(12)
        att["attestation_sha256"] = qwen4._session_attestation_digest(
            att["launch_session_id"], att["launch_pid"], att["bind_port"], att["challenge"]
        )
    for cohort in doc["cohorts"]:
        for phase in ("warmups", "requests"):
            for row in cohort[phase]:
                row["prefix_nonce"] = row["prefix_nonce"].replace(":base-1", ":cand-1")
                row["prompt_head_preview"] = row["prompt_head_preview"].replace(
                    ":base-1", ":cand-1"
                )
                row["prompt_head_sha256"] = qwen4.sha(
                    (row["prefix_nonce"] + ":head").encode("utf-8")
                )
                qwen4.write(cand / (row["id"] + ".json"), row)
    qwen4.write(cand / "result.json", doc)
    _scale_trial_timings(cand, ttft_scale=0.5, tpot_scale=1.0)
    return plan, base, cand, bi, ci


@pytest.mark.parametrize(
    "minimum,ttft_ms,tpot_ms,verdict,quality_ok,reason",
    [
        (10, 50, 13.799999, "PASS", True, ""),
        (10, 50, 13.800000, "PASS", True, ""),
        (10, 50, 13.800001, "FAIL", False, "above the limit by 1e-06 ms"),
        (10, 89.999999, 12, "PASS", True, ""),
        (10, 90.000000, 12, "PASS", True, ""),
        (10, 90.000001, 12, "FAIL", True, "short by 1e-06 percentage points"),
        # The shortfall exceeds tolerance but both percentages round to 10 at 12 digits.
        (10.000000000002, 90, 12, "FAIL", True, "10.000000000002% required"),
        (0.00025, 99.99975, 12, "PASS", True, ""),
        (0, 100, 12, "FAIL", True, "did not improve"),
        (0, 99.999999, 12, "PASS", True, ""),
        (10, 100, 12, "FAIL", True, "minimum 10%"),
    ],
)
def test_ttft_task_limits(tmp_path, minimum, ttft_ms, tpot_ms, verdict, quality_ok, reason):
    gates = {
        "min_improvement_pct": minimum,
        "max_tpot_regression_pct": 15.0,
        "min_needle_recall": 1.0,
    }
    plan, base, cand, bi, ci = _comparison(tmp_path, gates=gates)
    policy, _, _ = qwen4.load_prepared(plan)
    _set_trial_timings(base, ttft_ms=100, tpot_ms=12)
    _set_trial_timings(cand, ttft_ms=ttft_ms, tpot_ms=tpot_ms)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    opt = load_task_module("qwen4-35b-ttft-npu", "optimization")
    assert report["verdict"] == verdict, report["reasons"]
    assert qwen4._iterative_quality_passed(report, policy) is quality_ok
    assert opt._quality_passed(report, policy) is quality_ok
    if reason:
        assert len(report["reasons"]) == 1
        assert reason in report["reasons"][0]


def test_offline_assessment_passes_and_recomputes_2x_speedup(comparison, capsys):
    plan, base, cand, bi, ci = comparison
    code = main(
        [
            "assess",
            "--prepared",
            str(plan),
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--baseline-identity",
            str(bi),
            "--candidate-identity",
            str(ci),
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verdict"] == "PASS"
    assert report["speedup"] == pytest.approx(2.0, rel=1e-4)


def test_paired_abba_multi_trial_assessment_passes(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    b1, b2, c1, c2 = (tmp_path / n for n in ("b1", "b2", "c1", "c2"))
    with sse_service() as (url, _):
        port = _url_port(url)
        bi1, ci1 = _write_identity_pair(
            plan, tmp_path, base_port=port, cand_port=port, name_prefix="pair1-"
        )
        bi2, ci2 = _write_identity_pair(
            plan, tmp_path, base_port=port, cand_port=port, name_prefix="pair2-"
        )
        for path, nonce, ident in (
            (b1, "b1", bi1),
            (b2, "b2", bi2),
            (c1, "c1", ci1),
            (c2, "c2", ci2),
        ):
            _collect_live(
                plan,
                path,
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=ident,
                trial_nonce=nonce,
            )
    for path in (b1, b2):
        _set_trial_timings(path, ttft_ms=20.0, tpot_ms=2.0)
    for path in (c1, c2):
        _set_trial_timings(path, ttft_ms=10.0, tpot_ms=2.0)
    report = qwen4.assess(
        plan,
        [b1, b2],
        [c1, c2],
        baseline_identity=[bi1, bi2],
        candidate_identity=[ci1, ci2],
    )
    assert report["verdict"] == "PASS"
    assert report["cases"][0]["baseline"]["trial_count"] == 2
    assert report["cases"][0]["candidate"]["request_count"] == 12


def test_assess_rejects_mixed_launch_identity_across_abba_trials(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    b1, b2, c1, c2 = (tmp_path / n for n in ("b1", "b2", "c1", "c2"))
    with sse_service() as (url, _):
        port = _url_port(url)
        bi1, ci1 = _write_identity_pair(
            plan, tmp_path, base_port=port, cand_port=port, name_prefix="p1-"
        )
        bi2, ci2 = _write_identity_pair(
            plan, tmp_path, base_port=port, cand_port=port, name_prefix="p2-"
        )
        rogue_cand = _write_identity(
            plan,
            tmp_path,
            "rogue-cand-ident.json",
            port=port,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "p2-vllm-cand", "# optimized\n"),
            extra_serve_args=["--disable-log-requests"],
            git_dirty=True,
        )
        for path, ident, nonce in (
            (b1, bi1, "b1"),
            (b2, bi2, "b2"),
            (c1, ci1, "c1"),
            (c2, rogue_cand, "c2"),
        ):
            _collect_live(
                plan,
                path,
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=ident,
                trial_nonce=nonce,
            )
    for path in (b1, b2):
        _set_trial_timings(path, ttft_ms=20.0, tpot_ms=2.0)
    for path in (c1, c2):
        _set_trial_timings(path, ttft_ms=10.0, tpot_ms=2.0)
    report = qwen4.assess(
        plan,
        [b1, b2],
        [c1, c2],
        baseline_identity=[bi1, bi2],
        candidate_identity=[ci1, ci2],
    )
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("does not match its launch identity" in r for r in report["reasons"])


@pytest.mark.parametrize(
    ("template", "hit"),
    [
        ("{}", True),
        ("X{}", False), ("{}X", False),
        ("_{}", False), ("{}_", False),
        ("-{}", False), ("{}-", False),
        ("2{}", False), ("{}2", False),
        ("确认码为{}。", True),
        ("The confirmation code is {}.", True),
        ("{},", True), ("{}:", True), ('"{}"', True),
        ("{}中", True), ("{}２", True),
        ("{0}X，正确的是{0}。", True),
    ],
)
def test_needle_boundaries(tmp_path, template, hit):
    plan = _prepare_synthetic(tmp_path)
    with sse_service(format_needle=template.format, ttft_delay_s=0, itl_delay_s=0) as (url, _):
        port = _url_port(url)
        bi, ci = _write_identity_pair(plan, tmp_path, base_port=port, cand_port=port)
        base, cand = tmp_path / "base", tmp_path / "cand"
        for folder, ident in ((base, bi), (cand, ci)):
            doc = _collect_live(
                plan, folder, endpoint=url, model="qwen4-35B", timeout=5, service_identity=ident
            )
            cohort, = doc["cohorts"]
            assert all(r["needle_matched"] is hit for r in cohort["warmups"] + cohort["requests"])
    _set_trial_timings(base, ttft_ms=20, tpot_ms=2)
    _set_trial_timings(cand, ttft_ms=8, tpot_ms=2)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == ("PASS" if hit else "INCONCLUSIVE")
    if not hit:
        assert "Baseline failed Needle recall" in report["reasons"][0]


@pytest.mark.parametrize("phase", ["warmups", "requests"])
def test_needle_replay_detects_stale_substring_hit(comparison, phase):
    plan, base, cand, bi, ci = comparison
    doc = qwen4.read(cand / "result.json")
    row = doc["cohorts"][0][phase][0]
    row["output_text"] = row["needle_value"] + "X"
    row["output_sha256"] = qwen4.sha(row["output_text"].encode())
    assert row["needle_matched"] is True
    qwen4.write(cand / (row["id"] + ".json"), row)
    qwen4.write(cand / "result.json", doc)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert (report["verdict"], report["speedup"]) == ("INCONCLUSIVE", None)
    assert "Inconsistent needle_matched flag" in report["reasons"][0]


@pytest.mark.parametrize(
    ("change", "recall"),
    [("extend", 5 / 6), ("lowercase", 5 / 6), ("replace", 5 / 6), ("all_wrong", 0)],
)
def test_faster_candidate_with_needle_loss_fails(tmp_path, change, recall):
    plan = _prepare_synthetic(tmp_path)
    policy, workload, _ = qwen4.load_prepared(plan)
    first = workload[0]["needle_value"]

    def change_one(code):
        if code != first:
            return code
        if change == "extend":
            return code + "X"
        if change == "lowercase":
            return code.lower()
        return code[:-1] + "X"

    base, cand = tmp_path / "base", tmp_path / "cand"
    candidate = {"corrupt_needle": True} if change == "all_wrong" else {"format_needle": change_one}
    with sse_service() as (base_url, _), sse_service(**candidate) as (cand_url, _):
        bi, ci = _write_identity_pair(
            plan, tmp_path, base_port=_url_port(base_url), cand_port=_url_port(cand_url)
        )
        for folder, url, ident in ((base, base_url, bi), (cand, cand_url, ci)):
            doc = _collect_live(
                plan, folder, endpoint=url, model="qwen4-35B", timeout=5, service_identity=ident
            )
            assert doc["status"] == "collected"
    _set_trial_timings(base, ttft_ms=20.0, tpot_ms=2.0)
    _set_trial_timings(cand, ttft_ms=8.0, tpot_ms=2.0)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL"
    assert report["speedup"] is None
    assert any("Needle recall" in r for r in report["reasons"])
    assert report["cases"][0]["candidate"]["needle_recall"] == recall
    opt = load_task_module("qwen4-35b-ttft-npu", "optimization")
    assert not qwen4._iterative_quality_passed(report, policy)
    assert not opt._quality_passed(report, policy)


def test_faster_candidate_with_decode_tpot_regression_fails(comparison):
    plan, base, cand, bi, ci = comparison
    _scale_trial_timings(cand, ttft_scale=1.0, tpot_scale=2.0)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL"
    assert report["speedup"] is None
    assert any("Decode TPOT" in r for r in report["reasons"])


@pytest.mark.parametrize("arm", ["baseline", "candidate"])
@pytest.mark.parametrize("phase", ["warmups", "requests"])
def test_completion_cap_on_replay(comparison, capsys, arm, phase):
    plan, base, cand, bi, ci = comparison
    folder = base if arm == "baseline" else cand
    doc = qwen4.read(folder / "result.json")
    cohort, = doc["cohorts"]
    row = cohort[phase][0]
    usage = row["usage"]
    usage.update(completion_tokens=129, total_tokens=usage["prompt_tokens"] + 129)
    row["tpot_ms"] = (row["last_token_ns"] - row["first_token_ns"]) / 1e6 / 128
    qwen4.write(folder / (row["id"] + ".json"), row)
    cohort["metrics"] = qwen4.summarize(cohort["requests"], cohort["wall_seconds"])
    qwen4.write(folder / "result.json", doc)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert (report["verdict"], report["speedup"]) == ("INCONCLUSIVE", None)
    assert report["cases"] == []
    assert "completion_tokens=129 exceeds max_tokens=128" in report["reasons"][0]
    assert not qwen4._iterative_quality_passed(report, qwen4.load_prepared(plan)[0])
    if arm == "baseline":
        assert main([
            "verify-baseline", "--prepared", str(plan), "--trial", str(base), "--identity", str(bi)
        ]) == 2
        assert json.loads(capsys.readouterr().out)["status"] == "invalid"


@pytest.mark.parametrize(("span_ms", "verdict"), [(279, "PASS"), (280, "FAIL")])
def test_completion_cap_keeps_tpot_gate(tmp_path, span_ms, verdict):
    plan = _prepare_synthetic(tmp_path)
    base, cand = tmp_path / "base", tmp_path / "cand"
    with sse_service(completion_tokens_override=128) as (url, _):
        port = _url_port(url)
        bi, ci = _write_identity_pair(plan, tmp_path, base_port=port, cand_port=port)
        for folder, identity in ((base, bi), (cand, ci)):
            doc = _collect_live(
                plan, folder, endpoint=url, model="qwen4-35B", timeout=5, service_identity=identity
            )
            assert doc["status"] == "collected"
    # 128 tokens give 127 intervals. The TPOT limit is 2.2 ms/token.
    _set_trial_timings(base, ttft_ms=20, tpot_ms=2)
    _set_trial_timings(cand, ttft_ms=8, tpot_ms=span_ms / 127)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == verdict
    assert report["speedup"] == (2.5 if verdict == "PASS" else None)


def test_zero_baseline_tpot_fails_closed_as_inconclusive(comparison):
    plan, base, cand, bi, ci = comparison
    doc = qwen4.read(base / "result.json")
    for cohort in doc["cohorts"]:
        for phase in ("warmups", "requests"):
            for row in cohort[phase]:
                row["usage"]["completion_tokens"] = 1
                row["usage"]["total_tokens"] = row["usage"]["prompt_tokens"] + 1
                row["last_token_ns"] = row["first_token_ns"]
                row["tpot_ms"] = 0.0
                qwen4.write(base / (row["id"] + ".json"), row)
        cohort["metrics"] = qwen4.summarize(cohort["requests"], cohort["wall_seconds"])
    qwen4.write(base / "result.json", doc)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("Baseline decode TPOT must be positive" in r for r in report["reasons"])


def test_unhealthy_baseline_needle_recall_is_inconclusive(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    base, cand = tmp_path / "base", tmp_path / "cand"
    with sse_service(corrupt_needle=True) as (url, _):
        bi = _write_identity(
            plan,
            tmp_path,
            "base-ident.json",
            port=_url_port(url),
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-base", "# base\n"),
            git_head=_TEST_BASE_COMMIT,
            git_dirty=False,
        )
        _collect_live(
            plan,
            base,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=bi,
            trial_nonce="b",
        )
    with sse_service(corrupt_needle=False) as (url, _):
        ci = _write_identity(
            plan,
            tmp_path,
            "cand-ident.json",
            port=_url_port(url),
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-cand", "# optimized\n"),
            git_head=_TEST_BASE_COMMIT,
            git_dirty=True,
        )
        _collect_live(
            plan,
            cand,
            endpoint=url,
            model="qwen4-35B",
            timeout=5,
            service_identity=ci,
            trial_nonce="c",
        )
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None


@pytest.mark.parametrize(
    "tamper",
    [
        "needle_lie",
        "ttft_edit",
        "tpot_edit",
        "cached_tokens_high",
        "cached_tokens_missing",
        "duplicate_prefix",
        "duplicate_trial_nonce",
        "prepared_launcher_drift",
        "wrong_prompt_tokens",
    ],
)
def test_tampered_evidence_is_inconclusive(comparison, tamper):
    plan, base, cand, bi, ci = comparison
    if tamper == "prepared_launcher_drift":
        (plan / "baseline.py").write_text("tampered\n", encoding="utf-8")
    else:
        doc = qwen4.read(cand / "result.json")
        row = doc["cohorts"][0]["requests"][0]
        if tamper == "needle_lie":
            row["output_text"] = "No code here."
            row["output_sha256"] = qwen4.sha(row["output_text"].encode("utf-8"))
        elif tamper == "ttft_edit":
            row["ttft_ms"] = 0.001
        elif tamper == "tpot_edit":
            row["tpot_ms"] = 0.001
        elif tamper == "cached_tokens_high":
            row["cached_tokens"] = 1
        elif tamper == "cached_tokens_missing":
            row["cached_tokens"] = None
        elif tamper == "duplicate_prefix":
            row["prompt_head_sha256"] = doc["cohorts"][0]["warmups"][0]["prompt_head_sha256"]
        elif tamper == "duplicate_trial_nonce":
            doc["trial_nonce"] = qwen4.read(base / "result.json")["trial_nonce"]
        elif tamper == "wrong_prompt_tokens":
            row["usage"]["prompt_tokens"] = 10
        qwen4.write(cand / (row["id"] + ".json"), row)
        if tamper != "cached_tokens_missing":
            doc["cohorts"][0]["metrics"] = qwen4.summarize(
                doc["cohorts"][0]["requests"], doc["cohorts"][0]["wall_seconds"]
            )
        qwen4.write(cand / "result.json", doc)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None


def test_launcher_device_resolution_and_source_tree_hash(tmp_path):
    assert launcher.resolve_visible_devices(2, {"ASCEND_VISIBLE_DEVICES": "6,7"}) == {
        "source": "ASCEND_VISIBLE_DEVICES",
        "count": 2,
        "rt_visible_devices": "0,1",
    }
    assert launcher.resolve_visible_devices(2, {"ASCEND_RT_VISIBLE_DEVICES": "2,3"}) == {
        "source": "ASCEND_RT_VISIBLE_DEVICES",
        "count": 2,
        "rt_visible_devices": "2,3",
    }
    with pytest.raises(ValueError, match="requires 2"):
        launcher.resolve_visible_devices(2, {"ASCEND_VISIBLE_DEVICES": "7"})
    with pytest.raises(ValueError, match="Duplicate"):
        launcher.resolve_visible_devices(2, {"ASCEND_RT_VISIBLE_DEVICES": "1,1"})

    repo = tmp_path / "vllm-ascend"
    pkg = repo / "vllm_ascend"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("# v1\n", encoding="utf-8")
    (pkg / "__pycache__").mkdir()
    (pkg / "__pycache__" / "ignored.pyc").write_bytes(b"pyc")
    h1 = launcher.hash_source_tree(repo)
    (pkg / "__init__.py").write_text("# v2\n", encoding="utf-8")
    h2 = launcher.hash_source_tree(repo)
    assert h1["source_tree_sha256"] != h2["source_tree_sha256"]
    assert h1["file_count"] == 1


def test_launcher_asset_verification_and_dry_run_profiles(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(b'{"ok":true}')
    (model / "weights.safetensors").write_bytes(b"12345678")
    manifest = {
        "model": "synthetic/qwen4",
        "revision": "rev1",
        "files": [
            {
                "path": "config.json",
                "bytes": 11,
                "sha256": hashlib.sha256(b'{"ok":true}').hexdigest(),
            },
            {
                "path": "weights.safetensors",
                "bytes": 8,
                "sha256": hashlib.sha256(b"12345678").hexdigest(),
            },
        ],
    }
    meta_ok = launcher.verify_assets(model, manifest, mode="metadata")
    assert meta_ok["verified_files"] == 2 and meta_ok["hashed_files"] == 1
    full_ok = launcher.verify_assets(model, manifest, mode="full")
    assert full_ok["hashed_files"] == 2
    (model / "weights.safetensors").write_bytes(b"87654321")
    with pytest.raises(ValueError, match="hash mismatch"):
        launcher.verify_assets(model, manifest, mode="full")

    candidate_dir = tmp_path / "vllm-ascend"
    (candidate_dir / "vllm_ascend").mkdir(parents=True)
    (candidate_dir / "vllm_ascend" / "__init__.py").write_text("", encoding="utf-8")

    for profile, vis in (("a2", "6,7"), ("a2-box", "6,7"), ("a3", "0,1"), ("a5", "2")):
        opt_in = profile not in ("a2", "a2-box")
        plan = _prepare_synthetic(
            tmp_path,
            name=f"prepared-{profile}",
            profile=profile,
            allow_unverified_profile=opt_in,
        )
        ident_path = tmp_path / f"identity-{profile}.json"
        cmd, env_ov, ident = launcher.build_launch_spec(
            task_root=plan,
            model_path=str(model),
            port=18000,
            host="127.0.0.1",
            profile_name=profile,
            vllm_ascend_dir=candidate_dir,
            verify_mode="none",
            allow_remote_model=False,
            extra_serve_args=[],
            base_env={"ASCEND_VISIBLE_DEVICES": vis},
            image_digest=_TEST_IMAGE_DIGEST,
            allow_unverified_profile=opt_in,
        )
        assert cmd[1] == "serve"
        assert "--host" in cmd and "127.0.0.1" in cmd
        assert "--enable-prompt-tokens-details" in cmd
        for args in (cmd, ident["serve_args"]):
            assert "--no-enable-prefix-caching" in args
            assert "--enable-prefix-caching" not in args
            assert args.count("--profiler-config") == int(profile == "a2-box")
        if profile == "a2-box":
            flag = cmd.index("--profiler-config") + 1
            launcher._bind_profiler_directory(cmd, ident_path)
            config = json.loads(cmd[flag])
            assert config["profiler"] == "torch" and config["ignore_frontend"] is True
            assert config["torch_profiler_with_stack"] is False
            assert config["torch_profiler_with_memory"] is False
            directory = tmp_path / (ident_path.name + ".traces")
            assert config["torch_profiler_dir"] == str(directory.resolve())
            assert directory.is_dir() and "{trace_dir}" in ident["serve_args"][flag - 7]
            with pytest.raises(FileExistsError):
                launcher._bind_profiler_directory(
                    cmd[:7] + ident["serve_args"], ident_path,
                )
        assert env_ov["PYTHONPATH"].startswith(str(candidate_dir.resolve()))
        assert ident["profile"] == profile
        assert ident["image_digest"] == _TEST_IMAGE_DIGEST
        assert ident["allow_unverified_profile"] is opt_in
        assert ident["vllm_ascend_source"]["file_count"] == 1
        assert not ident_path.exists()


@pytest.mark.parametrize(
    "flag", ["--enable-prefix-caching", "--enable_prefix_caching", "--enable-pref"]
)
def test_launcher_rejects_prefix_caching_override(tmp_path, flag):
    plan = _prepare_synthetic(tmp_path)
    with pytest.raises(ValueError, match="prefix caching"):
        _write_identity(plan, tmp_path, "identity.json", extra_serve_args=[flag])


@pytest.mark.parametrize("flag", [
    "--profiler-config", "--profiler_config={}", "--profiler-config.torch_profiler_dir=other",
])
def test_box_profile_is_frozen(tmp_path, flag):
    plan = _prepare_synthetic(tmp_path, profile="a2-box")
    with pytest.raises(ValueError, match="profiler-config"):
        _write_identity(plan, tmp_path, "id.json", profile="a2-box", extra_serve_args=[flag])


@pytest.mark.parametrize(
    "override", [None, "--enable-prefix-caching", "--enable_prefix_caching", "--enable-pref"]
)
def test_identity_requires_explicitly_disabled_prefix_caching(tmp_path, override):
    plan = _prepare_synthetic(tmp_path)
    path = _write_identity(plan, tmp_path, "identity.json")
    ident = qwen4.read(path)
    if override is None:
        ident["serve_args"].remove("--no-enable-prefix-caching")
    else:
        ident["serve_args"].append(override)
    qwen4.write(path, ident)
    profile = qwen4.read(plan / "task.json")["hardware_profiles"]["a2"]
    with pytest.raises(ValueError, match="prefix caching"):
        qwen4._verify_identity(path, qwen4.read(plan / "policy.json"), profile, "qwen4-35B")


@pytest.mark.parametrize("profile", ["a2", "a3", "a5"])
def test_managed_baseline_rejects_experimental_opt_in_before_launch(tmp_path, monkeypatch, profile):
    plan = _prepare_synthetic(tmp_path, profile=profile, allow_unverified_profile=True)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("An unverified baseline must never start a trial")

    monkeypatch.setattr(qwen4, "_measure_trial", unexpected_launch)
    with pytest.raises(ValueError, match="Unverified hardware profile"):
        qwen4.measure_baseline(plan, tmp_path / "repo", tmp_path / "model", tmp_path)


@pytest.mark.parametrize(("profile", "vis"), [("a3", "0,1"), ("a5", "2")])
def test_reserved_unverified_profiles_fail_closed_without_opt_in(tmp_path, profile, vis):
    with pytest.raises(ValueError, match="reserved_unverified"):
        _prepare_synthetic(tmp_path, name=f"blocked-{profile}", profile=profile)
    plan = _prepare_synthetic(
        tmp_path,
        name=f"optin-{profile}",
        profile=profile,
        allow_unverified_profile=True,
    )
    model = tmp_path / f"model-{profile}"
    model.mkdir()
    with pytest.raises(ValueError, match="reserved_unverified"):
        launcher.build_launch_spec(
            task_root=plan,
            model_path=str(model),
            port=18093,
            host="127.0.0.1",
            profile_name=profile,
            vllm_ascend_dir=None,
            verify_mode="none",
            allow_remote_model=False,
            extra_serve_args=[],
            base_env={"ASCEND_VISIBLE_DEVICES": vis},
            image_digest=_TEST_IMAGE_DIGEST,
        )


@pytest.mark.parametrize(
    ("max_model_len", "extra_args"),
    [
        (1048576, []),
        (None, ["--max-model-len", "1048576"]),
        (None, ["--max-model-len=1048576"]),
        (None, ["--max_model_len=1048576"]),
    ],
)
def test_a2_resolved_max_model_len_exceeding_524288_fails_closed(
    tmp_path, max_model_len, extra_args
):
    model = tmp_path / "model"
    model.mkdir()
    plan = _prepare_synthetic(tmp_path)
    with pytest.raises(ValueError, match="exceeds verified limit 524288"):
        launcher.build_launch_spec(
            task_root=plan,
            model_path=str(model),
            port=18094,
            host="127.0.0.1",
            profile_name="a2",
            vllm_ascend_dir=None,
            verify_mode="none",
            allow_remote_model=False,
            extra_serve_args=extra_args,
            base_env={"ASCEND_VISIBLE_DEVICES": "6,7"},
            image_digest=_TEST_IMAGE_DIGEST,
            max_model_len=max_model_len,
        )


def test_unverified_profile_opt_in_returns_inconclusive_in_assess(tmp_path):
    plan = _prepare_synthetic(
        tmp_path,
        name="prepared-a2-1m",
        profile="a2",
        allow_unverified_profile=True,
    )
    base, cand = tmp_path / "base", tmp_path / "cand"
    with sse_service(reported_max_model_len=1048576) as (url, _):
        port = _url_port(url)
        bi = _write_identity(
            plan,
            tmp_path,
            "base-1m.json",
            port=port,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-base", "# base\n"),
            max_model_len=1048576,
            allow_unverified_profile=True,
        )
        ci = _write_identity(
            plan,
            tmp_path,
            "cand-1m.json",
            port=port,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-cand", "# opt\n"),
            git_dirty=True,
            max_model_len=1048576,
            allow_unverified_profile=True,
        )
        for path, ident, nonce in ((base, bi, "b1"), (cand, ci, "c1")):
            _collect_live(
                plan,
                path,
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=ident,
                trial_nonce=nonce,
            )
    _scale_trial_timings(cand, ttft_scale=0.5, tpot_scale=1.0)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("Unverified hardware profile" in r for r in report["reasons"])


def test_prepare_rejects_mutable_image_tag_and_assess_checks_baseline_commit(tmp_path):
    with pytest.raises(ValueError, match="immutable sha256"):
        _prepare_synthetic(
            tmp_path,
            name="bad-tag",
            image_digest="quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0",
        )
    with pytest.raises(ValueError, match="40-hex"):
        _prepare_synthetic(tmp_path, name="bad-sha", baseline_vllm_ascend_commit="e1ee54b")

    plan = _prepare_synthetic(tmp_path, name="good-pins")
    base, cand = tmp_path / "base", tmp_path / "cand"
    with sse_service() as (url, _):
        port = _url_port(url)
        dirty_base = _write_identity(
            plan,
            tmp_path,
            "dirty-base.json",
            port=port,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-base", "# base\n"),
            git_dirty=True,
        )
        cand_id = _write_identity(
            plan,
            tmp_path,
            "cand.json",
            port=port,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-cand", "# opt\n"),
            git_dirty=True,
        )
        for path, ident, nonce in ((base, dirty_base, "b"), (cand, cand_id, "c")):
            _collect_live(
                plan,
                path,
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=ident,
                trial_nonce=nonce,
            )
    _scale_trial_timings(cand, ttft_scale=0.5, tpot_scale=1.0)
    report = qwen4.assess(
        plan, base, cand, baseline_identity=dirty_base, candidate_identity=cand_id
    )
    assert report["verdict"] == "INCONCLUSIVE"
    assert any("baseline_vllm_ascend_commit" in r for r in report["reasons"])


def test_serve_cli_execs_verified_bundle(tmp_path, monkeypatch):
    plan = _prepare_synthetic(tmp_path)
    src_dir = _make_vllm_ascend_dir(tmp_path)

    def fake_execv(python, command):
        assert python == sys.executable
        assert command[:2] == [python, str((plan / "baseline.py").resolve())]
        assert "--profile" in command and "a2" in command
        assert "--image-digest" in command and _TEST_IMAGE_DIGEST in command
        assert "--vllm-ascend-dir" in command
        assert "--verify-assets" in command
        assert command[command.index("--verify-assets") + 1] == "full"
        assert "--max-model-len" in command and "262144" in command
        assert "--extra-serve-arg=--language-model-only" in command
        raise SystemExit(0)

    help_result = subprocess.run(
        [sys.executable, "-I", str(plan / "benchmark.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert all(w in help_result.stdout for w in ("prepare", "serve", "collect", "assess"))

    monkeypatch.setattr("os.execv", fake_execv)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "serve",
                "--prepared",
                str(plan),
                "--model-path",
                str(tmp_path / "model"),
                "--vllm-ascend-dir",
                str(src_dir),
                "--port",
                "18091",
                "--identity-output",
                str(tmp_path / "identity.json"),
                "--max-model-len",
                "262144",
                "--extra-serve-arg=--language-model-only",
            ]
        )
    assert exc.value.code == 0


def test_launcher_max_model_len_override_replaces_profile_value(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    plan = _prepare_synthetic(tmp_path, name="prepared-max-len")
    cmd, _, ident = launcher.build_launch_spec(
        task_root=plan,
        model_path=str(model),
        port=18095,
        host="127.0.0.1",
        profile_name="a2",
        vllm_ascend_dir=None,
        verify_mode="none",
        allow_remote_model=False,
        extra_serve_args=["--language-model-only"],
        base_env={"ASCEND_VISIBLE_DEVICES": "6,7"},
        image_digest=_TEST_IMAGE_DIGEST,
        max_model_len=262144,
    )
    assert cmd.count("--max-model-len") == 1
    idx = cmd.index("--max-model-len")
    assert cmd[idx + 1] == "262144"
    assert ident["resolved_max_model_len"] == 262144
    assert "--language-model-only" in ident["serve_args"]


def test_a5_profile_rejects_mismatched_pinned_manifest_unless_none(tmp_path):
    model = tmp_path / "mxfp-model"
    model.mkdir()
    plan = _prepare_synthetic(
        tmp_path,
        name="prepared-a5-manifest",
        profile="a5",
        allow_unverified_profile=True,
    )
    with pytest.raises(ValueError, match="Pinned model-assets.json covers"):
        launcher.build_launch_spec(
            task_root=plan,
            model_path=str(model),
            port=18092,
            host="127.0.0.1",
            profile_name="a5",
            vllm_ascend_dir=None,
            verify_mode="metadata",
            allow_remote_model=False,
            extra_serve_args=[],
            base_env={"ASCEND_VISIBLE_DEVICES": "2"},
            image_digest=_TEST_IMAGE_DIGEST,
            allow_unverified_profile=True,
        )


def test_assess_requires_both_service_identities_for_pass(comparison):
    plan, base, cand, bi, ci = comparison
    missing_both = qwen4.assess(plan, base, cand)
    assert missing_both["verdict"] == "INCONCLUSIVE"
    assert missing_both["speedup"] is None
    assert any("One service identity file" in r for r in missing_both["reasons"])

    missing_cand = qwen4.assess(plan, base, cand, baseline_identity=bi)
    assert missing_cand["verdict"] == "INCONCLUSIVE"
    missing_base = qwen4.assess(plan, base, cand, candidate_identity=ci)
    assert missing_base["verdict"] == "INCONCLUSIVE"


def test_assess_checks_identity_serve_args_and_env_parity(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    base, cand = tmp_path / "base", tmp_path / "cand"
    with sse_service() as (url, _):
        port = _url_port(url)
        bi, ci = _write_identity_pair(
            plan,
            tmp_path,
            base_port=port,
            cand_port=port,
            base_env={"ASCEND_VISIBLE_DEVICES": "6,7"},
            cand_env={"ASCEND_RT_VISIBLE_DEVICES": "6,7"},
            name_prefix="parity-",
        )
        for path, ident, nonce in ((base, bi, "b"), (cand, ci, "c")):
            _collect_live(
                plan,
                path,
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=ident,
                trial_nonce=nonce,
            )
    _set_trial_timings(base, ttft_ms=20.0, tpot_ms=2.0)
    _set_trial_timings(cand, ttft_ms=10.0, tpot_ms=2.0)
    ok = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert ok["verdict"] == "PASS"

    cand_ident = qwen4.read(ci)
    cand_ident["env_overrides"]["HCCL_BUFFSIZE"] = "2048"
    qwen4.write(ci, cand_ident)
    cand_doc = qwen4.read(cand / "result.json")
    cand_doc["service_identity_sha256"] = qwen4.sha(ci.read_bytes())
    qwen4.write(cand / "result.json", cand_doc)
    bad_env = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert bad_env["verdict"] == "INCONCLUSIVE"
    assert any("env_overrides differ" in r for r in bad_env["reasons"])

    cand_ident["env_overrides"]["HCCL_BUFFSIZE"] = "1024"
    cand_ident["serve_args"].append("--disable-log-requests")
    qwen4.write(ci, cand_ident)
    cand_doc["service_identity_sha256"] = qwen4.sha(ci.read_bytes())
    qwen4.write(cand / "result.json", cand_doc)
    bad_args = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert bad_args["verdict"] == "INCONCLUSIVE"
    assert any("serve_args differ" in r for r in bad_args["reasons"])


@pytest.mark.parametrize(
    "defect",
    [
        "metadata_mode",
        "none_mode",
        "missing_assets",
        "partial_hash_count",
        "remote_source",
        "revision_mismatch",
    ],
)
def test_assess_requires_full_model_assets_and_cross_arm_parity(comparison, defect):
    plan, base, cand, bi, ci = comparison
    cand_ident = qwen4.read(ci)
    if defect == "metadata_mode":
        cand_ident["model_assets"]["mode"] = "metadata"
        cand_ident["model_assets"]["hashed_files"] = 23
    elif defect == "none_mode":
        cand_ident["model_assets"]["mode"] = "none"
        cand_ident["model_assets"]["verified_files"] = 0
        cand_ident["model_assets"]["hashed_files"] = 0
    elif defect == "missing_assets":
        cand_ident.pop("model_assets", None)
    elif defect == "partial_hash_count":
        cand_ident["model_assets"]["hashed_files"] = 10
    elif defect == "remote_source":
        cand_ident["model_source"] = "remote_id"
    elif defect == "revision_mismatch":
        cand_ident["model_assets"]["revision"] = "0" * 40
    qwen4.write(ci, cand_ident)
    cand_doc = qwen4.read(cand / "result.json")
    cand_doc["service_identity_sha256"] = qwen4.sha(ci.read_bytes())
    qwen4.write(cand / "result.json", cand_doc)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any(
        "model_assets" in r or "model_source" in r for r in report["reasons"]
    )


def test_resolve_final_max_model_len_matches_between_benchmark_and_baseline():
    samples = [
        ["--max-model-len", "524288"],
        ["--max-model-len", "524288", "--max-model-len=262144"],
        ["--max-model-len", "524288", "--max_model_len", "1048576"],
        ["--max-model-len", "524288", "--max_model_len=131072"],
        ["--trust-remote-code"],
    ]
    for sample in samples:
        assert qwen4._resolve_final_max_model_len(sample) == (
            launcher.resolve_final_max_model_len(sample)
        )


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _install_mock_vllm(tmp_path, script_body: str):
    bin_dir = tmp_path / "mock-bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    py_script = bin_dir / "mock_vllm.py"
    py_script.write_text(script_body, encoding="utf-8")
    if os.name == "nt":
        cmd = bin_dir / "vllm.cmd"
        cmd.write_text(f'@echo off\r\n"{sys.executable}" "{py_script}" %*\r\n', encoding="utf-8")
    else:
        exe = bin_dir / "vllm"
        exe.write_text(f"#!{sys.executable}\n{script_body}", encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_dir


def test_dry_run_identity_is_rejected_by_collect_and_assess_as_inconclusive(
    comparison, tmp_path, monkeypatch
):
    plan, base, cand, bi, ci = comparison
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    src_dir = _make_vllm_ascend_dir(tmp_path, "dry-run-cand", "# dry run\n")
    dry_ident = tmp_path / "dry-run-ident.json"

    with sse_service() as (url, _):
        port = _url_port(url)
        monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "6,7")
        rc = subprocess.run(
            [
                sys.executable,
                str(plan / "baseline.py"),
                "--model-path",
                str(model),
                "--port",
                str(port),
                "--vllm-ascend-dir",
                str(src_dir),
                "--image-digest",
                _TEST_IMAGE_DIGEST,
                "--verify-assets",
                "none",
                "--identity-output",
                str(dry_ident),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert rc.returncode == 0, rc.stderr
        raw_dry = qwen4.read(dry_ident)
        assert raw_dry["launch_mode"] == "dry_run"
        assert raw_dry["launch_session_id"] is None
        assert raw_dry["session_attestation_url"] is None
        assert raw_dry["launch_pid"] is None
        assert raw_dry["readiness"] is None

        manifest = qwen4.read(plan / "model-assets.json")
        raw_dry["vllm_ascend_source"]["git_head"] = _TEST_BASE_COMMIT
        raw_dry["vllm_ascend_source"]["git_dirty"] = True
        raw_dry["model_source"] = "local_directory"
        raw_dry["model_assets"] = {
            "mode": "full",
            "model": manifest["model"],
            "revision": manifest["revision"],
            "verified_files": len(manifest["files"]),
            "hashed_files": len(manifest["files"]),
        }
        qwen4.write(dry_ident, raw_dry)

        with pytest.raises(ValueError, match="launch_mode must be 'live'"):
            qwen4.collect(
                plan,
                tmp_path / "dry-collect",
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=dry_ident,
                trial_nonce="dry-1",
            )

    cand_doc = qwen4.read(cand / "result.json")
    cand_doc["service_identity_sha256"] = qwen4.sha(dry_ident.read_bytes())
    qwen4.write(cand / "result.json", cand_doc)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=dry_ident)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("launch_mode must be 'live'" in r for r in report["reasons"])


def test_collect_and_assess_reject_endpoint_port_mismatch_with_identity(comparison, tmp_path):
    plan, base, cand, bi, ci = comparison
    with sse_service() as (url, _):
        wrong_port_ident = _write_identity(
            plan,
            tmp_path,
            "wrong-port.json",
            port=_url_port(url) + 1,
            vllm_ascend_dir=_make_vllm_ascend_dir(tmp_path, "vllm-wrong-port", "# opt\n"),
            git_dirty=True,
        )
        with pytest.raises(ValueError, match="host/port does not match live service identity"):
            qwen4.collect(
                plan,
                tmp_path / "wrong-port-collect",
                endpoint=url,
                model="qwen4-35B",
                timeout=5,
                service_identity=wrong_port_ident,
                trial_nonce="wrong-port",
            )

    cand_doc = qwen4.read(cand / "result.json")
    bad_port = qwen4.read(ci)["bind_port"] + 1
    cand_doc["endpoint_readiness"]["models_url"] = f"http://127.0.0.1:{bad_port}/v1/models"
    qwen4.write(cand / "result.json", cand_doc)
    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("does not match service identity bind_port" in r for r in report["reasons"])


_MOCK_VLLM_SCRIPT = """
import json, os, re, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])
startup_delay = float(os.environ.get("MOCK_VLLM_STARTUP_DELAY", "0"))
if startup_delay > 0:
    time.sleep(startup_delay)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({
                "object": "list",
                "data": [{"id": model_name, "object": "model", "max_model_len": max_len}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        content = req["messages"][0]["content"]
        match = re.search(r"(?:confirmation code |确认码为 )([A-Z]+-\\d+-[A-Z]+)", content)
        needle = match.group(1) if match else "UNKNOWN-0000-NONE"
        prompt_tokens = len(content.split()) + 16
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("The confirmation code is ", needle, "."):
            line = (
                b"data: "
                + json.dumps({"choices": [{"index": 0, "delta": {"content": piece}}]}).encode()
                + b"\\n\\n"
            )
            self.wfile.write(line)
            self.wfile.flush()
            time.sleep(0.005)
        done_choice = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        self.wfile.write(b"data: " + json.dumps(done_choice).encode() + b"\\n\\n")
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": 9,
            "total_tokens": prompt_tokens + 9,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        usage_line = (
            b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\\n\\n"
        )
        self.wfile.write(usage_line)
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, fmt, *a):
        return

class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

server = ReusableHTTPServer((host, port), Handler)

def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(20.0, server.shutdown)
timer.start()
try:
    server.serve_forever(poll_interval=0.02)
finally:
    timer.cancel()
    timer.join()
    server.server_close()
"""


def _spawn_launcher(plan, model, src_dir, port, ident_path, bin_dir, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "6,7"
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen(
        [
            sys.executable,
            str(plan / "baseline.py"),
            "--model-path",
            str(model),
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--vllm-ascend-dir",
            str(src_dir),
            "--image-digest",
            _TEST_IMAGE_DIGEST,
            "--verify-assets",
            "none",
            "--ready-timeout-seconds",
            "10",
            "--identity-output",
            str(ident_path),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_identity(proc, ident_path, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not ident_path.exists():
        assert proc.poll() is None, proc.stderr.read() if proc.stderr else "launcher exited"
        time.sleep(0.05)
    assert ident_path.exists(), "Live launcher did not write readiness receipt after /v1/models"
    return qwen4.read(ident_path)


def _stop_launcher_proc(proc, ident_path=None):
    if ident_path is not None and ident_path.exists():
        try:
            child_pid = qwen4.read(ident_path).get("launch_pid")
            if isinstance(child_pid, int) and child_pid > 0:
                os.kill(child_pid, signal.SIGTERM)
        except OSError:
            pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_live_launch_writes_readiness_receipt_only_after_models_ready(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="live-launch-plan")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "live-vllm-ascend", "# live\n")
    port = _free_loopback_port()
    ident_path = tmp_path / "live-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_SCRIPT)
    proc = _spawn_launcher(
        plan,
        model,
        src_dir,
        port,
        ident_path,
        bin_dir,
        extra_env={"MOCK_VLLM_STARTUP_DELAY": "0.35"},
    )
    try:
        time.sleep(0.1)
        assert not ident_path.exists()
        ident = _wait_for_identity(proc, ident_path)
        assert ident["launch_mode"] == "live"
        assert len(ident["launch_session_id"]) == 32
        assert ident["session_attestation_url"].endswith("/session")
        assert isinstance(ident["launch_pid"], int) and ident["launch_pid"] > 0
        assert ident["launch_started_utc"] <= ident["ready_at_utc"]
        assert ident["readiness"]["served_model_id"] == "qwen4-35B"
        assert ident["readiness"]["reported_max_model_len"] == 524288
        assert ident["bind_port"] == port

        collected = qwen4.collect(
            plan,
            tmp_path / "live-collect",
            endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="qwen4-35B",
            timeout=5,
            service_identity=ident_path,
            trial_nonce="live-1",
            max_requests=1,
        )
        assert collected["status"] == "collected"
        assert collected["endpoint_readiness"]["reported_max_model_len"] == 524288
        assert (
            collected["session_continuity"]["before"]["launch_session_id"]
            == ident["launch_session_id"]
        )
        assert (
            collected["session_continuity"]["after"]["launch_session_id"]
            == ident["launch_session_id"]
        )
    finally:
        _stop_launcher_proc(proc, ident_path)


def test_collect_rejects_old_receipt_after_service_restart_on_same_port(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="restart-plan")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "restart-vllm-ascend", "# restart\n")
    port = _free_loopback_port()
    ident1_path = tmp_path / "launch-1-ident.json"
    ident2_path = tmp_path / "launch-2-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_SCRIPT)

    proc1 = _spawn_launcher(plan, model, src_dir, port, ident1_path, bin_dir)
    try:
        ident1 = _wait_for_identity(proc1, ident1_path)
    finally:
        _stop_launcher_proc(proc1, ident1_path)

    proc2 = _spawn_launcher(plan, model, src_dir, port, ident2_path, bin_dir)
    try:
        ident2 = _wait_for_identity(proc2, ident2_path)
        assert ident2["launch_session_id"] != ident1["launch_session_id"]
        with pytest.raises(ValueError, match="session attestation unreachable"):
            qwen4.collect(
                plan,
                tmp_path / "stale-receipt-collect",
                endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                model="qwen4-35B",
                timeout=5,
                service_identity=ident1_path,
                trial_nonce="stale-1",
                max_requests=1,
            )
        fresh = qwen4.collect(
            plan,
            tmp_path / "fresh-receipt-collect",
            endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
            model="qwen4-35B",
            timeout=5,
            service_identity=ident2_path,
            trial_nonce="fresh-2",
            max_requests=1,
        )
        assert fresh["status"] == "collected"
        assert (
            fresh["session_continuity"]["before"]["launch_session_id"]
            == ident2["launch_session_id"]
        )
    finally:
        _stop_launcher_proc(proc2, ident2_path)

    bare_proc = subprocess.Popen(
        [
            sys.executable,
            str(bin_dir / "mock_vllm.py"),
            "serve",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "qwen4-35B",
            "--max-model-len",
            "524288",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if launcher.probe_models_endpoint(
                f"http://127.0.0.1:{port}/v1/models", "qwen4-35B", timeout=1.0
            ):
                break
            time.sleep(0.05)
        with pytest.raises(ValueError, match="session attestation unreachable"):
            qwen4.collect(
                plan,
                tmp_path / "bare-restart-collect",
                endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                model="qwen4-35B",
                timeout=5,
                service_identity=ident2_path,
                trial_nonce="stale-bare",
                max_requests=1,
            )
    finally:
        bare_proc.terminate()
        try:
            bare_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            bare_proc.kill()
            bare_proc.wait()
    if os.name == "posix":
        assert bare_proc.returncode == 0


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal and process-group semantics")
def test_terminate_and_reap_kills_child_ignoring_sigterm():
    import select

    child = """
import signal
import time

signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ready", flush=True)
time.sleep(30)
"""
    with subprocess.Popen(
        [sys.executable, "-c", child], stdout=subprocess.PIPE, start_new_session=True
    ) as proc:
        try:
            assert select.select([proc.stdout], [], [], 5)[0], "child did not signal readiness"
            assert proc.stdout.readline() == b"ready\n"
            launcher._terminate_and_reap(proc, timeout=0.25, kill_timeout=2.0)
            assert proc.returncode == -signal.SIGKILL
            assert not launcher._pgroup_exists(proc.pid)
        finally:
            if proc.poll() is None:
                proc.kill()


def test_collect_fails_closed_if_service_exits_mid_collection(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="mid-exit-plan")
    out_dir = tmp_path / "mid-exit-collect"

    with sse_service() as (url, _):
        port = _url_port(url)
        ident_path = _write_identity(plan, tmp_path, "mid-exit-ident.json", port=port)
        ident = qwen4.read(ident_path)
        sid = ident["launch_session_id"]
        pid = ident["launch_pid"]
        probes = [0]

        class DyingSessionHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                challenge = urllib.parse.parse_qs(parsed.query).get("challenge", [""])[0]
                probes[0] += 1
                if probes[0] > 1:
                    body = json.dumps({"child_alive": False}).encode("utf-8")
                    self.send_response(410)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(
                    {
                        "launch_session_id": sid,
                        "launch_pid": pid,
                        "bind_host": "127.0.0.1",
                        "bind_port": port,
                        "child_alive": True,
                        "challenge": challenge,
                        "observed_utc": "2026-12-15T16:05:00Z",
                        "attestation_sha256": qwen4._session_attestation_digest(
                            sid, pid, port, challenge
                        ),
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *a):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), DyingSessionHandler)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        ident["session_attestation_url"] = f"http://127.0.0.1:{server.server_address[1]}/session"
        qwen4.write(ident_path, ident)
        try:
            with pytest.raises(ValueError, match="session attestation unreachable"):
                qwen4.collect(
                    plan,
                    out_dir,
                    endpoint=url,
                    model="qwen4-35B",
                    timeout=5,
                    service_identity=ident_path,
                    trial_nonce="mid-exit",
                    max_requests=1,
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    assert probes[0] == 2
    doc = qwen4.read(out_dir / "result.json")
    assert doc["status"] == "session_continuity_failure"


@pytest.mark.parametrize(
    "defect",
    [
        "reused_session_id",
        "bad_digest",
        "child_not_alive",
        "duplicate_challenge",
        "predates_ready",
    ],
)
def test_assess_rejects_reused_launch_session_and_tampered_session_continuity(comparison, defect):
    plan, base, cand, bi, ci = comparison
    cand_doc = qwen4.read(cand / "result.json")
    cand_ident = qwen4.read(ci)
    if defect == "reused_session_id":
        base_sid = qwen4.read(bi)["launch_session_id"]
        cand_ident["launch_session_id"] = base_sid
        qwen4.write(ci, cand_ident)
        cand_doc["service_identity_sha256"] = qwen4.sha(ci.read_bytes())
        for phase in ("before", "after"):
            att = cand_doc["session_continuity"][phase]
            att["launch_session_id"] = base_sid
            att["attestation_sha256"] = qwen4._session_attestation_digest(
                base_sid, att["launch_pid"], att["bind_port"], att["challenge"]
            )
    elif defect == "bad_digest":
        cand_doc["session_continuity"]["after"]["attestation_sha256"] = "0" * 64
    elif defect == "child_not_alive":
        cand_doc["session_continuity"]["after"]["child_alive"] = False
    elif defect == "duplicate_challenge":
        cand_doc["session_continuity"]["after"] = dict(cand_doc["session_continuity"]["before"])
    elif defect == "predates_ready":
        cand_doc["session_continuity"]["before"]["observed_utc"] = "2026-12-15T15:59:00Z"
    qwen4.write(cand / "result.json", cand_doc)

    report = qwen4.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any(
        "session" in r.lower() or "attestation" in r.lower() or "child" in r.lower()
        for r in report["reasons"]
    )


def test_failed_live_launch_writes_no_identity_receipt(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="failed-launch-plan")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "fail-vllm-ascend", "# fail\n")
    port = _free_loopback_port()
    ident_path = tmp_path / "never-written.json"
    bin_dir = _install_mock_vllm(tmp_path, "import sys\nsys.exit(2)\n")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "6,7"

    rc = subprocess.run(
        [
            sys.executable,
            str(plan / "baseline.py"),
            "--model-path",
            str(model),
            "--port",
            str(port),
            "--vllm-ascend-dir",
            str(src_dir),
            "--image-digest",
            _TEST_IMAGE_DIGEST,
            "--verify-assets",
            "none",
            "--ready-timeout-seconds",
            "5",
            "--identity-output",
            str(ident_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert rc.returncode == 2
    assert not ident_path.exists()


def test_live_launch_refuses_preexisting_listener_on_target_port(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="occupied-port-plan")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "occupied-vllm-ascend", "# occupied\n")
    ident_path = tmp_path / "occupied-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, "import time\ntime.sleep(5)\n")
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "6,7"

    with sse_service() as (url, _):
        port = _url_port(url)
        rc = subprocess.run(
            [
                sys.executable,
                str(plan / "baseline.py"),
                "--model-path",
                str(model),
                "--port",
                str(port),
                "--vllm-ascend-dir",
                str(src_dir),
                "--image-digest",
                _TEST_IMAGE_DIGEST,
                "--verify-assets",
                "none",
                "--ready-timeout-seconds",
                "5",
                "--identity-output",
                str(ident_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    assert rc.returncode != 0
    assert "already accepting connections before launch" in rc.stderr
    assert not ident_path.exists()


@pytest.mark.parametrize("failure_point", ["session_listener", "identity_write"])
def test_live_launch_terminates_child_on_post_ready_exception(
    tmp_path, monkeypatch, failure_point
):
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, f"cleanup-src-{failure_point}", "# cleanup\n")
    port = _free_loopback_port()
    ident_path = tmp_path / f"cleanup-{failure_point}-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_SCRIPT)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "6,7")

    spawned = []
    real_popen = launcher.subprocess.Popen

    def tracking_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(launcher.subprocess, "Popen", tracking_popen)

    session_urls = []
    if failure_point == "session_listener":
        def fail_listener(**_kwargs):
            raise OSError("simulated session socket failure")

        monkeypatch.setattr(launcher, "_start_session_attestation_server", fail_listener)
        expected_msg = "simulated session socket failure"
    else:
        real_start = launcher._start_session_attestation_server

        def tracking_start(**kwargs):
            server, thread, url = real_start(**kwargs)
            session_urls.append(url)
            return server, thread, url

        def fail_write(_path, _payload):
            raise OSError("simulated identity write failure")

        monkeypatch.setattr(launcher, "_start_session_attestation_server", tracking_start)
        monkeypatch.setattr(launcher, "_write_json_atomic_new", fail_write)
        expected_msg = "simulated identity write failure"

    with pytest.raises(OSError, match=expected_msg):
        launcher.main(
            [
                "--model-path",
                str(model),
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
                "--vllm-ascend-dir",
                str(src_dir),
                "--image-digest",
                _TEST_IMAGE_DIGEST,
                "--verify-assets",
                "none",
                "--ready-timeout-seconds",
                "10",
                "--identity-output",
                str(ident_path),
            ]
        )

    assert not ident_path.exists()
    assert len(spawned) == 1
    assert spawned[0].poll() is not None
    if os.name != "nt":
        assert not launcher._port_is_listening("127.0.0.1", port)
    if session_urls:
        session_port = _url_port(session_urls[0])
        assert not launcher._port_is_listening("127.0.0.1", session_port)
