"""Offline CPU tests for qwen4-35b-pd-decode-npu CLI, 1P1D launcher, collector, and assessor.

Synthetic loopback HTTP SSE and Prometheus fixtures here verify task mechanics only;
they do not qualify real Ascend NPU execution or Qwen4 model accuracy.
"""

import base64
import contextlib
import hashlib
import json
import math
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
from pathlib import Path

import pytest

from tests.benchmark.engineering_task_support import load_task_module

qwen4_pd = load_task_module("qwen4-35b-pd-decode-npu", "benchmark")
launcher = load_task_module("qwen4-35b-pd-decode-npu", "baseline")
main = qwen4_pd.main

_TEST_IMAGE_DIGEST = "sha256:" + "a" * 64
_TEST_BASE_COMMIT = "b" * 40
_PROXY_RELPATH = "examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"


def _prepare_synthetic(tmp_path, name="prepared", **overrides):
    root = tmp_path / name
    params = dict(
        concurrencies=[2],
        requests_per_concurrency=2,
        warmup_requests=1,
        warmup_output_tokens=16,
        profile="a2",
        image_digest=_TEST_IMAGE_DIGEST,
        baseline_vllm_ascend_commit=_TEST_BASE_COMMIT,
        target_prompt_tokens=256,
        prompt_token_tolerance=32,
        target_output_tokens=32,
        output_token_tolerance=4,
        max_cached_prefix_tokens=32,
        min_external_kv_hit_ratio=0.9,
        tokenizer_mode="whitespace",
        gates={
            "min_improvement_pct": 10.0,
            "max_tpot_regression_pct": 10.0,
            "max_tpot_p95_ms": None,
            "max_ttft_regression_pct": 15.0,
            "min_needle_recall": 1.0,
            "max_repetition_ratio": 0.35,
        },
    )
    params.update(overrides)
    qwen4_pd.prepare(root, **params)
    return root


def _make_vllm_ascend_dir(tmp_path, name="vllm-ascend", content="x = 1\n", proxy_body=None):
    repo = tmp_path / name
    pkg = repo / "vllm_ascend"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(content, encoding="utf-8")
    proxy = repo / _PROXY_RELPATH
    proxy.parent.mkdir(parents=True, exist_ok=True)
    proxy.write_text(proxy_body or _MOCK_PROXY_SCRIPT, encoding="utf-8")
    return repo


def _url_port(url: str) -> int:
    port = urllib.parse.urlsplit(url).port
    assert port is not None
    return port


class _TestHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64


def _free_loopback_ports(count: int) -> list[int]:
    sockets = []
    ports = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
            ports.append(int(sock.getsockname()[1]))
    finally:
        for sock in sockets:
            sock.close()
    return ports


def _diverse_text(index: int, token_count: int) -> str:
    vocab = [
        "scheduler", "pipeline", "attention", "dispatch", "expert", "routing",
        "tensor", "parallel", "memory", "bandwidth", "kernel", "graph",
        "capture", "token", "window", "shard", "checkpoint", "metric",
        "latency", "throughput", "buffer", "fabric", "channel", "queue",
        "batch", "verify", "draft", "sparse", "index", "linear",
        "recurrent", "state", "matrix", "stream", "worker", "engine",
    ]
    words = []
    for pos in range(token_count):
        w1 = vocab[(pos * 7 + index * 3) % len(vocab)]
        w2 = vocab[(pos * 13 + index * 5 + 1) % len(vocab)]
        words.append(f"{w1}{pos}{w2}")
    return " ".join(words)


def _write_identity(
    plan,
    tmp_path,
    filename,
    *,
    profile="a2",
    proxy_port=18510,
    prefill_port=18511,
    decode_port=18513,
    prefill_kv_port=19610,
    decode_kv_port=19630,
    base_env=None,
    vllm_ascend_dir=None,
    git_head=_TEST_BASE_COMMIT,
    git_dirty=False,
    max_model_len=None,
    prefill_extra_serve_args=None,
    decode_extra_serve_args=None,
    allow_unverified_profile=False,
    dry_run=False,
):
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    src_dir = vllm_ascend_dir or _make_vllm_ascend_dir(tmp_path)
    default_env = {"ASCEND_VISIBLE_DEVICES": "2,3" if profile == "a5" else "4,5,6,7"}
    _, _, ident = launcher.build_launch_spec(
        task_root=plan,
        model_path=str(model),
        host="127.0.0.1",
        proxy_port=proxy_port,
        prefill_port=prefill_port,
        decode_port=decode_port,
        prefill_kv_port=prefill_kv_port,
        decode_kv_port=decode_kv_port,
        profile_name=profile,
        vllm_ascend_dir=src_dir,
        verify_mode="none",
        allow_remote_model=False,
        prefill_extra_serve_args=prefill_extra_serve_args or [],
        decode_extra_serve_args=decode_extra_serve_args or [],
        base_env=base_env or default_env,
        image_digest=_TEST_IMAGE_DIGEST,
        max_model_len=max_model_len,
        allow_unverified_profile=allow_unverified_profile,
        dry_run=dry_run,
    )
    ident["vllm_ascend_source"]["git_head"] = git_head
    ident["vllm_ascend_source"]["git_dirty"] = git_dirty
    manifest = qwen4_pd.read(plan / "model-assets.json")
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
        sid = secrets.token_hex(16)
        p_len = ident["resolved_max_model_len"]["prefill"]
        d_len = ident["resolved_max_model_len"]["decode"]
        ident["launch_mode"] = "live"
        ident["launch_session_id"] = sid
        ident["session_attestation_url"] = f"http://127.0.0.1:{proxy_port}/session"
        ident["launch_pids"] = {"prefill": 41001, "decode": 41002, "proxy": 41003}
        ident["launch_started_utc"] = "2026-12-16T08:00:00Z"
        ident["ready_at_utc"] = "2026-12-16T08:01:00Z"
        ident["readiness"] = {
            "prefill": {
                "models_url": f"http://127.0.0.1:{prefill_port}/v1/models",
                "http_status": 200,
                "served_model_id": ident["served_model_name"],
                "reported_max_model_len": p_len,
                "models_response_sha256": qwen4_pd.sha(f"p:{prefill_port}:{p_len}".encode()),
            },
            "decode": {
                "models_url": f"http://127.0.0.1:{decode_port}/v1/models",
                "http_status": 200,
                "served_model_id": ident["served_model_name"],
                "reported_max_model_len": d_len,
                "models_response_sha256": qwen4_pd.sha(f"d:{decode_port}:{d_len}".encode()),
            },
            "proxy": {
                "models_url": f"http://127.0.0.1:{proxy_port}/v1/models",
                "http_status": 200,
                "served_model_id": ident["served_model_name"],
                "reported_max_model_len": d_len,
                "models_response_sha256": qwen4_pd.sha(f"x:{proxy_port}:{d_len}".encode()),
                "healthcheck": {
                    "healthcheck_url": f"http://127.0.0.1:{proxy_port}/healthcheck",
                    "http_status": 200,
                    "status": "ok",
                    "prefill_instances": 1,
                    "decode_instances": 1,
                    "healthcheck_response_sha256": qwen4_pd.sha(
                        f"hc:{proxy_port}".encode()
                    ),
                },
            },
        }
    out = tmp_path / filename
    qwen4_pd.write(out, ident)
    return out


@contextlib.contextmanager
def _live_session_for(ident_path):
    ident = qwen4_pd.read(ident_path)
    sid = ident["launch_session_id"]
    pids = ident["launch_pids"]
    proxy_port = ident["proxy_port"]
    prefill_port = ident["prefill_port"]
    decode_port = ident["decode_port"]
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
                    "launch_pids": pids,
                    "bind_host": bind_host,
                    "proxy_port": proxy_port,
                    "prefill_port": prefill_port,
                    "decode_port": decode_port,
                    "all_alive": True,
                    "challenge": challenge,
                    "observed_utc": "2026-12-16T08:05:00Z",
                    "attestation_sha256": qwen4_pd._session_attestation_digest(
                        sid,
                        pids["prefill"],
                        pids["decode"],
                        pids["proxy"],
                        proxy_port,
                        prefill_port,
                        decode_port,
                        challenge,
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

    server = _TestHTTPServer(("127.0.0.1", 0), SessionHandler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    ident["session_attestation_url"] = f"http://127.0.0.1:{server.server_address[1]}/session"
    qwen4_pd.write(ident_path, ident)
    try:
        yield ident_path
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@contextlib.contextmanager
def pd_stack_service(
    *,
    served_model_id="Qwen4-35B-A3B",
    reported_max_model_len=524288,
    cached_tokens=0,
    corrupt_needle=False,
    needle_response=None,
    repetitive_output=False,
    bypass_prefill=False,
    bypass_kv_transfer=False,
    prefill_runs_decode=False,
    ttft_delay_s=0.008,
    itl_delay_s=0.003,
    omit_done=False,
    omit_usage=False,
    omit_decode_ext_hit_metric=False,
    decode_mtp_samples=None,
    decode_optional_samples=None,
    fixed_length_text=None,
    throughput_finish_reason="length",
    quality_finish_reason="stop",
    quality_reasoning_only=False,
    finish_sequence=None,
    finish_peers=(),
    completion_override=None,
):
    """Three loopback HTTP servers simulating Prefill, Decode, and Proxy with /metrics."""
    lock = threading.Lock()
    req_counter = [0]
    p_stats = {"prompt": 0.0, "gen": 0.0, "ext_q": 0.0, "ext_h": 0.0, "drafts": 0.0, "acc": 0.0}
    d_stats = {"prompt": 0.0, "gen": 0.0, "ext_q": 0.0, "ext_h": 0.0, "drafts": 0.0, "acc": 0.0}
    # One (drafts, accepted) pair per Decode scrape. None omits that series.
    mtp_samples = iter(decode_mtp_samples) if decode_mtp_samples is not None else None
    optional_iters = (
        {key: iter(values) for key, values in decode_optional_samples.items()}
        if decode_optional_samples is not None
        else {}
    )

    def _metrics_body(stats: dict, *, omit_ext_hit: bool = False) -> bytes:
        lbl = f'engine="0",model_name="{served_model_id}"'
        drafts, accepted = stats["drafts"], stats["acc"]
        ext_q = stats["ext_q"]
        preempt = 0.0
        if stats is d_stats and mtp_samples is not None:
            drafts, accepted = next(mtp_samples)
        if stats is d_stats and optional_iters:
            if "external_prefix_cache_queries_total" in optional_iters:
                ext_q = next(optional_iters["external_prefix_cache_queries_total"])
            if "num_preemptions_total" in optional_iters:
                preempt = next(optional_iters["num_preemptions_total"])
        lines = [
            f'vllm:prompt_tokens_total{{{lbl}}} {stats["prompt"]}',
            f'vllm:generation_tokens_total{{{lbl}}} {stats["gen"]}',
        ]
        if ext_q is not None:
            lines.append(f'vllm:external_prefix_cache_queries_total{{{lbl}}} {ext_q}')
        if not omit_ext_hit:
            lines.append(f'vllm:external_prefix_cache_hits_total{{{lbl}}} {stats["ext_h"]}')
        if drafts is not None:
            lines.append(f'vllm:spec_decode_num_drafts_total{{{lbl}}} {drafts}')
        if accepted is not None:
            lines.append(f'vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {accepted}')
        if preempt is not None:
            lines.append(f'vllm:num_preemptions_total{{{lbl}}} {preempt}')
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _models_body() -> bytes:
        return json.dumps(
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

    def _make_role_handler(stats_dict, *, omit_ext_hit: bool = False):
        class RoleHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = _models_body()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/metrics":
                    with lock:
                        body = _metrics_body(stats_dict, omit_ext_hit=omit_ext_hit)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, fmt, *a):
                return

        return RoleHandler

    class ProxyHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/v1/models":
                body = _models_body()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/healthcheck":
                body = json.dumps(
                    {"status": "ok", "prefill_instances": 1, "decode_instances": 1}
                ).encode()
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

            with lock:
                req_counter[0] += 1
                idx = req_counter[0]
            user_content = body["messages"][0]["content"]
            prompt_tokens = len(user_content.split()) + 16
            ignore_eos = bool(body.get("ignore_eos", False))
            max_tokens = int(body.get("max_tokens", 32))
            match = re.search(r"(?:confirmation code |确认码为 )([A-Z]+-\d+-[A-Z]+)", user_content)

            if ignore_eos:
                comp_tokens = completion_override if completion_override is not None else max_tokens
                finish = throughput_finish_reason
                if fixed_length_text is not None:
                    text = fixed_length_text
                elif repetitive_output:
                    text = "repeat phrase loop forever " * 40
                else:
                    text = _diverse_text(idx, comp_tokens)
                third = len(text) // 3
                pieces = [text[:third], text[third : 2 * third], text[2 * third :]]
            else:
                needle = match.group(1) if match else "UNKNOWN-0000-NONE"
                if corrupt_needle:
                    needle = "WRONG-0000-CODE"
                if repetitive_output:
                    pieces = [f"Code {needle}. ", "stuck loop phrase " * 30]
                elif needle_response is not None:
                    answer = needle_response(needle)
                    pieces = [answer[:3], answer[3:8], answer[8:]]
                else:
                    pieces = ["The confirmation code is ", needle, "."]
                comp_tokens = 12
                finish = quality_finish_reason

            with lock:
                if not bypass_prefill:
                    p_stats["prompt"] += max(1, prompt_tokens - 1)
                    p_stats["gen"] += comp_tokens if prefill_runs_decode else 1
                    p_stats["ext_q"] += max(1, prompt_tokens - 1)
                d_stats["prompt"] += prompt_tokens
                d_stats["gen"] += 0 if prefill_runs_decode else comp_tokens
                d_stats["ext_q"] += prompt_tokens
                if not bypass_kv_transfer:
                    d_stats["ext_h"] += max(1, prompt_tokens - 1)
                d_stats["drafts"] += max(1, comp_tokens // 2)
                d_stats["acc"] += max(1, comp_tokens // 2)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            time.sleep(ttft_delay_s)
            for p_idx, piece in enumerate(pieces):
                if p_idx > 0 and itl_delay_s > 0:
                    time.sleep(itl_delay_s)
                delta = (
                    {"reasoning_content": piece}
                    if (not ignore_eos and quality_reasoning_only)
                    else {"content": piece}
                )
                line = (
                    b"data: "
                    + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode()
                    + b"\n\n"
                )
                self.wfile.write(line)
                self.wfile.flush()
            phase = "quality"
            if ignore_eos:
                phase = "warmup" if user_content.startswith("PREFIX_NONCE::w") else "throughput"
            reasons = (finish_sequence or {}).get(phase, (finish,))
            for reason in reasons:
                choice = {"index": 0, "delta": {}, "finish_reason": reason}
                finish_chunk = json.dumps({"choices": [choice, *finish_peers]}).encode()
                self.wfile.write(b"data: " + finish_chunk + b"\n\n")
            if not omit_usage:
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                }
                if cached_tokens is not None:
                    usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
                self.wfile.write(
                    b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n"
                )
            if not omit_done:
                self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, fmt, *a):
            return

    p_srv = _TestHTTPServer(("127.0.0.1", 0), _make_role_handler(p_stats))
    d_srv = _TestHTTPServer(
        ("127.0.0.1", 0),
        _make_role_handler(d_stats, omit_ext_hit=omit_decode_ext_hit_metric),
    )
    x_srv = _TestHTTPServer(("127.0.0.1", 0), ProxyHandler)
    threads = [
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        for srv in (p_srv, d_srv, x_srv)
    ]
    for t in threads:
        t.start()
    try:
        yield {
            "proxy_url": f"http://127.0.0.1:{x_srv.server_port}/v1/chat/completions",
            "proxy_port": x_srv.server_port,
            "prefill_port": p_srv.server_port,
            "decode_port": d_srv.server_port,
        }
    finally:
        for srv in (x_srv, d_srv, p_srv):
            srv.shutdown()
            srv.server_close()
        for t in threads:
            t.join(timeout=2)


def _collect_live(plan, output, *, service_identity, **kwargs):
    with _live_session_for(service_identity):
        return qwen4_pd.collect(plan, output, service_identity=service_identity, **kwargs)


def _set_trial_timings(
    trial_dir, *, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=1.0, wall_s=1.2
):
    doc = qwen4_pd.read(trial_dir / "result.json")
    decode_devices = int(doc["decode_devices"])
    base_ns = 10_000_000_000

    for row in doc["warmups"] + doc["quality_probe"]["requests"]:
        ct = int(row["usage"]["completion_tokens"])
        dispatch_ns = base_ns
        first_ns = dispatch_ns + int(round(ttft_ms * 1e6))
        last_ns = first_ns + int(round(tpot_ms * max(0, ct - 1) * 1e6))
        row["dispatch_ns"] = dispatch_ns
        row["first_token_ns"] = first_ns
        row["last_token_ns"] = last_ns
        row["ttft_ms"] = (first_ns - dispatch_ns) / 1e6
        row["tpot_ms"] = ((last_ns - first_ns) / 1e6) / (ct - 1) if ct > 1 else 0.0
        row["e2e_ms"] = max(row["ttft_ms"] + (last_ns - first_ns) / 1e6 + 1.0, row["ttft_ms"])
        qwen4_pd.write(trial_dir / (row["id"] + ".json"), row)

    for cohort in doc["cohorts"]:
        rows = cohort["requests"]
        span_ns = int(round(decode_span_s * 1e9))
        for idx, row in enumerate(rows):
            ct = int(row["usage"]["completion_tokens"])
            decode_dur_ns = int(round(tpot_ms * max(0, ct - 1) * 1e6))
            stagger = 0 if len(rows) == 1 else int(
                round((span_ns - decode_dur_ns) * (idx / (len(rows) - 1)))
            )
            first_ns = base_ns + int(round(ttft_ms * 1e6)) + max(0, stagger)
            dispatch_ns = first_ns - int(round(ttft_ms * 1e6))
            last_ns = first_ns + decode_dur_ns
            if idx == len(rows) - 1:
                last_ns = base_ns + int(round(ttft_ms * 1e6)) + span_ns
                first_ns = last_ns - decode_dur_ns
                dispatch_ns = first_ns - int(round(ttft_ms * 1e6))
            row["dispatch_ns"] = dispatch_ns
            row["first_token_ns"] = first_ns
            row["last_token_ns"] = last_ns
            row["ttft_ms"] = (first_ns - dispatch_ns) / 1e6
            row["tpot_ms"] = ((last_ns - first_ns) / 1e6) / (ct - 1) if ct > 1 else 0.0
            row["e2e_ms"] = (last_ns - dispatch_ns) / 1e6 + 1.0
            qwen4_pd.write(trial_dir / (row["id"] + ".json"), row)
        cohort["wall_seconds"] = max(wall_s, decode_span_s + 0.05)
        cohort["metrics"] = qwen4_pd.summarize_throughput_cohort(
            rows, cohort["wall_seconds"], decode_devices, total_devices=decode_devices * 2
        )
    qwen4_pd.write(trial_dir / "result.json", doc)


def _rewrite_copied_trial(trial_dir, new_nonce: str, ident_path):
    doc = qwen4_pd.read(trial_dir / "result.json")
    old_nonce = doc["trial_nonce"]
    ident = qwen4_pd.read(ident_path)
    doc["trial_nonce"] = new_nonce
    doc["service_identity_sha256"] = qwen4_pd.sha(ident_path.read_bytes())
    for phase in ("before", "after"):
        att = doc["session_continuity"][phase]
        att["launch_session_id"] = ident["launch_session_id"]
        att["launch_pids"] = dict(ident["launch_pids"])
        att["proxy_port"] = ident["proxy_port"]
        att["prefill_port"] = ident["prefill_port"]
        att["decode_port"] = ident["decode_port"]
        att["challenge"] = secrets.token_hex(12)
        att["attestation_sha256"] = qwen4_pd._session_attestation_digest(
            att["launch_session_id"],
            att["launch_pids"]["prefill"],
            att["launch_pids"]["decode"],
            att["launch_pids"]["proxy"],
            att["proxy_port"],
            att["prefill_port"],
            att["decode_port"],
            att["challenge"],
        )

    def _update_row(row):
        row["prefix_nonce"] = row["prefix_nonce"].replace(f":{old_nonce}", f":{new_nonce}")
        row["prompt_head_preview"] = row["prompt_head_preview"].replace(
            f":{old_nonce}", f":{new_nonce}"
        )
        row["prompt_head_sha256"] = qwen4_pd.sha((row["prefix_nonce"] + ":head").encode("utf-8"))
        qwen4_pd.write(trial_dir / (row["id"] + ".json"), row)

    for row in doc["warmups"]:
        _update_row(row)
    for row in doc["quality_probe"]["requests"]:
        _update_row(row)
    for cohort in doc["cohorts"]:
        for row in cohort["requests"]:
            _update_row(row)
    qwen4_pd.write(trial_dir / "result.json", doc)


@pytest.fixture
def comparison(tmp_path):
    return _comparison(tmp_path)


def _comparison(
    tmp_path, *, decode_mtp_samples=None, decode_optional_samples=None, **overrides
):
    plan = _prepare_synthetic(tmp_path, **overrides)
    base, cand = tmp_path / "baseline", tmp_path / "candidate"
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    with pd_stack_service(
        decode_mtp_samples=decode_mtp_samples,
        decode_optional_samples=decode_optional_samples,
    ) as stack:
        bi = _write_identity(
            plan,
            tmp_path,
            "base-ident.json",
            proxy_port=stack["proxy_port"],
            prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
            prefill_kv_port=19610,
            decode_kv_port=19630,
            vllm_ascend_dir=base_src,
            git_head=_TEST_BASE_COMMIT,
            git_dirty=False,
        )
        ci = _write_identity(
            plan,
            tmp_path,
            "cand-ident.json",
            proxy_port=stack["proxy_port"],
            prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
            prefill_kv_port=19620,
            decode_kv_port=19640,
            vllm_ascend_dir=cand_src,
            git_head=_TEST_BASE_COMMIT,
            git_dirty=True,
        )
        _collect_live(
            plan,
            base,
            endpoint=stack["proxy_url"],
            model="Qwen4-35B-A3B",
            timeout=5,
            service_identity=bi,
            trial_nonce="base-1",
        )
    _set_trial_timings(base, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    shutil.copytree(base, cand)
    _rewrite_copied_trial(cand, "cand-1", ci)
    _set_trial_timings(cand, ttft_ms=48.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)
    return plan, base, cand, bi, ci


def test_offline_assessment_passes_and_recomputes_2x_decode_throughput_speedup(comparison, capsys):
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
    assert report["quality"]["baseline"]["needle_recall"] == 1.0
    assert report["quality"]["candidate"]["needle_recall"] == 1.0


def test_paired_abba_multi_trial_assessment_passes(tmp_path):
    plan = _prepare_synthetic(tmp_path, concurrencies=[2, 4], requests_per_concurrency=4)
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    b1, b2, c1, c2 = (tmp_path / n for n in ("b1", "b2", "c1", "c2"))
    with pd_stack_service() as stack:
        bi1 = _write_identity(
            plan, tmp_path, "bi1.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src, git_dirty=False,
        )
        bi2 = _write_identity(
            plan, tmp_path, "bi2.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src, git_dirty=False,
        )
        ci1 = _write_identity(
            plan, tmp_path, "ci1.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src, git_dirty=True,
        )
        ci2 = _write_identity(
            plan, tmp_path, "ci2.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src, git_dirty=True,
        )
        runs = ((b1, bi1, "b1"), (b2, bi2, "b2"), (c1, ci1, "c1"), (c2, ci2, "c2"))
        for path, ident, nonce in runs:
            _collect_live(
                plan, path, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
                timeout=5, service_identity=ident, trial_nonce=nonce,
            )
    for path in (b1, b2):
        _set_trial_timings(path, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    for path in (c1, c2):
        _set_trial_timings(path, ttft_ms=48.0, tpot_ms=9.5, decode_span_s=1.0, wall_s=1.2)
    report = qwen4_pd.assess(
        plan, [b1, b2], [c1, c2], baseline_identity=[bi1, bi2], candidate_identity=[ci1, ci2]
    )
    assert report["verdict"] == "PASS"
    assert report["speedup"] == pytest.approx(2.0, rel=1e-4)
    assert [c["concurrency"] for c in report["cases"]] == [2, 4]
    assert report["cases"][0]["baseline"]["trial_count"] == 2


@pytest.mark.parametrize("arm", ["Baseline", "Candidate"])
def test_assess_checks_the_second_cohort_in_policy_order(tmp_path, arm):
    plan, base, cand, bi, ci = _comparison(tmp_path, concurrencies=[2, 1])
    path = (base if arm == "Baseline" else cand) / "result.json"

    def replay_with_gap(gap):
        doc = qwen4_pd.read(path)
        first, second = (c["pd_metrics"]["prefill"] for c in doc["cohorts"])
        key = "prompt_tokens_total"
        # Move both ends equally so the delta and summary stay valid.
        shift = first["after"]["counters"][key] + gap - second["before"]["counters"][key]
        for snapshot in second.values():
            snapshot["counters"][key] += shift
        qwen4_pd.write(path, doc)
        return qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)

    valid = replay_with_gap(5)
    assert valid["verdict"] == "PASS", valid["reasons"]
    assert valid["speedup"] == pytest.approx(2.0)

    invalid = replay_with_gap(-1)
    assert invalid["verdict"] == "INCONCLUSIVE"
    assert invalid["speedup"] is None
    assert invalid["cases"] == []
    reason = invalid["reasons"][0]
    assert all(k in reason for k in (arm, "C=2 -> C=1", "prefill", "prompt_tokens_total"))


@pytest.mark.parametrize(
    "answer,hits",
    [
        ("{}", 6),
        ("The confirmation code is {}.", 6),
        ("确认码为{}。", 6),
        ("确认码是{}。", 6),
        ("唯一确认码为 {}，请勿混淆。", 6),
        ("{}。", 6),
        ("{}中", 6),
        ("{}２", 6),  # Only ASCII digits extend the identifier.
        ("{}X，正确的是{}。", 6),
        ("{}X", 0),
        ("X{}", 0),
        ("{}2", 0),
        ("_{}", 0),
        ("{}_", 0),
        ("-{}", 0),
        ("{}-", 0),
    ],
)
def test_needle_boundaries(tmp_path, answer, hits):
    def render(code):
        return answer.replace("{}", code)

    _check_needle_recall(tmp_path, render, hits)


def test_needle_is_case_sensitive(tmp_path):
    _check_needle_recall(tmp_path, str.lower, 0)


def test_needle_wrong_final_letter(tmp_path):
    _check_needle_recall(tmp_path, lambda code: code[:-1] + "X", 0)


def test_one_extended_code_fails_perfect_recall(tmp_path):
    def extend_first(code):
        return code + "X" if code.startswith("PDORBIT-") else code

    _check_needle_recall(tmp_path, extend_first, 5)


def _check_needle_recall(tmp_path, render, hits):
    plan = _prepare_synthetic(tmp_path)
    policy, _, _ = qwen4_pd.load_prepared(plan)

    def collect(name, response, span):
        folder = tmp_path / name
        src = _make_vllm_ascend_dir(tmp_path, f"src-{name}", f"arm = '{name}'\n")
        with pd_stack_service(needle_response=response) as stack:
            ident = _write_identity(
                plan, tmp_path, f"{name}.json", proxy_port=stack["proxy_port"],
                prefill_port=stack["prefill_port"], decode_port=stack["decode_port"],
                vllm_ascend_dir=src, git_dirty=(name == "candidate"),
            )
            _collect_live(
                plan, folder, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
                timeout=5, service_identity=ident, trial_nonce=name,
            )
        _set_trial_timings(folder, decode_span_s=span, wall_s=2.2)
        return folder, ident

    base, bi = collect("baseline", None, 2)
    cand, ci = collect("candidate", render, 1)
    probe = qwen4_pd.read(cand / "result.json")["quality_probe"]
    rows = probe["requests"]
    assert len(rows) == 6
    assert all(r["output_text"] == render(r["needle_value"]) for r in rows)
    assert all(isinstance(r["needle_matched"], bool) for r in rows)
    assert sum(r["needle_matched"] for r in rows) == hits
    assert probe["metrics"]["needle_matched_count"] == hits

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["quality"]["candidate"]["needle_recall"] == hits / 6
    ok = hits == 6
    assert report["verdict"] == ("PASS" if ok else "FAIL"), report["reasons"]
    _assert_iterative_quality(report, policy, ok)


@pytest.mark.parametrize("suffix,verdict", [("。", "PASS"), ("X", "INCONCLUSIVE")])
def test_replay_archived_needle_hit(comparison, suffix, verdict):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    probe = doc["quality_probe"]
    row = probe["requests"][0]
    # Recreate the old substring scorer's saved hit, including the per-request copy.
    text = "确认码为" + row["needle_value"] + suffix
    row["output_text"] = text
    row["output_sha256"] = qwen4_pd.sha(text.encode("utf-8"))
    row["repetition_ratio"] = qwen4_pd.compute_repetition_ratio(text)
    row["needle_matched"] = row["needle_value"] in text
    probe["metrics"] = qwen4_pd.summarize_quality(probe["requests"])
    qwen4_pd.write(cand / (row["id"] + ".json"), row)
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == verdict, report["reasons"]
    if verdict == "INCONCLUSIVE":
        assert any("Inconsistent needle_matched flag" in reason for reason in report["reasons"])


def _latency_comparison(tmp_path, **overrides):
    gates = {
        "min_improvement_pct": 10.0,
        "max_tpot_regression_pct": 15.0,
        "max_tpot_p95_ms": None,
        "max_ttft_regression_pct": 15.0,
        "min_needle_recall": 1.0,
        "max_repetition_ratio": 0.35,
    }
    gates.update(overrides)
    plan, base, cand, bi, ci = _comparison(tmp_path, gates=gates)
    _set_trial_timings(base, ttft_ms=100, tpot_ms=12, decode_span_s=0.6)
    return plan, base, cand, bi, ci


def _assert_iterative_quality(report, policy, expected):
    opt = load_task_module("qwen4-35b-pd-decode-npu", "optimization")
    assert qwen4_pd._iterative_quality_passed(report, policy) is expected
    assert opt._quality_passed(report, policy) is expected


@pytest.mark.parametrize(
    ("timing", "metric", "limit_ms", "gate"),
    [
        ("ttft_ms", "ttft_p95_ms", 115.0, "TTFT P95"),
        ("tpot_ms", "tpot_median_ms", 13.8, "Decode TPOT"),
    ],
)
@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_latency_regression_boundary(
    tmp_path, timing, metric, limit_ms, gate, offset_ns
):
    plan, base, cand, bi, ci = _latency_comparison(tmp_path)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    # Keep the Decode span fixed. One ns/token moves the last token by 31 ns
    # relative to the first in each of the two 32-token requests.
    observed_ms = limit_ms + offset_ns / 1e6
    _set_trial_timings(cand, **{timing: observed_ms}, decode_span_s=0.45)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)

    case, = report["cases"]
    assert case["candidate"][metric] == pytest.approx(observed_ms, rel=0, abs=1e-12)
    assert case["observed_speedup"] == pytest.approx(4 / 3)
    _assert_iterative_quality(report, policy, offset_ns <= 0)
    if offset_ns <= 0:
        assert report["verdict"] == "PASS", report["reasons"]
        assert report["speedup"] == pytest.approx(4 / 3)
        assert report["reasons"] == []
    else:
        assert report["verdict"] == "FAIL"
        assert report["speedup"] is None
        reason, = report["reasons"]
        assert reason.startswith(f"{gate} regression gate failed at C=2")
        assert f"observed {observed_ms:.15g} ms" in reason
        assert f"limit {limit_ms:g} ms exceeded by 1e-06 ms" in reason


@pytest.mark.parametrize(("base_s", "target_s"), [(13.2, 12.0), (12.1, 11.0)])
@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_decode_gain_boundary(tmp_path, base_s, target_s, offset_ns):
    plan, base, cand, bi, ci = _latency_comparison(tmp_path)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    # Same output count on both sides. Both exact span ratios are 11/10.
    candidate_s = target_s + offset_ns / 1e9
    _set_trial_timings(base, decode_span_s=base_s, wall_s=base_s + 0.2)
    _set_trial_timings(cand, decode_span_s=candidate_s, wall_s=candidate_s + 0.2)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)

    _assert_iterative_quality(report, policy, True)
    if offset_ns <= 0:
        assert report["verdict"] == "PASS", report["reasons"]
        assert report["speedup"] == pytest.approx(base_s / candidate_s)
    else:
        assert report["verdict"] == "FAIL"
        assert report["speedup"] is None
        reason, = report["reasons"]
        assert "10% required" in reason
        assert "short by" in reason and "percentage points" in reason


@pytest.mark.parametrize(("offset_ns", "expected"), [(-1, "PASS"), (0, "FAIL"), (1, "FAIL")])
def test_decode_gain_zero_minimum(tmp_path, offset_ns, expected):
    plan, base, cand, bi, ci = _latency_comparison(tmp_path, min_improvement_pct=0)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    _set_trial_timings(cand, decode_span_s=0.6 + offset_ns / 1e9)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)

    assert report["verdict"] == expected
    _assert_iterative_quality(report, policy, True)
    if expected == "PASS":
        assert report["speedup"] > 1
    else:
        assert report["speedup"] is None
        reason, = report["reasons"]
        assert "did not improve" in reason and "minimum 0%" in reason


def test_latency_limits_do_not_relax_absolute_tpot_cap(tmp_path):
    # The smallest representable change to the literal SLO still matters.
    cap = math.nextafter(13.8, 0.0)
    plan, base, cand, bi, ci = _latency_comparison(tmp_path, max_tpot_p95_ms=cap)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    _set_trial_timings(cand, ttft_ms=115, tpot_ms=13.8, decode_span_s=0.45)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL"
    reason, = report["reasons"]
    assert reason.startswith("Decode TPOT P95 SLO failed")
    _assert_iterative_quality(report, policy, False)


def test_latency_limits_do_not_change_throughput_target(tmp_path):
    plan, base, cand, bi, ci = _latency_comparison(tmp_path)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    _set_trial_timings(cand, ttft_ms=115, tpot_ms=13.8, decode_span_s=0.59)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL"
    assert report["speedup"] is None
    reason, = report["reasons"]
    assert reason.startswith("Decode throughput gain gate failed")
    _assert_iterative_quality(report, policy, True)


@pytest.mark.parametrize("offset_ns", [-1, 0, 1])
def test_interpolated_ttft_boundary_in_second_cohort(tmp_path, offset_ns):
    plan, base, cand, bi, ci = _comparison(tmp_path, concurrencies=[2, 1])
    policy, _, _ = qwen4_pd.load_prepared(plan)
    _set_trial_timings(base, ttft_ms=100, decode_span_s=0.6)
    _set_trial_timings(cand, ttft_ms=100, decode_span_s=0.45)
    doc = qwen4_pd.read(cand / "result.json")
    cohort = doc["cohorts"][1]
    assert cohort["concurrency"] == 1
    # P95 interpolates to 115 ms even though the slower request takes 116 ms.
    # Shift dispatch only so the Decode span and per-token times cannot move.
    for row, ms in zip(cohort["requests"], (96, 116), strict=True):
        ttft_ns = ms * 1_000_000 + offset_ns
        row["dispatch_ns"] = row["first_token_ns"] - ttft_ns
        row["ttft_ms"] = ttft_ns / 1e6
        row["e2e_ms"] = (row["last_token_ns"] - row["dispatch_ns"]) / 1e6 + 1.0
        qwen4_pd.write(cand / (row["id"] + ".json"), row)
    devices = doc["decode_devices"]
    cohort["metrics"] = qwen4_pd.summarize_throughput_cohort(
        cohort["requests"], cohort["wall_seconds"], devices, total_devices=2 * devices
    )
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    first, second = report["cases"]
    assert first["candidate"]["ttft_p95_ms"] == 100
    assert second["candidate"]["ttft_p95_ms"] == pytest.approx(
        115 + offset_ns / 1e6, rel=0, abs=1e-12
    )
    _assert_iterative_quality(report, policy, offset_ns <= 0)
    if offset_ns > 0:
        assert report["verdict"] == "FAIL"
        reason, = report["reasons"]
        assert reason.startswith("TTFT P95 regression gate failed at C=1")
    else:
        assert report["verdict"] == "PASS", report["reasons"]
        assert report["speedup"] == pytest.approx(4 / 3)


@pytest.mark.parametrize("offset_ns", [0, 1])
def test_long_ttft_retains_nanosecond_resolution(tmp_path, offset_ns):
    # At this scale a relative tolerance of 1e-12 alone would admit a full ns.
    plan, base, cand, bi, ci = _latency_comparison(tmp_path)
    policy, _, _ = qwen4_pd.load_prepared(plan)
    _set_trial_timings(base, ttft_ms=1_000_000, decode_span_s=0.6, wall_s=1200)
    _set_trial_timings(
        cand, ttft_ms=1_150_000 + offset_ns / 1e6, decode_span_s=0.45, wall_s=1200
    )
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == ("FAIL" if offset_ns else "PASS"), report["reasons"]
    _assert_iterative_quality(report, policy, offset_ns == 0)
    if offset_ns:
        reason, = report["reasons"]
        assert "observed 1150000.000001 ms, limit 1150000 ms" in reason


@pytest.mark.parametrize(
    ("metric", "value", "expected"),
    [
        ("tpot_median_ms", 0.0, False),
        ("tpot_median_ms", -1.0, False),
        ("tpot_median_ms", math.nan, False),
        ("tpot_median_ms", math.inf, False),
        ("ttft_p95_ms", math.inf, False),
        ("ttft_p95_ms", math.nan, True),
    ],
)
def test_iterative_latency_guards(metric, value, expected):
    # Exercise only the helpers' existing guards. Non-finite measurements
    # cannot be serialized as task evidence.
    policy = {
        "concurrencies": [2],
        "gates": {
            "max_tpot_regression_pct": 15,
            "max_ttft_regression_pct": 15,
            "min_needle_recall": 1,
            "max_repetition_ratio": 0.35,
        },
    }
    report = {
        "verdict": "PASS",
        "quality": {
            "candidate": {
                "request_count": 6,
                "clean_stop_count": 6,
                "needle_recall": 1,
                "max_repetition_ratio": 0,
            }
        },
        "cases": [
            {
                "baseline": {"tpot_median_ms": 12.0, "ttft_p95_ms": 100.0},
                "candidate": {
                    "max_repetition_ratio": 0,
                    "tpot_median_ms": 12.0,
                    "ttft_p95_ms": 100.0,
                    metric: value,
                },
            }
        ],
    }
    _assert_iterative_quality(report, policy, expected)


def test_repetition_ratio_helper():
    assert qwen4_pd.compute_repetition_ratio("PDORBIT-4821-ALPHA") == 0.0
    assert qwen4_pd.compute_repetition_ratio(_diverse_text(1, 64)) < 0.05
    assert qwen4_pd.compute_repetition_ratio("repeat token loop forever " * 30) > 0.85


@pytest.mark.parametrize("unit", ["repeat", "123", "!!!", "重", "ab", "abcde"])
def test_repetition_loops(unit):
    score = qwen4_pd.compute_repetition_ratio
    assert score((unit * 1024)[:1024]) > 0.99


def test_character_period_boundaries():
    score = qwen4_pd.compute_repetition_ratio
    assert score("!" * 95) == 0.0
    assert score("!" * 96) == pytest.approx(95 / 96)
    assert score("123" * 32) == pytest.approx(93 / 96)
    assert score("abcde" * 20 + "ab") == pytest.approx(97 / 102)
    pair = "a" * 47 + "b"
    assert score(pair * 2) == 0.0
    assert score(pair * 2 + "a") == pytest.approx(49 / 97)
    assert score("a" * 1023 + "b") == 0.0


def test_repetition_preserves_nonperiodic_and_word_scores():
    score = qwen4_pd.compute_repetition_ratio
    digest = hashlib.sha512(b"diverse").hexdigest()
    assert score(digest) == 0.0
    assert score(base64.b64encode(digest.encode()).decode()) == 0.0
    assert score("https://example.org/" + digest) == 0.0
    assert score("PD" + digest + "END") == 0.0
    assert score(_diverse_text(1, 1024)) == 0.0
    assert score(" ".join(str(i) for i in range(1024))) == 0.0
    assert score("确认码为 PDORBIT-4821-ALPHA。请保留 original code for later use.") == 0.0
    assert score("repeat " * 32) == pytest.approx(27 / 28)


@pytest.mark.parametrize("limit,verdict", [(0.99, "INCONCLUSIVE"), (1023 / 1024, "PASS")])
def test_periodic_baseline_respects_frozen_limit(tmp_path, monkeypatch, limit, verdict):
    # The mock reports 1,024 completion tokens. Keep warmup and quality responses intact.
    diverse = _diverse_text

    def render(index, count):
        return "ab" * count if count == 1024 else diverse(index, count)

    monkeypatch.setitem(globals(), "_diverse_text", render)
    gates = {
        "min_improvement_pct": 10.0,
        "max_tpot_regression_pct": 10.0,
        "max_tpot_p95_ms": None,
        "max_ttft_regression_pct": 15.0,
        "min_needle_recall": 1.0,
        "max_repetition_ratio": limit,
    }
    plan, base, cand, bi, ci = _comparison(tmp_path, target_output_tokens=1024, gates=gates)
    _set_trial_timings(base, decode_span_s=16.0, wall_s=16.2)
    _set_trial_timings(cand, decode_span_s=12.0, wall_s=12.2)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == verdict, report["reasons"]
    if verdict == "INCONCLUSIVE":
        assert any("Baseline failed repetition gate" in reason for reason in report["reasons"])


@pytest.mark.parametrize(
    ("failure_case", "expected_reason"),
    [
        ("low_gain", "Decode throughput gain gate failed"),
        ("tpot_reg", "Decode TPOT regression gate failed"),
        ("tpot_p95_slo", "Decode TPOT P95 SLO failed"),
        ("ttft_reg", "TTFT P95 regression gate failed"),
        ("needle_loss", "Candidate quality probe Needle recall gate failed"),
        ("quality_rep", "Candidate quality probe repetition gate failed"),
        ("throughput_rep", "Candidate output repetition gate failed"),
        ("joined_loop", "Candidate output repetition gate failed"),
    ],
)
def test_candidate_gate_failures_return_fail_with_no_speedup(
    tmp_path, failure_case, expected_reason
):
    gates = {
        "min_improvement_pct": 10.0,
        "max_tpot_regression_pct": 10.0,
        "max_tpot_p95_ms": 12.0 if failure_case == "tpot_p95_slo" else None,
        "max_ttft_regression_pct": 15.0,
        "min_needle_recall": 1.0,
        "max_repetition_ratio": 0.35,
    }
    plan = _prepare_synthetic(tmp_path, name=f"plan-{failure_case}", gates=gates)
    base, cand = tmp_path / "base", tmp_path / "cand"
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    with pd_stack_service() as stack:
        bi = _write_identity(
            plan, tmp_path, "bi.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src, git_dirty=False,
        )
        _collect_live(
            plan, base, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=bi, trial_nonce="b",
        )
    with pd_stack_service(
        corrupt_needle=(failure_case == "needle_loss"),
        repetitive_output=(failure_case in {"quality_rep", "throughput_rep"}),
        fixed_length_text="repeat" * 32 if failure_case == "joined_loop" else None,
    ) as stack:
        ci = _write_identity(
            plan, tmp_path, "ci.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src, git_dirty=True,
        )
        _collect_live(
            plan, cand, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ci, trial_nonce="c",
        )
    if failure_case == "throughput_rep":
        cand_doc = qwen4_pd.read(cand / "result.json")
        for row in cand_doc["quality_probe"]["requests"]:
            row["output_text"] = f"The confirmation code is {row['needle_value']}."
            row["output_sha256"] = qwen4_pd.sha(row["output_text"].encode("utf-8"))
            row["repetition_ratio"] = qwen4_pd.compute_repetition_ratio(row["output_text"])
            row["needle_matched"] = True
            qwen4_pd.write(cand / (row["id"] + ".json"), row)
        cand_doc["quality_probe"]["metrics"] = qwen4_pd.summarize_quality(
            cand_doc["quality_probe"]["requests"]
        )
        qwen4_pd.write(cand / "result.json", cand_doc)

    _set_trial_timings(base, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    if failure_case == "low_gain":
        _set_trial_timings(cand, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=1.95, wall_s=2.1)
    elif failure_case == "tpot_reg":
        _set_trial_timings(cand, ttft_ms=50.0, tpot_ms=15.0, decode_span_s=1.0, wall_s=1.2)
    elif failure_case == "tpot_p95_slo":
        _set_trial_timings(cand, ttft_ms=50.0, tpot_ms=10.5, decode_span_s=1.0, wall_s=1.2)
        cand_doc = qwen4_pd.read(cand / "result.json")
        row = cand_doc["cohorts"][0]["requests"][0]
        ct = row["usage"]["completion_tokens"]
        row["last_token_ns"] = row["first_token_ns"] + int(round(14.0 * (ct - 1) * 1e6))
        row["tpot_ms"] = ((row["last_token_ns"] - row["first_token_ns"]) / 1e6) / (ct - 1)
        row["e2e_ms"] = (row["last_token_ns"] - row["dispatch_ns"]) / 1e6 + 1.0
        qwen4_pd.write(cand / (row["id"] + ".json"), row)
        cand_doc["cohorts"][0]["metrics"] = qwen4_pd.summarize_throughput_cohort(
            cand_doc["cohorts"][0]["requests"], cand_doc["cohorts"][0]["wall_seconds"], 2, 4
        )
        qwen4_pd.write(cand / "result.json", cand_doc)
    elif failure_case == "ttft_reg":
        _set_trial_timings(cand, ttft_ms=80.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)
    else:
        _set_trial_timings(cand, ttft_ms=48.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL", report
    assert report["speedup"] is None
    assert any(expected_reason in r for r in report["reasons"])
    if failure_case == "joined_loop":
        policy, _, _ = qwen4_pd.load_prepared(plan)
        opt = load_task_module("qwen4-35b-pd-decode-npu", "optimization")
        assert not qwen4_pd._iterative_quality_passed(report, policy)
        assert not opt._quality_passed(report, policy)


@pytest.mark.parametrize(
    ("bypass_mode", "expected_msg"),
    [
        ("bypass_prefill", "Prefill prompt_tokens delta"),
        ("bypass_kv_transfer", "Decode external KV hit ratio"),
        ("prefill_runs_decode", "Prefill generation_tokens delta"),
        ("omit_decode_ext_hit_metric", "Missing required Prometheus counter"),
    ],
)
def test_1p1d_anti_bypass_rejects_non_disaggregated_execution(tmp_path, bypass_mode, expected_msg):
    plan = _prepare_synthetic(tmp_path, name=f"bypass-{bypass_mode}")
    with pd_stack_service(**{bypass_mode: True}) as stack:
        ident = _write_identity(
            plan, tmp_path, "ident.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        with pytest.raises(ValueError, match=expected_msg):
            _collect_live(
                plan, tmp_path / "trial", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
                timeout=5, service_identity=ident, trial_nonce="byp",
            )
        retained = qwen4_pd.read(tmp_path / "trial" / "result.json")
        assert retained["status"] == "anti_bypass_failure"
        assert expected_msg in retained["error_detail"]


def _collect_finish_stream(tmp_path, **stream):
    plan = _prepare_synthetic(tmp_path)
    with pd_stack_service(**stream) as stack:
        ident = _write_identity(
            plan, tmp_path, "ident.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        return _collect_live(
            plan, tmp_path / "trial", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident,
        )


@pytest.mark.parametrize("phase", ["warmup", "quality", "throughput"])
@pytest.mark.parametrize("reasons", [("stop", "length"), ("length", "stop"), None])
def test_pd_stream_finish_reasons(tmp_path, phase, reasons):
    normal = "stop" if phase == "quality" else "length"
    sequence = reasons or (normal, normal)
    doc = _collect_finish_stream(tmp_path, finish_sequence={phase: sequence})
    if reasons is None:
        assert doc["status"] == "collected"
        return
    assert doc["status"] == "request_failure"
    if phase == "warmup":
        row = doc["warmups"][0]
    elif phase == "quality":
        row = doc["quality_probe"]["requests"][0]
    else:
        row = doc["cohorts"][0]["requests"][0]
    first, second = reasons
    assert row["error"] == "ValueError"
    assert row["error_detail"] == f"Conflicting finish_reason: {first!r} then {second!r}"


@pytest.mark.parametrize(
    ("peer", "error"),
    [
        ({"index": 1, "finish_reason": "stop"}, None),
        (None, "SSE choice must be a JSON object"),
        ({"index": "0"}, "SSE choice index must be an integer"),
        ({"index": None}, "SSE choice index must be an integer"),
    ],
)
def test_pd_finish_choice_after_index_zero(tmp_path, peer, error):
    doc = _collect_finish_stream(tmp_path, finish_peers=[peer])
    if error is None:
        assert doc["status"] == "collected"
        return
    assert doc["status"] == "request_failure"
    row = doc["warmups"][0]
    assert row["error"] == "ValueError"
    assert row["error_detail"] == error


def test_throughput_premature_stop_finish_reason_fails_closed(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="stop-finish")
    with pd_stack_service(throughput_finish_reason="stop") as stack:
        ident = _write_identity(
            plan, tmp_path, "ident.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        doc = _collect_live(
            plan, tmp_path / "trial", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="stop",
        )
        assert doc["status"] == "request_failure"
        assert "finish_reason" in doc["warmups"][0]["error_detail"]


@pytest.mark.parametrize(
    ("role", "counter"),
    [
        ("prefill", "prompt_tokens_total"),
        ("prefill", "generation_tokens_total"),
        ("decode", "prompt_tokens_total"),
        ("decode", "generation_tokens_total"),
        ("decode", "external_prefix_cache_hits_total"),
    ],
)
def test_assess_checks_counters_between_quality_and_throughput(comparison, role, counter):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    pair = doc["cohorts"][0]["pd_metrics"][role]
    # A reset between phases leaves the per-cohort delta and summary intact.
    offset = pair["before"]["counters"][counter]
    assert offset == doc["quality_probe"]["pd_metrics"][role]["after"]["counters"][counter] > 0
    for snapshot in pair.values():
        snapshot["counters"][counter] -= offset
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any(role in r and counter in r and "C=2" in r for r in report["reasons"])


@pytest.mark.parametrize(
    ("phase", "role", "sides", "change"),
    [
        ("quality", "prefill", ("before",), "scheme"),
        ("quality", "decode", ("after",), "host"),
        ("cohort", "prefill", ("before", "after"), "host"),
        ("cohort", "decode", ("before",), "query"),
    ],
)
def test_assess_binds_each_scrape_to_the_launched_role(comparison, phase, role, sides, change):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(base / "result.json")
    section = doc["quality_probe"] if phase == "quality" else doc["cohorts"][0]
    for side in sides:
        snapshot = section["pd_metrics"][role][side]
        url = urllib.parse.urlsplit(snapshot["metrics_url"])
        if change == "host":
            url = url._replace(netloc=f"other.invalid:{url.port}")
        elif change == "scheme":
            url = url._replace(scheme="https")
        else:
            url = url._replace(query="other=1")
        snapshot["metrics_url"] = url.geturl()
    qwen4_pd.write(base / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any(role in r and "/metrics" in r for r in report["reasons"])


@pytest.mark.parametrize("defect", ["missing", "ratio", "bool", "nonfinite"])
def test_assess_requires_replayed_pd_summary(comparison, defect):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    if defect == "missing":
        del doc["quality_probe"]["pd_summary"]
    elif defect == "ratio":
        doc["cohorts"][0]["pd_summary"]["external_kv_hit_ratio"] = 0.0
    elif defect == "bool":
        # False compares equal to a numeric zero in a plain dict comparison.
        doc["quality_probe"]["pd_summary"]["decode_preemptions"] = False
    if defect == "nonfinite":
        # An out-of-range JSON number overflows on read, before comparison.
        raw = json.dumps(doc).replace('"decode_preemptions": 0.0', '"decode_preemptions": 1e999', 1)
        (cand / "result.json").write_text(raw, encoding="utf-8")
    else:
        qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("pd_summary" in r for r in report["reasons"])


def _wildcard_candidate(cand, ci):
    ident = qwen4_pd.read(ci)
    ident["bind_host"] = "0.0.0.0"
    qwen4_pd.write(ci, ident)
    doc = qwen4_pd.read(cand / "result.json")
    doc["service_identity_sha256"] = qwen4_pd.sha(ci.read_bytes())
    return doc


@pytest.mark.parametrize("host", ["other.invalid", "localhost"])
def test_assess_binds_wildcard_scrapes_to_exact_probe_host(comparison, host):
    plan, base, cand, bi, ci = comparison
    doc = _wildcard_candidate(cand, ci)
    # Make readiness agree with the substitution. Only the launch probe can disprove it.
    readiness = doc["endpoint_readiness"]["decode"]
    readiness["models_url"] = readiness["models_url"].replace("127.0.0.1", host)
    for phase in (doc["quality_probe"], *doc["cohorts"]):
        for snapshot in phase["pd_metrics"]["decode"].values():
            snapshot["metrics_url"] = snapshot["metrics_url"].replace("127.0.0.1", host)
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("decode before metrics_url" in r for r in report["reasons"])


def test_assess_allows_counter_gaps_and_optional_metrics_on_wildcard_bind(comparison):
    plan, base, cand, bi, ci = comparison
    doc = _wildcard_candidate(cand, ci)
    for snapshot in doc["cohorts"][0]["pd_metrics"]["decode"].values():
        snapshot["counters"]["generation_tokens_total"] += 5
        snapshot["present_metrics"].remove("num_preemptions_total")
    doc["cohorts"][0]["pd_summary"]["decode_preemptions"] = None
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert report["speedup"] == pytest.approx(2.0)


_MTP_DRAFTS = "spec_decode_num_drafts_total"
_MTP_ACCEPTED = "spec_decode_num_accepted_tokens_total"
_MTP_RATIO = "decode_mtp_accepted_per_draft"


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        pytest.param((100, 100), (110, 115), 1.5, id="observed"),
        pytest.param((100, None), (110, 115), None, id="accepted-appears"),
        pytest.param((100, 100), (110, 100), 0.0, id="zero-accepted"),
        pytest.param((100, None), (110, None), None, id="accepted-absent"),
        pytest.param((100, 100), (110, None), None, id="accepted-disappears"),
        pytest.param((None, 100), (110, 115), None, id="drafts-appear"),
        pytest.param((100, 100), (None, 115), None, id="drafts-disappear"),
        pytest.param((None, 100), (None, 115), None, id="drafts-absent"),
        pytest.param((100, 100), (100, 100), None, id="no-new-drafts"),
        pytest.param((100, 100), (100, 115), None, id="only-accepted-advances"),
        pytest.param((0, 0), (10, 15), 1.5, id="observed-zero-start"),
        pytest.param((0, 0), (10, 0), 0.0, id="observed-zero-both-ends"),
        pytest.param((0, None), (10, 0), None, id="missing-is-not-observed-zero"),
        pytest.param((100, None), (None, 115), None, id="disjoint-series"),
        pytest.param((None, None), (None, None), None, id="no-mtp"),
    ],
)
def test_collect_and_replay_decode_mtp_window(tmp_path, before, after, expected):
    plan, base, cand, bi, ci = _comparison(
        tmp_path, decode_mtp_samples=[before, after, (200, 300), (210, 320)]
    )
    doc = qwen4_pd.read(base / "result.json")
    quality = doc["quality_probe"]
    for side, sample in (("before", before), ("after", after)):
        snapshot = quality["pd_metrics"]["decode"][side]
        for key, reading in zip((_MTP_DRAFTS, _MTP_ACCEPTED), sample):
            assert (key in snapshot["present_metrics"]) == (reading is not None)
            assert snapshot["counters"][key] == (0 if reading is None else reading)

    actual = quality["pd_summary"][_MTP_RATIO]
    assert actual == expected
    assert actual is None or type(actual) in (float, int)
    assert doc["cohorts"][0]["pd_summary"][_MTP_RATIO] == 2.0
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert report["speedup"] == pytest.approx(2.0)


def test_collect_mtp_is_local_to_each_decode_window(tmp_path):
    # Optional counters can reset between phases. The second cohort starts from
    # measured zero even though the first one lost its final draft reading.
    plan, base, cand, bi, ci = _comparison(
        tmp_path,
        concurrencies=[2, 1],
        decode_mtp_samples=[
            (100, 100), (110, 115),
            (110, 115), (None, 135),
            (0, 0), (8, 0),
        ],
    )
    doc = qwen4_pd.read(base / "result.json")
    first, second = doc["cohorts"]
    assert doc["quality_probe"]["pd_summary"][_MTP_RATIO] == 1.5
    assert first["pd_summary"][_MTP_RATIO] is None
    assert second["pd_summary"][_MTP_RATIO] == 0.0
    assert qwen4_pd.verify_baseline(plan, base, bi)["status"] == "verified"
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert [case["concurrency"] for case in report["cases"]] == [2, 1]


@pytest.mark.parametrize(
    ("before", "after", "counter"),
    [
        ((100, 100), (99, 115), _MTP_DRAFTS),
        ((100, 100), (110, 99), _MTP_ACCEPTED),
        ((100, 100), (100, 99), _MTP_ACCEPTED),
        ((100, None), (99, 115), _MTP_DRAFTS),
        ((100, 100), (None, 99), _MTP_ACCEPTED),
    ],
)
def test_collect_rejects_observed_mtp_decrease(tmp_path, before, after, counter):
    # A missing partner or a zero denominator must not conceal a real reset.
    message = f"Negative /metrics delta for {counter}"
    with pytest.raises(ValueError, match=message):
        _comparison(tmp_path, decode_mtp_samples=[(0, 0), (10, 10), before, after])
    doc = qwen4_pd.read(tmp_path / "baseline" / "result.json")
    assert doc["status"] == "anti_bypass_failure"
    assert doc["error_detail"] == message
    assert doc["cohorts"][0]["pd_summary"] is None


def test_missing_mtp_does_not_hide_a_candidate_gate_failure(tmp_path):
    plan, base, cand, bi, ci = _comparison(
        tmp_path, decode_mtp_samples=[(10, 10), (20, 30), (20, 30), (30, None)]
    )
    _set_trial_timings(cand, decode_span_s=1.95, wall_s=2.1)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL", report["reasons"]
    assert report["speedup"] is None
    assert any("Decode throughput gain gate failed" in reason for reason in report["reasons"])


@pytest.mark.parametrize(
    ("arm", "before", "after", "legacy"),
    [
        ("Candidate", (100, None), (110, 115), 11.5),
        ("Baseline", (None, 100), (110, 115), 15 / 110),
        ("Candidate", (100, None), (110, None), 0.0),
        ("Baseline", (100, 100), (100, 100), 0.0),
    ],
)
def test_assess_rejects_legacy_numeric_mtp_for_unmeasured_window(
    tmp_path, arm, before, after, legacy
):
    plan, base, cand, bi, ci = _comparison(
        tmp_path, decode_mtp_samples=[before, after, (110, 115), (130, 145)]
    )
    path = (base if arm == "Baseline" else cand) / "result.json"
    doc = qwen4_pd.read(path)
    doc["quality_probe"]["pd_summary"][_MTP_RATIO] = legacy
    qwen4_pd.write(path, doc)
    original = path.read_bytes()

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["cases"] == []
    assert report["speedup"] is None
    assert f"{arm} trial 0: quality: inconsistent pd_summary.{_MTP_RATIO}" in report["reasons"][0]
    assert path.read_bytes() == original


def test_verify_baseline_requires_explicit_null_for_missing_mtp(tmp_path, capsys):
    plan, base, _, bi, _ = _comparison(
        tmp_path, decode_mtp_samples=[(0, 0), (100, 100), (100, None), (110, 115)]
    )
    args = [
        "verify-baseline",
        "--prepared", str(plan),
        "--trial", str(base),
        "--identity", str(bi),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"

    path = base / "result.json"
    doc = qwen4_pd.read(path)
    summary = doc["cohorts"][0]["pd_summary"]
    del summary[_MTP_RATIO]
    qwen4_pd.write(path, doc)
    assert main(args) == 2
    invalid = json.loads(capsys.readouterr().out)
    assert invalid["status"] == "invalid"
    assert f"C=2: inconsistent pd_summary.{_MTP_RATIO}" in invalid["reason"]

    summary[_MTP_RATIO] = 11.5
    qwen4_pd.write(path, doc)
    assert main(args) == 2
    legacy = json.loads(capsys.readouterr().out)
    assert legacy["reason"] == invalid["reason"]


@pytest.fixture(scope="module")
def mtp_replay_files(tmp_path_factory):
    # Collect once. Each replay test reads a private copy of the three windows
    # (measured zero, unavailable, measured one) into memory.
    _, base, _, bi, _ = _comparison(
        tmp_path_factory.mktemp("mtp-replay"),
        concurrencies=[2, 1],
        decode_mtp_samples=[
            (0, 0), (10, 0),
            (None, 100), (110, 115),
            (110, 115), (120, 125),
        ],
    )
    return base / "result.json", bi


@pytest.fixture
def mtp_history(mtp_replay_files):
    trial, identity = mtp_replay_files
    return qwen4_pd.read(trial), qwen4_pd.read(identity)


@pytest.mark.parametrize(
    "value",
    [None, True, "1.0", 1.0000000000000002, float("nan"), float("inf")],
)
def test_replay_requires_exact_numeric_mtp_after_unavailable_window(mtp_history, value):
    doc, ident = mtp_history
    summary = doc["cohorts"][1]["pd_summary"]
    assert summary[_MTP_RATIO] == 1.0
    summary[_MTP_RATIO] = value
    # Exercise the retained reader directly, including non-finite Python values
    # which the collector's strict JSON writer cannot serialize.
    with pytest.raises(ValueError, match=rf"C=1: inconsistent pd_summary\.{_MTP_RATIO}"):
        qwen4_pd._verify_pd_history(doc, ident, 0.9)


def test_mtp_replay_distinguishes_measured_zero_from_false_and_null(mtp_history):
    doc, ident = mtp_history
    quality = doc["quality_probe"]
    for value in (0, 0.0):
        quality["pd_summary"][_MTP_RATIO] = value
        qwen4_pd._verify_pd_history(doc, ident, 0.9)
    for value in (False, None):
        quality["pd_summary"][_MTP_RATIO] = value
        with pytest.raises(ValueError, match=rf"quality: inconsistent pd_summary\.{_MTP_RATIO}"):
            qwen4_pd._verify_pd_history(doc, ident, 0.9)


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("no-presence-list", "Missing present_metrics list"),
        ("invalid-presence-entry", "Missing present_metrics list"),
        ("no-counter-slot", f"Invalid counter {_MTP_DRAFTS}"),
        ("boolean-counter", f"Invalid counter {_MTP_DRAFTS}"),
    ],
)
def test_unavailable_mtp_still_requires_valid_snapshot(mtp_history, defect, reason):
    doc, ident = mtp_history
    before = doc["cohorts"][0]["pd_metrics"]["decode"]["before"]
    assert _MTP_DRAFTS not in before["present_metrics"]
    if defect == "no-presence-list":
        del before["present_metrics"]
    elif defect == "invalid-presence-entry":
        before["present_metrics"].append(None)
    elif defect == "no-counter-slot":
        del before["counters"][_MTP_DRAFTS]
    elif defect == "boolean-counter":
        before["counters"][_MTP_DRAFTS] = False

    with pytest.raises(ValueError, match=f"C=2: {reason}"):
        qwen4_pd._verify_pd_history(doc, ident, 0.9)


def test_mtp_replay_uses_decode_presence_even_with_populated_counters(comparison):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    quality = doc["quality_probe"]
    snapshot = quality["pd_metrics"]["decode"]["before"]
    # Every slot exists in retained snapshots. Only the Decode presence list
    # tells us which of them were observed in this scrape.
    assert snapshot["counters"][_MTP_ACCEPTED] > 0
    snapshot["present_metrics"].remove(_MTP_ACCEPTED)
    quality["pd_summary"][_MTP_RATIO] = None
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert report["speedup"] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("defect", "reason"),
    [
        ("missing-hit-counter", "Missing required Prometheus counter"),
        ("reset-between-phases", "decreased between phases"),
        ("reset-within-phase", f"Negative /metrics delta for {_MTP_ACCEPTED}"),
        ("null-preemptions", "inconsistent pd_summary.decode_preemptions"),
        ("null-kv-ratio", "inconsistent pd_summary.external_kv_hit_ratio"),
    ],
)
def test_unavailable_mtp_does_not_mask_inconsistent_history(mtp_history, defect, reason):
    doc, ident = mtp_history
    cohort = doc["cohorts"][0]
    decode = cohort["pd_metrics"]["decode"]
    if defect == "missing-hit-counter":
        decode["after"]["present_metrics"].remove("external_prefix_cache_hits_total")
    elif defect == "reset-between-phases":
        for snapshot in decode.values():
            snapshot["counters"]["generation_tokens_total"] -= 1
    elif defect == "reset-within-phase":
        decode["after"]["counters"][_MTP_ACCEPTED] = 99
    elif defect == "null-preemptions":
        cohort["pd_summary"]["decode_preemptions"] = None
    elif defect == "null-kv-ratio":
        cohort["pd_summary"]["external_kv_hit_ratio"] = None

    with pytest.raises(ValueError, match=re.escape(reason)):
        qwen4_pd._verify_pd_history(doc, ident, 0.9)


_DECODE_EXT_QUERIES_COUNTER = "external_prefix_cache_queries_total"
_DECODE_EXT_QUERIES_FIELD = "decode_external_kv_queries"
_DECODE_PREEMPT_COUNTER = "num_preemptions_total"
_DECODE_PREEMPT_FIELD = "decode_preemptions"
_OPTIONAL_DECODE_COUNTERS = (
    (_DECODE_EXT_QUERIES_COUNTER, _DECODE_EXT_QUERIES_FIELD),
    (_DECODE_PREEMPT_COUNTER, _DECODE_PREEMPT_FIELD),
)


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(7, None, id="end-missing"),
        pytest.param(None, 9, id="start-missing"),
        pytest.param(None, None, id="both-missing"),
        pytest.param(7, 9, id="advances"),
        pytest.param(0, 9, id="advances-from-zero"),
        pytest.param(7, 7, id="zero-delta"),
        pytest.param(7, 6, id="decreases"),
        pytest.param(7, 0, id="resets-to-zero"),
    ],
)
def test_collect_and_replay_optional_decode_delta_matrix(
    tmp_path, counter, field, before, after
):
    samples = {counter: [before, after, 10, 12]}
    if before is not None and after is not None and after < before:
        message = f"Negative /metrics delta for {counter}"
        with pytest.raises(ValueError, match=message):
            _comparison(tmp_path, decode_optional_samples=samples)
        doc = qwen4_pd.read(tmp_path / "baseline" / "result.json")
        assert doc["status"] == "anti_bypass_failure"
        assert doc["error_detail"] == message
        return

    plan, base, cand, bi, ci = _comparison(tmp_path, decode_optional_samples=samples)
    doc = qwen4_pd.read(base / "result.json")
    probe = doc["quality_probe"]
    for side, value in (("before", before), ("after", after)):
        snapshot = probe["pd_metrics"]["decode"][side]
        assert (counter in snapshot["present_metrics"]) == (value is not None)
        assert snapshot["counters"][counter] == (0 if value is None else value)

    expected = None if None in (before, after) else after - before
    assert field in probe["pd_summary"]
    assert probe["pd_summary"][field] == expected
    assert probe["pd_summary"][field] is None or type(probe["pd_summary"][field]) in (float, int)
    assert doc["cohorts"][0]["pd_summary"][field] == 2
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert report["speedup"] == pytest.approx(2.0)


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
def test_optional_decode_counter_missing_in_throughput_cohort_window(tmp_path, counter, field):
    plan, base, cand, bi, ci = _comparison(
        tmp_path,
        concurrencies=[2, 1],
        decode_optional_samples={counter: [1, 4, 7, None, 0, 0]},
    )
    doc = qwen4_pd.read(base / "result.json")
    first, second = doc["cohorts"]
    assert doc["quality_probe"]["pd_summary"][field] == 3.0
    assert first["pd_summary"][field] is None
    assert second["pd_summary"][field] == 0.0
    assert qwen4_pd.verify_baseline(plan, base, bi)["status"] == "verified"
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert [case["concurrency"] for case in report["cases"]] == [2, 1]


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
def test_optional_decode_counter_decrease_in_throughput_cohort_aborts(tmp_path, counter, field):
    message = f"Negative /metrics delta for {counter}"
    with pytest.raises(ValueError, match=message):
        _comparison(tmp_path, decode_optional_samples={counter: [1, 4, 7, 5]})
    doc = qwen4_pd.read(tmp_path / "baseline" / "result.json")
    assert doc["status"] == "anti_bypass_failure"
    assert doc["error_detail"] == message
    assert doc["cohorts"][0]["pd_summary"] is None


@pytest.mark.parametrize(
    ("missing_counter", "decreased_counter"),
    [
        (_DECODE_EXT_QUERIES_COUNTER, _DECODE_PREEMPT_COUNTER),
        (_DECODE_PREEMPT_COUNTER, _DECODE_EXT_QUERIES_COUNTER),
    ],
)
def test_missing_optional_decode_counter_does_not_mask_other_decrease(
    tmp_path, missing_counter, decreased_counter
):
    message = f"Negative /metrics delta for {decreased_counter}"
    samples = {
        missing_counter: [7, None, 10, 12],
        decreased_counter: [7, 5, 10, 12],
    }
    with pytest.raises(ValueError, match=message):
        _comparison(tmp_path, decode_optional_samples=samples)
    doc = qwen4_pd.read(tmp_path / "baseline" / "result.json")
    assert doc["status"] == "anti_bypass_failure"
    assert doc["error_detail"] == message


@pytest.mark.parametrize(
    ("missing_counter", "missing_field", "advancing_counter", "advancing_field"),
    [
        (
            _DECODE_EXT_QUERIES_COUNTER,
            _DECODE_EXT_QUERIES_FIELD,
            _DECODE_PREEMPT_COUNTER,
            _DECODE_PREEMPT_FIELD,
        ),
        (
            _DECODE_PREEMPT_COUNTER,
            _DECODE_PREEMPT_FIELD,
            _DECODE_EXT_QUERIES_COUNTER,
            _DECODE_EXT_QUERIES_FIELD,
        ),
    ],
)
def test_missing_optional_decode_counter_preserves_other_numeric_delta(
    tmp_path, missing_counter, missing_field, advancing_counter, advancing_field
):
    samples = {
        missing_counter: [7, None, 10, 12],
        advancing_counter: [4, 9, 10, 14],
    }
    plan, base, cand, bi, ci = _comparison(tmp_path, decode_optional_samples=samples)
    doc = qwen4_pd.read(base / "result.json")
    probe = doc["quality_probe"]["pd_summary"]
    assert probe[missing_field] is None
    assert probe[advancing_field] == 5.0
    cohort = doc["cohorts"][0]["pd_summary"]
    assert cohort[missing_field] == 2.0
    assert cohort[advancing_field] == 4.0
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report["reasons"]
    assert report["speedup"] == pytest.approx(2.0)


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
@pytest.mark.parametrize(
    ("arm", "before", "after", "legacy"),
    [
        ("Baseline", None, 9, 9.0),
        ("Candidate", None, None, 0.0),
        ("Candidate", 7, None, 0.0),
    ],
)
def test_assess_rejects_legacy_numeric_optional_decode_for_unmeasured_window(
    tmp_path, counter, field, arm, before, after, legacy
):
    plan, base, cand, bi, ci = _comparison(
        tmp_path, decode_optional_samples={counter: [before, after, 10, 12]}
    )
    path = (base if arm == "Baseline" else cand) / "result.json"
    doc = qwen4_pd.read(path)
    doc["quality_probe"]["pd_summary"][field] = legacy
    qwen4_pd.write(path, doc)
    original = path.read_bytes()

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["cases"] == []
    assert report["speedup"] is None
    assert f"{arm} trial 0: quality: inconsistent pd_summary.{field}" in report["reasons"][0]
    assert path.read_bytes() == original


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
def test_verify_baseline_requires_explicit_null_for_missing_optional_decode(
    tmp_path, capsys, counter, field
):
    plan, base, _, bi, _ = _comparison(
        tmp_path, decode_optional_samples={counter: [0, 0, None, 9]}
    )
    args = [
        "verify-baseline",
        "--prepared", str(plan),
        "--trial", str(base),
        "--identity", str(bi),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"

    path = base / "result.json"
    doc = qwen4_pd.read(path)
    summary = doc["cohorts"][0]["pd_summary"]
    del summary[field]
    qwen4_pd.write(path, doc)
    assert main(args) == 2
    invalid = json.loads(capsys.readouterr().out)
    assert invalid["status"] == "invalid"
    assert f"C=2: inconsistent pd_summary.{field}" in invalid["reason"]

    summary[field] = 9.0
    qwen4_pd.write(path, doc)
    assert main(args) == 2
    legacy = json.loads(capsys.readouterr().out)
    assert legacy["reason"] == invalid["reason"]


@pytest.mark.parametrize(("counter", "field"), _OPTIONAL_DECODE_COUNTERS)
def test_optional_decode_replay_guards_and_measured_zero(tmp_path, counter, field):
    _, base, _, bi, _ = _comparison(
        tmp_path,
        concurrencies=[2, 1],
        decode_optional_samples={counter: [5, 5, 7, None, 10, 12]},
    )
    doc = qwen4_pd.read(base / "result.json")
    ident = qwen4_pd.read(bi)

    # Measured zero admits int/float zero and rejects False or None.
    for value in (0, 0.0):
        doc["quality_probe"]["pd_summary"][field] = value
        qwen4_pd._verify_pd_history(doc, ident, 0.9)
    for bad in (False, None):
        doc["quality_probe"]["pd_summary"][field] = bad
        with pytest.raises(ValueError, match=rf"quality: inconsistent pd_summary\.{field}"):
            qwen4_pd._verify_pd_history(doc, ident, 0.9)
    doc["quality_probe"]["pd_summary"][field] = 0.0

    # Measured positive value rejects None, bool, string, off-by-epsilon, and non-finite floats.
    for bad in (None, True, "2.0", 2.0000000000000004, float("nan"), float("inf")):
        doc["cohorts"][1]["pd_summary"][field] = bad
        with pytest.raises(ValueError, match=rf"C=1: inconsistent pd_summary\.{field}"):
            qwen4_pd._verify_pd_history(doc, ident, 0.9)
    doc["cohorts"][1]["pd_summary"][field] = 2.0

    # An unavailable optional counter never admits null on non-optional fields.
    assert doc["cohorts"][0]["pd_summary"][field] is None
    doc["cohorts"][0]["pd_summary"]["external_kv_hit_ratio"] = None
    with pytest.raises(ValueError, match=r"C=2: inconsistent pd_summary\.external_kv_hit_ratio"):
        qwen4_pd._verify_pd_history(doc, ident, 0.9)


def test_assess_rejects_missing_prometheus_counter_as_inconclusive(comparison):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    doc["cohorts"][0]["pd_metrics"]["decode"]["after"]["present_metrics"] = [
        "prompt_tokens_total",
        "generation_tokens_total",
    ]
    qwen4_pd.write(cand / "result.json", doc)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("Missing required Prometheus counter" in r for r in report["reasons"])


def test_assess_rejects_tampered_pd_metrics_as_inconclusive(comparison):
    plan, base, cand, bi, ci = comparison
    doc = qwen4_pd.read(cand / "result.json")
    doc["cohorts"][0]["pd_metrics"]["decode"]["after"]["counters"][
        "external_prefix_cache_hits_total"
    ] = doc["cohorts"][0]["pd_metrics"]["decode"]["before"]["counters"][
        "external_prefix_cache_hits_total"
    ]
    qwen4_pd.write(cand / "result.json", doc)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("external KV hit ratio" in r for r in report["reasons"])


@pytest.mark.parametrize(
    "tamper",
    [
        "needle_lie",
        "ttft_edit",
        "tpot_edit",
        "repetition_edit",
        "wall_shorter_than_decode_span",
        "cached_tokens_high",
        "cached_tokens_missing",
        "duplicate_prefix",
        "duplicate_trial_nonce",
        "prepared_launcher_drift",
        "wrong_prompt_tokens",
        "wrong_completion_tokens",
    ],
)
def test_tampered_evidence_is_inconclusive(comparison, tamper):
    plan, base, cand, bi, ci = comparison
    if tamper == "prepared_launcher_drift":
        (plan / "baseline.py").write_text("tampered\n", encoding="utf-8")
    else:
        doc = qwen4_pd.read(cand / "result.json")
        if tamper == "needle_lie":
            row = doc["quality_probe"]["requests"][0]
            row["output_text"] = "No code here."
            row["output_sha256"] = qwen4_pd.sha(row["output_text"].encode("utf-8"))
            qwen4_pd.write(cand / (row["id"] + ".json"), row)
        elif tamper == "wall_shorter_than_decode_span":
            doc["cohorts"][0]["wall_seconds"] = 0.05
            doc["cohorts"][0]["metrics"] = qwen4_pd.summarize_throughput_cohort(
                doc["cohorts"][0]["requests"], 0.05, 2
            )
        elif tamper == "duplicate_trial_nonce":
            doc["trial_nonce"] = qwen4_pd.read(base / "result.json")["trial_nonce"]
        else:
            row = doc["cohorts"][0]["requests"][0]
            if tamper == "ttft_edit":
                row["ttft_ms"] = 0.001
            elif tamper == "tpot_edit":
                row["tpot_ms"] = 0.001
            elif tamper == "repetition_edit":
                row["repetition_ratio"] = 0.0
                row["output_text"] = "repeat phrase loop forever " * 30
                row["output_sha256"] = qwen4_pd.sha(row["output_text"].encode("utf-8"))
            elif tamper == "cached_tokens_high":
                row["cached_tokens"] = 999
            elif tamper == "cached_tokens_missing":
                row["cached_tokens"] = None
            elif tamper == "duplicate_prefix":
                row["prompt_head_sha256"] = doc["warmups"][0]["prompt_head_sha256"]
            elif tamper == "wrong_prompt_tokens":
                row["usage"]["prompt_tokens"] = 10
            elif tamper == "wrong_completion_tokens":
                row["usage"]["completion_tokens"] = 10
            qwen4_pd.write(cand / (row["id"] + ".json"), row)
            if tamper != "cached_tokens_missing":
                doc["cohorts"][0]["metrics"] = qwen4_pd.summarize_throughput_cohort(
                    doc["cohorts"][0]["requests"], doc["cohorts"][0]["wall_seconds"], 2
                )
        qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None


def test_unhealthy_baseline_needle_recall_is_inconclusive(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    base, cand = tmp_path / "base", tmp_path / "cand"
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    with pd_stack_service(corrupt_needle=True) as stack:
        bi = _write_identity(
            plan, tmp_path, "bi.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src, git_dirty=False,
        )
        _collect_live(
            plan, base, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=bi, trial_nonce="b",
        )
    with pd_stack_service(corrupt_needle=False) as stack:
        ci = _write_identity(
            plan, tmp_path, "ci.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src, git_dirty=True,
        )
        _collect_live(
            plan, cand, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ci, trial_nonce="c",
        )
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None


def test_device_resolution_and_profiles_fail_closed(tmp_path):
    assert launcher.resolve_pd_visible_devices(2, 2, {"ASCEND_VISIBLE_DEVICES": "4,5,6,7"}) == {
        "source": "ASCEND_VISIBLE_DEVICES",
        "count": 4,
        "prefill_rt_devices": "0,1",
        "decode_rt_devices": "2,3",
    }
    assert launcher.resolve_pd_visible_devices(2, 2, {"ASCEND_RT_VISIBLE_DEVICES": "4-7"}) == {
        "source": "ASCEND_RT_VISIBLE_DEVICES",
        "count": 4,
        "prefill_rt_devices": "4,5",
        "decode_rt_devices": "6,7",
    }
    assert launcher.resolve_pd_visible_devices(
        2, 2, {}, prefill_devices="4,5", decode_devices="6,7"
    ) == {
        "source": "explicit_role_devices",
        "count": 4,
        "prefill_rt_devices": "4,5",
        "decode_rt_devices": "6,7",
    }
    with pytest.raises(ValueError, match="disjoint"):
        launcher.resolve_pd_visible_devices(
            2, 2, {}, prefill_devices="4,5", decode_devices="5,6"
        )
    with pytest.raises(ValueError, match="requires 4"):
        launcher.resolve_pd_visible_devices(2, 2, {"ASCEND_VISIBLE_DEVICES": "6,7"})

    for profile, vis in (("a3", "0,1,2,3"), ("a5", "2,3")):
        with pytest.raises(ValueError, match="reserved_unverified"):
            _prepare_synthetic(tmp_path, name=f"blocked-{profile}", profile=profile)
        plan = _prepare_synthetic(
            tmp_path, name=f"optin-{profile}", profile=profile, allow_unverified_profile=True
        )
        model = tmp_path / f"model-{profile}"
        model.mkdir(exist_ok=True)
        src = _make_vllm_ascend_dir(tmp_path, f"src-{profile}")
        with pytest.raises(ValueError, match="reserved_unverified"):
            launcher.build_launch_spec(
                task_root=plan, model_path=str(model), host="127.0.0.1",
                proxy_port=18510, prefill_port=18511, decode_port=18513,
                prefill_kv_port=33610, decode_kv_port=33630,
                profile_name=profile, vllm_ascend_dir=src, verify_mode="none",
                allow_remote_model=False, prefill_extra_serve_args=[],
                decode_extra_serve_args=[], base_env={"ASCEND_VISIBLE_DEVICES": vis},
                image_digest=_TEST_IMAGE_DIGEST,
            )

    # Reserved a3 profile still builds launch spec under --allow-unverified-profile
    a3_plan = _prepare_synthetic(
        tmp_path, name="optin-a3-spec", profile="a3", allow_unverified_profile=True
    )
    a3_model = tmp_path / "model-a3"
    a3_model.mkdir(exist_ok=True)
    a3_src = _make_vllm_ascend_dir(tmp_path, "src-a3")
    cmds, envs, ident = launcher.build_launch_spec(
        task_root=a3_plan, model_path=str(a3_model), host="127.0.0.1",
        proxy_port=18510, prefill_port=18911, decode_port=18913,
        prefill_kv_port=33610, decode_kv_port=33630,
        profile_name="a3", vllm_ascend_dir=a3_src, verify_mode="none",
        allow_remote_model=False, prefill_extra_serve_args=[],
        decode_extra_serve_args=[], base_env={"ASCEND_VISIBLE_DEVICES": "0,1,2,3"},
        image_digest=_TEST_IMAGE_DIGEST, allow_unverified_profile=True,
    )
    assert ident["profile"] == "a3" and ident["profile_status"] == "reserved_unverified"
    for role in ("prefill", "decode"):
        assert envs[role]["GBSA_PAGE_SIZE"] == "128"
        assert envs[role]["VLLM_ASCEND_QWEN4_ALLOW_EXPERIMENTAL_TP1"] == "1"
        assert int(envs[role]["HCCL_BUFFSIZE"]) >= 1024
        assert "--block-size" not in cmds[role]
        assert "--no-enable-prefix-caching" in cmds[role]
        assert "--tool-call-parser" not in cmds[role]
        assert '"kv_lease_duration":120' in " ".join(cmds[role])


@pytest.mark.parametrize(
    ("max_len", "p_extra", "d_extra"),
    [
        (1048576, [], []),
        (None, ["--max-model-len", "1048576"], []),
        (None, [], ["--max-model-len=1048576"]),
    ],
)
def test_a2_resolved_max_model_len_exceeding_524288_fails_closed(
    tmp_path, max_len, p_extra, d_extra
):
    model = tmp_path / "model"
    model.mkdir()
    src = _make_vllm_ascend_dir(tmp_path)
    plan = _prepare_synthetic(tmp_path)
    with pytest.raises(ValueError, match="exceeds configured limit 524288"):
        launcher.build_launch_spec(
            task_root=plan, model_path=str(model), host="127.0.0.1",
            proxy_port=18510, prefill_port=18511, decode_port=18513,
            prefill_kv_port=33610, decode_kv_port=33630,
            profile_name="a2", vllm_ascend_dir=src, verify_mode="none",
            allow_remote_model=False, prefill_extra_serve_args=p_extra,
            decode_extra_serve_args=d_extra, base_env={"ASCEND_VISIBLE_DEVICES": "4,5,6,7"},
            image_digest=_TEST_IMAGE_DIGEST, max_model_len=max_len,
        )


def test_unverified_profile_opt_in_returns_inconclusive_in_assess(tmp_path):
    plan = _prepare_synthetic(
        tmp_path, name="optin-a2-1m", profile="a2", allow_unverified_profile=True
    )
    base, cand = tmp_path / "base", tmp_path / "cand"
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    with pd_stack_service(reported_max_model_len=1048576) as stack:
        bi = _write_identity(
            plan, tmp_path, "bi-1m.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src,
            max_model_len=1048576, allow_unverified_profile=True,
        )
        ci = _write_identity(
            plan, tmp_path, "ci-1m.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src,
            git_dirty=True, max_model_len=1048576, allow_unverified_profile=True,
        )
        _collect_live(
            plan, base, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=bi, trial_nonce="b1",
        )
    _set_trial_timings(base, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    shutil.copytree(base, cand)
    _rewrite_copied_trial(cand, "c1", ci)
    _set_trial_timings(cand, ttft_ms=48.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("Unverified hardware profile" in r for r in report["reasons"])


def test_prepare_pins_and_identity_parity_and_assets(comparison, tmp_path):
    with pytest.raises(ValueError, match="immutable sha256"):
        _prepare_synthetic(tmp_path, name="bad-img", image_digest="quay.io/ascend/vllm:latest")
    with pytest.raises(ValueError, match="40-hex"):
        _prepare_synthetic(tmp_path, name="bad-sha", baseline_vllm_ascend_commit="1234567")

    plan, base, cand, bi, ci = comparison
    defects = (
        "metadata_mode",
        "remote_source",
        "decode_env_drift",
        "decode_arg_drift",
        "proxy_drift",
        "dirty_base",
    )
    for defect in defects:
        c_copy = tmp_path / f"cand-{defect}"
        shutil.copytree(cand, c_copy)
        ci_copy = tmp_path / f"ci-{defect}.json"
        bi_copy = tmp_path / f"bi-{defect}.json"
        shutil.copyfile(ci, ci_copy)
        shutil.copyfile(bi, bi_copy)
        b_copy = tmp_path / f"base-{defect}"
        shutil.copytree(base, b_copy)

        if defect == "dirty_base":
            bi_data = qwen4_pd.read(bi_copy)
            bi_data["vllm_ascend_source"]["git_dirty"] = True
            qwen4_pd.write(bi_copy, bi_data)
            b_doc = qwen4_pd.read(b_copy / "result.json")
            b_doc["service_identity_sha256"] = qwen4_pd.sha(bi_copy.read_bytes())
            qwen4_pd.write(b_copy / "result.json", b_doc)
        else:
            ci_data = qwen4_pd.read(ci_copy)
            if defect == "metadata_mode":
                ci_data["model_assets"]["mode"] = "metadata"
            elif defect == "remote_source":
                ci_data["model_source"] = "remote_id"
            elif defect == "decode_env_drift":
                ci_data["decode_env_overrides"]["HCCL_BUFFSIZE"] = "2048"
            elif defect == "decode_arg_drift":
                ci_data["decode_serve_args"].append("--disable-log-requests")
            elif defect == "proxy_drift":
                ci_data["proxy_script_sha256"] = "f" * 64
            qwen4_pd.write(ci_copy, ci_data)
            c_doc = qwen4_pd.read(c_copy / "result.json")
            c_doc["service_identity_sha256"] = qwen4_pd.sha(ci_copy.read_bytes())
            qwen4_pd.write(c_copy / "result.json", c_doc)

        rep = qwen4_pd.assess(
            plan, b_copy, c_copy, baseline_identity=bi_copy, candidate_identity=ci_copy
        )
        assert rep["verdict"] == "INCONCLUSIVE", (defect, rep)
        assert rep["speedup"] is None


def test_serve_cli_execs_verified_bundle_and_standalone_help(tmp_path, monkeypatch):
    plan = _prepare_synthetic(tmp_path)
    src_dir = _make_vllm_ascend_dir(tmp_path)

    help_result = subprocess.run(
        [sys.executable, "-I", str(plan / "benchmark.py"), "--help"],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
    )
    assert help_result.returncode == 0, help_result.stderr
    assert all(w in help_result.stdout for w in ("prepare", "serve", "collect", "assess"))

    def fake_execv(python, command):
        assert python == sys.executable
        assert command[:2] == [python, str((plan / "baseline.py").resolve())]
        assert "--verify-assets" in command
        assert command[command.index("--verify-assets") + 1] == "full"
        assert "--prefill-extra-serve-arg=--language-model-only" in command
        assert "--decode-extra-serve-arg=--language-model-only" in command
        raise SystemExit(0)

    monkeypatch.setattr("os.execv", fake_execv)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "serve",
                "--prepared", str(plan),
                "--model-path", str(tmp_path / "model"),
                "--vllm-ascend-dir", str(src_dir),
                "--identity-output", str(tmp_path / "ident.json"),
                "--prefill-extra-serve-arg=--language-model-only",
                "--decode-extra-serve-arg=--language-model-only",
            ]
        )
    assert exc.value.code == 0


def test_resolve_final_max_model_len_matches_between_benchmark_and_baseline():
    samples = [
        ["--max-model-len", "524288"],
        ["--max-model-len", "524288", "--max-model-len=262144"],
        ["--max-model-len", "524288", "--max_model_len", "1048576"],
        ["--trust-remote-code"],
    ]
    for sample in samples:
        assert qwen4_pd._resolve_final_max_model_len(sample) == (
            launcher.resolve_final_max_model_len(sample)
        )


def test_launcher_verify_assets_full_and_hash_mismatch(tmp_path):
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
    full_ok = launcher.verify_assets(model, manifest, mode="full")
    assert full_ok["verified_files"] == 2 and full_ok["hashed_files"] == 2
    (model / "weights.safetensors").write_bytes(b"87654321")
    with pytest.raises(ValueError, match="hash mismatch"):
        launcher.verify_assets(model, manifest, mode="full")


_MOCK_VLLM_PD_SCRIPT = """
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
host = args[args.index("--host") + 1]
model_name = args[args.index("--served-model-name") + 1]
max_len = int(args[args.index("--max-model-len") + 1])
kv_cfg = json.loads(args[args.index("--kv-transfer-config") + 1])
role = kv_cfg["kv_role"]
if os.environ.get("MOCK_FAIL_ROLE") == role:
    sys.exit(3)
delay = float(os.environ.get("MOCK_VLLM_STARTUP_DELAY", "0"))
if delay > 0:
    time.sleep(delay)

lock = threading.Lock()
stats = {"prompt": 0.0, "gen": 0.0, "ext_q": 0.0, "ext_h": 0.0, "drafts": 0.0, "acc": 0.0}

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
        if self.path == "/metrics":
            with lock:
                lbl = f'engine="0",model_name="{model_name}"'
                lines = [
                    f'vllm:prompt_tokens_total{{{lbl}}} {stats["prompt"]}',
                    f'vllm:generation_tokens_total{{{lbl}}} {stats["gen"]}',
                    f'vllm:external_prefix_cache_queries_total{{{lbl}}} {stats["ext_q"]}',
                    f'vllm:external_prefix_cache_hits_total{{{lbl}}} {stats["ext_h"]}',
                    f'vllm:spec_decode_num_drafts_total{{{lbl}}} {stats["drafts"]}',
                    f'vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {stats["acc"]}',
                    f'vllm:num_preemptions_total{{{lbl}}} 0.0',
                ]
            body = ("\\n".join(lines) + "\\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/_record":
            with lock:
                for k, v in req.items():
                    stats[k] = stats.get(k, 0.0) + float(v)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt, *a):
        return

class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64

server = ReusableHTTPServer((host, port), Handler)

def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(25.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""

_MOCK_PROXY_SCRIPT = """
import json, os, re, signal, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
host = args[args.index("--host") + 1]
port = int(args[args.index("--port") + 1])
p_host = args[args.index("--prefiller-hosts") + 1]
p_port = int(args[args.index("--prefiller-ports") + 1])
d_host = args[args.index("--decoder-hosts") + 1]
d_port = int(args[args.index("--decoder-ports") + 1])

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req_idx = [0]
lock = threading.Lock()

def _post_record(h, p, payload):
    req = urllib.request.Request(
        f"http://{h}:{p}/_record",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=5) as resp:
        resp.read()

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/v1/models":
            with opener.open(f"http://{d_host}:{d_port}/v1/models", timeout=5) as resp:
                body = resp.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/healthcheck":
            mode = os.environ.get("MOCK_PROXY_HEALTHCHECK_MODE", "ok")
            if mode == "503":
                body = json.dumps({"status": "error"}).encode()
                self.send_response(503)
            elif mode == "missing_decode":
                payload = {"status": "ok", "prefill_instances": 1, "decode_instances": 0}
                body = json.dumps(payload).encode()
                self.send_response(200)
            else:
                payload = {"status": "ok", "prefill_instances": 1, "decode_instances": 1}
                body = json.dumps(payload).encode()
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
        pt = len(content.split()) + 16
        ignore_eos = bool(req.get("ignore_eos", False))
        max_tokens = int(req.get("max_tokens", 32))
        with lock:
            req_idx[0] += 1
            idx = req_idx[0]
        if ignore_eos:
            ct = max_tokens
            finish = "length"
            words = [f"tok{idx}w{i}z{(i*7+idx)%97}" for i in range(ct)]
            text = " ".join(words)
            pieces = [text[:len(text)//2], text[len(text)//2:]]
        else:
            m = re.search(r"(?:confirmation code |确认码为 )([A-Z]+-\\d+-[A-Z]+)", content)
            needle = m.group(1) if m else "UNKNOWN-0000-NONE"
            ct = 10
            finish = "stop"
            pieces = ["The confirmation code is ", needle, "."]
        _post_record(p_host, p_port, {"prompt": pt - 1, "gen": 1, "ext_q": pt - 1})
        d_rec = {
            "prompt": pt,
            "gen": ct,
            "ext_q": pt,
            "ext_h": pt - 1,
            "drafts": ct // 2,
            "acc": ct // 2,
        }
        _post_record(d_host, d_port, d_rec)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(0.005)
        for piece in pieces:
            chunk = json.dumps({"choices": [{"index": 0, "delta": {"content": piece}}]}).encode()
            self.wfile.write(b"data: " + chunk + b"\\n\\n")
            self.wfile.flush()
            time.sleep(0.003)
        fin = json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}).encode()
        self.wfile.write(b"data: " + fin + b"\\n\\n")
        usage = {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
        usg = json.dumps({"choices": [], "usage": usage}).encode()
        self.wfile.write(b"data: " + usg + b"\\n\\n")
        self.wfile.write(b"data: [DONE]\\n\\n")
        self.wfile.flush()

    def log_message(self, fmt, *a):
        return

class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 64

server = ReusableHTTPServer((host, port), Handler)

def _stop(*_a):
    threading.Thread(target=server.shutdown, daemon=True).start()

signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
timer = threading.Timer(25.0, server.shutdown)
timer.daemon = True
timer.start()
server.serve_forever(poll_interval=0.02)
timer.cancel()
server.server_close()
"""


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


def _spawn_launcher(plan, model, src_dir, ports, ident_path, bin_dir, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "4,5,6,7"
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen(
        [
            sys.executable,
            str(plan / "baseline.py"),
            "--model-path", str(model),
            "--host", "127.0.0.1",
            "--proxy-port", str(ports[0]),
            "--prefill-port", str(ports[1]),
            "--decode-port", str(ports[2]),
            "--prefill-kv-port", str(ports[3]),
            "--decode-kv-port", str(ports[4]),
            "--vllm-ascend-dir", str(src_dir),
            "--image-digest", _TEST_IMAGE_DIGEST,
            "--verify-assets", "none",
            "--ready-timeout-seconds", "12",
            "--identity-output", str(ident_path),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_identity(proc, ident_path, timeout=12.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not ident_path.exists():
        assert proc.poll() is None, proc.stderr.read() if proc.stderr else "launcher exited"
        time.sleep(0.05)
    assert ident_path.exists(), "Live 1P1D launcher did not write readiness receipt"
    return qwen4_pd.read(ident_path)


def _stop_launcher_proc(proc, ident_path=None):
    if ident_path is not None and ident_path.exists():
        pids = qwen4_pd.read(ident_path).get("launch_pids") or {}
        for pid in pids.values():
            if isinstance(pid, int) and pid > 0:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def test_dry_run_identity_is_rejected_by_collect_and_assess_as_inconclusive(
    comparison, tmp_path, monkeypatch
):
    plan, base, cand, bi, ci = comparison
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    src_dir = _make_vllm_ascend_dir(tmp_path, "dry-run-src")
    dry_ident = tmp_path / "dry-run-ident.json"
    with pd_stack_service() as stack:
        monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,5,6,7")
        rc = subprocess.run(
            [
                sys.executable, str(plan / "baseline.py"),
                "--model-path", str(model),
                "--proxy-port", str(stack["proxy_port"]),
                "--prefill-port", str(stack["prefill_port"]),
                "--decode-port", str(stack["decode_port"]),
                "--vllm-ascend-dir", str(src_dir),
                "--image-digest", _TEST_IMAGE_DIGEST,
                "--verify-assets", "none",
                "--identity-output", str(dry_ident),
                "--dry-run",
            ],
            capture_output=True, text=True, timeout=15,
        )
        assert rc.returncode == 0, rc.stderr
        raw_dry = qwen4_pd.read(dry_ident)
        assert raw_dry["launch_mode"] == "dry_run"
        assert raw_dry["launch_session_id"] is None
        assert raw_dry["launch_pids"] is None
        assert raw_dry["readiness"] is None

        manifest = qwen4_pd.read(plan / "model-assets.json")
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
        qwen4_pd.write(dry_ident, raw_dry)

        with pytest.raises(ValueError, match="launch_mode must be 'live'"):
            qwen4_pd.collect(
                plan, tmp_path / "dry-collect", endpoint=stack["proxy_url"],
                model="Qwen4-35B-A3B", timeout=5, service_identity=dry_ident, trial_nonce="dry",
            )

    cand_doc = qwen4_pd.read(cand / "result.json")
    cand_doc["service_identity_sha256"] = qwen4_pd.sha(dry_ident.read_bytes())
    qwen4_pd.write(cand / "result.json", cand_doc)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=dry_ident)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("launch_mode must be 'live'" in r for r in report["reasons"])


def test_live_1p1d_launch_writes_receipt_only_after_all_three_ready(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="live-1p1d")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "live-src")
    ports = _free_loopback_ports(5)
    ident_path = tmp_path / "live-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)
    proc = _spawn_launcher(
        plan, model, src_dir, ports, ident_path, bin_dir,
        extra_env={"MOCK_VLLM_STARTUP_DELAY": "0.3"},
    )
    try:
        time.sleep(0.1)
        assert not ident_path.exists()
        ident = _wait_for_identity(proc, ident_path)
        assert ident["launch_mode"] == "live"
        assert len(ident["launch_session_id"]) == 32
        assert set(ident["launch_pids"]) == {"prefill", "decode", "proxy"}
        assert all(isinstance(v, int) and v > 0 for v in ident["launch_pids"].values())
        assert ident["launch_started_utc"] <= ident["ready_at_utc"]
        assert set(ident["readiness"]) == {"prefill", "decode", "proxy"}

        collected = qwen4_pd.collect(
            plan, tmp_path / "live-collect",
            endpoint=f"http://127.0.0.1:{ports[0]}/v1/chat/completions",
            model="Qwen4-35B-A3B", timeout=10, service_identity=ident_path, trial_nonce="live-1",
        )
        assert collected["status"] == "collected"
        assert collected["quality_probe"]["metrics"]["needle_recall"] == 1.0
        assert collected["cohorts"][0]["pd_summary"]["external_kv_hit_ratio"] >= 0.9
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


def test_collect_rejects_old_receipt_after_1p1d_restart_on_same_ports(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="restart-1p1d")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "restart-src")
    ports = _free_loopback_ports(5)
    ident1_path = tmp_path / "ident-1.json"
    ident2_path = tmp_path / "ident-2.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)

    proc1 = _spawn_launcher(plan, model, src_dir, ports, ident1_path, bin_dir)
    try:
        ident1 = _wait_for_identity(proc1, ident1_path)
    finally:
        _stop_launcher_proc(proc1, ident1_path)

    proc2 = _spawn_launcher(plan, model, src_dir, ports, ident2_path, bin_dir)
    try:
        ident2 = _wait_for_identity(proc2, ident2_path)
        assert ident2["launch_session_id"] != ident1["launch_session_id"]
        with pytest.raises(ValueError, match="session attestation unreachable"):
            qwen4_pd.collect(
                plan, tmp_path / "stale-collect",
                endpoint=f"http://127.0.0.1:{ports[0]}/v1/chat/completions",
                model="Qwen4-35B-A3B", timeout=10, service_identity=ident1_path, trial_nonce="s1",
            )
        fresh = qwen4_pd.collect(
            plan, tmp_path / "fresh-collect",
            endpoint=f"http://127.0.0.1:{ports[0]}/v1/chat/completions",
            model="Qwen4-35B-A3B", timeout=10, service_identity=ident2_path, trial_nonce="f2",
        )
        assert fresh["status"] == "collected"
    finally:
        _stop_launcher_proc(proc2, ident2_path)


def test_collect_fails_closed_if_any_1p1d_role_exits_mid_collection(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="mid-exit-1p1d")
    out_dir = tmp_path / "mid-exit-collect"
    with pd_stack_service() as stack:
        ident_path = _write_identity(
            plan, tmp_path, "mid-exit.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        ident = qwen4_pd.read(ident_path)
        sid = ident["launch_session_id"]
        pids = ident["launch_pids"]
        probes = [0]

        class DyingSessionHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                challenge = urllib.parse.parse_qs(parsed.query).get("challenge", [""])[0]
                probes[0] += 1
                if probes[0] > 1:
                    body = json.dumps({"all_alive": False}).encode("utf-8")
                    self.send_response(410)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(
                    {
                        "launch_session_id": sid,
                        "launch_pids": pids,
                        "bind_host": "127.0.0.1",
                        "proxy_port": stack["proxy_port"],
                        "prefill_port": stack["prefill_port"],
                        "decode_port": stack["decode_port"],
                        "all_alive": True,
                        "challenge": challenge,
                        "observed_utc": "2026-12-16T08:05:00Z",
                        "attestation_sha256": qwen4_pd._session_attestation_digest(
                            sid, pids["prefill"], pids["decode"], pids["proxy"],
                            stack["proxy_port"], stack["prefill_port"], stack["decode_port"],
                            challenge,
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
        qwen4_pd.write(ident_path, ident)
        try:
            with pytest.raises(ValueError, match="session attestation unreachable"):
                qwen4_pd.collect(
                    plan, out_dir, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
                    timeout=5, service_identity=ident_path, trial_nonce="mid",
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
    assert probes[0] == 2
    assert qwen4_pd.read(out_dir / "result.json")["status"] == "session_continuity_failure"


@pytest.mark.parametrize(
    "defect",
    ["reused_session_id", "bad_digest", "not_all_alive", "duplicate_challenge", "predates_ready"],
)
def test_assess_rejects_reused_launch_session_and_tampered_session_continuity(comparison, defect):
    plan, base, cand, bi, ci = comparison
    cand_doc = qwen4_pd.read(cand / "result.json")
    cand_ident = qwen4_pd.read(ci)
    if defect == "reused_session_id":
        base_sid = qwen4_pd.read(bi)["launch_session_id"]
        cand_ident["launch_session_id"] = base_sid
        qwen4_pd.write(ci, cand_ident)
        cand_doc["service_identity_sha256"] = qwen4_pd.sha(ci.read_bytes())
        for phase in ("before", "after"):
            att = cand_doc["session_continuity"][phase]
            att["launch_session_id"] = base_sid
            att["attestation_sha256"] = qwen4_pd._session_attestation_digest(
                base_sid, att["launch_pids"]["prefill"], att["launch_pids"]["decode"],
                att["launch_pids"]["proxy"], att["proxy_port"], att["prefill_port"],
                att["decode_port"], att["challenge"],
            )
    elif defect == "bad_digest":
        cand_doc["session_continuity"]["after"]["attestation_sha256"] = "0" * 64
    elif defect == "not_all_alive":
        cand_doc["session_continuity"]["after"]["all_alive"] = False
    elif defect == "duplicate_challenge":
        cand_doc["session_continuity"]["after"] = dict(cand_doc["session_continuity"]["before"])
    elif defect == "predates_ready":
        cand_doc["session_continuity"]["before"]["observed_utc"] = "2026-12-16T07:59:00Z"
    qwen4_pd.write(cand / "result.json", cand_doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None


def test_failed_1p1d_launch_writes_no_receipt_and_reaps_siblings(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="fail-1p1d")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "fail-src")
    ports = _free_loopback_ports(5)
    ident_path = tmp_path / "never-written.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "4,5,6,7"
    env["MOCK_FAIL_ROLE"] = "kv_consumer"

    rc = subprocess.run(
        [
            sys.executable, str(plan / "baseline.py"),
            "--model-path", str(model),
            "--proxy-port", str(ports[0]),
            "--prefill-port", str(ports[1]),
            "--decode-port", str(ports[2]),
            "--prefill-kv-port", str(ports[3]),
            "--decode-kv-port", str(ports[4]),
            "--vllm-ascend-dir", str(src_dir),
            "--image-digest", _TEST_IMAGE_DIGEST,
            "--verify-assets", "none",
            "--ready-timeout-seconds", "10",
            "--identity-output", str(ident_path),
        ],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert rc.returncode == 3
    assert not ident_path.exists()
    if os.name != "nt":
        assert not launcher._port_is_listening("127.0.0.1", ports[1])


def test_live_1p1d_launch_refuses_preexisting_listener_on_role_port(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="occupied-1p1d")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, "occupied-src")
    ident_path = tmp_path / "occupied.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)
    free_ports = _free_loopback_ports(4)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "4,5,6,7"

    with pd_stack_service() as stack:
        rc = subprocess.run(
            [
                sys.executable, str(plan / "baseline.py"),
                "--model-path", str(model),
                "--proxy-port", str(free_ports[0]),
                "--prefill-port", str(stack["prefill_port"]),
                "--decode-port", str(free_ports[1]),
                "--prefill-kv-port", str(free_ports[2]),
                "--decode-kv-port", str(free_ports[3]),
                "--vllm-ascend-dir", str(src_dir),
                "--image-digest", _TEST_IMAGE_DIGEST,
                "--verify-assets", "none",
                "--ready-timeout-seconds", "5",
                "--identity-output", str(ident_path),
            ],
            env=env, capture_output=True, text=True, timeout=15,
        )
    assert rc.returncode != 0
    assert "already accepting connections before launch" in rc.stderr
    assert not ident_path.exists()


@pytest.mark.parametrize("failure_point", ["session_listener", "identity_write"])
def test_live_1p1d_launch_terminates_all_three_children_on_post_ready_exception(
    tmp_path, monkeypatch, failure_point
):
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, f"cleanup-{failure_point}")
    ports = _free_loopback_ports(5)
    ident_path = tmp_path / f"cleanup-{failure_point}.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "4,5,6,7")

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
                "--model-path", str(model),
                "--host", "127.0.0.1",
                "--proxy-port", str(ports[0]),
                "--prefill-port", str(ports[1]),
                "--decode-port", str(ports[2]),
                "--prefill-kv-port", str(ports[3]),
                "--decode-kv-port", str(ports[4]),
                "--vllm-ascend-dir", str(src_dir),
                "--image-digest", _TEST_IMAGE_DIGEST,
                "--verify-assets", "none",
                "--ready-timeout-seconds", "12",
                "--identity-output", str(ident_path),
            ]
        )

    assert not ident_path.exists()
    assert len(spawned) == 3
    assert all(p.poll() is not None for p in spawned)
    if os.name != "nt":
        for port in ports[:3]:
            assert not launcher._port_is_listening("127.0.0.1", port)
    if session_urls:
        assert not launcher._port_is_listening("127.0.0.1", _url_port(session_urls[0]))


def _wait_for_pid_file(pid_file, *, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            raw = pid_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            raw = ""
        if raw:
            return int(raw)
        time.sleep(0.02)
    assert pid_file.exists()
    return int(pid_file.read_text(encoding="utf-8").strip())


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup check")
def test_terminate_and_reap_reaps_posix_grandchild_worker(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    pid_tmp = tmp_path / "grandchild.pid.tmp"
    parent_code = (
        "import os, pathlib, subprocess, sys, time; "
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"tmp = pathlib.Path({str(pid_tmp)!r}); "
        "tmp.write_text(str(gc.pid), encoding='utf-8'); "
        f"os.replace(tmp, {str(pid_file)!r}); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", parent_code],
        start_new_session=True,
    )
    grandchild_pid = None
    try:
        grandchild_pid = _wait_for_pid_file(pid_file)
        launcher._terminate_and_reap(proc, timeout=5.0)
        assert proc.poll() is not None
        wait_deadline = time.monotonic() + 5.0
        alive = True
        while time.monotonic() < wait_deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive
    finally:
        launcher._terminate_and_reap(proc, timeout=2.0)
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except OSError:
                pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group escalation checks")
@pytest.mark.parametrize("leader_exited_before_cleanup", [False, True])
def test_terminate_and_reap_escalates_sigkill_for_lingering_worker_after_leader_exit(
    tmp_path, leader_exited_before_cleanup
):
    pid_file = tmp_path / "stubborn-worker.pid"
    pid_tmp = tmp_path / "stubborn-worker.pid.tmp"
    worker_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"tmp = pathlib.Path({str(pid_tmp)!r}); "
        "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
        f"os.replace(tmp, {str(pid_file)!r}); "
        "time.sleep(60)"
    )
    if leader_exited_before_cleanup:
        leader_code = (
            "import subprocess, sys; "
            f"subprocess.Popen([sys.executable, '-c', {worker_code!r}])"
        )
    else:
        leader_code = (
            "import signal, subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', {worker_code!r}]); "
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
            "time.sleep(60)"
        )
    proc = subprocess.Popen(
        [sys.executable, "-c", leader_code],
        start_new_session=True,
    )
    grandchild_pid = None
    try:
        grandchild_pid = _wait_for_pid_file(pid_file)
        if leader_exited_before_cleanup:
            proc.wait(timeout=5.0)
            assert proc.poll() is not None
        assert _pid_alive(grandchild_pid)

        launcher._terminate_and_reap(proc, timeout=0.25, kill_timeout=2.0)

        assert proc.poll() is not None
        assert not _pid_alive(grandchild_pid)
        assert not launcher._pgroup_exists(proc.pid)
    finally:
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait(timeout=5.0)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup failure check")
def test_terminate_and_reap_raises_when_process_group_cannot_be_confirmed_empty(monkeypatch):
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        start_new_session=True,
    )
    real_pgroup_exists = launcher._pgroup_exists
    try:
        monkeypatch.setattr(launcher, "_pgroup_exists", lambda _pgid: True)
        with pytest.raises(RuntimeError, match="Failed to confirm cleanup"):
            launcher._terminate_and_reap(proc, timeout=0.05, kill_timeout=0.05)
    finally:
        monkeypatch.setattr(launcher, "_pgroup_exists", real_pgroup_exists)
        launcher._terminate_and_reap(proc, timeout=0.5, kill_timeout=1.0)


@pytest.mark.parametrize("hc_mode", ["503", "missing_decode"])
def test_live_1p1d_launch_rejects_unhealthy_proxy_healthcheck(tmp_path, hc_mode):
    plan = _prepare_synthetic(tmp_path, name=f"bad-hc-{hc_mode}")
    model = tmp_path / "model"
    model.mkdir()
    src_dir = _make_vllm_ascend_dir(tmp_path, f"hc-src-{hc_mode}")
    ports = _free_loopback_ports(5)
    ident_path = tmp_path / "no-hc-ident.json"
    bin_dir = _install_mock_vllm(tmp_path, _MOCK_VLLM_PD_SCRIPT)
    env = dict(os.environ)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["ASCEND_VISIBLE_DEVICES"] = "4,5,6,7"
    env["MOCK_PROXY_HEALTHCHECK_MODE"] = hc_mode
    rc = subprocess.run(
        [
            sys.executable,
            str(plan / "baseline.py"),
            "--model-path", str(model),
            "--host", "127.0.0.1",
            "--proxy-port", str(ports[0]),
            "--prefill-port", str(ports[1]),
            "--decode-port", str(ports[2]),
            "--prefill-kv-port", str(ports[3]),
            "--decode-kv-port", str(ports[4]),
            "--vllm-ascend-dir", str(src_dir),
            "--image-digest", _TEST_IMAGE_DIGEST,
            "--verify-assets", "none",
            "--ready-timeout-seconds", "1.5",
            "--identity-output", str(ident_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert rc.returncode != 0
    assert not ident_path.exists()
    if os.name != "nt":
        for port in ports[:3]:
            assert not launcher._port_is_listening("127.0.0.1", port)


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "missing_decode",
        "bad_port",
        "same_port_different_host",
        "same_port_different_scheme",
        "trial_endpoint_different_host",
    ],
)
def test_assess_rejects_missing_or_unhealthy_proxy_healthcheck_as_inconclusive(
    comparison, tmp_path, defect
):
    plan, base, cand, bi, ci = comparison
    ci_copy = tmp_path / f"ci-hc-{defect}.json"
    c_copy = tmp_path / f"cand-hc-{defect}"
    shutil.copyfile(ci, ci_copy)
    shutil.copytree(cand, c_copy)
    ci_data = qwen4_pd.read(ci_copy)
    proxy_port = ci_data["proxy_port"]
    c_doc = qwen4_pd.read(c_copy / "result.json")
    if defect == "missing":
        ci_data["readiness"]["proxy"].pop("healthcheck", None)
    elif defect == "missing_decode":
        ci_data["readiness"]["proxy"]["healthcheck"]["decode_instances"] = 0
    elif defect == "bad_port":
        ci_data["readiness"]["proxy"]["healthcheck"]["healthcheck_url"] = (
            "http://127.0.0.1:9999/healthcheck"
        )
    elif defect == "same_port_different_host":
        ci_data["readiness"]["proxy"]["healthcheck"]["healthcheck_url"] = (
            f"http://127.0.0.2:{proxy_port}/healthcheck"
        )
    elif defect == "same_port_different_scheme":
        ci_data["readiness"]["proxy"]["healthcheck"]["healthcheck_url"] = (
            f"https://127.0.0.1:{proxy_port}/healthcheck"
        )
    elif defect == "trial_endpoint_different_host":
        c_doc["endpoint_readiness"]["proxy"]["healthcheck"]["healthcheck_url"] = (
            f"http://127.0.0.2:{proxy_port}/healthcheck"
        )
    qwen4_pd.write(ci_copy, ci_data)
    c_doc["service_identity_sha256"] = qwen4_pd.sha(ci_copy.read_bytes())
    qwen4_pd.write(c_copy / "result.json", c_doc)
    report = qwen4_pd.assess(
        plan, base, c_copy, baseline_identity=bi, candidate_identity=ci_copy
    )
    assert report["verdict"] == "INCONCLUSIVE"
    assert report["speedup"] is None
    assert any("/healthcheck" in r for r in report["reasons"])


def test_inferencex_p90_interactivity_itl_p99_and_e2e_p95_metrics():
    records = [
        {
            "success": True,
            "first_token_ns": 1_000_000_000,
            "last_token_ns": 2_000_000_000,
            "usage": {"prompt_tokens": 4096, "completion_tokens": 1024},
            "ttft_ms": 200.0 + i * 10.0,
            "tpot_ms": 15.0 + i * 0.5,
            "chunk_itl_median_ms": 0.02,
            "chunk_itl_p99_ms": 30.0 + i * 2.0,
            "e2e_ms": 15500.0 + i * 500.0,
            "repetition_ratio": 0.05,
            "cached_tokens": 0,
        }
        for i in range(10)
    ]
    m = qwen4_pd.summarize_throughput_cohort(
        records, wall_seconds=18.0, decode_devices=2, total_devices=4
    )
    assert m is not None
    expected_p90 = qwen4_pd.percentile([r["tpot_ms"] for r in records], 90.0)
    assert m["tpot_p90_ms"] == pytest.approx(expected_p90)
    assert m["p90_interactivity_tok_per_s"] == pytest.approx(1000.0 / m["tpot_p90_ms"])
    assert m["chunk_itl_p99_ms"] >= 40.0
    assert m["e2e_p95_ms"] >= 19500.0
    assert m["input_tok_per_s_per_npu"] == pytest.approx((10 * 4096 / 18.0) / 4.0)
    assert m["output_tok_per_s_per_npu"] == pytest.approx((10 * 1024 / 18.0) / 4.0)
    assert m["total_tok_per_s_per_npu"] == pytest.approx((10 * 5120 / 18.0) / 4.0)


def test_npu_power_sampler_parses_board_watts_and_computes_j_per_tok(monkeypatch):
    sample_stdout = (
        "| 0     Ascend910 | OK | 162.5  46  0 / 0 |\n"
        "| 1     Ascend910 | OK | 168.0  47  0 / 0 |\n"
        "| 2     Ascend910 | OK | 155.0  45  0 / 0 |\n"
    )
    assert qwen4_pd.parse_npu_smi_power_w(sample_stdout) == pytest.approx(485.5)
    assert qwen4_pd.parse_npu_smi_power_w(sample_stdout, [0, 1]) == pytest.approx(330.5)
    assert qwen4_pd.parse_npu_smi_power_w(sample_stdout, [7]) is None
    # Partial reading: board 1 missing when [0, 1] requested must fail closed.
    partial_stdout = "| 0     Ascend910 | OK | 162.5  46  0 / 0 |\n"
    assert qwen4_pd.parse_npu_smi_power_w(partial_stdout, [0, 1]) is None
    assert qwen4_pd.parse_npu_smi_power_w(sample_stdout, [0, 7]) is None

    sampler = qwen4_pd._NpuPowerSampler(
        npu_ids=[0, 1], expected_pd_npu_ids=[0, 1], interval_s=0.1
    )
    monkeypatch.setattr(sampler, "_poll_once", lambda: 330.5)
    sampler._samples_w = [320.0, 340.0]
    summary = sampler.stop_and_summarize(
        decode_tok_per_s=660.0,
        wall_input_tok_per_s=1320.0,
        wall_output_tok_per_s=330.0,
        wall_total_tok_per_s=1650.0,
    )
    assert summary["available"] is True
    assert summary["cluster_efficiency_available"] is True
    assert summary["avg_power_w"] == pytest.approx(330.0)
    assert summary["peak_power_w"] == pytest.approx(340.0)
    # Energy uses the cohort wall window (same window the sampler spans), not the
    # shorter decode span: decode rate 660 vs wall output rate 330 -> 330 W / 330 tok/s.
    assert summary["j_per_tok"] == pytest.approx(1.0)
    assert summary["tok_per_mw"] == pytest.approx(1_000_000.0)
    assert summary["tok_per_mw"] == summary["output_tok_per_mw"]
    assert summary["input_tok_per_mw"] == pytest.approx(4_000_000.0)
    assert summary["output_tok_per_mw"] == pytest.approx(1_000_000.0)
    assert summary["total_tok_per_mw"] == pytest.approx(5_000_000.0)

    # All-partial / missing-board sampler records explicit unavailability.
    missing_sampler = qwen4_pd._NpuPowerSampler(
        npu_ids=[0, 1], expected_pd_npu_ids=[0, 1], interval_s=0.1
    )
    missing_sampler._dropped_samples = 3
    unavail = missing_sampler.stop_and_summarize(decode_tok_per_s=660.0)
    assert unavail["available"] is False
    assert unavail["cluster_efficiency_available"] is False
    assert unavail["samples"] == 0
    assert unavail["dropped_samples"] == 3
    assert "incomplete_requested_npu_ids" in unavail["unavailable_reason"]


def test_npu_power_coverage_rejects_partial_wrong_and_unproven_pd_boards():
    hdr = (
        "| NPU   Name        | Health | Power(W)  Temp(C)  Hugepages-Usage(page) |\n"
        "| Chip  Phy-ID      | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |\n"
    )
    a2_stdout = hdr + (
        "| 0     910B4       | OK     | 162.5     46       0 / 0                 |\n"
        "| 0     0           | 0000:C1:00.0 | 0   0 / 0    1000 / 32768          |\n"
        "| 1     910B4       | OK     | 168.0     47       0 / 0                 |\n"
        "| 0     1           | 0000:C2:00.0 | 0   0 / 0    1000 / 32768          |\n"
        "| 2     910B4       | OK     | 155.0     45       0 / 0                 |\n"
        "| 0     2           | 0000:C3:00.0 | 0   0 / 0    1000 / 32768          |\n"
        "| 3     910B4       | OK     | 150.0     44       0 / 0                 |\n"
        "| 0     3           | 0000:C4:00.0 | 0   0 / 0    1000 / 32768          |\n"
    )
    a3_stdout = hdr + (
        "| 0     910_9391    | OK     | 340.0     46       0 / 0                 |\n"
        "| 0     0           | 0000:9D:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 0     910_9391    | OK     | -         49       0 / 0                 |\n"
        "| 1     1           | 0000:9F:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1     910_9391    | OK     | 165.0     45       0 / 0                 |\n"
        "| 0     2           | 0000:99:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1     910_9391    | OK     | -         48       0 / 0                 |\n"
        "| 1     3           | 0000:9B:00.0 | 0   0 / 0    1000 / 65536          |\n"
    )
    # Non-sequential Phy-ID assignment: board 0 owns Phy-IDs 2,3; board 1 owns Phy-IDs 0,1.
    a3_nonseq_stdout = hdr + (
        "| 0     910_9391    | OK     | 340.0     46       0 / 0                 |\n"
        "| 0     2           | 0000:9D:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1     3           | 0000:9F:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1     910_9391    | OK     | 165.0     45       0 / 0                 |\n"
        "| 0     0           | 0000:99:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1     1           | 0000:9B:00.0 | 0   0 / 0    1000 / 65536          |\n"
    )
    # Multi-chip output lacking Phy-ID column must fail closed rather than guessing dev // 2.
    a3_no_phy_stdout = (
        "| NPU   Name        | Health | Power(W)  Temp(C)  Hugepages-Usage(page) |\n"
        "| Chip              | Bus-Id | AICore(%) Memory-Usage(MB) HBM-Usage(MB) |\n"
        "| 0     910_9391    | OK     | 340.0     46       0 / 0                 |\n"
        "| 0                 | 0000:9D:00.0 | 0   0 / 0    1000 / 65536          |\n"
        "| 1                 | 0000:9F:00.0 | 0   0 / 0    1000 / 65536          |\n"
    )
    ident_a2 = {
        "bind_host": "127.0.0.1",
        "prefill_devices": 1,
        "decode_devices": 1,
        "prefill_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "0"},
        "decode_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "1"},
    }
    boards, reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_a2, endpoint_host="127.0.0.1", npu_smi_stdout=a2_stdout, collector_env={},
        logical_to_phy={"prefill": {0: 0}, "decode": {1: 1}},
    )
    assert boards == [0, 1] and reason is None

    # A3 dual-die board: Phy-IDs 0 and 1 share physical NPU board 0.
    ident_a3 = {
        "bind_host": "127.0.0.1",
        "prefill_devices": 1,
        "decode_devices": 1,
        "prefill_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "0"},
        "decode_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "1"},
    }
    a3_boards, a3_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_a3, endpoint_host="127.0.0.1", npu_smi_stdout=a3_stdout, collector_env={},
        logical_to_phy={"prefill": {0: 0}, "decode": {1: 1}},
    )
    assert a3_boards == [0] and a3_reason is None

    # ASCEND_RT_VISIBLE_DEVICES holds logical IDs. Even when their numbers overlap
    # the npu-smi Phy-ID range, only the verified per-role map may decide the boards.
    mapped_boards, mapped_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_a3,
        endpoint_host="127.0.0.1",
        npu_smi_stdout=a3_stdout,
        collector_env={},
        logical_to_phy={"prefill": {0: 2}, "decode": {1: 3}},
    )
    assert mapped_boards == [1] and mapped_reason is None
    unmapped_boards, unmapped_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_a3,
        endpoint_host="127.0.0.1",
        npu_smi_stdout=a3_stdout,
        collector_env={},
    )
    assert (
        unmapped_boards is None
        and unmapped_reason == "logical_to_phy_mapping_unavailable"
    )

    # Non-sequential Phy-IDs: Phy-IDs 2,3 belong to board 0 (not board 1 from 2 // 2).
    ident_nonseq = {
        "bind_host": "127.0.0.1",
        "prefill_devices": 1,
        "decode_devices": 1,
        "prefill_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "2"},
        "decode_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "3"},
    }
    ns_boards, ns_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_nonseq, endpoint_host="127.0.0.1", npu_smi_stdout=a3_nonseq_stdout, collector_env={},
        logical_to_phy={"prefill": {2: 2}, "decode": {3: 3}},
    )
    assert ns_boards == [0] and ns_reason is None
    assert qwen4_pd.parse_npu_smi_power_w(a3_nonseq_stdout, ns_boards) == pytest.approx(340.0)

    # Missing Phy-ID on multi-chip board fails closed instead of row-index guessing.
    amb_boards, amb_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        ident_a3, endpoint_host="127.0.0.1", npu_smi_stdout=a3_no_phy_stdout, collector_env={},
        logical_to_phy={"prefill": {0: 0}, "decode": {1: 1}},
    )
    assert amb_boards is None and amb_reason == "npu_smi_phy_id_mapping_ambiguous"

    # Remote service host cannot prove local npu-smi coverage.
    rem_boards, rem_reason = qwen4_pd.resolve_bound_pd_npu_boards(
        {**ident_a2, "bind_host": "192.0.2.10"},
        endpoint_host="192.0.2.10",
        npu_smi_stdout=a2_stdout,
        collector_env={},
        logical_to_phy={"prefill": {0: 0}, "decode": {1: 1}},
    )
    assert rem_boards is None and rem_reason == "non_local_service_host"

    # Under-specified --power-npu-ids (only P board [0] when bound P+D is [0, 1]):
    # keeps local measured watts separately, never publishes cluster J/tok or tok/MW.
    p_only = qwen4_pd._NpuPowerSampler(npu_ids=[0], expected_pd_npu_ids=[0, 1], interval_s=0.1)
    p_only._samples_w = [162.5]
    p_only_sum = p_only.stop_and_summarize(decode_tok_per_s=660.0, wall_total_tok_per_s=1650.0)
    assert p_only_sum["available"] is False
    assert p_only_sum["cluster_efficiency_available"] is False
    assert p_only_sum["measured_avg_power_w"] == pytest.approx(162.5)
    assert p_only_sum["j_per_tok"] is None
    assert p_only_sum["tok_per_mw"] is None
    assert p_only_sum["total_tok_per_mw"] is None
    assert p_only_sum["unavailable_reason"] == "power_npu_ids_mismatch_bound_pd_boards"

    # Wrong board set ([0, 2] when bound P+D is [0, 1]) also blocks cluster efficiency.
    wrong_boards = qwen4_pd._NpuPowerSampler(
        npu_ids=[0, 2], expected_pd_npu_ids=[0, 1], interval_s=0.1
    )
    wrong_boards._samples_w = [317.5]
    wrong_sum = wrong_boards.stop_and_summarize(decode_tok_per_s=660.0)
    assert wrong_sum["available"] is False
    assert wrong_sum["cluster_efficiency_available"] is False
    assert wrong_sum["j_per_tok"] is None
    assert wrong_sum["unavailable_reason"] == "power_npu_ids_mismatch_bound_pd_boards"

    # Omitting --power-npu-ids on a multi-board host auto-scopes strictly to bound [0, 1],
    # never including unrelated tenant boards 2 and 3.
    unscoped = qwen4_pd._NpuPowerSampler(npu_ids=None, expected_pd_npu_ids=[0, 1], interval_s=0.1)
    assert unscoped._sample_npu_ids == [0, 1]
    assert qwen4_pd.parse_npu_smi_power_w(
        a2_stdout, unscoped._sample_npu_ids
    ) == pytest.approx(330.5)

    # Unproven coverage (e.g. remote host) fails closed without publishing cluster efficiency.
    unproven = qwen4_pd._NpuPowerSampler(
        npu_ids=None, expected_pd_npu_ids=None, coverage_unavailable_reason="non_local_service_host"
    )
    unproven._samples_w = [635.5]
    unproven_sum = unproven.stop_and_summarize(decode_tok_per_s=660.0)
    assert unproven_sum["available"] is False
    assert unproven_sum["cluster_efficiency_available"] is False
    assert unproven_sum["measured_avg_power_w"] == pytest.approx(635.5)
    assert unproven_sum["j_per_tok"] is None
    assert unproven_sum["unavailable_reason"] == "non_local_service_host"

    # End-to-end _aggregate_arm must also withhold cluster efficiency when a trial
    # recorded complete local watts on an under-specified (P-only) board subset.
    dummy_row = {
        "success": True, "needle_matched": True, "usage": {"prompt_tokens": 1320},
        "ttft_ms": 50.0, "tpot_ms": 10.0, "chunk_itl_median_ms": 10.0,
        "chunk_itl_p99_ms": 12.0, "e2e_ms": 200.0, "repetition_ratio": 0.0,
        "cached_tokens": 0,
    }
    doc = {
        "quality_probe": {"requests": [dummy_row]},
        "cohorts": [{
            "concurrency": 1,
            "requests": [dummy_row],
            "metrics": {
                "decode_output_tok_per_s": 660.0,
                "wall_input_tok_per_s": 1320.0,
                "wall_output_tok_per_s": 330.0,
                "wall_total_tok_per_s": 1650.0,
                "total_prompt_tokens": 1320,
                "wall_seconds": 1.0,
            },
            "power_metrics": p_only_sum,
        }],
    }
    _, agg = qwen4_pd._aggregate_arm([doc], decode_devices=1, total_devices=2)
    pm = agg[1]["power_metrics"]
    assert pm["available"] is False
    assert pm["cluster_efficiency_available"] is False
    assert pm["j_per_tok"] is None
    assert pm["tok_per_mw"] is None
    assert pm["measured_avg_power_w"] == pytest.approx(162.5)
    assert "power_npu_ids_mismatch_bound_pd_boards" in pm["unavailable_reason"]


def test_throughput_writes_follow_dispatch_power_stop_and_scrapes(tmp_path, monkeypatch):
    # Four requests on two workers force a second wave of dispatches.
    plan = _prepare_synthetic(tmp_path, name="pwr-window", requests_per_concurrency=4)
    trial = tmp_path / "trial-pwr"
    src = _make_vllm_ascend_dir(tmp_path, "vllm-pwr", "v = 1\n")
    events: list[str] = []
    orig_scrape = qwen4_pd._scrape_role_metrics
    orig_stop = qwen4_pd._NpuPowerSampler.stop
    orig_req = qwen4_pd._request
    orig_write = qwen4_pd.write

    def _traced_write(path, data):
        if path.stem.startswith("c2-r"):
            events.append("write")
        orig_write(path, data)

    def _traced_scrape(url, timeout):
        events.append("scrape")
        return orig_scrape(url, timeout)

    def _traced_req(*args, **kwargs):
        if kwargs.get("phase") == "throughput":
            events.append("cohort_req")
        return orig_req(*args, **kwargs)

    def _traced_stop(self):
        events.append("power_stop")
        return orig_stop(self)

    monkeypatch.setattr(qwen4_pd, "_scrape_role_metrics", _traced_scrape)
    monkeypatch.setattr(qwen4_pd, "_request", _traced_req)
    monkeypatch.setattr(qwen4_pd, "write", _traced_write)
    monkeypatch.setattr(qwen4_pd._NpuPowerSampler, "stop", _traced_stop)
    monkeypatch.setattr(qwen4_pd._NpuPowerSampler, "_poll_once", lambda self: 320.0)
    with pd_stack_service() as stack:
        ident = _write_identity(
            plan, tmp_path, "id-pwr.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=src,
        )
        _collect_live(
            plan, trial, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="pwr-win-1",
            sample_npu_power=True,
        )
    stop_idx = events.index("power_stop")
    last_req_idx = max(i for i, e in enumerate(events) if e == "cohort_req")
    assert stop_idx > last_req_idx
    assert events[stop_idx + 1 : stop_idx + 3] == ["scrape", "scrape"]
    assert events.count("cohort_req") == events.count("write") == 4
    assert events.index("write") > stop_idx + 2
    cohort, = qwen4_pd.read(trial / "result.json")["cohorts"]
    for row in cohort["requests"]:
        assert qwen4_pd.read(trial / (row["id"] + ".json")) == row


def test_post_cohort_scrape_error_preserves_throughput_records(tmp_path, monkeypatch):
    original = qwen4_pd._scrape_role_metrics
    scrapes = 0

    def fail_after_cohort(url, timeout):
        nonlocal scrapes
        scrapes += 1
        # Two roles before and after the quality probe, then two before throughput.
        if scrapes == 7:
            raise ValueError("post-cohort scrape failed")
        return original(url, timeout)

    monkeypatch.setattr(qwen4_pd, "_scrape_role_metrics", fail_after_cohort)
    with pytest.raises(ValueError, match="post-cohort scrape failed"):
        _comparison(tmp_path)
    for name in ("c2-r0", "c2-r1"):
        row = qwen4_pd.read(tmp_path / "baseline" / (name + ".json"))
        assert row["id"] == name


def test_throughput_write_error_prevents_success(tmp_path, monkeypatch):
    original = qwen4_pd.write

    def fail_last_write(path, data):
        if path.stem == "c2-r1":
            raise OSError("throughput record write failed")
        original(path, data)

    monkeypatch.setattr(qwen4_pd, "write", fail_last_write)
    with pytest.raises(OSError, match="throughput record write failed"):
        _comparison(tmp_path)
    assert qwen4_pd.read(tmp_path / "baseline" / "result.json")["status"] != "collected"


def test_collector_hash_tracks_running_code_with_an_older_plan(tmp_path):
    plan = _prepare_synthetic(tmp_path)
    # Simulate a self-consistent plan made by a different collector revision.
    archived = plan / "benchmark.py"
    archived.write_bytes(archived.read_bytes() + b"\n# archived revision\n")
    policy = qwen4_pd.read(plan / "policy.json")
    policy["evaluator_sha256"] = qwen4_pd.sha(archived.read_bytes())
    qwen4_pd.write(plan / "policy.json", policy)

    with pd_stack_service() as stack:
        ident = _write_identity(
            plan, tmp_path, "identity.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        doc = _collect_live(
            plan, tmp_path / "trial", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="collector-version",
        )
    assert doc["collector_sha256"] == qwen4_pd.sha(Path(qwen4_pd.__file__).read_bytes())
    assert doc["collector_sha256"] != policy["evaluator_sha256"]


def test_verify_trial_rejects_tampered_power_metrics(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="pwr-verify")
    trial = tmp_path / "trial-v"
    src = _make_vllm_ascend_dir(tmp_path, "vllm-v", "v = 1\n")
    with pd_stack_service() as stack:
        ident = _write_identity(
            plan, tmp_path, "id-v.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=src,
        )
        _collect_live(
            plan, trial, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="pwr-v-1",
        )
    policy, workload, policy_hash = qwen4_pd.load_prepared(plan)
    res_path = trial / "result.json"
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    cm = doc["cohorts"][0]["metrics"]
    avg_w = 320.0
    valid_pm = {
        "available": True,
        "cluster_efficiency_available": True,
        "npu_ids": [0, 1],
        "expected_pd_npu_ids": [0, 1],
        "samples": 5,
        "dropped_samples": 0,
        "avg_power_w": avg_w,
        "peak_power_w": 340.0,
        "j_per_tok": avg_w / cm["wall_output_tok_per_s"],
        "tok_per_mw": cm["wall_output_tok_per_s"] * 1e6 / avg_w,
        "input_tok_per_mw": cm["wall_input_tok_per_s"] * 1e6 / avg_w,
        "output_tok_per_mw": cm["wall_output_tok_per_s"] * 1e6 / avg_w,
        "total_tok_per_mw": cm["wall_total_tok_per_s"] * 1e6 / avg_w,
    }
    doc["cohorts"][0]["power_metrics"] = dict(valid_pm)
    res_path.write_text(json.dumps(doc), encoding="utf-8")
    qwen4_pd._verify_trial(
        trial,
        policy,
        workload,
        policy_hash,
        decode_devices=2,
        total_devices=4,
        expected_pd_npu_ids=[0, 1],
    )

    for bad_patch, match in (
        ({"j_per_tok": 0.001}, "j_per_tok arithmetic mismatch"),
        ({"peak_power_w": 300.0}, "Invalid avg_power_w/peak_power_w"),
        ({"npu_ids": [0]}, "verified P\\+D board set"),
        ({"npu_ids": [0], "expected_pd_npu_ids": [0]}, "P\\+D board set"),
        (
            {
                "available": False,
                "cluster_efficiency_available": False,
                "unavailable_reason": "partial",
                "avg_power_w": None,
                "peak_power_w": None,
                "tok_per_mw": None,
                "input_tok_per_mw": None,
                "output_tok_per_mw": None,
                "total_tok_per_mw": None,
                "j_per_tok": 0.5,
            },
            "must not publish j_per_tok",
        ),
    ):
        tampered = json.loads(json.dumps(doc))
        tampered["cohorts"][0]["power_metrics"].update(bad_patch)
        res_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            qwen4_pd._verify_trial(
                trial,
                policy,
                workload,
                policy_hash,
                decode_devices=2,
                total_devices=4,
                expected_pd_npu_ids=[0, 1],
            )


def test_verify_trial_requires_identity_derived_board_set(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="pwr-identity")
    trial = tmp_path / "trial-id"
    src = _make_vllm_ascend_dir(tmp_path, "vllm-id", "v = 1\n")
    with pd_stack_service() as stack:
        ident = _write_identity(
            plan,
            tmp_path,
            "id-pwr-identity.json",
            proxy_port=stack["proxy_port"],
            prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
            vllm_ascend_dir=src,
        )
        _collect_live(
            plan,
            trial,
            endpoint=stack["proxy_url"],
            model="Qwen4-35B-A3B",
            timeout=5,
            service_identity=ident,
            trial_nonce="pwr-identity-1",
        )
    policy, workload, policy_hash = qwen4_pd.load_prepared(plan)
    res_path = trial / "result.json"
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    cm = doc["cohorts"][0]["metrics"]
    avg_w = 320.0
    doc["cohorts"][0]["power_metrics"] = {
        "available": True,
        "cluster_efficiency_available": True,
        "npu_ids": [0, 1],
        "expected_pd_npu_ids": [0, 1],
        "samples": 5,
        "dropped_samples": 0,
        "avg_power_w": avg_w,
        "peak_power_w": 340.0,
        "j_per_tok": avg_w / cm["wall_output_tok_per_s"],
        "tok_per_mw": cm["wall_output_tok_per_s"] * 1e6 / avg_w,
        "input_tok_per_mw": cm["wall_input_tok_per_s"] * 1e6 / avg_w,
        "output_tok_per_mw": cm["wall_output_tok_per_s"] * 1e6 / avg_w,
        "total_tok_per_mw": cm["wall_total_tok_per_s"] * 1e6 / avg_w,
    }
    res_path.write_text(json.dumps(doc), encoding="utf-8")
    without_receipt = qwen4_pd._verify_trial(
        trial, policy, workload, policy_hash, decode_devices=2, total_devices=4
    )
    withheld = without_receipt["cohorts"][0]["power_metrics"]
    assert withheld["available"] is False
    assert withheld["cluster_efficiency_available"] is False
    assert withheld["j_per_tok"] is None
    assert "receipt" in withheld["unavailable_reason"]
    assert without_receipt["cohorts"][0]["metrics"] == doc["cohorts"][0]["metrics"]


def test_collection_topology_receipt_enables_offline_power_verification(tmp_path, monkeypatch):
    plan = _prepare_synthetic(tmp_path, name="pwr-receipt")
    trial = tmp_path / "trial-receipt"
    src = _make_vllm_ascend_dir(tmp_path, "vllm-receipt", "v = 1\n")
    topology = (
        "| NPU Name | Health | Power(W) |\n"
        "| Chip Phy-ID | Bus-Id | AICore(%) |\n"
        "| 0 910B4 | OK | 162.5 |\n"
        "| 0 0 | 0000:C1:00.0 | 0 |\n"
        "| 1 910B4 | OK | 168.0 |\n"
        "| 0 1 | 0000:C2:00.0 | 0 |\n"
        "| 2 910B4 | OK | 155.0 |\n"
        "| 0 2 | 0000:C3:00.0 | 0 |\n"
        "| 3 910B4 | OK | 150.0 |\n"
        "| 0 3 | 0000:C4:00.0 | 0 |\n"
    )
    monkeypatch.setattr(qwen4_pd, "_probe_local_npu_smi_topology", lambda: topology)
    monkeypatch.setattr(
        qwen4_pd,
        "_probe_role_logical_to_phy_maps",
        lambda _ident: (
            {"prefill": {0: 0, 1: 1}, "decode": {2: 2, 3: 3}},
            None,
        ),
    )
    monkeypatch.setattr(qwen4_pd._NpuPowerSampler, "_poll_once", lambda self: 320.0)
    with pd_stack_service() as stack:
        ident_path = _write_identity(
            plan,
            tmp_path,
            "id-pwr-receipt.json",
            proxy_port=stack["proxy_port"],
            prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
            vllm_ascend_dir=src,
        )
        _collect_live(
            plan,
            trial,
            endpoint=stack["proxy_url"],
            model="Qwen4-35B-A3B",
            timeout=5,
            service_identity=ident_path,
            trial_nonce="pwr-receipt-1",
            sample_npu_power=True,
        )
    res_path = trial / "result.json"
    doc = json.loads(res_path.read_text(encoding="utf-8"))
    receipt = doc["power_topology_receipt"]
    assert receipt["npu_smi_stdout"] == topology
    assert receipt["identity_sha256"] == doc["service_identity_sha256"]
    assert receipt["trial_nonce"] == doc["trial_nonce"]
    assert receipt["expected_pd_npu_ids"] == [0, 1, 2, 3]
    assert receipt["logical_to_phy"] == {
        "prefill": {"0": 0, "1": 1},
        "decode": {"2": 2, "3": 3},
    }
    assert receipt["logical_to_phy_source"] == "aclrtGetPhyDevIdByLogicDevId"
    assert receipt["logical_to_phy_detail"]["prefill"] == [
        {"visible_index": 0, "env_value": 0, "phy_id": 0},
        {"visible_index": 1, "env_value": 1, "phy_id": 1},
    ]
    assert doc["cohorts"][0]["power_metrics"]["available"] is True
    policy, workload, policy_hash = qwen4_pd.load_prepared(plan)
    ident = json.loads(ident_path.read_text(encoding="utf-8"))

    def _forbidden_probe():
        raise AssertionError("verification must not probe the verifying host's npu-smi")

    monkeypatch.setattr(qwen4_pd, "_probe_local_npu_smi_topology", _forbidden_probe)
    verified = qwen4_pd._verify_trial(
        trial,
        policy,
        workload,
        policy_hash,
        decode_devices=2,
        total_devices=4,
        verified_identity=ident,
    )
    assert verified["cohorts"][0]["power_metrics"]["available"] is True

    doc["power_topology_receipt"].pop("logical_to_phy")
    res_path.write_text(json.dumps(doc), encoding="utf-8")
    no_map = qwen4_pd._verify_trial(
        trial,
        policy,
        workload,
        policy_hash,
        decode_devices=2,
        total_devices=4,
        verified_identity=ident,
    )
    assert no_map["cohorts"][0]["metrics"] == doc["cohorts"][0]["metrics"]
    assert no_map["cohorts"][0]["power_metrics"]["available"] is False

    doc.pop("power_topology_receipt")
    res_path.write_text(json.dumps(doc), encoding="utf-8")
    without_receipt = qwen4_pd._verify_trial(
        trial,
        policy,
        workload,
        policy_hash,
        decode_devices=2,
        total_devices=4,
        verified_identity=ident,
    )
    assert without_receipt["cohorts"][0]["metrics"] == doc["cohorts"][0]["metrics"]
    withheld = without_receipt["cohorts"][0]["power_metrics"]
    assert withheld["available"] is False
    assert withheld["cluster_efficiency_available"] is False
    assert withheld["j_per_tok"] is None
    assert "receipt" in withheld["unavailable_reason"]


def test_acl_probe_uses_visible_indices_not_raw_env_ids(monkeypatch):
    ident = {
        "prefill_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "2,3"},
        "decode_env_overrides": {"ASCEND_RT_VISIBLE_DEVICES": "6,7"},
    }
    captured = {}

    class _Proc:
        returncode = 0
        stdout = '{"0": 101, "1": 103}'
        stderr = ""

    def _run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return _Proc()

    # A collector-level visibility variable must not shadow the role's override.
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ASCEND_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(qwen4_pd.subprocess, "run", _run)
    mapping, reason = qwen4_pd._probe_role_logical_to_phy_map(ident, "prefill")
    assert reason is None
    # 2 and 3 are env values, but the ACL call takes the renumbered visible
    # indices 0 and 1 (mapped to their respective Phy-IDs by the probe).
    assert mapping == {2: 101, 3: 103}
    assert captured["cmd"][3:] == ["2"]
    assert captured["env"]["ASCEND_RT_VISIBLE_DEVICES"] == "2,3"
    assert "ASCEND_VISIBLE_DEVICES" not in captured["env"]


def test_npu_smi_timeout_is_unavailable_not_fatal(monkeypatch):
    import subprocess

    def _timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["npu-smi", "info"], timeout=3.0)

    monkeypatch.setattr(qwen4_pd.subprocess, "run", _timeout)
    sampler = qwen4_pd._NpuPowerSampler(npu_ids=[0], expected_pd_npu_ids=[0], interval_s=0.1)
    assert sampler._poll_once() is None
    assert qwen4_pd._probe_local_npu_smi_topology() is None


def test_a2_assess_reports_six_metric_cluster_telemetry_and_a3_stays_reserved(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="a2-6m", profile="a2")
    base, cand = tmp_path / "base-a2", tmp_path / "cand-a2"
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base-a2", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand-a2", "v = 2\n")
    with pd_stack_service() as stack:
        bi = _write_identity(
            plan, tmp_path, "bi-a2.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=base_src,
            profile="a2",
        )
        ci = _write_identity(
            plan, tmp_path, "ci-a2.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=cand_src,
            profile="a2", git_dirty=True,
        )
        _collect_live(
            plan, base, endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=bi, trial_nonce="a2-b1",
        )
    _set_trial_timings(base, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    shutil.copytree(base, cand)
    _rewrite_copied_trial(cand, "a2-c1", ci)
    _set_trial_timings(cand, ttft_ms=48.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)
    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "PASS", report
    assert report["speedup"] == pytest.approx(2.0, rel=1e-2)
    assert report["cases"][0]["candidate"]["p90_interactivity_tok_per_s"] > 100.0
    assert report["cases"][0]["candidate"]["total_tok_per_s_per_npu"] == pytest.approx(
        report["cases"][0]["candidate"]["input_tok_per_s_per_npu"]
        + report["cases"][0]["candidate"]["output_tok_per_s_per_npu"]
    )


def test_qwen4_pd_decode_e2e_acceptance_target_is_50_pct(tmp_path):
    acceptance_path = Path(__file__).resolve().parents[1] / "e2e/qwen4_pd_decode/acceptance.json"
    gates = json.loads(acceptance_path.read_text(encoding="utf-8"))
    assert gates["min_improvement_pct"] == 50
    assert gates["min_needle_recall"] == 1
    assert 0 < gates["min_external_kv_hit_ratio"] <= 1.0
    prepared = _prepare_synthetic(
        tmp_path,
        name="prepared-50pct",
        min_external_kv_hit_ratio=gates["min_external_kv_hit_ratio"],
        gates={
            "min_improvement_pct": gates["min_improvement_pct"],
            "max_tpot_regression_pct": gates["max_tpot_regression_pct"],
            "max_tpot_p95_ms": None,
            "max_ttft_regression_pct": gates["max_ttft_regression_pct"],
            "min_needle_recall": gates["min_needle_recall"],
            "max_repetition_ratio": gates["max_repetition_ratio"],
        },
    )
    policy = json.loads((prepared / "policy.json").read_text(encoding="utf-8"))
    assert policy["gates"]["min_improvement_pct"] == 50.0


def test_a2_decode_profiler_config_fixed_and_source_hash_handles_csrc(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="a2-prof")
    repo = _make_vllm_ascend_dir(tmp_path, "vllm-csrc", "v = 1\n")
    (repo / "csrc/kernels").mkdir(parents=True)
    (repo / "csrc/kernels/fast_decode.cpp").write_text("// v1\n", encoding="utf-8")
    (repo / "csrc/output").mkdir(parents=True)
    (repo / "csrc/output/transient.txt").write_text("ignored\n", encoding="utf-8")
    (repo / "csrc/third_party/catlass").mkdir(parents=True)
    (repo / "csrc/third_party/catlass/h.h").write_text("ignored\n", encoding="utf-8")
    (repo / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    (repo / "cmake").mkdir()
    (repo / "cmake/utils.cmake").write_text("# utils\n", encoding="utf-8")

    h1 = launcher.hash_source_tree(repo)["source_tree_sha256"]
    (repo / "csrc/output/transient.txt").write_text("changed-ignored\n", encoding="utf-8")
    (repo / "csrc/third_party/catlass/h.h").write_text("changed-ignored\n", encoding="utf-8")
    assert launcher.hash_source_tree(repo)["source_tree_sha256"] == h1
    (repo / "csrc/kernels/fast_decode.cpp").write_text("// v2\n", encoding="utf-8")
    assert launcher.hash_source_tree(repo)["source_tree_sha256"] != h1

    commands, _, identity = launcher.build_launch_spec(
        task_root=plan,
        model_path="Eco-Tech/Qwen4-35B-A3B-w4a8",
        host="127.0.0.1",
        proxy_port=18510,
        prefill_port=18511,
        decode_port=18513,
        prefill_kv_port=33610,
        decode_kv_port=33630,
        profile_name="a2",
        vllm_ascend_dir=repo,
        verify_mode="none",
        allow_remote_model=True,
        prefill_extra_serve_args=[],
        decode_extra_serve_args=[],
        base_env={"ASCEND_VISIBLE_DEVICES": "0,1,2,3"},
        image_digest=_TEST_IMAGE_DIGEST,
        dry_run=True,
    )
    assert "--profiler-config" in identity["decode_serve_args"]
    idx = identity["decode_serve_args"].index("--profiler-config") + 1
    assert json.loads(identity["decode_serve_args"][idx])["torch_profiler_dir"] == "{trace_dir}"
    assert "--profiler-config" in commands["decode"]

    with pytest.raises(ValueError, match="fixes decode --profiler-config"):
        launcher.build_launch_spec(
            task_root=plan,
            model_path="Eco-Tech/Qwen4-35B-A3B-w4a8",
            host="127.0.0.1",
            proxy_port=18510,
            prefill_port=18511,
            decode_port=18513,
            prefill_kv_port=33610,
            decode_kv_port=33630,
            profile_name="a2",
            vllm_ascend_dir=repo,
            verify_mode="none",
            allow_remote_model=True,
            prefill_extra_serve_args=[],
            decode_extra_serve_args=["--profiler-config={}"],
            base_env={"ASCEND_VISIBLE_DEVICES": "0,1,2,3"},
            image_digest=_TEST_IMAGE_DIGEST,
            dry_run=True,
        )

    with pytest.raises(ValueError, match="fixes prefill --profiler-config"):
        launcher.build_launch_spec(
            task_root=plan,
            model_path="Eco-Tech/Qwen4-35B-A3B-w4a8",
            host="127.0.0.1",
            proxy_port=18510,
            prefill_port=18511,
            decode_port=18513,
            prefill_kv_port=33610,
            decode_kv_port=33630,
            profile_name="a2",
            vllm_ascend_dir=repo,
            verify_mode="none",
            allow_remote_model=True,
            prefill_extra_serve_args=["--profiler-config={}"],
            decode_extra_serve_args=[],
            base_env={"ASCEND_VISIBLE_DEVICES": "0,1,2,3"},
            image_digest=_TEST_IMAGE_DIGEST,
            dry_run=True,
        )

    child = launcher._child_env(
        {"PATH": "/usr/bin", "VLLM_TORCH_PROFILER_DIR": "/tmp/ambient-trace"},
        {"ASCEND_RT_VISIBLE_DEVICES": "2,3"},
    )
    assert "VLLM_TORCH_PROFILER_DIR" not in child


@pytest.mark.parametrize(
    ("quality_finish_reason", "quality_reasoning_only", "whitespace_only"),
    [
        ("length", False, False),
        ("length", True, False),
        ("stop", True, False),
        ("stop", False, True),
    ],
)
def test_quality_probe_non_stop_or_empty_fails_quality_not_service(
    tmp_path, quality_finish_reason, quality_reasoning_only, whitespace_only
):
    gates = {
        "min_improvement_pct": 10.0,
        "max_tpot_regression_pct": 15.0,
        "max_tpot_p95_ms": None,
        "max_ttft_regression_pct": 15.0,
        "min_needle_recall": 0.0,
        "max_repetition_ratio": 0.35,
    }
    plan = _prepare_synthetic(tmp_path, name="q-nonstop", gates=gates)
    base_src = _make_vllm_ascend_dir(tmp_path, "vllm-base", "v = 1\n")
    cand_src = _make_vllm_ascend_dir(tmp_path, "vllm-cand", "v = 2\n")
    base = tmp_path / "base"
    cand = tmp_path / "cand"

    with pd_stack_service(ttft_delay_s=0.008, itl_delay_s=0.003) as base_stack:
        bi = _write_identity(
            plan, tmp_path, "bi.json",
            proxy_port=base_stack["proxy_port"], prefill_port=base_stack["prefill_port"],
            decode_port=base_stack["decode_port"], vllm_ascend_dir=base_src,
        )
        base_doc = _collect_live(
            plan, base, endpoint=base_stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=bi, trial_nonce="b-clean",
        )
        assert base_doc["status"] == "collected"

    stack_kwargs = {
        "ttft_delay_s": 0.006,
        "itl_delay_s": 0.001,
        "quality_finish_reason": quality_finish_reason,
        "quality_reasoning_only": quality_reasoning_only,
    }
    if whitespace_only:
        stack_kwargs["needle_response"] = lambda _code: "   \n\t   "
    with pd_stack_service(**stack_kwargs) as cand_stack:
        ci = _write_identity(
            plan, tmp_path, "ci.json",
            proxy_port=cand_stack["proxy_port"], prefill_port=cand_stack["prefill_port"],
            decode_port=cand_stack["decode_port"], vllm_ascend_dir=cand_src,
            git_dirty=True,
        )
        cand_doc = _collect_live(
            plan, cand, endpoint=cand_stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ci, trial_nonce="c-nonstop",
        )
        assert cand_doc["status"] == "collected"

    q_rows = cand_doc["quality_probe"]["requests"]
    assert all(r["success"] is True for r in q_rows)
    assert all(r["finish_reason"] == quality_finish_reason for r in q_rows)
    assert all(r["needle_matched"] is False for r in q_rows)
    assert cand_doc["quality_probe"]["metrics"]["needle_recall"] == 0.0

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL", report
    assert report["quality"]["candidate"]["clean_stop_count"] == 0
    assert any("finish_reason='stop'" in reason for reason in report["reasons"])
    _assert_iterative_quality(report, qwen4_pd.load_prepared(plan)[0], False)

    ci_doc = qwen4_pd.read(ci)
    ci_clean = _write_identity(
        plan, tmp_path, "ci-clean.json",
        proxy_port=ci_doc["proxy_port"],
        prefill_port=ci_doc["prefill_port"],
        decode_port=ci_doc["decode_port"],
        vllm_ascend_dir=base_src,
        git_dirty=False,
    )
    bad_base = tmp_path / "bad-base"
    shutil.copytree(cand, bad_base)
    _rewrite_copied_trial(bad_base, "b-nonstop", ci_clean)
    with pytest.raises(ValueError, match="finish_reason='stop'"):
        qwen4_pd.verify_baseline(plan, bad_base, ci_clean)

    bad_base_report = qwen4_pd.assess(
        plan, bad_base, base, baseline_identity=ci_clean, candidate_identity=bi
    )
    assert bad_base_report["verdict"] == "INCONCLUSIVE"
    assert any("finish_reason='stop'" in reason for reason in bad_base_report["reasons"])

    tampered = tmp_path / "tampered"
    shutil.copytree(cand, tampered)
    t_doc = qwen4_pd.read(tampered / "result.json")
    t_row = t_doc["quality_probe"]["requests"][0]
    t_row["needle_matched"] = True
    t_doc["quality_probe"]["metrics"] = qwen4_pd.summarize_quality(
        t_doc["quality_probe"]["requests"]
    )
    qwen4_pd.write(tampered / (t_row["id"] + ".json"), t_row)
    qwen4_pd.write(tampered / "result.json", t_doc)
    tampered_report = qwen4_pd.assess(
        plan, base, tampered, baseline_identity=bi, candidate_identity=ci
    )
    assert tampered_report["verdict"] == "INCONCLUSIVE"
    assert any("Inconsistent needle_matched flag" in r for r in tampered_report["reasons"])

    if quality_reasoning_only:
        blanked = tmp_path / "blanked-reasoning"
        shutil.copytree(cand, blanked)
        b_doc = qwen4_pd.read(blanked / "result.json")
        b_row = b_doc["quality_probe"]["requests"][0]
        assert b_row["output_text"] == ""
        assert b_row["chunk_count"] > 0
        b_row["reasoning_text"] = ""
        qwen4_pd.write(blanked / (b_row["id"] + ".json"), b_row)
        qwen4_pd.write(blanked / "result.json", b_doc)
        blanked_report = qwen4_pd.assess(
            plan, base, blanked, baseline_identity=bi, candidate_identity=ci
        )
        assert blanked_report["verdict"] == "INCONCLUSIVE"
        assert any("Invalid output or finish_reason" in r for r in blanked_report["reasons"])


def test_quality_probe_partial_length_fails_even_when_min_recall_met(tmp_path):
    gates = {
        "min_improvement_pct": 5.0,
        "max_tpot_regression_pct": 15.0,
        "max_tpot_p95_ms": None,
        "max_ttft_regression_pct": 15.0,
        "min_needle_recall": 0.5,
        "max_repetition_ratio": 0.35,
    }
    plan, base, cand, bi, ci = _comparison(tmp_path, gates=gates)
    _set_trial_timings(base, ttft_ms=50.0, tpot_ms=10.0, decode_span_s=2.0, wall_s=2.2)
    _set_trial_timings(cand, ttft_ms=48.0, tpot_ms=9.0, decode_span_s=1.0, wall_s=1.2)
    doc = qwen4_pd.read(cand / "result.json")
    row = doc["quality_probe"]["requests"][0]
    row["finish_reason"] = "length"
    row["needle_matched"] = False
    doc["quality_probe"]["metrics"] = qwen4_pd.summarize_quality(doc["quality_probe"]["requests"])
    qwen4_pd.write(cand / (row["id"] + ".json"), row)
    qwen4_pd.write(cand / "result.json", doc)

    report = qwen4_pd.assess(plan, base, cand, baseline_identity=bi, candidate_identity=ci)
    assert report["verdict"] == "FAIL", report
    assert report["quality"]["candidate"]["needle_recall"] == pytest.approx(5 / 6)
    assert report["quality"]["candidate"]["clean_stop_count"] == 5
    _assert_iterative_quality(report, qwen4_pd.load_prepared(plan)[0], False)


def test_quality_probe_length_preserves_resident_box_without_teardown(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="box-q-length", profile="a2-box")
    repo = _make_vllm_ascend_dir(tmp_path, "box-repo", "v = 1\n")
    model = tmp_path / "model"
    model.mkdir()
    asset = model / "config.json"
    asset_bytes = b'{"model_type":"qwen4"}\n'
    asset.write_bytes(asset_bytes)
    manifest = qwen4_pd.read(plan / "model-assets.json")
    manifest["files"] = [
        {"path": "config.json", "bytes": len(asset_bytes), "sha256": qwen4_pd.sha(asset_bytes)}
    ]
    qwen4_pd.write(plan / "model-assets.json", manifest)
    policy_doc = qwen4_pd.read(plan / "policy.json")
    policy_doc["model_assets_sha256"] = qwen4_pd.sha((plan / "model-assets.json").read_bytes())
    qwen4_pd.write(plan / "policy.json", policy_doc)
    out = tmp_path / "out"
    out.mkdir()
    exit_exc: list[object] = []

    with pd_stack_service(quality_finish_reason="length") as stack:
        base_ident = _write_identity(
            plan, tmp_path, "box-base-ident.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"], vllm_ascend_dir=repo,
            profile="a2-box",
        )
        ident_doc = qwen4_pd.read(base_ident)
        ident_doc["service_lifetime"] = "box"
        ident_doc["proxy_mode"] = "box_pd_proxy"
        ident_doc["proxy_implementation"] = "in_process_pd_proxy"
        ident_doc["box_proxy_sha256"] = "a" * 64
        ident_doc["proxy_concurrency_model"] = "threaded"
        ident_doc["proxy_workers"] = None
        qwen4_pd.write(base_ident, ident_doc)

        class _StandInBox:
            profiling = False

            @contextlib.contextmanager
            def open(self, *_args, **_kwargs):
                try:
                    yield {
                        "endpoint": f"http://127.0.0.1:{stack['proxy_port']}",
                        "pd_side_urls": {
                            "prefill": f"http://127.0.0.1:{stack['prefill_port']}",
                            "decode": f"http://127.0.0.1:{stack['decode_port']}",
                        },
                        "pd_pids": {
                            "prefill": os.getpid(),
                            "decode": os.getpid(),
                            "proxy": os.getpid(),
                        },
                        "started_utc": "2026-01-01T00:00:00Z",
                        "pd_proxy": {
                            "mode": "box_pd_proxy",
                            "implementation": "in_process_pd_proxy",
                            "sha256": "a" * 64,
                            "concurrency_model": "threaded",
                        },
                        "receipt": {"route": "hot_patch", "verdict": "ok"},
                    }
                except BaseException as exc:
                    exit_exc.append(exc)
                    raise
                else:
                    exit_exc.append(None)

        ident_path, rc = qwen4_pd._measure_box(
            _StandInBox(),
            plan,
            repo,
            repo,
            model,
            out,
            reference_identity=base_ident,
            tree="b" * 40,
            proxy_workers=2,
            prefill_devices="0,1",
            decode_devices="2,3",
            tokenizer_path=None,
            max_model_len=None,
            collect_timeout_seconds=10.0,
        )

    assert rc is None
    assert ident_path.is_file()
    assert exit_exc == [None]
    assert (out / "box-receipt.json").is_file()
    collected = qwen4_pd.read(out / "candidate" / "result.json")
    assert collected["status"] == "collected"
    assert collected["quality_probe"]["metrics"]["needle_recall"] == 0.0


def test_quality_probe_non_stop_preserves_fail_closed_controls(tmp_path):
    plan = _prepare_synthetic(tmp_path, name="q-controls")
    with pd_stack_service(quality_finish_reason="other") as stack:
        ident = _write_identity(
            plan, tmp_path, "ident-other.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        doc = _collect_live(
            plan, tmp_path / "trial-other", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="other",
        )
        assert doc["status"] == "request_failure"
        assert "finish_reason" in doc["quality_probe"]["requests"][0]["error_detail"]

    with pd_stack_service(fixed_length_text="   \n  ") as stack:
        ident = _write_identity(
            plan, tmp_path, "ident-empty-tp.json",
            proxy_port=stack["proxy_port"], prefill_port=stack["prefill_port"],
            decode_port=stack["decode_port"],
        )
        doc = _collect_live(
            plan, tmp_path / "trial-empty-tp", endpoint=stack["proxy_url"], model="Qwen4-35B-A3B",
            timeout=5, service_identity=ident, trial_nonce="empty-tp",
        )
        assert doc["status"] == "request_failure"
        assert doc["warmups"][0]["error_detail"] == "Decoded content output is empty"

    policy = qwen4_pd.load_prepared(plan)[0]
    for bad_quality in (
        {"needle_recall": 1.0, "max_repetition_ratio": 0.0},
        {"request_count": 6, "needle_recall": 1.0, "max_repetition_ratio": 0.0},
        {
            "request_count": 6,
            "clean_stop_count": True,
            "needle_recall": 1.0,
            "max_repetition_ratio": 0.0,
        },
        {
            "request_count": 0,
            "clean_stop_count": 0,
            "needle_recall": 1.0,
            "max_repetition_ratio": 0.0,
        },
    ):
        report = {
            "verdict": "PASS",
            "quality": {"candidate": bad_quality},
            "cases": [
                {
                    "baseline": {"tpot_median_ms": 12.0, "ttft_p95_ms": 100.0},
                    "candidate": {
                        "max_repetition_ratio": 0.0,
                        "tpot_median_ms": 12.0,
                        "ttft_p95_ms": 100.0,
                    },
                }
                for _ in policy["concurrencies"]
            ],
        }
        _assert_iterative_quality(report, policy, False)
