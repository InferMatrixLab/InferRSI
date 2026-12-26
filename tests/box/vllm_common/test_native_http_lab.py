"""Contract and fault-injection tests for NativeHttpVllmLab (public HTTP control plane)."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import socketserver
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from subprocess import TimeoutExpired
from threading import Condition, Event, Lock, Thread
from time import monotonic, sleep
from urllib.parse import parse_qs, urlparse

import pytest

from inferrsi.box.control import Box
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
from inferrsi.box.repos.vllm_common import NativeHttpVllmLab, VllmConfig
from inferrsi.box.repos.vllm_common.worker_base import (
    decode_json_rpc_value,
    encode_json_rpc_value,
)
from inferrsi.harness.executor.local_process import supervised_service

MODULE = "native_fixture"
TARGET = f"{MODULE}:render_token"
SRC = Path(__file__).resolve().parents[3] / "src"
FIXTURE_DIR = Path(__file__).resolve().parent

@pytest.mark.parametrize("config_cls", [VllmConfig, VllmAscendConfig])
@pytest.mark.parametrize("enforce_eager", [None, True, False])
@pytest.mark.parametrize("json_args", [False, True], ids=["dict", "json"])
def test_native_launch_eager_precedence(config_cls, enforce_eager, json_args, tmp_path):
    compilation = {
        "mode": 3,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "compile_mm_encoder": True,
        "cudagraph_mm_encoder": True,
        "cudagraph_capture_sizes": [2, 4],
        "custom_ops": ["all", "-rotary_embedding"],
    }
    additional = {
        "ascend_compilation_config": {
            "enable_npugraph_ex": True,
            "enable_static_kernel": True,
            "enable_super_kernel": True,
            "fuse_norm_quant": False,
        },
        "xlite_graph_config": {"enabled": True, "full_mode": True},
        "ascend_scheduler_config": {"enabled": True},
    }
    engine_args = {
        "compilation_config": json.dumps(compilation) if json_args else compilation,
        "cudagraph_capture_sizes": [2, 4],
        "max_cudagraph_capture_size": 4,
        "max_model_len": 2048,
        "worker_extension_cls": "native_fixture.AscendExtension",
    }
    if config_cls is VllmAscendConfig:
        engine_args["additional_config"] = json.dumps(additional) if json_args else additional
    if enforce_eager is not None:
        engine_args["enforce_eager"] = enforce_eager
    config = config_cls(model="fixture", engine_args=engine_args)
    lab = NativeHttpVllmLab(config, "lease-eager-precedence", None)
    argv = lab._argv(tmp_path / "env.json", tmp_path / "serve.sock")
    eager = enforce_eager is not False

    assert ("--enforce-eager" in argv) is eager
    assert argv[argv.index("--max-model-len") + 1] == "2048"
    assert ("--cudagraph-capture-sizes" in argv) is not eager
    assert ("--max-cudagraph-capture-size" in argv) is not eager
    assert json.loads(argv[argv.index("--compilation-config") + 1]) == (
        {"mode": 0, "cudagraph_mode": "NONE", "custom_ops": compilation["custom_ops"]}
        if eager else compilation
    )
    if config_cls is VllmAscendConfig:
        assert json.loads(argv[argv.index("--additional-config") + 1]) == (
            {
                "ascend_compilation_config": {
                    "enable_npugraph_ex": False,
                    "fuse_norm_quant": False,
                },
                "ascend_scheduler_config": {"enabled": True},
            }
            if eager else additional
        )
        assert additional["xlite_graph_config"]["enabled"] is True
        assert additional["ascend_compilation_config"]["enable_npugraph_ex"] is True
    assert compilation["mode"] == 3
    assert compilation["cudagraph_mode"] == "FULL_DECODE_ONLY"


def _stop_on_term(stop_event: Event | None = None):
    def stop(*_):
        if stop_event is not None:
            stop_event.set()
        raise SystemExit

    signal.signal(signal.SIGTERM, stop)


def _http_worker_main(pipe, extension: str, caching: bool, rank: int):
    import native_fixture

    if extension.endswith(".PDWorkerExtension"):
        from pd_fixture import PDWorker

        worker = PDWorker(caching, rank)
    else:
        worker = getattr(native_fixture, extension.rsplit(".", 1)[-1])(caching, rank)
    while True:
        method, args = pipe.recv()
        try:
            pipe.send((True, getattr(worker, method)(*args)))
        except Exception as exc:
            pipe.send((False, str(exc)))


def _serve_public_http(argv: list[str]):
    """Minimal multi-process vLLM stand-in exposing ONLY vLLM public dev/RL HTTP routes on UDS."""
    assert argv[0] == "serve"
    assert "--middleware" not in argv
    assert "--config" not in argv
    assert "--host" not in argv
    assert "--port" not in argv
    assert os.environ.get("VLLM_SERVER_DEV_MODE") == "1"
    assert os.environ.get("VLLM_ALLOW_RUNTIME_LORA_UPDATING") == "0"
    assert "INFERRSI_BOX_SOCKET" not in os.environ
    assert argv[argv.index("--distributed-executor-backend") + 1] == "mp"

    uds_path = argv[argv.index("--uds") + 1]
    extension = argv[argv.index("--worker-extension-cls") + 1]
    ranks = int(argv[argv.index("--tensor-parallel-size") + 1])
    caching = "--enable-prefix-caching" in argv

    mode_flags = json.loads(os.environ.get("BOX_HTTP_FIXTURE_FLAGS", "{}"))
    missing_routes = set(mode_flags.get("missing_routes", ()))
    omit_clear_cache = bool(mode_flags.get("omit_clear_cache", False))
    omit_pause_parameters = bool(mode_flags.get("omit_pause_parameters", False))
    reject_clear_cache = bool(mode_flags.get("reject_clear_cache", False))
    fail_reset_cache = bool(mode_flags.get("fail_reset_cache", False))
    fail_reset_cache_once = bool(mode_flags.get("fail_reset_cache_once", False))
    commit_http_500 = bool(mode_flags.get("commit_http_500", False))
    commit_malformed_json = bool(mode_flags.get("commit_malformed_json", False))
    commit_hang_seconds = float(mode_flags.get("commit_hang_seconds", 0.0))
    abort_hang = bool(mode_flags.get("abort_hang", False))
    sse_tail_delay = float(mode_flags.get("sse_tail_delay", 0.0))
    disable_metrics_counter = bool(mode_flags.get("disable_metrics_counter", False))
    unlabeled_metrics_counter = bool(mode_flags.get("unlabeled_metrics_counter", False))
    write_profile_trace = bool(mode_flags.get("write_profile_trace", False))
    nested_profile_trace = bool(mode_flags.get("nested_profile_trace", False))
    stop_profile_status = int(mode_flags.get("stop_profile_status", 200))
    stop_profile_fail_on_call = int(mode_flags.get("stop_profile_fail_on_call", 0))
    inject_profile_symlink_on_call = int(mode_flags.get("inject_profile_symlink_on_call", 0))
    state_dir = Path(mode_flags["state_dir"]) if "state_dir" in mode_flags else Path.cwd()

    pd = None
    if "--kv-transfer-config" in argv:
        from pd_fixture import PDService

        pd = PDService(json.loads(argv[argv.index("--kv-transfer-config") + 1]))
        state_dir = pd.directory

    stop_event = Event()
    _stop_on_term(stop_event)
    ctx = mp.get_context("spawn")
    pipes = []
    workers = []
    old_hashseed = os.environ.get("PYTHONHASHSEED")
    try:
        for rank in range(ranks):
            parent, child = ctx.Pipe()
            pipes.append(parent)
            os.environ["PYTHONHASHSEED"] = str((0, 1, 42, 99999)[rank % 4])
            proc = ctx.Process(
                name=f"fixture-worker-{rank}",
                target=_http_worker_main,
                args=(child, extension, caching, rank),
            )
            workers.append(proc)
            proc.start()
            child.close()
    finally:
        if old_hashseed is None:
            os.environ.pop("PYTHONHASHSEED", None)
        else:
            os.environ["PYTHONHASHSEED"] = old_hashseed

    rpc_lock = Lock()
    state_cond = Condition()
    state = {
        "paused": False,
        "reject_new": False,
        "in_flight": 0,
        "aborted_event": Event(),
        "reset_cache_calls": 0,
        "commit_rpc_calls": 0,
        "finalize_rpc_calls": 0,
        "resume_calls": 0,
        "pause_modes": [],
        "request_success_total": 0,
        "profile_start_calls": 0,
        "profile_stop_calls": 0,
        "finish_reason_counts": {
            "stop": 0,
            "length": 0,
            "abort": 0,
            "error": 0,
            "repetition": 0,
        },
        "tail_settled": True,
    }

    def record_state():
        snapshot_path = state_dir / "fixture_state.json"
        pending_snapshot = snapshot_path.with_suffix(".json.tmp")
        # Readers in the test process must see a complete snapshot.
        pending_snapshot.write_text(
            json.dumps(
                {
                    "reset_cache_calls": state["reset_cache_calls"],
                    "commit_rpc_calls": state["commit_rpc_calls"],
                    "finalize_rpc_calls": state["finalize_rpc_calls"],
                    "resume_calls": state["resume_calls"],
                    "pause_modes": list(state["pause_modes"]),
                    "request_success_total": state["request_success_total"],
                    "profile_start_calls": state["profile_start_calls"],
                    "profile_stop_calls": state["profile_stop_calls"],
                    "tail_settled": state["tail_settled"],
                }
            ),
            encoding="utf-8",
        )
        pending_snapshot.replace(snapshot_path)

    record_state()

    def collective_rpc(method: str, args: tuple, timeout: float | None):
        with rpc_lock:
            deadline = None if timeout is None else monotonic() + float(timeout)
            for pipe in pipes:
                pipe.send((method, args))
            results = []
            for pipe in pipes:
                if deadline is not None and not pipe.poll(max(0.0, deadline - monotonic())):
                    raise TimeoutError("worker RPC timed out")
                ok, value = pipe.recv()
                if not ok:
                    raise RuntimeError(value)
                results.append(value)
            if method == "box_group_rpc_json" and args:
                inner = json.loads(args[0])
                command_obj = json.loads(inner.get("command", "{}"))
                if command_obj.get("operation_id") == "missing-rank":
                    return results[:-1]
            return results

    def build_openapi():
        pause_params = [{"name": "mode", "in": "query"}]
        if not omit_clear_cache:
            pause_params.append({"name": "clear_cache", "in": "query"})
        pause_post = {} if omit_pause_parameters else {"parameters": pause_params}
        all_paths = {
            "/health": {"get": {}},
            "/metrics": {"get": {}},
            "/pause": {"post": pause_post},
            "/resume": {"post": {}},
            "/is_paused": {"get": {}},
            "/reset_prefix_cache": {"post": {}},
            "/collective_rpc": {"post": {}},
            "/v1/completions": {"post": {}},
            "/tokenize": {"post": {}},
        }
        for route in missing_routes:
            all_paths.pop(route, None)
        if pd:
            all_paths["/reset_prefix_cache"]["post"]["parameters"] = [
                {"in": "query", "name": "reset_external"}
            ]
        return {"openapi": "3.1.0", "paths": all_paths}

    def hold_until_release(prompt: str, abort_event: Event) -> bool:
        marker = state_dir / f"{prompt}.waiting"
        release = state_dir / f"{prompt}.release"
        marker.touch()
        deadline = monotonic() + 15.0
        while not release.is_file() and monotonic() < deadline:
            if abort_event.is_set():
                return True
            sleep(0.01)
        return abort_event.is_set()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            return

        def _send_json(self, status: int, obj: object):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, raw: bytes, content_type: str = "text/plain"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length else b""

        def do_GET(self):
            parsed = urlparse(self.path)
            route = parsed.path
            if route in missing_routes:
                self._send_json(404, {"detail": "Not Found"})
                return
            if route == "/health":
                self._send_bytes(200, b"ok")
                return
            if route == "/openapi.json":
                self._send_json(200, build_openapi())
                return
            if route == "/is_paused":
                with state_cond:
                    paused = state["paused"]
                self._send_json(200, {"is_paused": paused})
                return
            if route == "/metrics":
                lines = ["# HELP vllm:request_success_total Total successful requests"]
                if not disable_metrics_counter:
                    with state_cond:
                        counts = dict(state["finish_reason_counts"])
                        total = state["request_success_total"]
                    if unlabeled_metrics_counter:
                        lines.append(f'vllm:request_success_total{{model_name="fixture"}} {total}')
                    else:
                        for reason, count in counts.items():
                            lines.append(
                                'vllm:request_success_total{engine="0",'
                                f'finished_reason="{reason}",model_name="fixture"}} {count}'
                            )
                self._send_bytes(200, ("\n".join(lines) + "\n").encode("utf-8"))
                return
            self._send_json(404, {"detail": "Not Found"})

        def do_POST(self):
            # Closing with an unread request body can drop the HTTP response.
            request_body = self._read_body()
            parsed = urlparse(self.path)
            route = parsed.path
            query = parse_qs(parsed.query)
            if route in missing_routes:
                self._send_json(404, {"detail": "Not Found"})
                return

            if route == "/start_profile":
                with state_cond:
                    state["profile_start_calls"] += 1
                    record_state()
                self._send_json(200, {})
                return

            if route == "/stop_profile":
                with state_cond:
                    state["profile_stop_calls"] += 1
                    stop_call = state["profile_stop_calls"]
                    record_state()
                if stop_profile_fail_on_call and stop_call == stop_profile_fail_on_call:
                    self._send_json(500, {"error": "injected stop_profile failure"})
                    return
                if stop_profile_status != 200:
                    self._send_json(stop_profile_status, {"error": "injected stop_profile status"})
                    return
                trace_dir_env = os.environ.get("VLLM_TORCH_PROFILER_DIR")
                if write_profile_trace and trace_dir_env:
                    trace_root = Path(trace_dir_env)
                    trace_payload = {
                        "traceEvents": [
                            {
                                "ph": "X",
                                "cat": "user_annotation",
                                "name": "stage",
                                "pid": 1,
                                "tid": 1,
                                "ts": 10,
                                "dur": 10 + stop_call,
                            }
                        ],
                        "distributedInfo": {"rank": 0},
                    }
                    if nested_profile_trace:
                        target_dir = trace_root / f"worker0_call_{stop_call}"
                        target_dir.mkdir(parents=True, exist_ok=True)
                        (target_dir / "trace.json").write_text(
                            json.dumps(trace_payload), encoding="utf-8"
                        )
                    else:
                        (trace_root / f"worker0_call_{stop_call}.json").write_text(
                            json.dumps(trace_payload), encoding="utf-8"
                        )
                    if (
                        inject_profile_symlink_on_call
                        and stop_call == inject_profile_symlink_on_call
                    ):
                        os.symlink(
                            str(state_dir / "fixture_state.json"),
                            str(trace_root / "injected-link.json"),
                        )
                self._send_json(200, {})
                return

            if route == "/pause":
                mode = (query.get("mode") or ["abort"])[0]
                if "clear_cache" in query and reject_clear_cache:
                    self._send_json(422, {"detail": "clear_cache unsupported"})
                    return
                with state_cond:
                    state["pause_modes"].append(mode)
                    record_state()
                    state["reject_new"] = mode != "keep"
                    if mode == "abort":
                        if abort_hang:
                            state_cond.wait(timeout=30.0)
                            self._send_json(500, {"error": "abort hung"})
                            return
                        state["aborted_event"].set()
                        state["tail_settled"] = True
                        state_cond.notify_all()
                        while state["in_flight"] > 0:
                            state_cond.wait(timeout=0.05)
                    elif mode == "wait":
                        while state["in_flight"] > 0 or not state["tail_settled"]:
                            if state["aborted_event"].is_set():
                                return
                            state_cond.wait(timeout=0.05)
                        if state["aborted_event"].is_set():
                            return
                    state["paused"] = True
                self._send_json(200, {"status": "paused"})
                return

            if route == "/resume":
                with state_cond:
                    state["resume_calls"] += 1
                    state["paused"] = False
                    state["reject_new"] = False
                    state["aborted_event"].clear()
                    record_state()
                    state_cond.notify_all()
                self._send_json(200, {"status": "resumed"})
                return

            if route == "/reset_prefix_cache":
                with state_cond:
                    state["reset_cache_calls"] += 1
                    call_num = state["reset_cache_calls"]
                    record_state()
                if pd and query.get("reset_external") == ["true"]:
                    pd.publish(call_num)
                success = not (fail_reset_cache or (fail_reset_cache_once and call_num == 1))
                self._send_json(200, {"success": success})
                return

            if route == "/collective_rpc":
                req = json.loads(request_body)
                method = req["method"]
                args = tuple(req.get("args", ()))
                timeout = req.get("timeout")
                if method == "box_group_rpc_json" and args:
                    inner = json.loads(args[0])
                    if inner.get("action") == "finalize":
                        with state_cond:
                            state["finalize_rpc_calls"] += 1
                            record_state()
                    if inner.get("action") == "commit":
                        with state_cond:
                            state["commit_rpc_calls"] += 1
                            record_state()
                        if commit_hang_seconds > 0:
                            stop_event.wait(commit_hang_seconds)
                            if stop_event.is_set():
                                return
                        if commit_http_500:
                            self._send_json(500, {"error": "injected commit 500"})
                            return
                        if commit_malformed_json:
                            self._send_bytes(200, b"{not-valid-json", "application/json")
                            return
                try:
                    results = collective_rpc(method, args, timeout)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return
                self._send_json(200, {"results": results})
                return

            if route in {"/v1/completions", "/v1/responses", "/tokenize"}:
                with state_cond:
                    if state["reject_new"] or state["paused"]:
                        self._send_json(503, {"error": "engine_paused"})
                        return
                    state["in_flight"] += 1
                    abort_event = state["aborted_event"]
                try:
                    req = json.loads(request_body)
                    if route == "/v1/responses":
                        if req.get("background") is True:
                            self._send_json(
                                200,
                                {
                                    "id": "resp-bg",
                                    "object": "response",
                                    "status": "queued",
                                    "output": [],
                                    "usage": None,
                                },
                            )
                            return
                        if req.get("input") == "fail-response":
                            self._send_json(
                                200,
                                {
                                    "id": "resp-fail",
                                    "object": "response",
                                    "status": "failed",
                                    "output": [],
                                    "error": {"message": "injected failure"},
                                },
                            )
                            return
                        if req.get("input") == "incomplete-max":
                            self._send_json(
                                200,
                                {
                                    "id": "resp-inc",
                                    "object": "response",
                                    "status": "incomplete",
                                    "incomplete_details": {"reason": "max_output_tokens"},
                                    "output": [{"type": "message"}],
                                    "error": None,
                                },
                            )
                            return
                        self._send_json(
                            200,
                            {
                                "id": "resp-ok",
                                "object": "response",
                                "status": "completed",
                                "output": [{"type": "message"}],
                                "error": None,
                            },
                        )
                        return
                    prompt = req["prompt"]
                    if route == "/tokenize":
                        if prompt.startswith("hold-") and hold_until_release(prompt, abort_event):
                            self._send_json(499, {"error": "aborted"})
                            return
                        self._send_json(200, {"tokens": list(map(ord, prompt))})
                        return
                    request_id = req.get("request_id", f"req-{monotonic()}")
                    transfer = pd.infer(req) if pd else {}
                    max_tokens = int(req.get("max_tokens", 2))
                    stream = bool(req.get("stream", False))
                    graph_size = {"graph-narrow": 1, "graph-wide": 2}.get(prompt, 0)
                    sparse = prompt == "sparse"
                    if prompt.startswith("err-"):
                        with state_cond:
                            if prompt.startswith("err-tail-"):
                                state["tail_settled"] = False
                            state["finish_reason_counts"]["error"] += 1
                            state["request_success_total"] += 1
                            record_state()
                        self._send_json(500, {"error": "injected request error"})
                        return
                    if prompt.startswith("abort-"):
                        with state_cond:
                            state["finish_reason_counts"]["abort"] += 1
                            state["request_success_total"] += 1
                            record_state()
                        self._send_json(499, {"error": "aborted"})
                        return
                    if prompt.startswith("hang-"):
                        aborted = hold_until_release(prompt, abort_event)
                        if aborted:
                            with state_cond:
                                state["finish_reason_counts"]["abort"] += 1
                                state["request_success_total"] += 1
                                record_state()
                            self._send_json(499, {"error": "aborted"})
                            return
                    finish_reason = "length" if prompt.startswith("length-") else "stop"
                    if stream:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()

                        def write_chunk(chunk: bytes):
                            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                            self.wfile.write(chunk)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()

                        for idx in range(max_tokens):
                            rank_tokens = collective_rpc("infer", (idx, sparse, graph_size), 10.0)
                            token = rank_tokens[-1]
                            done = idx + 1 == max_tokens
                            frame = json.dumps(
                                {
                                    "id": f"cmpl-{request_id}",
                                    "choices": [
                                        {
                                            "text": str(token),
                                            "token_ids": [token],
                                            "finish_reason": finish_reason if done else None,
                                        }
                                    ],
                                }
                            )
                            write_chunk(f"data: {frame}\n\n".encode("utf-8"))
                            if prompt.startswith("hold-") and idx == 0:
                                if hold_until_release(prompt, abort_event):
                                    write_chunk(b"")
                                    return
                        if sse_tail_delay > 0:
                            with state_cond:
                                state["tail_settled"] = False
                                record_state()

                            def delayed_tail():
                                sleep(sse_tail_delay)
                                with state_cond:
                                    state["tail_settled"] = True
                                    record_state()
                                    state_cond.notify_all()

                            Thread(target=delayed_tail, daemon=True).start()
                        with state_cond:
                            state["finish_reason_counts"][finish_reason] += 1
                            state["request_success_total"] += 1
                            record_state()
                        write_chunk(b"data: [DONE]\n\n")
                        if prompt.startswith("delay-eof-"):
                            (state_dir / f"{prompt}.eof_waiting").touch()
                            release = state_dir / f"{prompt}.release"
                            eof_deadline = monotonic() + 15.0
                            while (
                                not release.is_file()
                                and not stop_event.is_set()
                                and not abort_event.is_set()
                                and monotonic() < eof_deadline
                            ):
                                sleep(0.01)
                            try:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            except OSError:
                                pass
                            (state_dir / f"{prompt}.eof_sent").touch()
                        else:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        return

                    tokens = []
                    for idx in range(max_tokens):
                        rank_tokens = collective_rpc("infer", (idx, sparse, graph_size), 10.0)
                        tokens.append(rank_tokens[-1])
                    with state_cond:
                        state["finish_reason_counts"][finish_reason] += 1
                        state["request_success_total"] += 1
                        record_state()
                    self._send_json(
                        200,
                        {
                            "id": f"cmpl-{request_id}",
                            **transfer,
                            "choices": [
                                {
                                    "text": " ".join(map(str, tokens)),
                                    "token_ids": tokens,
                                    "finish_reason": finish_reason,
                                }
                            ],
                        },
                    )
                    return
                finally:
                    with state_cond:
                        state["in_flight"] -= 1
                        state_cond.notify_all()

            self._send_json(404, {"detail": "Not Found"})

    class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        block_on_close = False

        def server_bind(self):
            super().server_bind()
            self.server_name = "localhost"
            self.server_port = 0

    server = _UnixHTTPServer(uds_path, Handler)
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        stop_event.set()
        server.server_close()
        for proc in workers:
            proc.terminate()
        for proc in workers:
            proc.join(timeout=1)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1)


def _launch_http(
    tmp_path: Path,
    backend: str = "Ascend",
    *,
    ranks: int = 1,
    graphs: bool = False,
    use_jit: bool = False,
    structural: bool = False,
    enable_prefix_caching: bool | None = None,
    fixture_flags: dict | None = None,
    timeout: float = 8.0,
    wait_timeout: float = 3.0,
    abort_timeout: float = 2.0,
    serve_args: tuple[str, ...] = (),
    extra_engine_args: dict | None = None,
    preload_core_modules: tuple[str, ...] | None = None,
):
    if os.name != "posix":
        pytest.skip("process groups require POSIX")
    if not hasattr(socketserver, "UnixStreamServer"):
        pytest.skip("native HTTP lab requires a Unix domain socket server")
    executable = tmp_path / "vllm-http-cli"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from test_native_http_lab import _serve_public_http\n"
        "if __name__ == '__main__':\n"
        "    _serve_public_http(sys.argv[1:])\n",
        encoding="utf-8",
    )
    executable.chmod(0o700)
    caching = (not graphs) if enable_prefix_caching is None else enable_prefix_caching
    flags = {"state_dir": str(tmp_path), **(fixture_flags or {})}
    cfg_cls = VllmAscendConfig if backend == "Ascend" else VllmConfig
    engine_args = {
        "worker_extension_cls": f"native_fixture.{backend}Extension",
        "enable_prefix_caching": caching,
        "enforce_eager": not graphs,
        "tensor_parallel_size": ranks,
        "enable_expert_parallel": ranks > 1,
        **(extra_engine_args or {}),
    }
    allowed_targets = (
        TARGET,
        f"{MODULE}:core_value",
        *((f"{MODULE}:render_kernel",) if use_jit else ()),
        *(
            (
                f"{MODULE}:structural_helper",
                f"{MODULE}:TokenLayer.__init__",
                f"{MODULE}:TokenLayer.adjust",
                f"{MODULE}:TokenMetadata.__init__",
                f"{MODULE}:TokenMetadata.offset",
                f"{MODULE}:TokenMetadata.adjust",
            )
            if structural
            else ()
        ),
    )
    env = {"BOX_HTTP_FIXTURE_FLAGS": json.dumps(flags)}
    if use_jit:
        env["BOX_FIXTURE_USE_JIT"] = "1"
    config = cfg_cls(
        model="fixture",
        engine_args=engine_args,
        allowed_modules=(MODULE,),
        allowed_targets=allowed_targets,
        preload_core_modules=preload_core_modules,
        env=env,
    )

    @contextmanager
    def launch(argv, count):
        existing_pythonpath = os.environ.get("PYTHONPATH")
        pythonpath_parts = [str(SRC), str(FIXTURE_DIR)]
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(pythonpath_parts),
        }
        with supervised_service(
            argv,
            tmp_path,
            env,
            tmp_path / f"http-owned-{count}",
            {"kind": "native-http-fixture"},
        ) as domain:
            process, _ = domain
            try:
                yield domain
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=4)
                    except TimeoutExpired:
                        pass

    lab = NativeHttpVllmLab(
        config,
        "cpu-http-fixture",
        launch,
        executable=str(executable),
        serve_args=serve_args,
        wait_timeout=wait_timeout,
        abort_timeout=abort_timeout,
    )
    box = Box(lab, timeout=timeout)
    return lab, box


def _request(lab, path: str, payload=None):
    port = int(lab.base_url.rsplit(":", 1)[-1])
    conn = HTTPConnection("127.0.0.1", port, timeout=8)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        return conn, conn.getresponse()
    except BaseException:
        conn.close()
        raise


def _status(lab, path: str, payload=None) -> int:
    conn, resp = _request(lab, path, payload)
    with closing(conn), resp:
        resp.read()
        return resp.status


def _wait(cond, timeout: float = 5.0):
    end = monotonic() + timeout
    while not cond():
        assert monotonic() < end
        sleep(0.01)


def _ok(rec: dict) -> dict:
    assert rec["code"] == "ok", rec
    return rec["details"]


def _patch(
    box: Box, patch_id: str, *, role: str = "worker", delta: int = 6
) -> PatchSpec:
    observed = _ok(box.source(MODULE))
    old = observed["source"]
    if f"return value + {delta}" in old:
        new = old.replace(f"return value + {delta}", f"return value + {delta + 3}")
    else:
        new = old.replace("return value + 1", f"return value + {delta}")
    assert old != new
    return PatchSpec(
        patch_id=patch_id,
        module=MODULE,
        source=new,
        targets=("render_token",),
        base_hash=observed["source_hash"],
        instance_id=box.identity.instance_id,
        generation=box.identity.generation,
        baseline_revision="fixture-base",
        candidate_revision="fixture-candidate",
        role=role,
    )


def _tokens(lab, prompt: str = "public", max_tokens: int = 2) -> list[int]:
    conn, resp = _request(lab, "/v1/completions", {"prompt": prompt, "max_tokens": max_tokens})
    with closing(conn), resp:
        assert resp.status == 200
        return json.load(resp)["choices"][0]["token_ids"]


def _visible(lab, tokens: list[int]) -> None:
    assert _tokens(lab) == tokens


def _fixture_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "fixture_state.json").read_text(encoding="utf-8"))


def test_json_rpc_value_roundtrip():
    nested = {
        "a": b'{"ok":true}',
        "b": [1, "x", {"rejection": b'{"code":"rejected"}'}],
        "c": (True, None),
    }
    encoded = encode_json_rpc_value(nested)
    wire = json.dumps(encoded)
    decoded = decode_json_rpc_value(json.loads(wire))
    assert decoded == {
        "a": b'{"ok":true}',
        "b": [1, "x", {"rejection": b'{"code":"rejected"}'}],
        "c": [True, None],
    }


@pytest.mark.parametrize(("backend", "ranks"), [("Ascend", 1), ("Cuda", 2)])
def test_native_http_full_lifecycle_multi_rank_and_sse_drain(
    tmp_path: Path, backend: str, ranks: int
):
    lab, box = _launch_http(tmp_path, backend, ranks=ranks)
    try:
        assert lab.startup["control_plane"] == "native_http"
        assert len(lab.startup["workers"]) == ranks
        assert lab.is_paused(monotonic() + 2.0) is False
        assert _tokens(lab) == [1, 2]

        # Active SSE stream must drain cleanly before install commits; new traffic gets 503.
        patch = _patch(box, "http-editable")
        conn, resp = _request(
            lab, "/v1/completions", {"prompt": "hold-install", "stream": True, "max_tokens": 2}
        )
        with closing(conn), resp, ThreadPoolExecutor() as pool:
            _wait(lambda: (tmp_path / "hold-install.waiting").is_file())
            first = json.loads(resp.readline()[5:])
            assert first["choices"][0]["token_ids"] == [1]
            mutation = pool.submit(box.install, patch)
            _wait(lambda: _status(lab, "/v1/completions", {"prompt": "blocked"}) == 503)
            assert _status(lab, "/health") == 200
            assert not mutation.done()
            (tmp_path / "hold-install.release").touch()
            raw_rest = resp.read()
            assert b"data: [DONE]\n\n" in raw_rest
            _ok(mutation.result())

        assert _tokens(lab) == [6, 7]
        assert lab.last_drain_audit == {"mode": "wait", "residual_aborted": False}

        # Check: streaming, concurrent, tokenize — with per-rank witnesses.
        streamed = _ok(
            box.check(
                "generate",
                {
                    "prompt": "check",
                    "stream": True,
                    "sampling_params": {"max_tokens": 2},
                    "witness_policy": "all_ranks",
                },
            )
        )
        assert streamed["output"]["token_ids"] == [6, 7]
        assert streamed["witnesses"][TARGET]["ranks_hit"] == list(range(ranks))
        assert streamed["witnesses"][TARGET]["policy_satisfied"] is True

        concurrent = _ok(
            box.check(
                "generate",
                {
                    "prompts": ["c1", "c2"],
                    "concurrent": True,
                    "sampling_params": {"max_tokens": 2},
                },
            )
        )
        assert len(concurrent["output"]["outputs"]) == 2

        tokenized = _ok(box.check("tokenize", {"prompt": "abc"}))
        assert tokenized["output"]["token_ids"] == [97, 98, 99]
        assert tokenized["witnesses"][TARGET]["calls"] == 0

        # Rejected prepare MUST NOT wipe prefix cache.
        resets_before = _fixture_state(tmp_path)["reset_cache_calls"]
        bad = replace(_patch(box, "bad-base"), base_hash="0" * 64)
        assert box.install(bad)["code"] == "base_mismatch"
        assert _fixture_state(tmp_path)["reset_cache_calls"] == resets_before
        assert not box.isolated
        assert _tokens(lab) == [6, 7]

        # role="core" and role="all" rejected cleanly without isolating.
        assert box.source(MODULE, role="core")["code"] == "restart_required"
        assert box.install(_patch(box, "core-edit", role="core"))["code"] == "restart_required"
        assert box.install(_patch(box, "all-edit", role="all"))["code"] == "restart_required"
        assert (
            box.check(
                "generate",
                {"prompt": "x", "observe_targets": [f"core@{MODULE}:core_value"]},
            )["code"]
            == "restart_required"
        )
        assert not box.isolated

        # Reset state & uninstall restore original behavior.
        _ok(box.reset("state"))
        _ok(box.uninstall())
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True
        assert lab.cleanup_proof["domain_empty"] is True


def test_native_http_graph_recapture_and_release_old(tmp_path: Path):
    lab, box = _launch_http(tmp_path, "Cuda", ranks=2, graphs=True)
    try:
        assert _tokens(lab, prompt="graph-narrow", max_tokens=2) == [1, 2]
        patch = _patch(box, "graph-patch")
        installed = _ok(box.install(patch, rebuild=["recapture"], sizes=[1], release_old=True))
        assert installed["graphs"]["captured_sizes"] == [1]
        assert installed["graphs"]["eager_sizes"] == [2]
        assert installed["graphs"]["release_old"] is True
        assert _tokens(lab, prompt="graph-narrow", max_tokens=2) == [6, 7]
        assert _tokens(lab, prompt="graph-wide", max_tokens=2) == [6, 7]
        _ok(box.uninstall(rebuild=["recapture"], sizes=[1]))
        assert _tokens(lab, prompt="graph-narrow", max_tokens=2) == [1, 2]
    finally:
        assert box.close() is True


def test_wait_timeout_escalates_to_abort_and_recovers(tmp_path: Path):
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        enable_prefix_caching=False,
        abort_timeout=2.0,
        timeout=6.0,
    )
    try:
        patch = _patch(box, "after-abort")
        resets_before = _fixture_state(tmp_path)["reset_cache_calls"]
        with ThreadPoolExecutor() as pool:
            hung = pool.submit(_status, lab, "/v1/completions", {"prompt": "hang-stuck"})
            _wait(lambda: (tmp_path / "hang-stuck.waiting").is_file())
            lab.wait_timeout = 0.3
            _ok(box.install(patch))
            assert hung.result() == 499
        assert lab.last_drain_audit == {"mode": "abort", "residual_aborted": True}
        state = _fixture_state(tmp_path)
        assert "abort" in state["pause_modes"]
        # Escalated abort must reset cache after prepare and before commit even with cache off.
        assert state["reset_cache_calls"] == resets_before + 1
        assert not box.isolated
        assert _tokens(lab) == [6, 7]
    finally:
        assert box.close() is True


def test_abort_escalation_with_disabled_cache_fails_closed_when_reset_fails(tmp_path: Path):
    """With prefix caching off, a failed post-abort cache reset blocks commit and isolates."""
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        enable_prefix_caching=False,
        fixture_flags={"fail_reset_cache_once": True},
        abort_timeout=2.0,
        timeout=6.0,
    )
    try:
        patch = _patch(box, "abort-reset-fails")
        before = _fixture_state(tmp_path)
        with ThreadPoolExecutor() as pool:
            hung = pool.submit(_status, lab, "/v1/completions", {"prompt": "hang-abort-reset"})
            _wait(lambda: (tmp_path / "hang-abort-reset.waiting").is_file())
            lab.wait_timeout = 0.3
            res = box.install(patch)
            assert hung.result() == 499
        assert res["code"] == "in_doubt"
        assert res["phase"] == "in_doubt"
        assert box.isolated
        assert lab.isolated
        after = _fixture_state(tmp_path)
        assert after["reset_cache_calls"] == before["reset_cache_calls"] + 1
        assert after["commit_rpc_calls"] == 0
        assert after["finalize_rpc_calls"] == 0
        assert after["resume_calls"] == before["resume_calls"]
    finally:
        assert box.close() is True


def test_abort_timeout_fails_closed_to_in_doubt_and_respawns(tmp_path: Path):
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        fixture_flags={"abort_hang": True},
        abort_timeout=0.3,
    )
    try:
        patch = _patch(box, "cannot-abort")
        with ThreadPoolExecutor() as pool:
            pool.submit(_status, lab, "/v1/completions", {"prompt": "hang-wedged"})
            _wait(lambda: (tmp_path / "hang-wedged.waiting").is_file())
            lab.wait_timeout = 0.2
            res = box.install(patch)
            assert (res["code"], res["phase"]) == ("in_doubt", "in_doubt"), res
            assert "mode=abort timed out" in res["details"]["reason"]
            assert box.isolated
            assert _fixture_state(tmp_path)["commit_rpc_calls"] == 0
        # Respawn replaces the wedged process group cleanly.
        assert _ok(box.reset("respawn"))["old_domain_empty"] is True
        assert not box.isolated
    finally:
        assert box.close() is True


@pytest.mark.parametrize(
    "flags",
    [
        {"commit_http_500": True},
        {"commit_malformed_json": True},
        {"commit_hang_seconds": 3.0},
    ],
)
def test_commit_http_fault_never_retries_and_isolates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: dict
):
    lab, box = _launch_http(tmp_path, "Ascend", fixture_flags=flags, timeout=8.0)
    try:
        patch = _patch(box, "commit-bad")
        monkeypatch.setattr(box, "_timeout", 1.5)
        res = box.install(patch)
        assert res["code"] == "in_doubt"
        assert box.isolated
        assert lab.isolated
        assert _fixture_state(tmp_path)["commit_rpc_calls"] == 1
    finally:
        assert box.close() is True


def test_reset_prefix_cache_false_fails_closed(tmp_path: Path):
    """First success=false goes directly to in_doubt without retrying, committing, or resuming."""
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        enable_prefix_caching=True,
        fixture_flags={"fail_reset_cache_once": True},
        timeout=5.0,
    )
    try:
        patch = _patch(box, "cache-busy")
        before = _fixture_state(tmp_path)
        res = box.install(patch)
        assert res["code"] == "in_doubt"
        assert res["phase"] == "in_doubt"
        assert box.isolated
        assert lab.isolated
        after = _fixture_state(tmp_path)
        assert after["reset_cache_calls"] == 1
        assert after["commit_rpc_calls"] == 0
        assert after["finalize_rpc_calls"] == 0
        assert after["resume_calls"] == before["resume_calls"]
    finally:
        assert box.close() is True


def test_sse_tail_delay_settled_by_post_check_pause(tmp_path: Path):
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        fixture_flags={"sse_tail_delay": 0.25},
        timeout=6.0,
    )
    try:
        _ok(box.source(MODULE))
        res = _ok(
            box.check(
                "generate",
                {"prompt": "tail-race", "stream": True, "sampling_params": {"max_tokens": 2}},
            )
        )
        assert res["witnesses"][TARGET]["calls"] == 2
        # Post-check pause waited for the delayed SSE tail to settle before collecting witnesses.
        assert _fixture_state(tmp_path)["tail_settled"] is True
    finally:
        assert box.close() is True


def test_startup_capability_and_security_guards(tmp_path: Path):
    def sub(name: str) -> Path:
        path = tmp_path / name
        path.mkdir()
        return path

    # Managed option overrides rejected before launch.
    for bad_args in (
        ("--host", "0.0.0.0"),
        ("--uds", "/tmp/bad.sock"),
        ("--grpc",),
        ("--grpc-port", "50051"),
    ):
        with pytest.raises(ValueError, match="Box-managed"):
            _launch_http(sub(f"bad-{bad_args[0].lstrip('-')}"), serve_args=bad_args)

    # DP > 1 and preload_core_modules rejected before launch.
    with pytest.raises(BoxError) as dp_err:
        _launch_http(sub("dp2"), extra_engine_args={"data_parallel_size": 2})
    assert dp_err.value.code == "restart_required"

    with pytest.raises(BoxError) as core_err:
        _launch_http(sub("core-preload"), preload_core_modules=(MODULE,))
    assert core_err.value.code == "restart_required"

    # Missing /pause or /reset_prefix_cache route fails closed at startup.
    with pytest.raises(BoxError) as missing_err:
        _launch_http(sub("no-pause"), fixture_flags={"missing_routes": ["/pause"]})
    assert missing_err.value.code == "restart_required"

    with pytest.raises(BoxError) as missing_reset_err:
        _launch_http(
            sub("no-reset-cache"),
            enable_prefix_caching=False,
            fixture_flags={"missing_routes": ["/reset_prefix_cache"]},
        )
    assert missing_reset_err.value.code == "restart_required"

    # With prefix caching enabled, missing /openapi.json, omitted /pause parameters, or missing
    # clear_cache param MUST fail closed with restart_required BEFORE issuing any /pause call.
    for case_name, flags in (
        ("openapi-404-cached", {"missing_routes": ["/openapi.json"]}),
        ("no-pause-params-cached", {"omit_pause_parameters": True}),
        ("no-cc-cached", {"omit_clear_cache": True}),
    ):
        case_dir = sub(case_name)
        with pytest.raises(BoxError) as cc_err:
            _launch_http(case_dir, enable_prefix_caching=True, fixture_flags=flags)
        assert cc_err.value.code == "restart_required"
        assert _fixture_state(case_dir)["pause_modes"] == []

    # ...but succeeds cleanly when prefix caching is disabled.
    lab, box = _launch_http(
        sub("no-cc-uncached"),
        enable_prefix_caching=False,
        fixture_flags={"omit_clear_cache": True, "reject_clear_cache": True},
    )
    try:
        _ok(box.install(_patch(box, "no-clear-cache-ok")))
        assert _tokens(lab) == [6, 7]
    finally:
        assert box.close() is True


def test_proxy_completion_counter_fallback_and_worker_method_untouched(tmp_path: Path):
    """Fallback counts distinct successful completions; worker.execute_model stays untouched."""
    from types import SimpleNamespace

    from inferrsi.box.repos.vllm_common.http_lab import _SSECompletionTracker
    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    # SSE tracker requires [DONE] + successful finish_reason with zero error frames.
    ok_tracker = _SSECompletionTracker()
    ok_tracker.feed(b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
    assert ok_tracker.completed is True
    len_tracker = _SSECompletionTracker()
    len_tracker.feed(b'data: {"choices":[{"finish_reason":"length"}]}\n\ndata: [DONE]\n\n')
    assert len_tracker.completed is True
    abort_tracker = _SSECompletionTracker()
    abort_tracker.feed(b'data: {"choices":[{"finish_reason":"abort"}]}\n\ndata: [DONE]\n\n')
    assert abort_tracker.completed is False
    err_reason_tracker = _SSECompletionTracker()
    err_reason_tracker.feed(b'data: {"choices":[{"finish_reason":"error"}]}\n\ndata: [DONE]\n\n')
    assert err_reason_tracker.completed is False
    err_tracker = _SSECompletionTracker()
    err_tracker.feed(b'data: {"error":"aborted"}\n\ndata: [DONE]\n\n')
    assert err_tracker.completed is False
    trunc_tracker = _SSECompletionTracker()
    trunc_tracker.feed(b'data: {"choices":[{"finish_reason":null}]}\n\n')
    assert trunc_tracker.completed is False

    # WorkerService never wraps worker.execute_model.
    # Run inside an isolated subprocess so Endpoint preloading does not AST-instrument the shared
    # in-process `native_fixture` module used by other tests in the same pytest worker.
    import subprocess as _subprocess

    probe_code = (
        "from native_fixture import CudaExtension\n"
        "from inferrsi.box.protocol import Identity\n"
        "from inferrsi.box.repos.vllm_common import VllmConfig\n"
        "from inferrsi.box.repos.vllm_common.worker_base import WorkerService\n"
        "for is_native_http in (False, True):\n"
        "    worker = CudaExtension(caching=False, rank=0)\n"
        "    orig_execute = worker.execute_model\n"
        "    cfg = VllmConfig(\n"
        "        model='fixture',\n"
        "        allowed_modules=('native_fixture',),\n"
        "        preload_modules=('native_fixture',),\n"
        "    )\n"
        "    WorkerService(\n"
        "        worker,\n"
        "        worker.box_backend,\n"
        "        cfg,\n"
        "        Identity('inst', 'lease', 'worker-0', 0, 'act'),\n"
        "        native_http=is_native_http,\n"
        "        prefix_cache_enabled=False,\n"
        "    )\n"
        "    assert 'execute_model' not in worker.__dict__\n"
        "    assert worker.execute_model == orig_execute\n"
    )
    probe_env = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (SRC, FIXTURE_DIR)))}
    _subprocess.run([sys.executable, "-c", probe_code], env=probe_env, check=True)

    def build_search(lab, box):
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 2}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}
        return search

    def stream_request(
        lab, prompt: str, *, max_tokens: int = 4, disconnect_after_first: bool = False
    ):
        parsed = urlparse(lab.base_url)
        with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)) as conn:
            conn.request(
                "POST",
                "/v1/completions",
                json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": True}),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            tokens = []
            while True:
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                frame = json.loads(payload)
                for choice in frame["choices"]:
                    tokens.extend(choice.get("token_ids") or ())
                if disconnect_after_first and tokens:
                    return tokens
            return tokens

    active_dir = tmp_path / "fallback-active"
    active_dir.mkdir()
    lab, box = _launch_http(
        active_dir,
        "Cuda",
        ranks=2,
        fixture_flags={"disable_metrics_counter": True},
    )
    try:
        assert lab.request_success_total(monotonic() + 5.0) is None
        assert lab.completed_inference_requests() == 0
        search = build_search(lab, box)

        # 1. One multi-step streaming request (4 decode steps) counts as 1, NOT 4 -> stage fails.
        scope_multi = search.begin_stage("measure-multistep", monotonic() + 15.0)
        assert stream_request(lab, "multi-step", max_tokens=4) == [1, 2, 3, 4]
        assert lab.completed_inference_requests() == 1
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_multi, {"status": "completed"}, monotonic() + 15.0, {})

        # 2. One succeeded + one cancelled mid-stream request counts as 1, NOT 2 -> stage fails.
        scope_cancel = search.begin_stage("measure-cancelled", monotonic() + 15.0)
        assert _tokens(lab) == [1, 2]
        assert stream_request(lab, "hold-cancel", max_tokens=4, disconnect_after_first=True) == [1]
        (active_dir / "hold-cancel.release").write_text("go", encoding="utf-8")
        # Non-inference POST (/tokenize) and GET (/health) do not inflate inference count either.
        assert _status(lab, "/tokenize", {"prompt": "not-gen"}) == 200
        assert _status(lab, "/health") == 200
        assert lab.completed_inference_requests() == 2
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_cancel, {"status": "completed"}, monotonic() + 15.0, {})

        # 3. Two genuinely completed requests (1 non-stream + 1 multi-step SSE [DONE]) -> verified.
        scope_ok = search.begin_stage("measure-ok", monotonic() + 15.0)
        assert _tokens(lab) == [1, 2]
        assert stream_request(lab, "stream-ok", max_tokens=3) == [1, 2, 3]
        defn_ok: dict = {}
        search.finish_stage(scope_ok, {"status": "completed"}, monotonic() + 15.0, defn_ok)
        assert defn_ok["box_request_audit"]["verified"] is True
        assert defn_ok["box_request_audit"]["counter_source"] == "proxy_stage"
        assert defn_ok["box_request_audit"]["metrics_delta"] is None
        assert defn_ok["box_request_audit"]["completed_requests_delta"] == 2

        # 4. Neither /metrics nor proxy counter available -> completed stage fails closed.
        orig_proxy = lab._proxy
        lab._proxy = None
        try:
            scope_missing = search.begin_stage("measure-no-counter", monotonic() + 15.0)
            with pytest.raises(
                BoxSearchError, match="missing native HTTP Box stage-owned request-count"
            ):
                search.finish_stage(scope_missing, {"status": "completed"}, monotonic() + 15.0, {})
            scope_fail = search.begin_stage("quality-fail", monotonic() + 15.0)
            defn_fail: dict = {}
            search.finish_stage(
                scope_fail, {"status": "candidate_failure"}, monotonic() + 15.0, defn_fail
            )
            assert defn_fail["box_request_audit"]["verified"] is False
        finally:
            lab._proxy = orig_proxy
    finally:
        assert box.close() is True


def test_metrics_request_success_counts_only_successful_finish_reasons(tmp_path: Path):
    """Metrics reader counts only stop/length finished_reason buckets and fails closed otherwise."""
    from types import SimpleNamespace

    from inferrsi.box.repos.vllm_common.http_lab import _parse_request_success_total
    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    # Direct parser coverage: stop + length counted; error/abort/repetition excluded;
    # escaped labels, optional timestamps, and _created companion series handled cleanly.
    mixed_text = "\n".join(
        [
            "# HELP vllm:request_success_total Count of finished requests.",
            "# TYPE vllm:request_success_total counter",
            (
                'vllm:request_success_total{engine="0",finished_reason="stop",'
                'model_name="a,b=\\"c\\""} 2.0 1712345678000'
            ),
            'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"} 3.0',
            'vllm:request_success_total{engine="0",finished_reason="error",model_name="m"} 5.0',
            'vllm:request_success_total{engine="0",finished_reason="abort",model_name="m"} 7.0',
            (
                'vllm:request_success_total{engine="0",finished_reason="repetition",'
                'model_name="m"} 11.0'
            ),
            'vllm:request_success_total_created{engine="0",finished_reason="stop"} 1712345678.0',
        ]
    )
    assert _parse_request_success_total(mixed_text) == 5.0

    # Only failed/aborted series observed -> 0.0 (never None, never inflated).
    assert (
        _parse_request_success_total(
            'vllm:request_success_total{engine="0",finished_reason="error"} 4.0\n'
            'vllm:request_success_total{engine="0",finished_reason="abort"} 2.0\n'
        )
        == 0.0
    )

    # Missing/unlabeled/malformed/non-finite samples fail closed to None.
    for bad in (
        "# no samples at all\n",
        "vllm:request_success_total 2.0\n",
        'vllm:request_success_total{model_name="m"} 2.0\n',
        'vllm:request_success_total{finished_reason=""} 2.0\n',
        'vllm:request_success_total{finished_reason="stop"} NaN\n',
        'vllm:request_success_total{finished_reason="stop"} -1.0\n',
        'vllm:request_success_total{finished_reason="stop" 2.0\n',
        'vllm:request_success_total{finished_reason="stop"} 1.0\n'
        'vllm:request_success_total{model_name="m"} 1.0\n',
    ):
        assert _parse_request_success_total(bad) is None, bad

    def build_search(lab, box):
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 2}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}
        return search

    labeled_dir = tmp_path / "labeled-metrics"
    labeled_dir.mkdir()
    lab, box = _launch_http(labeled_dir, "Cuda", ranks=1)
    try:
        search = build_search(lab, box)

        # Mixed stop + error for a 2-request stage MUST fail closed (delta=1 < 2).
        scope_err = search.begin_stage("measure-stop-and-error", monotonic() + 15.0)
        assert _tokens(lab, prompt="ok-stop") == [1, 2]
        assert _status(lab, "/v1/completions", {"prompt": "err-fail"}) == 500
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_err, {"status": "completed"}, monotonic() + 15.0, {})

        # Mixed stop + abort for a 2-request stage MUST fail closed (delta=1 < 2).
        scope_abort = search.begin_stage("measure-stop-and-abort", monotonic() + 15.0)
        assert _tokens(lab, prompt="ok-stop-2") == [1, 2]
        assert _status(lab, "/v1/completions", {"prompt": "abort-fail"}) == 499
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_abort, {"status": "completed"}, monotonic() + 15.0, {})

        # All-success mixed stop + length for a 2-request stage verifies cleanly (delta=2).
        scope_ok = search.begin_stage("measure-stop-and-length", monotonic() + 15.0)
        assert _tokens(lab, prompt="ok-stop-3") == [1, 2]
        assert _tokens(lab, prompt="length-cap") == [1, 2]
        defn_ok: dict = {}
        search.finish_stage(scope_ok, {"status": "completed"}, monotonic() + 15.0, defn_ok)
        assert defn_ok["box_request_audit"]["verified"] is True
        assert defn_ok["box_request_audit"]["counter_source"] == "proxy_stage+metrics"
        assert defn_ok["box_request_audit"]["completed_requests_delta"] == 2
        assert defn_ok["box_request_audit"]["metrics_delta"] == 2.0
    finally:
        assert box.close() is True

    # Unlabeled vllm:request_success_total fails closed on /metrics (returns None) so it never
    # trusts unlabeled buckets; when proxy counter is also absent, stage fails closed.
    unlabeled_dir = tmp_path / "unlabeled-metrics"
    unlabeled_dir.mkdir()
    lab_u, box_u = _launch_http(
        unlabeled_dir,
        "Cuda",
        ranks=1,
        fixture_flags={"unlabeled_metrics_counter": True},
    )
    try:
        assert lab_u.request_success_total(monotonic() + 5.0) is None
        search_u = build_search(lab_u, box_u)
        orig_proxy = lab_u._proxy
        lab_u._proxy = None
        try:
            scope_u = search_u.begin_stage("measure-unlabeled", monotonic() + 15.0)
            with pytest.raises(
                BoxSearchError, match="missing native HTTP Box stage-owned request-count"
            ):
                search_u.finish_stage(scope_u, {"status": "completed"}, monotonic() + 15.0, {})
        finally:
            lab_u._proxy = orig_proxy
    finally:
        assert box_u.close() is True


def test_proxy_delayed_eof_settles_in_own_stage_and_prevents_inheritance(tmp_path, monkeypatch):
    """Completed SSE streams settle immediately at [DONE] and cannot leak into a later stage."""
    from types import SimpleNamespace

    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    def build_search(lab, box):
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 1}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}
        return search

    def stream_until_done(lab, prompt: str, *, max_tokens: int = 2) -> list[int]:
        parsed = urlparse(lab.base_url)
        with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)) as conn:
            conn.request(
                "POST",
                "/v1/completions",
                json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": True}),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            tokens: list[int] = []
            while True:
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                frame = json.loads(payload)
                for choice in frame["choices"]:
                    tokens.extend(choice.get("token_ids") or ())
            return tokens

    case_dir = tmp_path / "delayed-eof"
    case_dir.mkdir()
    lab, box = _launch_http(
        case_dir,
        "Cuda",
        ranks=1,
        fixture_flags={"disable_metrics_counter": True},
    )
    try:
        search = build_search(lab, box)

        # Stage 1: upstream flushes finish_reason="stop" + [DONE] but holds EOF open.
        scope_1 = search.begin_stage("measure-delayed-eof-1", monotonic() + 15.0)
        assert stream_until_done(lab, "delay-eof-1", max_tokens=2) == [1, 2]
        _wait(lambda: (case_dir / "delay-eof-1.eof_waiting").is_file())
        assert not (case_dir / "delay-eof-1.eof_sent").is_file()

        # Stage 1 MUST settle and verify BEFORE upstream EOF is released.
        defn_1: dict = {}
        search.finish_stage(scope_1, {"status": "completed"}, monotonic() + 15.0, defn_1)
        assert defn_1["box_request_audit"]["verified"] is True
        assert defn_1["box_request_audit"]["counter_source"] == "proxy_stage"
        assert defn_1["box_request_audit"]["completed_requests_delta"] == 1
        assert lab.completed_inference_requests() == 1

        # Stage 2: release Stage 1's delayed EOF and send zero requests in Stage 2.
        # Stage 2 MUST NOT inherit Stage 1's delayed EOF or double-count it.
        scope_2 = search.begin_stage("measure-delayed-eof-2", monotonic() + 15.0)
        (case_dir / "delay-eof-1.release").write_text("go", encoding="utf-8")
        _wait(lambda: (case_dir / "delay-eof-1.eof_sent").is_file())
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_2, {"status": "completed"}, monotonic() + 15.0, {})
        assert lab.completed_inference_requests() == 1

        # Stage 3 -> Stage 4: an incomplete request started in Stage 3 that finishes [DONE]
        # during Stage 4 MUST NOT verify Stage 4 either.
        scope_3 = search.begin_stage("measure-stale-3", monotonic() + 15.0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            stale = pool.submit(stream_until_done, lab, "hold-stale-3", max_tokens=2)
            _wait(lambda: (case_dir / "hold-stale-3.waiting").is_file())
            defn_3: dict = {}
            search.finish_stage(
                scope_3, {"status": "candidate_failure"}, monotonic() + 15.0, defn_3
            )
            assert defn_3["box_request_audit"]["verified"] is False

            scope_4 = search.begin_stage("measure-stale-4", monotonic() + 15.0)
            (case_dir / "hold-stale-3.release").write_text("go", encoding="utf-8")
            assert stale.result(timeout=10.0) == [1, 2]
            with pytest.raises(
                BoxSearchError, match="incomplete native HTTP Box stage request count"
            ):
                search.finish_stage(scope_4, {"status": "completed"}, monotonic() + 15.0, {})

        # In S4 the same terminal frame is insufficient until the handler releases the request.
        search.settings["sampling"] = {"s4": {"stop": "enforce"}}
        scope = search.begin_stage("measure-s4", monotonic() + 15.0)
        assert stream_until_done(lab, "delay-eof-s4") == [1, 2]
        _wait(lambda: (case_dir / "delay-eof-s4.eof_waiting").is_file())
        wait = lab._proxy._cond.wait

        def release_eof_on_drain(timeout):
            (case_dir / "delay-eof-s4.release").touch()
            return wait(timeout)

        monkeypatch.setattr(lab._proxy._cond, "wait", release_eof_on_drain)
        step = {}
        search.finish_stage(
            scope, {"status": "completed", "s4": {"requests": 1}}, monotonic() + 15.0, step,
        )
        audit = step["box_request_audit"]
        assert audit["verified"] and audit["admitted_requests_delta"] == 1
        assert audit["in_flight"] == audit["failed_requests_delta"] == 0
        assert (case_dir / "delay-eof-s4.release").exists()
    finally:
        assert box.close() is True


def test_proxy_non_streaming_responses_rejects_queued_background_and_counts_completed(
    tmp_path: Path,
):
    """Queued background /v1/responses acks do not verify a stage; completed ones do."""
    from types import SimpleNamespace

    from inferrsi.box.repos.vllm_common.http_lab import (
        _is_successful_json_inference_response,
        _SSECompletionTracker,
    )
    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    # Unit checks across all non-streaming JSON inference routes and SSE response.incomplete.
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi","background":true}',
            b'{"id":"r1","status":"queued","output":[]}',
        )
        is False
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi","background":true}',
            b'{"id":"r1","status":"completed","output":[]}',
        )
        is False
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi"}',
            b'{"id":"r2","status":"in_progress","output":[]}',
        )
        is False
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi"}',
            b'{"id":"r3","status":"completed","output":[{"type":"message"}],"error":null}',
        )
        is True
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi"}',
            b'{"id":"r4","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}',
        )
        is True
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/responses",
            b'{"input":"hi"}',
            b'{"id":"r5","status":"incomplete","incomplete_details":{"reason":"content_filter"}}',
        )
        is False
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/completions",
            b'{"prompt":"hi"}',
            b'{"choices":[{"text":"ok","finish_reason":"abort"}]}',
        )
        is False
    )
    assert (
        _is_successful_json_inference_response(
            "/v1/completions",
            b'{"prompt":"hi"}',
            b'{"choices":[{"text":"ok","finish_reason":"stop"}]}',
        )
        is True
    )
    assert _is_successful_json_inference_response("/v1/embeddings", b"{}", b'{"data":[]}') is False
    assert (
        _is_successful_json_inference_response("/v1/embeddings", b"{}", b'{"data":[{"index":0}]}')
        is True
    )
    assert _is_successful_json_inference_response("/v1/responses", b"{}", b"") is False

    inc_ok = _SSECompletionTracker()
    inc_ok.feed(
        b'data: {"type":"response.incomplete","error":null,'
        b'"response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}}}\n\n'
    )
    assert inc_ok.completed is True
    inc_bad = _SSECompletionTracker()
    inc_bad.feed(
        b'data: {"type":"response.incomplete",'
        b'"response":{"status":"incomplete","incomplete_details":{"reason":"content_filter"}}}\n\n'
    )
    assert inc_bad.completed is False

    def post_responses(lab, payload: dict) -> tuple[int, dict]:
        parsed = urlparse(lab.base_url)
        with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)) as conn:
            conn.request(
                "POST",
                "/v1/responses",
                json.dumps(payload),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read())

    case_dir = tmp_path / "responses-bg"
    case_dir.mkdir()
    lab, box = _launch_http(
        case_dir,
        "Cuda",
        ranks=1,
        fixture_flags={"disable_metrics_counter": True},
    )
    try:
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 1}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}

        # 1. Queued background ack returns HTTP 200 status="queued" -> MUST NOT verify stage.
        scope_bg = search.begin_stage("measure-responses-bg", monotonic() + 15.0)
        status, body = post_responses(lab, {"input": "bg", "background": True})
        assert status == 200 and body["status"] == "queued"
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_bg, {"status": "completed"}, monotonic() + 15.0, {})
        assert lab.completed_inference_requests() == 0

        # 2. Failed HTTP 200 response payload -> MUST NOT verify stage.
        scope_fail = search.begin_stage("measure-responses-failed", monotonic() + 15.0)
        status, body = post_responses(lab, {"input": "fail-response"})
        assert status == 200 and body["status"] == "failed"
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_fail, {"status": "completed"}, monotonic() + 15.0, {})
        assert lab.completed_inference_requests() == 0

        # 3. Genuinely completed response -> verifies stage cleanly.
        scope_ok = search.begin_stage("measure-responses-ok", monotonic() + 15.0)
        status, body = post_responses(lab, {"input": "sync-ok"})
        assert status == 200 and body["status"] == "completed"
        defn_ok: dict = {}
        search.finish_stage(scope_ok, {"status": "completed"}, monotonic() + 15.0, defn_ok)
        assert defn_ok["box_request_audit"]["verified"] is True
        assert defn_ok["box_request_audit"]["counter_source"] == "proxy_stage"
        assert defn_ok["box_request_audit"]["completed_requests_delta"] == 1
        assert lab.completed_inference_requests() == 1

        # 4. Truncated max_output_tokens incomplete response verifies like finish_reason=length.
        scope_inc = search.begin_stage("measure-responses-incomplete-max", monotonic() + 15.0)
        status, body = post_responses(lab, {"input": "incomplete-max"})
        assert status == 200 and body["status"] == "incomplete"
        defn_inc: dict = {}
        search.finish_stage(scope_inc, {"status": "completed"}, monotonic() + 15.0, defn_inc)
        assert defn_inc["box_request_audit"]["verified"] is True
        assert defn_inc["box_request_audit"]["completed_requests_delta"] == 1
        assert lab.completed_inference_requests() == 2
    finally:
        assert box.close() is True


def test_metrics_present_two_stage_late_prior_completion_does_not_verify_next_stage(
    tmp_path: Path,
):
    """With /metrics present, a late completion from Stage 1 cannot verify Stage 2."""
    from types import SimpleNamespace

    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    def stream_until_done(lab, prompt: str, *, max_tokens: int = 2) -> list[int]:
        parsed = urlparse(lab.base_url)
        with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=10.0)) as conn:
            conn.request(
                "POST",
                "/v1/completions",
                json.dumps({"prompt": prompt, "max_tokens": max_tokens, "stream": True}),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            tokens: list[int] = []
            while True:
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                frame = json.loads(payload)
                for choice in frame["choices"]:
                    tokens.extend(choice.get("token_ids") or ())
            return tokens

    case_dir = tmp_path / "metrics-two-stage"
    case_dir.mkdir()
    lab, box = _launch_http(case_dir, "Cuda", ranks=1)
    try:
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 1}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}

        # Stage 1 starts a request that stays in flight past Stage 1 close.
        scope_1 = search.begin_stage("measure-prior-1", monotonic() + 15.0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            prior_fut = pool.submit(stream_until_done, lab, "hold-metrics-late-1", max_tokens=2)
            _wait(lambda: (case_dir / "hold-metrics-late-1.waiting").is_file())
            defn_1: dict = {}
            search.finish_stage(
                scope_1, {"status": "candidate_failure"}, monotonic() + 15.0, defn_1
            )
            assert defn_1["box_request_audit"]["verified"] is False

            # Stage 2 begins while metrics are still at 0.0, then Stage 1's request finishes.
            metrics_before_2 = lab.request_success_total(monotonic() + 5.0)
            assert metrics_before_2 == 0.0
            scope_2 = search.begin_stage("measure-next-2", monotonic() + 15.0)
            (case_dir / "hold-metrics-late-1.release").write_text("go", encoding="utf-8")
            assert prior_fut.result(timeout=10.0) == [1, 2]

            # Server-wide /metrics DID advance 0.0 -> 1.0, yet Stage 2 owns zero completions
            # and MUST fail closed.
            assert lab.request_success_total(monotonic() + 5.0) == 1.0
            with pytest.raises(
                BoxSearchError, match="incomplete native HTTP Box stage request count"
            ):
                search.finish_stage(scope_2, {"status": "completed"}, monotonic() + 15.0, {})

        # Positive control: Stage 3 owns a real completion and verifies both proxy and /metrics.
        scope_3 = search.begin_stage("measure-positive-3", monotonic() + 15.0)
        assert stream_until_done(lab, "positive-control-3", max_tokens=2) == [1, 2]
        defn_3: dict = {}
        search.finish_stage(scope_3, {"status": "completed"}, monotonic() + 15.0, defn_3)
        assert defn_3["box_request_audit"]["verified"] is True
        assert defn_3["box_request_audit"]["counter_source"] == "proxy_stage+metrics"
        assert defn_3["box_request_audit"]["completed_requests_delta"] == 1
        assert defn_3["box_request_audit"]["metrics_delta"] == 1.0
    finally:
        assert box.close() is True


def test_proxy_captures_stage_before_reading_request_body(tmp_path: Path):
    """A request paused in the body reader across A -> B stays owned by A, never crediting B."""
    import socket as _socket
    from types import SimpleNamespace

    from inferrsi.harness.executor.serving.box_search import BoxSearchError, NativeVllmBoxSearch

    case_dir = tmp_path / "body-hold"
    case_dir.mkdir()
    lab, box = _launch_http(case_dir, "Cuda", ranks=1)
    try:
        search = NativeVllmBoxSearch.__new__(NativeVllmBoxSearch)
        search.formal = False
        search._lab = lab
        search.box = box
        search._stage_identity = box.identity
        search.require_owner = lambda: None
        search.profile = SimpleNamespace(
            warmup_requests=1,
            is_compound=False,
            native_serve={"control_plane": "native_http"},
        )
        search.settings = {"scenarios": [{"requests": 1}], "quality": {"samples": 1}}
        search._timeout = 5.0
        search.end = monotonic() + 30.0
        search._current_evidence = {"drain_window_verification": {"verified": False, "stages": []}}

        parsed = urlparse(lab.base_url)
        assert parsed.hostname is not None and parsed.port is not None
        assert lab._proxy is not None

        # Stage A: complete one request AND hold a second request inside _read_request_body.
        scope_a = search.begin_stage("measure-body-a", monotonic() + 15.0)
        assert _tokens(lab, prompt="stage-a-first") == [1, 2]

        payload = json.dumps({"prompt": "stage-a-held-body", "max_tokens": 2}).encode("utf-8")
        headers = (
            b"POST /v1/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
        )
        with _socket.create_connection((parsed.hostname, parsed.port), timeout=10.0) as held_sock:
            held_sock.sendall(headers + payload[:10])
            # Confirm proxy admitted the request and registered it before body read finished.
            _wait(lambda: len(lab._proxy._in_flight) == 1)

            defn_a: dict = {}
            search.finish_stage(scope_a, {"status": "completed"}, monotonic() + 15.0, defn_a)
            assert defn_a["box_request_audit"]["verified"] is True
            assert defn_a["box_request_audit"]["completed_requests_delta"] == 1
            assert defn_a["box_request_audit"]["metrics_delta"] == 1.0

            # Stage B starts with no new requests, then Stage A's held body resumes and finishes.
            scope_b = search.begin_stage("measure-body-b", monotonic() + 15.0)
            held_sock.sendall(payload[10:])
            raw_resp = bytearray()
            while True:
                chunk = held_sock.recv(4096)
                if not chunk:
                    break
                raw_resp.extend(chunk)
        assert raw_resp.startswith(b"HTTP/1.1 200")
        _wait(lambda: len(lab._proxy._in_flight) == 0)
        # Backend /metrics advanced (1.0 -> 2.0), but Stage B owns 0 completions -> MUST fail.
        assert lab.request_success_total(monotonic() + 5.0) == 2.0
        with pytest.raises(BoxSearchError, match="incomplete native HTTP Box stage request count"):
            search.finish_stage(scope_b, {"status": "completed"}, monotonic() + 15.0, {})

        # S4 must detect a failed admission even when the proxy and engine success totals agree.
        search.settings["sampling"] = {"s4": {"stop": "enforce"}}
        scope_retry = search.begin_stage("measure-retry", monotonic() + 15.0)
        with _socket.create_connection((parsed.hostname, parsed.port), timeout=10.0) as bad_sock:
            bad_sock.sendall(
                b"POST /v1/completions HTTP/1.1\r\n"
                b"Host: localhost\r\n"
                b"Content-Length: -1\r\n"
                b"Connection: close\r\n\r\n"
            )
            bad_resp = bad_sock.recv(4096)
        assert bad_resp.startswith(b"HTTP/1.1 400")
        _wait(lambda: len(lab._proxy._in_flight) == 0)
        assert _tokens(lab, prompt="retry") == [1, 2]
        retry: dict = {}
        with pytest.raises(BoxSearchError, match="proxy counter"):
            search.finish_stage(
                scope_retry, {"status": "completed", "s4": {"requests": 1}},
                monotonic() + 15.0, retry,
            )
        audit = retry["box_request_audit"]
        assert not audit["verified"] and audit["admitted_requests_delta"] == 2
        assert audit["failed_requests_delta"] == audit["completed_requests_delta"] == 1
        assert audit["in_flight"] == 0
        del search.settings["sampling"]

        # Fresh request admitted during Stage C earns credit and verifies cleanly.
        scope_c = search.begin_stage("measure-body-c", monotonic() + 15.0)
        assert _tokens(lab, prompt="stage-c-fresh") == [1, 2]
        defn_c: dict = {}
        search.finish_stage(scope_c, {"status": "completed"}, monotonic() + 15.0, defn_c)
        assert defn_c["box_request_audit"]["verified"] is True
        assert defn_c["box_request_audit"]["counter_source"] == "proxy_stage+metrics"
        assert defn_c["box_request_audit"]["completed_requests_delta"] == 1
        assert defn_c["box_request_audit"]["metrics_delta"] == 1.0
    finally:
        assert box.close() is True


def test_unavailable_profiling_endpoint_allows_next_inference_stage(tmp_path: Path):
    lab, box = _launch_http(tmp_path, fixture_flags={"missing_routes": ["/start_profile"]})
    try:
        assert lab.begin_inference_stage("profile")
        parsed = urlparse(lab.base_url)
        with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)) as conn:
            for route in ("/start_profile", "/stop_profile"):
                conn.request(
                    "POST",
                    route,
                    body=b"{}",
                    headers={
                        "Content-Type": "application/json",
                        "X-Inferrsi-Box-Profiler": "profile",
                    },
                )
                response = conn.getresponse()
                response.read()
                assert response.status == 403
        with pytest.raises(BoxError) as err:
            lab.start_profile(monotonic() + 5.0)
        assert err.value.code == "restart_required"
        assert lab.finish_inference_stage("profile") == 0
        assert not lab.isolated
        assert not lab.profiler_active
        assert lab.begin_inference_stage("measure")
        assert _tokens(lab) == [1, 2]
        assert lab.finish_inference_stage("measure") == 1
    finally:
        assert box.close() is True


def test_controller_uds_boundary_and_inference_isolation(tmp_path: Path):
    """Verify owner-only UDS control boundary and 403 blocking of control APIs on base_url."""
    lab, box = _launch_http(tmp_path, "Ascend", ranks=1)
    try:
        assert lab.startup["control_transport"] == "controller_uds"
        assert lab._uds_path is not None
        euid = os.geteuid()
        dir_st = os.lstat(lab._uds_path.parent)
        sock_st = os.lstat(lab._uds_path)
        assert stat.S_ISDIR(dir_st.st_mode) and stat.S_IMODE(dir_st.st_mode) == 0o700
        assert dir_st.st_uid == euid
        assert stat.S_ISSOCK(sock_st.st_mode) and stat.S_IMODE(sock_st.st_mode) == 0o600
        assert sock_st.st_uid == euid

        before = _fixture_state(tmp_path)
        parsed = urlparse(lab.base_url)

        def raw_req(method: str, path: str, body: dict | None = None) -> int:
            with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)) as conn:
                if body is None:
                    conn.request(method, path)
                else:
                    conn.request(
                        method,
                        path,
                        json.dumps(body),
                        {"Content-Type": "application/json"},
                    )
                resp = conn.getresponse()
                resp.read()
                return resp.status

        # Benign inference and observability routes remain accessible on base_url.
        assert raw_req("GET", "/health") == 200
        assert raw_req("GET", "/metrics") == 200
        assert raw_req("POST", "/tokenize", {"prompt": "hi"}) == 200
        assert _tokens(lab) == [1, 2]

        # Privileged control routes, traversal tricks, and unsafe methods are blocked (403).
        for method, path, body in (
            ("GET", "/is_paused", None),
            ("GET", "/openapi.json", None),
            ("POST", "/collective_rpc", {"method": "box_boot_json", "args": []}),
            ("POST", "/pause?mode=wait", None),
            ("POST", "/resume", None),
            ("POST", "/reset_prefix_cache", None),
            ("POST", "/start_profile", {}),
            ("POST", "/stop_profile", {}),
            ("POST", "/sleep", None),
            ("POST", "/v1/../pause?mode=wait", None),
            ("POST", "//pause?mode=wait", None),
            ("POST", "/%70ause?mode=wait", None),
            ("DELETE", "/v1/completions", None),
        ):
            assert raw_req(method, path, body) == 403, (method, path)

        assert lab.begin_inference_stage("profile-active-token")
        try:
            for route in ("/start_profile", "/stop_profile"):
                with closing(HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)) as conn:
                    conn.request(
                        "POST",
                        route,
                        json.dumps({}),
                        {
                            "Content-Type": "application/json",
                            "X-Inferrsi-Box-Profiler": "profile-active-token",
                        },
                    )
                    resp = conn.getresponse()
                    resp.read()
                    assert resp.status == 403, route
        finally:
            assert lab.finish_inference_stage("profile-active-token") == 0

        after = _fixture_state(tmp_path)
        assert after["pause_modes"] == before["pause_modes"]
        assert after["reset_cache_calls"] == before["reset_cache_calls"]
        assert after["profile_start_calls"] == 0
        assert after["profile_stop_calls"] == 0
        assert lab.is_paused(monotonic() + 5.0) is False

        # Weakening the UDS dir permissions fails the boundary verification closed.
        os.chmod(lab._uds_path.parent, 0o755)
        try:
            with pytest.raises(BoxError) as err:
                lab._verify_uds_boundary()
            assert err.value.code == "in_doubt"
        finally:
            os.chmod(lab._uds_path.parent, 0o700)
    finally:
        assert box.close() is True


def _send_partial_post(base_url: str, path: str, payload: dict) -> tuple[object, bytes]:
    import socket as _socket

    parsed = urlparse(base_url)
    assert parsed.hostname is not None and parsed.port is not None
    raw_body = json.dumps(payload).encode("utf-8")
    raw_headers = (
        f"POST {path} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(raw_body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode("ascii")
    sock = _socket.create_connection((parsed.hostname, parsed.port), timeout=10.0)
    sock.sendall(raw_headers + raw_body[:10])
    return sock, raw_body[10:]


def _finish_raw_post(sock, remainder: bytes) -> bytes:
    sock.sendall(remainder)
    chunks = bytearray()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


def test_run_check_proxy_gate_blocks_public_and_slow_body_then_recovers(tmp_path: Path):
    """Check window rejects public and slow-body requests, then recovers on settled exits."""
    lab, box = _launch_http(tmp_path, "Ascend", ranks=1, timeout=8.0)
    try:
        _ok(box.source(MODULE))
        assert lab._proxy is not None
        assert lab.base_url is not None

        held_sock, remainder = _send_partial_post(
            lab.base_url, "/v1/completions", {"prompt": "slow-body-check", "max_tokens": 2}
        )
        try:
            _wait(lambda: len(lab._proxy._in_flight) == 1)
            with ThreadPoolExecutor(max_workers=1) as pool:
                check_fut = pool.submit(
                    box.check, "tokenize", {"prompt": "hold-tok-gate"}
                )
                _wait(lambda: (tmp_path / "hold-tok-gate.waiting").is_file())
                assert lab._proxy.check_window_active is True

                for path, payload in (
                    ("/health", None),
                    ("/tokenize", {"prompt": "blocked"}),
                    ("/v1/completions", {"prompt": "blocked", "max_tokens": 2}),
                ):
                    conn, resp = _request(lab, path, payload)
                    with closing(conn), resp:
                        assert resp.status == 503
                        assert "error" in json.load(resp)

                raw_slow = _finish_raw_post(held_sock, remainder)
                assert raw_slow.startswith(b"HTTP/1.1 503")
                assert b"check window" in raw_slow
                _wait(lambda: len(lab._proxy._in_flight) == 0)

                (tmp_path / "hold-tok-gate.release").touch()
                checked = _ok(check_fut.result(timeout=8.0))
        finally:
            held_sock.close()

        assert checked["output"]["token_ids"] == list(map(ord, "hold-tok-gate"))
        assert checked["witnesses"][TARGET]["calls"] == 0
        assert checked["witnesses"][TARGET]["hit"] is False
        assert lab._proxy.check_window_active is False
        assert not box.isolated
        assert not lab.isolated
        assert _status(lab, "/health") == 200
        assert _tokens(lab) == [1, 2]

        err_res = box.check("generate", {"prompt": "err-check-settled"})
        assert err_res["code"] != "in_doubt"
        assert lab._proxy.check_window_active is False
        assert not box.isolated
        assert not lab.isolated
        assert _status(lab, "/health") == 200
        assert _tokens(lab) == [1, 2]

        pre_cancel = Event()
        pre_cancel.set()
        cancelled = box.check("tokenize", {"prompt": "abc"}, cancellation=pre_cancel)
        assert cancelled["code"] == "cancelled"
        assert lab._proxy.check_window_active is False
        assert not box.isolated
        assert not lab.isolated
        assert _status(lab, "/health") == 200
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True


def test_run_check_waits_for_in_flight_dispatch_before_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pre-gate admitted upstream dispatches drain while paused before arm() and _resume()."""
    from inferrsi.box.repos.vllm_common import http_lab as http_lab_mod

    lab, box = _launch_http(tmp_path, "Ascend", ranks=1, timeout=8.0)
    try:
        _ok(box.source(MODULE))
        assert lab._proxy is not None
        assert lab._participants is not None

        dispatch_entered = Event()
        release_dispatch = Event()
        order: list[str] = []
        intercepted = False
        orig_request = http_lab_mod._UnixHTTPConnection.request

        def gated_request(self, method, url, *args, **kwargs):
            nonlocal intercepted
            if not intercepted and url == "/v1/completions" and lab._proxy._active_dispatches > 0:
                intercepted = True
                dispatch_entered.set()
                assert release_dispatch.wait(timeout=8.0)
            return orig_request(self, method, url, *args, **kwargs)

        orig_arm = lab._participants.arm
        orig_resume = lab._resume

        def traced_arm(*args, **kwargs):
            assert lab._proxy.check_window_active is True
            order.append(f"arm:{lab._proxy._active_dispatches}")
            return orig_arm(*args, **kwargs)

        def traced_resume(*args, **kwargs):
            assert lab._proxy.check_window_active is True
            order.append(f"resume:{lab._proxy._active_dispatches}")
            return orig_resume(*args, **kwargs)

        monkeypatch.setattr(http_lab_mod._UnixHTTPConnection, "request", gated_request)
        monkeypatch.setattr(lab._participants, "arm", traced_arm)
        monkeypatch.setattr(lab, "_resume", traced_resume)

        with ThreadPoolExecutor(max_workers=2) as pool:
            public_fut = pool.submit(
                _status, lab, "/v1/completions", {"prompt": "pre-gate-dispatch"}
            )
            assert dispatch_entered.wait(timeout=5.0)
            check_fut = pool.submit(
                box.check,
                "generate",
                {"prompt": "after-dispatch-drain", "sampling_params": {"max_tokens": 2}},
            )
            _wait(lambda: lab._proxy.check_window_active)
            _wait(lambda: lab.is_paused(monotonic() + 2.0) is True)
            assert not order
            assert not check_fut.done()

            release_dispatch.set()
            assert public_fut.result(timeout=5.0) == 503
            checked = _ok(check_fut.result(timeout=8.0))

        assert order[:2] == ["arm:0", "resume:0"]
        assert checked["witnesses"][TARGET]["calls"] == 2
        assert lab._proxy.check_window_active is False
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True


def test_run_check_in_flight_cancel_transition_stays_closed_until_respawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """In-flight check cancellation keeps admission closed through isolation until respawn."""
    lab, box = _launch_http(tmp_path, "Ascend", ranks=1, timeout=8.0)
    try:
        _ok(box.source(MODULE))
        assert lab._proxy is not None
        assert lab.base_url is not None
        old_identity = box.identity
        proxy = lab._proxy

        in_isolate = Event()
        finish_isolate = Event()
        transition_log: list[tuple[str, bool, bool]] = []
        orig_isolate = lab.isolate
        orig_exit = proxy.exit_check_window
        isolate_hook_used = False

        def traced_isolate():
            nonlocal isolate_hook_used
            transition_log.append(("isolate_enter", lab.isolated, proxy.check_window_active))
            if not isolate_hook_used:
                isolate_hook_used = True
                in_isolate.set()
                assert finish_isolate.wait(timeout=8.0)
            orig_isolate()
            transition_log.append(("isolate_done", lab.isolated, proxy.check_window_active))

        def traced_exit():
            transition_log.append(("exit_enter", lab.isolated, proxy.check_window_active))
            orig_exit()
            transition_log.append(("exit_done", lab.isolated, proxy.check_window_active))

        monkeypatch.setattr(lab, "isolate", traced_isolate)
        monkeypatch.setattr(proxy, "exit_check_window", traced_exit)

        held_sock, remainder = _send_partial_post(
            lab.base_url, "/v1/completions", {"prompt": "slow-body-cancel", "max_tokens": 2}
        )
        try:
            _wait(lambda: len(proxy._in_flight) == 1)
            cancel_ev = Event()
            with ThreadPoolExecutor(max_workers=1) as pool:
                check_fut = pool.submit(
                    box.check,
                    "tokenize",
                    {"prompt": "hold-tok-cancel"},
                    cancellation=cancel_ev,
                )
                _wait(lambda: (tmp_path / "hold-tok-cancel.waiting").is_file())
                cancel_ev.set()
                (tmp_path / "hold-tok-cancel.release").touch()
                assert in_isolate.wait(timeout=5.0)

                assert _status(lab, "/health") == 503
                raw_slow = _finish_raw_post(held_sock, remainder)
                assert raw_slow.startswith(b"HTTP/1.1 503")

                finish_isolate.set()
                res = check_fut.result(timeout=8.0)
        finally:
            held_sock.close()

        assert (res["code"], res["phase"]) == ("in_doubt", "in_doubt")
        assert box.isolated is True
        assert lab.isolated is True
        assert proxy.check_window_active is False
        assert ("isolate_enter", False, True) in transition_log
        assert ("isolate_done", True, True) in transition_log
        assert ("exit_enter", True, True) in transition_log
        assert ("exit_done", True, False) in transition_log
        assert transition_log.index(("isolate_done", True, True)) < transition_log.index(
            ("exit_enter", True, True)
        )

        assert _status(lab, "/health") == 503
        assert _status(lab, "/v1/completions", {"prompt": "still-isolated"}) == 503

        cancel_ev.clear()
        assert box.isolated is True
        assert lab.isolated is True
        assert _status(lab, "/health") == 503
        assert _status(lab, "/v1/completions", {"prompt": "after-clear"}) == 503

        pre_set = Event()
        pre_set.set()
        still_isolated = box.check("tokenize", {"prompt": "no-clear"}, cancellation=pre_set)
        assert still_isolated["code"] == "in_doubt"
        assert box.isolated is True
        assert lab.isolated is True

        respawn = _ok(box.reset("respawn"))
        assert respawn["old_domain_empty"] is True
        assert box.identity.instance_id != old_identity.instance_id
        assert box.identity.activation_id != old_identity.activation_id
        assert box.isolated is False
        assert lab.isolated is False
        assert _status(lab, "/health") == 200
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True


def test_run_check_residual_aborted_prefix_cache_reset_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify independent negative, pre-check, post-check, and refusal prefix-cache resets."""
    from inferrsi.box.protocol import Command, Identity, encode, receipt

    lab, box = _launch_http(tmp_path, "Ascend", enable_prefix_caching=False)
    try:
        _ok(box.source(MODULE))

        before_neg = _fixture_state(tmp_path)["reset_cache_calls"]
        _ok(box.check("generate", {"prompt": "clean-neg", "sampling_params": {"max_tokens": 2}}))
        assert _fixture_state(tmp_path)["reset_cache_calls"] == before_neg
        assert lab.last_drain_audit == {"mode": "wait", "residual_aborted": False}
        assert not box.isolated

        before_pre = _fixture_state(tmp_path)["reset_cache_calls"]
        with ThreadPoolExecutor(max_workers=1) as pool:
            hung = pool.submit(_status, lab, "/v1/completions", {"prompt": "hang-precheck-reset"})
            _wait(lambda: (tmp_path / "hang-precheck-reset.waiting").is_file())
            _ok(
                box.check(
                    "generate",
                    {"prompt": "after-precheck-abort", "sampling_params": {"max_tokens": 2}},
                )
            )
            assert hung.result(timeout=5.0) == 499
        assert _fixture_state(tmp_path)["reset_cache_calls"] == before_pre + 1
        assert not box.isolated
        assert _tokens(lab) == [1, 2]

        before_post = _fixture_state(tmp_path)["reset_cache_calls"]
        post_res = box.check("generate", {"prompt": "err-tail-postcheck"})
        assert post_res["code"] != "in_doubt"
        assert lab.last_drain_audit == {"mode": "abort", "residual_aborted": True}
        assert _fixture_state(tmp_path)["reset_cache_calls"] == before_post + 1
        assert not box.isolated
        assert not lab.isolated
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True

    def make_double(pre_aborted: bool, post_aborted: bool, reset_ok: bool, arm_rejects: bool):
        cfg = VllmConfig(model="fixture", allowed_modules=(MODULE,), allowed_targets=(TARGET,))
        dbl = NativeHttpVllmLab(cfg, "double-lease", None)
        ident = Identity("inst-1", "double-lease", "worker-0", 0, "act-1")
        dbl._identity = ident
        events: list[str] = []
        pauses = iter((pre_aborted, post_aborted))

        class FakeProxy:
            def __init__(self) -> None:
                self._depth = 0

            @property
            def check_window_active(self) -> bool:
                return self._depth > 0

            def enter_check_window(self) -> None:
                self._depth += 1
                events.append("gate_enter")

            def wait_for_dispatches(self, deadline, cancellation=None) -> None:
                events.append("wait_dispatches")

            def exit_check_window(self) -> None:
                events.append(f"gate_exit:isolated={dbl.isolated}")
                self._depth = max(0, self._depth - 1)

        class FakeParticipants:
            def arm(self, command, external_ids):
                events.append("arm")
                if arm_rejects:
                    return encode(
                        receipt(
                            command,
                            ident,
                            "invalid_request",
                            phase="rejected",
                            details={"reason": "rejected-arm"},
                        )
                    )
                return None

            def finish(self, command, output, policy):
                events.append("finish")
                return (
                    encode(
                        receipt(
                            command,
                            ident,
                            "ok",
                            phase="observed",
                            details={"completed": True, "output": output, "witnesses": {}},
                        )
                    ),
                    ident,
                )

            def abort(self, command):
                events.append("abort")
                return (
                    encode(
                        receipt(
                            command,
                            ident,
                            "invalid_request",
                            phase="rejected",
                            details={"reason": "aborted"},
                        )
                    ),
                    ident,
                )

        dbl._proxy = FakeProxy()
        dbl._participants = FakeParticipants()
        monkeypatch.setattr(
            dbl,
            "_pause_and_quiesce",
            lambda deadline, cancellation, *, allow_abort_escalation: (
                events.append(f"pause:{allow_abort_escalation}"),
                next(pauses),
            )[1],
        )
        monkeypatch.setattr(
            dbl,
            "_reset_prefix_cache",
            lambda deadline, cancellation: (events.append("reset"), reset_ok)[1],
        )
        monkeypatch.setattr(
            dbl,
            "_resume",
            lambda deadline, cancellation: events.append("resume"),
        )
        monkeypatch.setattr(
            dbl,
            "_workload",
            lambda *args, **kwargs: (events.append("workload"), {"token_ids": [1]})[1],
        )
        monkeypatch.setattr(
            dbl,
            "isolate",
            lambda: (
                events.append(f"isolate:gate={dbl._proxy.check_window_active}"),
                setattr(dbl, "_isolated", True),
            )[0],
        )
        cmd = Command(
            "check",
            "op-1",
            "tx-1",
            monotonic() + 10.0,
            ident,
            {"workload": "tokenize", "input": {"prompt": "hi"}},
        )
        return dbl, cmd, events

    dbl_rej, cmd_rej, ev_rej = make_double(True, False, True, True)
    dbl_rej.exchange(cmd_rej.wire(), cmd_rej.deadline, None)
    assert ev_rej == [
        "gate_enter",
        "pause:True",
        "wait_dispatches",
        "reset",
        "arm",
        "resume",
        "gate_exit:isolated=False",
    ]
    assert dbl_rej.isolated is False

    dbl_post_ok, cmd_post_ok, ev_post_ok = make_double(False, True, True, False)
    dbl_post_ok.exchange(cmd_post_ok.wire(), cmd_post_ok.deadline, None)
    assert ev_post_ok == [
        "gate_enter",
        "pause:True",
        "wait_dispatches",
        "arm",
        "resume",
        "workload",
        "pause:False",
        "reset",
        "finish",
        "resume",
        "gate_exit:isolated=False",
    ]
    assert dbl_post_ok.isolated is False

    dbl_post_refuse, cmd_post_refuse, ev_post_refuse = make_double(False, True, False, False)
    with pytest.raises(BoxError) as refuse_err:
        dbl_post_refuse.exchange(cmd_post_refuse.wire(), cmd_post_refuse.deadline, None)
    assert refuse_err.value.code == "in_doubt"
    assert dbl_post_refuse.isolated is True
    assert dbl_post_refuse._proxy.check_window_active is False
    assert ev_post_refuse == [
        "gate_enter",
        "pause:True",
        "wait_dispatches",
        "arm",
        "resume",
        "workload",
        "pause:False",
        "reset",
        "isolate:gate=True",
        "gate_exit:isolated=True",
    ]


def test_run_check_refused_prefix_cache_reset_transition_isolates_until_respawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Refused pre-check prefix-cache reset keeps admission closed through isolation to respawn."""
    lab, box = _launch_http(
        tmp_path,
        "Ascend",
        enable_prefix_caching=False,
        fixture_flags={"fail_reset_cache_once": True},
    )
    try:
        _ok(box.source(MODULE))
        assert lab._proxy is not None
        assert lab.base_url is not None
        old_identity = box.identity
        proxy = lab._proxy
        before = _fixture_state(tmp_path)

        in_isolate = Event()
        finish_isolate = Event()
        transition_log: list[tuple[str, bool, bool]] = []
        orig_isolate = lab.isolate
        orig_exit = proxy.exit_check_window
        isolate_hook_used = False

        def traced_isolate():
            nonlocal isolate_hook_used
            transition_log.append(("isolate_enter", lab.isolated, proxy.check_window_active))
            if not isolate_hook_used:
                isolate_hook_used = True
                in_isolate.set()
                assert finish_isolate.wait(timeout=8.0)
            orig_isolate()
            transition_log.append(("isolate_done", lab.isolated, proxy.check_window_active))

        def traced_exit():
            transition_log.append(("exit_enter", lab.isolated, proxy.check_window_active))
            orig_exit()
            transition_log.append(("exit_done", lab.isolated, proxy.check_window_active))

        monkeypatch.setattr(lab, "isolate", traced_isolate)
        monkeypatch.setattr(proxy, "exit_check_window", traced_exit)

        held_sock, remainder = _send_partial_post(
            lab.base_url, "/v1/completions", {"prompt": "slow-body-refuse", "max_tokens": 2}
        )
        try:
            _wait(lambda: len(proxy._in_flight) == 1)
            with ThreadPoolExecutor(max_workers=2) as pool:
                hung = pool.submit(
                    _status, lab, "/v1/completions", {"prompt": "hang-precheck-refuse"}
                )
                _wait(lambda: (tmp_path / "hang-precheck-refuse.waiting").is_file())
                lab.wait_timeout = 0.25
                check_fut = pool.submit(
                    box.check,
                    "generate",
                    {"prompt": "refused-reset", "sampling_params": {"max_tokens": 2}},
                )
                assert in_isolate.wait(timeout=5.0)

                assert _status(lab, "/health") == 503
                raw_slow = _finish_raw_post(held_sock, remainder)
                assert raw_slow.startswith(b"HTTP/1.1 503")

                finish_isolate.set()
                res = check_fut.result(timeout=8.0)
                assert hung.result(timeout=5.0) == 499
        finally:
            held_sock.close()

        assert (res["code"], res["phase"]) == ("in_doubt", "in_doubt")
        assert box.isolated is True
        assert lab.isolated is True
        assert proxy.check_window_active is False
        assert transition_log.index(("isolate_done", True, True)) < transition_log.index(
            ("exit_enter", True, True)
        )
        after = _fixture_state(tmp_path)
        assert after["reset_cache_calls"] == before["reset_cache_calls"] + 1
        assert after["resume_calls"] == before["resume_calls"]
        assert _status(lab, "/health") == 503
        assert _status(lab, "/v1/completions", {"prompt": "isolated-after-refuse"}) == 503

        respawn = _ok(box.reset("respawn"))
        assert respawn["old_domain_empty"] is True
        assert box.identity.instance_id != old_identity.instance_id
        assert box.identity.activation_id != old_identity.activation_id
        assert box.isolated is False
        assert lab.isolated is False
        assert _status(lab, "/health") == 200
        assert _tokens(lab) == [1, 2]
    finally:
        assert box.close() is True


def test_inference_proxy_upstream_drop_before_vs_after_headers():
    """Pre-header upstream failures return 502; post-header drops close without 502 injection."""
    import http.client
    import socket as _socket
    import struct
    from tempfile import TemporaryDirectory

    from inferrsi.box.repos.vllm_common.http_lab import _InferenceProxy

    if os.name != "posix" or not hasattr(socketserver, "UnixStreamServer"):
        pytest.skip("native HTTP proxy requires POSIX Unix domain sockets")

    temp_base = "/tmp" if Path("/tmp").is_dir() else None
    sock_dir = TemporaryDirectory(prefix="px-", dir=temp_base)
    uds_path = Path(sock_dir.name) / "u.sock"

    class FaultHandler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            raw_headers = bytearray()
            while b"\r\n\r\n" not in raw_headers:
                chunk = self.connection.recv(4096)
                if not chunk:
                    return
                raw_headers.extend(chunk)
            head, tail = bytes(raw_headers).split(b"\r\n\r\n", 1)
            content_length = 0
            for line in head.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    content_length = int(line.split(b":", 1)[1].strip())
            body = bytearray(tail)
            while len(body) < content_length:
                chunk = self.connection.recv(content_length - len(body))
                if not chunk:
                    break
                body.extend(chunk)
            mode = json.loads(body)["prompt"]

            if mode == "drop-before-headers":
                return
            if mode == "reset-before-headers":
                self.connection.setsockopt(
                    _socket.SOL_SOCKET, _socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
                return
            if mode == "trunc-chunked-mid":
                frame = b'data: {"choices":[{"text":"a","finish_reason":null}]}\n\n'
                self.connection.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{len(frame):x}\r\n".encode("ascii")
                    + frame
                    + b"\r\n20\r\npartial-chunk"
                )
                return
            if mode == "trunc-chunked-no-eof":
                frame = b'data: {"choices":[{"text":"b","finish_reason":null}]}\n\n'
                self.connection.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{len(frame):x}\r\n".encode("ascii")
                    + frame
                    + b"\r\n"
                )
                return
            if mode == "trunc-content-length":
                self.connection.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 100\r\n\r\n"
                    b'{"partial":'
                )
                return
            if mode == "ok-sse":
                frame = (
                    b'data: {"choices":[{"text":"ok","finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
                self.connection.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{len(frame):x}\r\n".encode("ascii")
                    + frame
                    + b"\r\n0\r\n\r\n"
                )

    class UpstreamServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True
        block_on_close = False

    upstream = UpstreamServer(str(uds_path), FaultHandler)
    upstream_thread = Thread(target=upstream.serve_forever, kwargs={"poll_interval": 0.05})
    upstream_thread.daemon = True
    upstream_thread.start()
    proxy = _InferenceProxy(uds_path, 0, lambda: False)

    def raw_post(prompt: str) -> bytes:
        body = json.dumps({"prompt": prompt}).encode("utf-8")
        req = (
            b"POST /v1/completions HTTP/1.1\r\n"
            b"Host: localhost\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\n".encode("ascii")
            + b"Connection: close\r\n\r\n"
            + body
        )
        with _socket.create_connection(("127.0.0.1", proxy.port), timeout=5.0) as sock:
            sock.sendall(req)
            out = bytearray()
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                out.extend(chunk)
            return bytes(out)

    try:
        for pre_mode in ("drop-before-headers", "reset-before-headers"):
            with closing(HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)) as conn:
                conn.request(
                    "POST",
                    "/v1/completions",
                    json.dumps({"prompt": pre_mode}),
                    {"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                assert resp.status == 502, pre_mode
                assert json.loads(resp.read()) == {"error": "upstream unavailable"}

        for post_mode, marker in (
            ("trunc-chunked-mid", b'"text":"a"'),
            ("trunc-chunked-no-eof", b'"text":"b"'),
        ):
            raw = raw_post(post_mode)
            assert raw.startswith(b"HTTP/1.1 200"), (post_mode, raw)
            assert marker in raw, (post_mode, raw)
            assert b"HTTP/1.1 502" not in raw, (post_mode, raw)
            assert b"upstream unavailable" not in raw, (post_mode, raw)
            assert b"\r\n0\r\n\r\n" not in raw, (post_mode, raw)

            with closing(HTTPConnection("127.0.0.1", proxy.port, timeout=5.0)) as conn:
                conn.request(
                    "POST",
                    "/v1/completions",
                    json.dumps({"prompt": post_mode}),
                    {"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                assert resp.status == 200, post_mode
                with pytest.raises(http.client.IncompleteRead):
                    resp.read()

        raw_cl = raw_post("trunc-content-length")
        assert raw_cl.startswith(b"HTTP/1.1 200"), raw_cl
        assert b'{"partial":' in raw_cl, raw_cl
        assert b"HTTP/1.1 502" not in raw_cl, raw_cl
        assert b"upstream unavailable" not in raw_cl, raw_cl
        assert proxy.completed_requests == 0

        raw_ok = raw_post("ok-sse")
        assert raw_ok.startswith(b"HTTP/1.1 200"), raw_ok
        assert b"data: [DONE]" in raw_ok
        assert raw_ok.endswith(b"\r\n0\r\n\r\n")
        assert proxy.completed_requests == 1
    finally:
        proxy.close()
        upstream.shutdown()
        upstream.server_close()
        upstream_thread.join(timeout=2.0)
        sock_dir.cleanup()


@pytest.mark.parametrize(
    ("config_cls", "engine_args"),
    [
        pytest.param(VllmConfig, {}, id="vllm-default-absent"),
        pytest.param(VllmConfig, {"worker_extension_cls": None}, id="vllm-none"),
        pytest.param(VllmConfig, {"worker_extension_cls": ""}, id="vllm-empty"),
        pytest.param(VllmConfig, {"worker_extension_cls": "   "}, id="vllm-spaces"),
        pytest.param(VllmConfig, {"worker_extension_cls": "\t\n"}, id="vllm-whitespace"),
        pytest.param(VllmConfig, {"worker_extension_cls": 123}, id="vllm-int"),
        pytest.param(VllmConfig, {"worker_extension_cls": True}, id="vllm-bool"),
        pytest.param(
            VllmConfig,
            {"worker_extension_cls": ["native_fixture.AscendExtension"]},
            id="vllm-list",
        ),
        pytest.param(VllmAscendConfig, {"worker_extension_cls": ""}, id="ascend-empty"),
        pytest.param(VllmAscendConfig, {"worker_extension_cls": "  "}, id="ascend-spaces"),
        pytest.param(VllmAscendConfig, {"worker_extension_cls": 42}, id="ascend-int"),
    ],
)
def test_native_http_lab_rejects_missing_or_invalid_worker_extension_cls(
    config_cls, engine_args, tmp_path: Path, monkeypatch
):
    """Fail closed with ValueError before any launch side effect on bad worker_extension_cls."""
    import inferrsi.box.repos.vllm_common.http_lab as http_lab_mod

    config = config_cls(model="fixture", engine_args=engine_args)
    launch_calls: list[tuple[list[str], int]] = []
    dir_calls: list[tuple[tuple, dict]] = []
    write_calls: list[tuple[Path, str]] = []

    def fake_launch(argv, launch_number):
        launch_calls.append((list(argv), launch_number))
        raise AssertionError("launch must not run when worker_extension_cls is invalid")

    def fake_tempdir(*args, **kwargs):
        dir_calls.append((args, kwargs))
        raise AssertionError("TemporaryDirectory must not run when worker_extension_cls is invalid")

    orig_write_text = Path.write_text

    def spy_write_text(self: Path, data: str, *args, **kwargs):
        write_calls.append((self, data))
        return orig_write_text(self, data, *args, **kwargs)

    lab = NativeHttpVllmLab(config, "lease-invalid-ext", fake_launch)
    with pytest.raises(ValueError, match="worker_extension_cls"):
        lab._argv(tmp_path / "env.json", tmp_path / "v.sock")

    monkeypatch.setattr(http_lab_mod, "TemporaryDirectory", fake_tempdir)
    monkeypatch.setattr(Path, "write_text", spy_write_text)
    with pytest.raises(ValueError, match="worker_extension_cls"):
        lab.start(monotonic() + 5.0)

    assert lab.launches == 0
    assert lab._temporary is None
    assert lab._uds_path is None
    assert dir_calls == []
    assert write_calls == []
    assert launch_calls == []


def test_native_http_lab_valid_worker_extension_cls_and_default_ascend_argv(tmp_path: Path):
    """Preserve argv generation for valid VllmConfig extensions and default VllmAscendConfig."""
    from inferrsi.box.repos.vllm_ascend.config import WORKER_EXTENSION_CLS

    env_path = tmp_path / "env.json"
    uds_path = tmp_path / "v.sock"

    default_vllm = VllmConfig(model="fixture")
    assert "worker_extension_cls" not in default_vllm.effective_engine_args()

    valid_vllm = VllmConfig(
        model="fixture",
        engine_args={"worker_extension_cls": "native_fixture.CudaExtension"},
    )
    vllm_argv = NativeHttpVllmLab(valid_vllm, "lease-vllm-ok", None)._argv(env_path, uds_path)
    assert vllm_argv[:6] == [
        sys.executable,
        "-m",
        "inferrsi.box.repos.vllm_common.http_lab",
        str(env_path),
        "vllm",
        "serve",
    ]
    assert vllm_argv[vllm_argv.index("--uds") + 1] == str(uds_path)
    assert vllm_argv[vllm_argv.index("--distributed-executor-backend") + 1] == "mp"
    assert (
        vllm_argv[vllm_argv.index("--worker-extension-cls") + 1]
        == "native_fixture.CudaExtension"
    )
    assert "--enable-prefix-caching" in vllm_argv

    default_ascend = VllmAscendConfig(model="fixture")
    ascend_argv = NativeHttpVllmLab(default_ascend, "lease-ascend-ok", None)._argv(
        env_path, uds_path
    )
    assert ascend_argv[ascend_argv.index("--worker-extension-cls") + 1] == WORKER_EXTENSION_CLS
    assert ascend_argv[ascend_argv.index("--uds") + 1] == str(uds_path)
    assert "--enable-prefix-caching" in ascend_argv
