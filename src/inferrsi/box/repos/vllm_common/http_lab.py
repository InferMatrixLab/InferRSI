"""Box Lab for an owned native vLLM service using public HTTP control endpoints."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import secrets
import socket
import stat
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Condition, Event, Lock, Thread, Timer
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from ...patch import install_specs, module_role
from ...protocol import (
    MAX_DIAGNOSTIC_ENTRIES,
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    BoxError,
    Command,
    Identity,
    LateReceipt,
    decode,
    encode,
    pack_failure_diagnostics,
    receipt,
)
from .config import parse_workload
from .owned import OwnedLab
from .participants import Participants, failure_entry
from .vllm_entrypoint import (
    BOX_COLLECTIVE_RPC_PATH,
    CONTROL_TOKEN_ENV,
    resolve_vllm_python,
)
from .worker_base import decode_json_rpc_value, encode_json_rpc_value

_MANAGED_OPTIONS = frozenset(
    {
        "--config",
        "--host",
        "--port",
        "--uds",
        "--grpc",
        "--grpc-port",
        "--headless",
        "--api-server-count",
        "--middleware",
        "--distributed-executor-backend",
        "--worker-extension-cls",
        "--enable-prefix-caching",
        "--disable-prefix-caching",
        "--no-enable-prefix-caching",
    }
)
_SINGLE_GROUP_PARALLEL_KEYS = (
    "data_parallel_size",
    "pipeline_parallel_size",
    "prefill_context_parallel_size",
    "decode_context_parallel_size",
)
_LEGACY_SOCKET_ENV = "INFERRSI_BOX_SOCKET"
_PROFILE_ACK_LIMIT = 65536
_METRIC_SUCCESS_NAME = "vllm:request_success_total"
_SUCCESSFUL_METRIC_FINISH_REASONS = frozenset({"stop", "length"})
_SUCCESSFUL_SSE_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "function_call"})
_PROM_LABEL_NAME_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_ALLOWED_GET_PATHS = frozenset({"/health", "/version", "/metrics", "/v1/models"})
_ALLOWED_POST_PATHS = frozenset(
    {
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/responses",
        "/tokenize",
        "/detokenize",
    }
)
_COUNTED_INFERENCE_PATHS = frozenset(
    {
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/embeddings",
        "/v1/responses",
    }
)
_FORBIDDEN_BODY = b'{"error":"privileged control route blocked on inference endpoint"}'
_ISOLATED_BODY = b'{"error":"native HTTP Box control plane is isolated"}'
_CHECK_WINDOW_BODY = b'{"error":"native HTTP Box check window is active"}'
_MAX_PROXY_BODY_BYTES = 32 * 1024 * 1024


def _is_allowed_inference_route(method: str, raw_target: str) -> bool:
    """Allow only non-privileged inference/health/metrics routes on the loopback proxy."""
    if (
        not raw_target
        or not raw_target.startswith("/")
        or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_target)
        or "\\" in raw_target
    ):
        return False
    lowered = raw_target.lower()
    if any(token in lowered for token in ("%2f", "%2e", "%5c", "%00")):
        return False
    path = urlsplit(raw_target).path
    if "//" in path:
        return False
    segments = path.split("/")
    if any(seg in (".", "..") for seg in segments):
        return False
    if method in ("GET", "HEAD"):
        if path in _ALLOWED_GET_PATHS:
            return True
        return path.startswith("/v1/models/") and len(segments) == 4 and bool(segments[3])
    if method == "POST":
        return path in _ALLOWED_POST_PATHS
    return False


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP/1.1 client connection over an owner-only POSIX Unix domain socket."""

    def __init__(self, uds_path: str, timeout: float | None = None):
        super().__init__("localhost", timeout=timeout)
        self._uds_path = uds_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None:
            sock.settimeout(self.timeout)
        try:
            sock.connect(self._uds_path)
        except BaseException:
            sock.close()
            raise
        self.sock = sock


def _read_request_body(handler: BaseHTTPRequestHandler) -> bytes:
    transfer = (handler.headers.get("Transfer-Encoding") or "").lower()
    length_header = handler.headers.get("Content-Length")
    if "chunked" in transfer and length_header is not None:
        raise ValueError("conflicting Transfer-Encoding and Content-Length headers")
    if "chunked" in transfer:
        chunks = bytearray()
        while True:
            line = handler.rfile.readline(65536)
            if not line:
                break
            size_text = line.split(b";", 1)[0].strip()
            size = int(size_text, 16)
            if size < 0 or len(chunks) + size > _MAX_PROXY_BODY_BYTES:
                raise ValueError("invalid chunk size")
            if size == 0:
                while True:
                    trailer = handler.rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            chunks.extend(handler.rfile.read(size))
            handler.rfile.read(2)
        return bytes(chunks)
    if not length_header:
        return b""
    length = int(length_header)
    if length < 0 or length > _MAX_PROXY_BODY_BYTES:
        raise ValueError("invalid Content-Length")
    return handler.rfile.read(length) if length > 0 else b""


def _parse_prometheus_labels(text: str) -> tuple[dict[str, str], str] | None:
    """Parse a Prometheus `{k="v",...}` label block and return `(labels, remainder)`."""
    if not text.startswith("{"):
        return None
    idx = 1
    n = len(text)
    labels: dict[str, str] = {}
    while idx < n:
        while idx < n and text[idx] in " \t":
            idx += 1
        if idx < n and text[idx] == "}":
            return labels, text[idx + 1 :]
        name_match = _PROM_LABEL_NAME_RE.match(text, idx)
        if not name_match:
            return None
        name = name_match.group(0)
        idx = name_match.end()
        while idx < n and text[idx] in " \t":
            idx += 1
        if idx >= n or text[idx] != "=":
            return None
        idx += 1
        while idx < n and text[idx] in " \t":
            idx += 1
        if idx >= n or text[idx] != '"':
            return None
        idx += 1
        value_chars: list[str] = []
        closed = False
        while idx < n:
            ch = text[idx]
            idx += 1
            if ch == '"':
                closed = True
                break
            if ch == "\\":
                if idx >= n:
                    return None
                esc = text[idx]
                idx += 1
                # Prometheus text format defines only \\, \" and \n escapes inside label values;
                # fail closed on any unrecognized escape sequence.
                if esc == "n":
                    value_chars.append("\n")
                elif esc in ('"', "\\"):
                    value_chars.append(esc)
                else:
                    return None
            elif ch == "\n":
                return None
            else:
                value_chars.append(ch)
        if not closed:
            return None
        labels[name] = "".join(value_chars)
        while idx < n and text[idx] in " \t":
            idx += 1
        if idx < n and text[idx] == ",":
            idx += 1
            continue
        if idx < n and text[idx] == "}":
            return labels, text[idx + 1 :]
        return None
    return None


def _parse_request_success_total(metrics_text: str) -> float | None:
    """Sum `vllm:request_success_total` across successful `finished_reason` buckets only.

    Fails closed (returns `None`) if the metric is absent, malformed, or omits the
    `finished_reason` label on any sample so failed/aborted requests can never be counted.
    """
    saw_metric = False
    total = 0.0
    prefix_len = len(_METRIC_SUCCESS_NAME)
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or not line.startswith(_METRIC_SUCCESS_NAME):
            continue
        rest = line[prefix_len:]
        if not rest or rest[0] not in "{ \t":
            continue
        saw_metric = True
        if not rest.startswith("{"):
            return None
        parsed = _parse_prometheus_labels(rest)
        if parsed is None:
            return None
        labels, value_part = parsed
        reason = labels.get("finished_reason")
        if not reason:
            return None
        if not value_part or value_part[0] not in " \t":
            return None
        tokens = value_part.split()
        if not tokens or len(tokens) > 2:
            return None
        try:
            value = float(tokens[0])
        except ValueError:
            return None
        if not math.isfinite(value) or value < 0:
            return None
        if reason in _SUCCESSFUL_METRIC_FINISH_REASONS:
            total += value
    return total if saw_metric else None


def _is_successful_response_object(resp_obj: dict[str, Any]) -> bool:
    """Return True iff a Responses API object represents terminal generation completion."""
    if resp_obj.get("error") is not None:
        return False
    status = resp_obj.get("status")
    if status == "completed":
        return True
    if status == "incomplete":
        details = resp_obj.get("incomplete_details")
        return isinstance(details, dict) and details.get("reason") == "max_output_tokens"
    return False


def _is_successful_json_inference_response(
    route_path: str, req_body: bytes, resp_body: bytes
) -> bool:
    """Verify terminal completion evidence for non-streaming HTTP 200 JSON inference responses."""
    if not resp_body:
        return False
    try:
        payload = json.loads(resp_body)
    except ValueError:
        return False
    if not isinstance(payload, dict) or payload.get("error") is not None:
        return False
    if route_path == "/v1/responses":
        if req_body:
            try:
                req_payload = json.loads(req_body)
            except ValueError:
                return False
            if isinstance(req_payload, dict) and req_payload.get("background") is True:
                return False
        return _is_successful_response_object(payload)
    if route_path in ("/v1/completions", "/v1/chat/completions"):
        choices = payload.get("choices")
        return (
            isinstance(choices, list)
            and bool(choices)
            and all(
                isinstance(choice, dict)
                and choice.get("finish_reason") in _SUCCESSFUL_SSE_FINISH_REASONS
                for choice in choices
            )
        )
    if route_path == "/v1/embeddings":
        data = payload.get("data")
        return isinstance(data, list) and bool(data)
    return False


class _SSECompletionTracker:
    """Track whether an SSE stream delivered a complete, non-error terminal response."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self.saw_error = False
        self.saw_finish = False
        self.saw_done = False

    def _consume_line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        payload = line[5:].strip()
        if payload == b"[DONE]":
            self.saw_done = True
            return
        try:
            frame = json.loads(payload)
        except ValueError:
            return
        if isinstance(frame, dict):
            frame_type = frame.get("type")
            if frame.get("error") is not None or frame_type in ("error", "response.failed"):
                self.saw_error = True
            elif frame_type == "response.incomplete":
                resp_obj = frame.get("response")
                if isinstance(resp_obj, dict) and _is_successful_response_object(resp_obj):
                    self.saw_finish = True
                    self.saw_done = True
                else:
                    self.saw_error = True
            elif frame_type == "response.completed":
                resp_obj = frame.get("response")
                if resp_obj is None or (
                    isinstance(resp_obj, dict) and _is_successful_response_object(resp_obj)
                ):
                    self.saw_finish = True
                    self.saw_done = True
                else:
                    self.saw_error = True
            for choice in frame.get("choices") or ():
                if isinstance(choice, dict):
                    reason = choice.get("finish_reason")
                    if reason is not None:
                        if reason in _SUCCESSFUL_SSE_FINISH_REASONS:
                            self.saw_finish = True
                        else:
                            self.saw_error = True

    def feed(self, chunk: bytes) -> None:
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(b"\n")
            if idx < 0:
                if len(self._buf) > MAX_MESSAGE_BYTES:
                    self._buf.clear()
                break
            line = bytes(self._buf[:idx]).rstrip(b"\r")
            del self._buf[: idx + 1]
            self._consume_line(line)

    def finish(self) -> None:
        if self._buf:
            line = bytes(self._buf).rstrip(b"\r")
            self._buf.clear()
            self._consume_line(line)

    @property
    def completed(self) -> bool:
        return self.saw_done and self.saw_finish and not self.saw_error


@dataclass(eq=False)
class _ProxyRequestState:
    stage_id: str | None
    delivering_terminal: bool = False
    counted: bool = False


class _InferenceProxy:
    """Controller-owned loopback HTTP proxy forwarding only non-privileged inference routes."""

    def __init__(self, uds_path: Path, port: int, is_isolated: Callable[[], bool]):
        self._uds_path = str(uds_path)
        self._is_isolated = is_isolated
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._active_upstreams: set[socket.socket] = set()
        self._in_flight: set[_ProxyRequestState] = set()
        self._active_stage_id: str | None = None
        self._stage_admitted = self._stage_completed = self._stage_failed = 0
        self._completed_requests = 0
        self._check_window_depth = 0
        self._active_dispatches = 0
        self._closed = False
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_local_error(self, status: int, body: bytes) -> None:
                self.close_connection = True
                self._headers_sent = True
                with suppress(OSError):
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(body)

            def _handle(self) -> None:
                self._headers_sent = False
                if not _is_allowed_inference_route(self.command, self.path):
                    self._send_local_error(403, _FORBIDDEN_BODY)
                    return
                rejection = proxy._gate_rejection()
                if rejection is not None:
                    self._send_local_error(503, rejection)
                    return
                route_path = urlsplit(self.path).path
                count_request = self.command == "POST" and route_path in _COUNTED_INFERENCE_PATHS
                conn: _UnixHTTPConnection | None = None
                upstream_sock: socket.socket | None = None
                req_state: _ProxyRequestState | None = None
                dispatched = False
                try:
                    if count_request:
                        # Capture stage ownership at route admission, before _read_request_body
                        # can block across a stage transition.
                        req_state = proxy._enter_counted_request()
                    try:
                        body = _read_request_body(self) if self.command == "POST" else b""
                    except (OSError, ValueError):
                        self._send_local_error(400, b'{"error":"malformed request body"}')
                        return
                    headers: dict[str, str] = {}
                    for key, value in self.headers.items():
                        low = key.lower()
                        if low in _HOP_BY_HOP_HEADERS or low in ("host", "content-length"):
                            continue
                        headers[key] = value
                    headers["Host"] = "localhost"
                    headers["Connection"] = "close"
                    if self.command == "POST":
                        headers["Content-Length"] = str(len(body))

                    rejection = proxy._begin_upstream_dispatch()
                    if rejection is not None:
                        self._send_local_error(503, rejection)
                        return
                    dispatched = True
                    conn = _UnixHTTPConnection(proxy._uds_path, timeout=None)
                    conn.connect()
                    upstream_sock = conn.sock
                    rejection = proxy._register_upstream(upstream_sock)
                    if rejection is not None:
                        proxy._finish_upstream_dispatch()
                        dispatched = False
                        self._send_local_error(503, rejection)
                        return
                    conn.request(
                        self.command,
                        self.path,
                        body=body if self.command == "POST" else None,
                        headers=headers,
                    )
                    resp = conn.getresponse()
                    proxy._finish_upstream_dispatch()
                    dispatched = False
                    content_type = (resp.getheader("Content-Type") or "").lower()
                    content_length = resp.getheader("Content-Length")
                    is_sse = "text/event-stream" in content_type
                    stream_chunked = (
                        self.command != "HEAD" and (is_sse or content_length is None)
                    )
                    expected_len = (
                        int(content_length)
                        if (not stream_chunked and content_length is not None)
                        else None
                    )
                    self.send_response(resp.status, resp.reason)
                    for key, value in resp.getheaders():
                        low = key.lower()
                        if low in _HOP_BY_HOP_HEADERS:
                            continue
                        if stream_chunked and low == "content-length":
                            continue
                        self.send_header(key, value)
                    if stream_chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "close")
                    self._headers_sent = True
                    self.end_headers()
                    self.close_connection = True
                    if self.command == "HEAD":
                        return
                    recorded = False
                    if expected_len == 0 and not stream_chunked:
                        self.wfile.flush()
                        return
                    json_buf: bytearray | None = (
                        bytearray()
                        if (count_request and not is_sse and resp.status == 200)
                        else None
                    )
                    json_overflow = False
                    if stream_chunked:
                        tracker = _SSECompletionTracker() if is_sse else None
                        while True:
                            chunk = resp.read1(8192)
                            if not chunk:
                                break
                            if json_buf is not None and not json_overflow:
                                if len(json_buf) + len(chunk) > MAX_MESSAGE_BYTES:
                                    json_overflow = True
                                    json_buf.clear()
                                else:
                                    json_buf.extend(chunk)
                            will_complete = False
                            if tracker is not None and not recorded:
                                tracker.feed(chunk)
                                will_complete = resp.status == 200 and tracker.completed
                            if will_complete and req_state is not None:
                                proxy._mark_delivering_terminal(req_state)
                            try:
                                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                                self.wfile.write(chunk)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                            except BaseException:
                                if will_complete and req_state is not None:
                                    proxy._clear_delivering_terminal(req_state)
                                raise
                            if will_complete:
                                recorded = True
                                if req_state is not None:
                                    proxy._record_completed(req_state)
                        if tracker is not None:
                            tracker.finish()
                            body_ok = tracker.completed
                        else:
                            body_ok = (
                                not json_overflow
                                and json_buf is not None
                                and _is_successful_json_inference_response(
                                    route_path, body, bytes(json_buf)
                                )
                            )
                        will_complete = not recorded and resp.status == 200 and body_ok
                        if will_complete and req_state is not None:
                            proxy._mark_delivering_terminal(req_state)
                        try:
                            self.wfile.write(b"0\r\n\r\n")
                            self.wfile.flush()
                        except BaseException:
                            if will_complete and req_state is not None:
                                proxy._clear_delivering_terminal(req_state)
                            raise
                        if will_complete:
                            recorded = True
                            if req_state is not None:
                                proxy._record_completed(req_state)
                    else:
                        written = 0
                        while True:
                            chunk = resp.read1(65536)
                            if not chunk:
                                break
                            if json_buf is not None and not json_overflow:
                                if len(json_buf) + len(chunk) > MAX_MESSAGE_BYTES:
                                    json_overflow = True
                                    json_buf.clear()
                                else:
                                    json_buf.extend(chunk)
                            next_written = written + len(chunk)
                            will_complete = (
                                not recorded
                                and resp.status == 200
                                and expected_len is not None
                                and next_written == expected_len
                                and not json_overflow
                                and json_buf is not None
                                and _is_successful_json_inference_response(
                                    route_path, body, bytes(json_buf)
                                )
                            )
                            if will_complete and req_state is not None:
                                proxy._mark_delivering_terminal(req_state)
                            try:
                                self.wfile.write(chunk)
                                if will_complete:
                                    self.wfile.flush()
                            except BaseException:
                                if will_complete and req_state is not None:
                                    proxy._clear_delivering_terminal(req_state)
                                raise
                            written = next_written
                            if will_complete:
                                recorded = True
                                if req_state is not None:
                                    proxy._record_completed(req_state)
                        if not recorded:
                            will_complete = (
                                resp.status == 200
                                and (expected_len is None or written == expected_len)
                                and not json_overflow
                                and json_buf is not None
                                and _is_successful_json_inference_response(
                                    route_path, body, bytes(json_buf)
                                )
                            )
                            if will_complete and req_state is not None:
                                proxy._mark_delivering_terminal(req_state)
                            try:
                                self.wfile.flush()
                            except BaseException:
                                if will_complete and req_state is not None:
                                    proxy._clear_delivering_terminal(req_state)
                                raise
                            if will_complete:
                                recorded = True
                                if req_state is not None:
                                    proxy._record_completed(req_state)
                except (OSError, http.client.HTTPException):
                    self.close_connection = True
                    if not self._headers_sent:
                        self._send_local_error(502, b'{"error":"upstream unavailable"}')
                finally:
                    if dispatched:
                        proxy._finish_upstream_dispatch()
                    if req_state is not None:
                        proxy._exit_counted_request(req_state)
                    if upstream_sock is not None:
                        with proxy._lock:
                            proxy._active_upstreams.discard(upstream_sock)
                    if conn is not None:
                        with suppress(OSError):
                            conn.close()

            do_GET = _handle
            do_HEAD = _handle
            do_POST = _handle
            do_PUT = _handle
            do_DELETE = _handle
            do_PATCH = _handle
            do_OPTIONS = _handle

        class Server(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True
            block_on_close = False

        self._server = Server(("127.0.0.1", port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name="box-http-inference-proxy",
        )
        self._thread.start()

    def _gate_rejection_locked(self) -> bytes | None:
        if self._closed or self._is_isolated():
            return _ISOLATED_BODY
        if self._check_window_depth > 0:
            return _CHECK_WINDOW_BODY
        return None

    def _gate_rejection(self) -> bytes | None:
        with self._lock:
            return self._gate_rejection_locked()

    def _begin_upstream_dispatch(self) -> bytes | None:
        with self._lock:
            rejection = self._gate_rejection_locked()
            if rejection is not None:
                return rejection
            self._active_dispatches += 1
            return None

    def _register_upstream(self, upstream_sock: socket.socket | None) -> bytes | None:
        with self._lock:
            rejection = self._gate_rejection_locked()
            if rejection is not None:
                return rejection
            if upstream_sock is not None:
                self._active_upstreams.add(upstream_sock)
            return None

    def _finish_upstream_dispatch(self) -> None:
        with self._lock:
            if self._active_dispatches > 0:
                self._active_dispatches -= 1
                if self._active_dispatches == 0:
                    self._cond.notify_all()

    @property
    def check_window_active(self) -> bool:
        with self._lock:
            return self._check_window_depth > 0

    def enter_check_window(self) -> None:
        with self._lock:
            self._check_window_depth += 1

    def exit_check_window(self) -> None:
        with self._lock:
            if self._check_window_depth > 0:
                self._check_window_depth -= 1
            self._cond.notify_all()

    def wait_for_dispatches(
        self, deadline: float, cancellation: Event | None = None
    ) -> None:
        with self._lock:
            while not self._closed and self._active_dispatches > 0:
                remaining = _remaining(deadline, cancellation)
                self._cond.wait(timeout=min(0.05, remaining))
            if self._closed:
                raise BoxError("in_doubt", "native HTTP inference proxy closed during check")
            _remaining(deadline, cancellation)

    def _enter_counted_request(self) -> _ProxyRequestState:
        with self._lock:
            state = _ProxyRequestState(stage_id=self._active_stage_id)
            self._in_flight.add(state)
            if state.stage_id is not None:
                self._stage_admitted += 1
            return state

    def _mark_delivering_terminal(self, state: _ProxyRequestState) -> None:
        with self._lock:
            state.delivering_terminal = True

    def _clear_delivering_terminal(self, state: _ProxyRequestState) -> None:
        with self._lock:
            state.delivering_terminal = False
            self._cond.notify_all()

    def _record_completed(self, state: _ProxyRequestState) -> None:
        with self._lock:
            state.delivering_terminal = False
            if not state.counted:
                state.counted = True
                self._completed_requests += 1
                if state.stage_id is not None and state.stage_id == self._active_stage_id:
                    self._stage_completed += 1
            self._cond.notify_all()

    def _exit_counted_request(self, state: _ProxyRequestState) -> None:
        with self._lock:
            state.delivering_terminal = False
            self._in_flight.discard(state)
            if (
                not state.counted and state.stage_id is not None
                and state.stage_id == self._active_stage_id
            ):
                self._stage_failed += 1
            self._cond.notify_all()

    def begin_stage(self, stage_id: str) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._active_stage_id = stage_id
            self._stage_admitted = self._stage_completed = self._stage_failed = 0
            return True

    def finish_stage(
        self, stage_id: str, deadline: float | None = None, *, audit: dict[str, int] | None = None
    ) -> int | None:
        # A terminal frame can precede EOF. Audited windows require every admission to exit,
        # including failed requests that never reached terminal delivery.
        end = monotonic() + 2.0 if deadline is None else deadline
        with self._lock:
            while not self._closed and any(
                req.stage_id == stage_id and (audit is not None or req.delivering_terminal)
                for req in self._in_flight
            ):
                remaining = end - monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            if self._active_stage_id != stage_id:
                return None
            self._active_stage_id = None
            if audit is not None:
                audit.update(
                    admitted_requests_delta=self._stage_admitted,
                    failed_requests_delta=self._stage_failed,
                    in_flight=sum(req.stage_id == stage_id for req in self._in_flight),
                )
            return self._stage_completed

    def settled_completed_requests(self, deadline: float | None = None) -> int:
        end = monotonic() + 2.0 if deadline is None else deadline
        with self._lock:
            while not self._closed and any(req.delivering_terminal for req in self._in_flight):
                remaining = end - monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)
            return self._completed_requests

    @property
    def completed_requests(self) -> int:
        return self.settled_completed_requests()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._active_stage_id = None
            sockets = list(self._active_upstreams)
            self._cond.notify_all()
        for sock in sockets:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with suppress(OSError):
                sock.close()
        with suppress(OSError):
            self._server.shutdown()
        with suppress(OSError):
            self._server.server_close()
        self._thread.join(timeout=2.0)


def _remaining(deadline: float, cancellation: Event | None = None) -> float:
    if cancellation is not None and cancellation.is_set():
        raise TimeoutError("Box operation cancelled")
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Box operation expired")
    return seconds


def _require(proof: bool, reason: str) -> None:
    if not proof:
        raise BoxError("in_doubt", reason)


def _read_bounded(response: http.client.HTTPResponse, *, limit: int = MAX_MESSAGE_BYTES) -> bytes:
    raw = response.read(limit + 1)
    if len(raw) > limit:
        raise BoxError("in_doubt", "native vLLM HTTP response exceeded frame limit")
    return raw


@contextmanager
def _uds_http_connection(
    uds_path: Path, deadline: float, cancellation: Event | None = None, *,
    preserve_complete=False,
):
    timeout = _remaining(deadline, cancellation)
    with closing(_UnixHTTPConnection(str(uds_path), timeout=timeout)) as channel:
        channel.connect()
        transport = channel.sock
        timed_out = Event()

        def interrupt() -> None:
            timed_out.set()
            with suppress(OSError):
                transport.shutdown(socket.SHUT_RDWR)

        timer = Timer(_remaining(deadline, cancellation), interrupt)
        timer.daemon = True
        timer.start()
        try:
            yield channel
            if not preserve_complete:
                if timed_out.is_set():
                    raise TimeoutError("Box HTTP operation timed out")
                _remaining(deadline, cancellation)
        except (OSError, http.client.HTTPException, ValueError):
            if timed_out.is_set():
                raise TimeoutError("Box HTTP operation timed out") from None
            _remaining(deadline, cancellation)
            raise
        finally:
            timer.cancel()


@contextmanager
def _http_connection(port: int, deadline: float, cancellation: Event | None = None):
    timeout = _remaining(deadline, cancellation)
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as channel:
        channel.connect()
        transport = channel.sock
        timed_out = Event()

        def interrupt() -> None:
            timed_out.set()
            with suppress(OSError):
                transport.shutdown(socket.SHUT_RDWR)

        timer = Timer(_remaining(deadline, cancellation), interrupt)
        timer.daemon = True
        timer.start()
        try:
            yield channel
            if timed_out.is_set():
                raise TimeoutError("Box HTTP operation timed out")
            _remaining(deadline, cancellation)
        except (OSError, http.client.HTTPException, ValueError):
            if timed_out.is_set():
                raise TimeoutError("Box HTTP operation timed out") from None
            _remaining(deadline, cancellation)
            raise
        finally:
            timer.cancel()


def _completion_stream(
    response: http.client.HTTPResponse,
    deadline: float,
    cancellation: Event | None = None,
) -> tuple[str, list[int], str]:
    identity: str | None = None
    tokens: list[int] = []
    texts: list[str] = []
    finished = False
    while _remaining(deadline, cancellation):
        line = response.readline(MAX_MESSAGE_BYTES + 1)
        if not line or len(line) > MAX_MESSAGE_BYTES:
            break
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            if finished and identity is not None:
                return identity, tokens, "".join(texts)
            break
        frame = json.loads(payload)
        if "error" in frame or (identity is not None and frame["id"] != identity):
            break
        identity = frame["id"]
        for choice in frame["choices"]:
            texts.append(choice["text"])
            tokens.extend(choice.get("token_ids") or ())
            finished |= choice.get("finish_reason") is not None
    raise http.client.HTTPException("native completion stream did not finish")


class _HttpWorkerGroup:
    """Coordinate worker-only Box RPCs via vLLM's public POST /collective_rpc."""

    def __init__(
        self,
        lab: NativeHttpVllmLab,
        boot: dict[int, dict[str, Any]],
        process_group: int,
        world_size: int,
    ):
        self.lab = lab
        self.boot = boot
        self.process_group = process_group
        self.ranks = frozenset(range(world_size))
        self._rank_by_pid = {entry["pid"]: rank for rank, entry in boot.items()}

    def call(
        self,
        action: str,
        command: Command,
        *args: Any,
        valid_identities: tuple[dict[str, Any], ...],
    ) -> dict[str, dict[str, Any]]:
        cancellation = self.lab._active_cancellation
        wire_text = command.wire().decode("utf-8")
        payload_json = json.dumps(
            {
                "action": action,
                "command": wire_text,
                "args": encode_json_rpc_value(list(args)),
            },
            separators=(",", ":"),
        )
        # Single non-retried HTTP call per phase (especially critical for commit/finalize).
        try:
            replies = self.lab._collective_rpc(
                "box_group_rpc_json",
                [payload_json],
                deadline=min(command.deadline, getattr(self.lab, "phase_deadline", math.inf)),
                cancellation=cancellation,
            )
        except (OSError, BoxError, http.client.HTTPException) as error:
            code = ("deadline_exceeded" if isinstance(error, TimeoutError)
                    else error.code if isinstance(error, BoxError) else "in_doubt")
            reason = "missing_receipt"
            if isinstance(error, BoxError) and isinstance(error.__cause__, ValueError):
                reason, code = "decode_error", "malformed"
            raise BoxError("in_doubt", str(error), failure_diagnostics=pack_failure_diagnostics(
                failure_entry(command, action, {"rank": rank, "role": "worker"}, reason, code)
                for rank in sorted(self.ranks)
            )) from error

        expected = asdict(command.expected)
        indexed, duplicates, failures = {}, set(), []
        for frame in replies:
            pid = frame.get("pid") if isinstance(frame, dict) else None
            rank = self._rank_by_pid.get(pid) if type(pid) is int else None
            if rank is None:
                continue
            try:
                if os.getpgid(pid) != self.process_group:
                    continue
            except OSError:
                continue
            if rank in indexed:
                duplicates.add(rank)
            else:
                indexed[rank] = frame
        frames, received = {}, []
        for rank in sorted(self.ranks):
            boot = self.boot[rank]
            route = {"rank": rank, "role": "worker"}
            if rank not in indexed:
                failures.append(failure_entry(
                    command, action, route, "missing_receipt", "in_doubt",
                ))
                continue
            frame = indexed[rank]
            fields = [name for name, valid in (
                ("rank", type(frame.get("rank")) is int and frame["rank"] == rank),
                ("pid", rank not in duplicates),
                ("device", frame.get("device") == boot["device"]),
                ("role", frame.get("role") == route["role"]),
                ("phase", frame.get("phase") == action),
                ("operation_id", frame.get("operation_id") == command.operation_id),
                ("transaction_id", frame.get("transaction_id") == command.transaction_id),
                ("requested", frame.get("requested") == expected
                 and type(frame["requested"]["generation"]) is int),
                ("identity", frame.get("identity") in valid_identities
                 and type(frame["identity"]["generation"]) is int),
                ("result", "result" in frame),
                ("error", "error" in frame),
            ) if not valid]
            if fields:
                failures.append(failure_entry(
                    command, action, route, "field_mismatch", "conflict", fields,
                ))
                continue
            received.append(rank)
            route["identity"] = next(identity for identity in valid_identities
                                     if identity == frame["identity"])
            try:
                result = decode_json_rpc_value(frame.get("result"))
            except (BoxError, ValueError, TypeError, RecursionError):
                failures.append(failure_entry(command, action, route, "decode_error", "malformed"))
                continue
            error = frame.get("error")
            if error is not None and not (
                action == "commit" and error in ("worker_error", "rebuild_failed")
            ):
                reason = "participant_in_doubt" if error == "in_doubt" else "missing_receipt"
                failures.append(failure_entry(command, action, route, reason, error))
                continue
            frames[f"workers/rank{rank}"] = {**frame, **route, "result": result}
        omitted = len(replies) - len(indexed)
        diagnostics = pack_failure_diagnostics(failures, omitted) if failures or omitted else None
        if received and (monotonic() >= command.deadline or (
            cancellation is not None and cancellation.is_set()
        )):
            details = {"late_rpc": {
                "phase": action, "ranks": received[:MAX_DIAGNOSTIC_ENTRIES],
                "omitted_count": max(0, len(received) - MAX_DIAGNOSTIC_ENTRIES),
            }}
            raise LateReceipt(
                "worker RPC arrived after its admission window",
                encode(receipt(
                    command, command.expected, "in_doubt", phase="in_doubt", details=details,
                )),
                failure_diagnostics=diagnostics,
            )
        if diagnostics is not None:
            raise BoxError(
                "in_doubt", "participant did not settle its RPC",
                failure_diagnostics=diagnostics,
            )
        return frames


class NativeHttpVllmLab(OwnedLab):
    """Manage one native ``vllm serve`` domain using only vLLM public HTTP control endpoints.

    Drives quiescence, cache reset, and worker 2PC exclusively through vLLM's native
    ``/pause``, ``/is_paused``, ``/reset_prefix_cache``, ``/collective_rpc``, and
    ``/resume`` endpoints bound to an owner-only controller Unix domain socket under
    ``VLLM_SERVER_DEV_MODE=1`` (zero ``EngineCoreProc`` hooks, ``sitecustomize``, or
    custom ASGI middleware), while exposing only non-privileged inference/health/metrics
    routes on loopback ``base_url``.
    """

    control_plane = "native_http"

    def __init__(
        self,
        config,
        lease_id,
        launch,
        *,
        port: int | None = None,
        executable: str = "vllm",
        serve_args: tuple[str, ...] = (),
        wait_timeout: float = 10.0,
        private_only: bool = False,
        abort_timeout: float = 5.0,
        require_all_dp_rpc: bool = False,
    ):
        super().__init__(config, lease_id, launch)
        if type(require_all_dp_rpc) is not bool:
            raise ValueError("require_all_dp_rpc must be a bool")
        if (
            isinstance(wait_timeout, bool)
            or not isinstance(wait_timeout, (int, float))
            or not math.isfinite(wait_timeout)
            or wait_timeout <= 0
        ):
            raise ValueError("wait_timeout must be a positive finite number")
        if (
            isinstance(abort_timeout, bool)
            or not isinstance(abort_timeout, (int, float))
            or not math.isfinite(abort_timeout)
            or abort_timeout <= 0
        ):
            raise ValueError("abort_timeout must be a positive finite number")
        if any(arg.split("=", 1)[0].replace("_", "-") in _MANAGED_OPTIONS for arg in serve_args):
            raise ValueError("serve_args overrides a Box-managed native serving option")
        self.port = port
        self.executable = executable
        self.serve_args = tuple(serve_args)
        self.private_only = private_only
        self.require_all_dp_rpc = require_all_dp_rpc
        self.wait_timeout = float(wait_timeout)
        self.abort_timeout = float(abort_timeout)
        self.base_url: str | None = None
        self._port: int | None = None
        self._uds_path: Path | None = None
        self._proxy: _InferenceProxy | None = None
        self._identity: Identity | None = None
        self._participants: Participants | None = None
        self._isolated = False
        self._profiler_active = False
        self._pause_supports_clear_cache = True
        self._collective_rpc_path = "/collective_rpc"
        self._control_token: str | None = None
        self._last_drain_audit: dict[str, Any] | None = None
        self._active_cancellation: Event | None = None

    @property
    def isolated(self) -> bool:
        return self._isolated

    @property
    def profiler_active(self) -> bool:
        return self._profiler_active

    @property
    def last_drain_audit(self) -> dict[str, Any] | None:
        return dict(self._last_drain_audit) if self._last_drain_audit is not None else None

    def _validate_topology_before_launch(self) -> int:
        if self.config.preload_core_modules:
            raise BoxError(
                "restart_required", "native HTTP control plane only supports worker role"
            )
        engine_args = self.config.effective_engine_args()
        world_size = engine_args.get("tensor_parallel_size", 1)
        if type(world_size) is not int or world_size < 1:
            raise BoxError("invalid_request", "tensor_parallel_size must be a positive integer")
        if any(engine_args.get(key, 1) != 1 for key in _SINGLE_GROUP_PARALLEL_KEYS):
            raise BoxError(
                "restart_required", "native HTTP Box requires one DP/PP/context group"
            )
        return world_size

    def _require_worker_extension_cls(
        self, engine_args: dict[str, Any] | None = None
    ) -> str:
        args = self.config.effective_engine_args() if engine_args is None else engine_args
        extension = args.get("worker_extension_cls")
        if not isinstance(extension, str) or not extension.strip():
            raise ValueError(
                "NativeHttpVllmLab requires engine_args['worker_extension_cls'] "
                "to be a non-empty string"
            )
        return extension

    def _argv(self, env_path: Path, uds_path: Path) -> list[str]:
        engine_args = self.config.effective_engine_args()
        extension = self._require_worker_extension_cls(engine_args)
        engine_args.pop("worker_extension_cls")
        for key in ("model", "distributed_executor_backend", "enable_prefix_caching"):
            engine_args.pop(key)
        cache = (
            "--enable-prefix-caching"
            if self.config.prefix_caching_enabled
            else "--disable-prefix-caching"
        )
        argv = [
            sys.executable,
            "-m",
            "inferrsi.box.repos.vllm_common.http_lab",
            str(env_path),
            self.executable,
            "serve",
            self.config.model,
            "--uds",
            str(uds_path),
            "--api-server-count",
            "1",
            "--distributed-executor-backend",
            "mp",
            "--worker-extension-cls",
            extension,
            cache,
        ]
        for key, value in engine_args.items():
            flag = "--" + key.replace("_", "-")
            if flag in _MANAGED_OPTIONS:
                raise ValueError(f"engine_args overrides Box-managed option {flag}")
            if value is True:
                argv.append(flag)
            elif value is not False and value is not None:
                argv.append(flag)
                if isinstance(value, dict):
                    argv.append(json.dumps(value))
                elif isinstance(value, (list, tuple)):
                    argv.extend(map(str, value))
                else:
                    argv.append(str(value))
        return argv + list(self.serve_args)

    def _verify_http_domain(self, pids: tuple[int, ...]) -> bool:
        group = self._owner.get("process_group_id")
        return (
            group == self._process.pid
            and len(set(pids)) == len(pids)
            and all(type(pid) is int and pid > 0 and os.getpgid(pid) == group for pid in pids)
        )

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        deadline: float,
        cancellation: Event | None = None,
        limit: int = MAX_MESSAGE_BYTES,
        preserve_complete: bool = False,
    ) -> tuple[int, bytes]:
        assert self._uds_path is not None
        with _uds_http_connection(
            self._uds_path, deadline, cancellation, preserve_complete=preserve_complete,
        ) as channel:
            channel.request(method, path, body=body, headers=headers or {})
            with channel.getresponse() as response:
                data = _read_bounded(response, limit=limit)
                if preserve_complete and response.length:
                    raise http.client.IncompleteRead(data, response.length)
                return response.status, data

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        deadline: float,
        cancellation: Event | None = None,
        preserve_complete: bool = False,
    ) -> tuple[int, Any]:
        body = None
        req_headers: dict[str, str] = dict(headers) if headers else {}
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        status, raw = self._request_raw(
            method, path, body=body, headers=req_headers, deadline=deadline,
            cancellation=cancellation, preserve_complete=preserve_complete,
        )
        if not raw:
            return status, None
        try:
            return status, json.loads(raw)
        except ValueError as exc:
            raise BoxError(
                "in_doubt", f"native vLLM endpoint {path} returned malformed JSON"
            ) from exc

    def _collective_rpc(
        self,
        method: str,
        args: list[Any],
        *,
        deadline: float,
        cancellation: Event | None = None,
        allow_missing_route: bool = False,
    ) -> list[Any]:
        timeout = _remaining(deadline, cancellation)
        route = self._collective_rpc_path
        headers: dict[str, str] | None = None
        if route == BOX_COLLECTIVE_RPC_PATH:
            if not self._control_token:
                raise BoxError("in_doubt", "Box all-DP control token is missing")
            headers = {"Authorization": f"Bearer {self._control_token}"}
        status, body = self._request_json(
            "POST",
            route,
            payload={"method": method, "args": args, "kwargs": {}, "timeout": timeout},
            headers=headers,
            deadline=deadline,
            cancellation=cancellation,
            preserve_complete=method == "box_group_rpc_json",
        )
        if status in (404, 405) and allow_missing_route:
            raise BoxError(
                "restart_required",
                f"vLLM server missing {route} endpoint "
                "(requires VLLM_SERVER_DEV_MODE=1)",
            )
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise BoxError(
                "in_doubt", f"native {route} ({method}) returned HTTP {status}"
            )
        return body["results"]

    def _healthy(self, deadline: float) -> bool:
        try:
            status, _ = self._request_raw(
                "GET", "/health", deadline=min(deadline, monotonic() + 0.5)
            )
            return status == 200
        except (OSError, http.client.HTTPException, TimeoutError, BoxError):
            return False

    def _probe_openapi(self, deadline: float) -> None:
        self._collective_rpc_path = "/collective_rpc"
        try:
            status, spec = self._request_json("GET", "/openapi.json", deadline=deadline)
        except (OSError, http.client.HTTPException, BoxError) as exc:
            if self.require_all_dp_rpc:
                raise BoxError(
                    "restart_required",
                    f"vLLM /openapi.json unavailable to verify {BOX_COLLECTIVE_RPC_PATH} support",
                ) from exc
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /openapi.json unavailable to verify /pause clear_cache=false support "
                    "while prefix caching is enabled",
                ) from exc
            self._pause_supports_clear_cache = False
            return
        if status == 404 or not isinstance(spec, dict):
            if self.require_all_dp_rpc:
                raise BoxError(
                    "restart_required",
                    f"vLLM /openapi.json unavailable to verify {BOX_COLLECTIVE_RPC_PATH} support",
                )
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /openapi.json unavailable to verify /pause clear_cache=false support "
                    "while prefix caching is enabled",
                )
            self._pause_supports_clear_cache = False
            return
        if status != 200:
            raise BoxError("restart_required", f"vLLM /openapi.json returned HTTP {status}")
        paths = spec.get("paths")
        if not isinstance(paths, dict):
            if self.require_all_dp_rpc:
                raise BoxError(
                    "restart_required",
                    f"vLLM /openapi.json missing paths to verify {BOX_COLLECTIVE_RPC_PATH} support",
                )
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /openapi.json missing paths to verify /pause clear_cache=false support "
                    "while prefix caching is enabled",
                )
            self._pause_supports_clear_cache = False
            return
        required = ["/pause", "/resume", "/is_paused", "/collective_rpc", "/reset_prefix_cache"]
        for route in required:
            if route not in paths:
                raise BoxError(
                    "restart_required",
                    f"vLLM server missing required public control endpoint {route}",
                )
        box_rpc_entry = paths.get(BOX_COLLECTIVE_RPC_PATH)
        if isinstance(box_rpc_entry, dict) and "post" in box_rpc_entry:
            self._collective_rpc_path = BOX_COLLECTIVE_RPC_PATH
        elif self.require_all_dp_rpc:
            raise BoxError(
                "restart_required",
                f"vLLM server missing {BOX_COLLECTIVE_RPC_PATH} endpoint for all-DP RPC",
            )
        pause_entry = paths.get("/pause")
        pause_post = pause_entry.get("post") if isinstance(pause_entry, dict) else None
        raw_params = pause_post.get("parameters") if isinstance(pause_post, dict) else None
        if not isinstance(raw_params, list):
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /pause OpenAPI schema omits query parameters while prefix caching "
                    "is enabled",
                )
            self._pause_supports_clear_cache = False
            return
        query_names = {
            param.get("name")
            for param in raw_params
            if isinstance(param, dict) and param.get("in") == "query"
        }
        if query_names and "mode" not in query_names:
            raise BoxError(
                "restart_required", "vLLM /pause endpoint does not declare mode query parameter"
            )
        if "clear_cache" in query_names:
            self._pause_supports_clear_cache = True
        else:
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /pause does not support clear_cache=false while prefix caching "
                    "is enabled",
                )
            self._pause_supports_clear_cache = False

    def _pause_path(self, mode: str) -> str:
        if self._pause_supports_clear_cache:
            return f"/pause?mode={mode}&clear_cache=false"
        return f"/pause?mode={mode}"

    def is_paused(self, deadline: float, cancellation: Event | None = None) -> bool:
        status, body = self._request_json(
            "GET", "/is_paused", deadline=deadline, cancellation=cancellation
        )
        if status in (404, 405):
            raise BoxError(
                "restart_required",
                "vLLM server missing public /is_paused endpoint (requires VLLM_SERVER_DEV_MODE=1)",
            )
        if status != 200 or not isinstance(body, dict) or type(body.get("is_paused")) is not bool:
            raise BoxError("in_doubt", f"native /is_paused returned HTTP {status}")
        return body["is_paused"]

    def request_success_total(self, deadline: float) -> float | None:
        """Read cumulative successful ``vllm:request_success_total`` from ``GET /metrics``."""
        status, raw = self._request_raw("GET", "/metrics", deadline=deadline)
        if status != 200:
            raise BoxError("in_doubt", f"native /metrics returned HTTP {status}")
        return _parse_request_success_total(raw.decode("utf-8", errors="replace"))

    def start_profile(self, deadline: float, cancellation: Event | None = None) -> None:
        """Start vLLM profiling over the owner-only controller UDS."""
        if self._isolated or self._uds_path is None or self._identity is None:
            raise BoxError("in_doubt", "native HTTP control plane is isolated")
        if self._profiler_active:
            raise BoxError("invalid_request", "native HTTP profiler session is already active")
        _remaining(deadline, cancellation)
        try:
            status, _ = self._request_raw(
                "POST",
                "/start_profile",
                body=b"{}",
                headers={"Content-Type": "application/json"},
                deadline=deadline,
                cancellation=cancellation,
                limit=_PROFILE_ACK_LIMIT,
            )
        except TimeoutError:
            self.isolate()
            raise
        except BoxError as exc:
            self.isolate()
            if exc.code == "in_doubt":
                raise
            raise BoxError("in_doubt", f"native /start_profile failed: {exc}") from exc
        except (OSError, http.client.HTTPException) as exc:
            self.isolate()
            raise BoxError("in_doubt", f"native /start_profile failed: {exc}") from exc
        if status in (404, 405):
            raise BoxError(
                "restart_required",
                f"vLLM server missing /start_profile endpoint (HTTP {status})",
            )
        if not 200 <= status < 300:
            self.isolate()
            raise BoxError("in_doubt", f"native /start_profile returned HTTP {status}")
        self._profiler_active = True

    def stop_profile(self, deadline: float, cancellation: Event | None = None) -> None:
        """Stop vLLM profiling over the owner-only controller UDS."""
        if self._isolated or self._uds_path is None or self._identity is None:
            raise BoxError("in_doubt", "native HTTP control plane is isolated")
        if not self._profiler_active:
            raise BoxError("invalid_request", "native HTTP profiler session is not active")
        try:
            _remaining(deadline, cancellation)
            status, _ = self._request_raw(
                "POST",
                "/stop_profile",
                body=b"{}",
                headers={"Content-Type": "application/json"},
                deadline=deadline,
                cancellation=cancellation,
                limit=_PROFILE_ACK_LIMIT,
            )
        except TimeoutError:
            self.isolate()
            raise
        except BoxError as exc:
            self.isolate()
            if exc.code == "in_doubt":
                raise
            raise BoxError("in_doubt", f"native /stop_profile failed: {exc}") from exc
        except (OSError, http.client.HTTPException) as exc:
            self.isolate()
            raise BoxError("in_doubt", f"native /stop_profile failed: {exc}") from exc
        if not 200 <= status < 300:
            self.isolate()
            raise BoxError("in_doubt", f"native /stop_profile returned HTTP {status}")
        self._profiler_active = False

    def begin_inference_stage(self, stage_id: str) -> bool:
        """Start stage-scoped completion attribution on the loopback inference proxy."""
        if self._isolated or self._proxy is None:
            return False
        return self._proxy.begin_stage(stage_id)

    def finish_inference_stage(
        self, stage_id: str, deadline: float | None = None, *, audit: dict[str, int] | None = None
    ) -> int | None:
        """Return stage completions and optionally audit all admissions through handler exit."""
        if self._isolated or self._proxy is None:
            return None
        return self._proxy.finish_stage(stage_id, deadline=deadline, audit=audit)

    def completed_inference_requests(self, deadline: float | None = None) -> int | None:
        """Return settled monotonic count of completed HTTP 200 inference responses on base_url."""
        if self._isolated or self._proxy is None:
            return None
        return self._proxy.settled_completed_requests(deadline=deadline)

    def _verify_uds_boundary(self) -> None:
        assert self._uds_path is not None
        euid = os.geteuid()
        dir_stat = os.lstat(self._uds_path.parent)
        _require(
            stat.S_ISDIR(dir_stat.st_mode)
            and stat.S_IMODE(dir_stat.st_mode) == 0o700
            and dir_stat.st_uid == euid,
            "controller UDS directory did not prove owner-only 0700 boundary",
        )
        sock_stat = os.lstat(self._uds_path)
        _require(
            stat.S_ISSOCK(sock_stat.st_mode) and sock_stat.st_uid == euid,
            "controller UDS endpoint is not an owner-only Unix socket",
        )
        os.chmod(self._uds_path, 0o600)
        sock_stat = os.lstat(self._uds_path)
        _require(
            stat.S_ISSOCK(sock_stat.st_mode)
            and stat.S_IMODE(sock_stat.st_mode) == 0o600
            and sock_stat.st_uid == euid,
            "controller UDS socket did not prove owner-only 0600 permissions",
        )

    def _stop_proxy(self) -> None:
        if self._proxy is not None:
            proxy = self._proxy
            self._proxy = None
            proxy.close()

    def _verify_inference_isolation(self, deadline: float) -> None:
        """Benign isolation self-check proving loopback base_url blocks privileged control APIs."""
        assert self._port is not None
        with _http_connection(self._port, deadline) as channel:
            channel.request("GET", "/health")
            with channel.getresponse() as resp:
                _read_bounded(resp)
                _require(
                    resp.status == 200,
                    f"inference loopback endpoint /health returned HTTP {resp.status}",
                )
        for method, path, body in (
            ("GET", "/is_paused", None),
            ("GET", "/openapi.json", None),
            ("POST", "/collective_rpc", b"{}"),
            ("POST", BOX_COLLECTIVE_RPC_PATH, b"{}"),
            ("POST", "/pause?mode=wait", None),
            ("POST", "/resume", None),
            ("POST", "/abort_requests", b"{}"),
            ("POST", "/reset_prefix_cache", None),
            ("POST", "/start_profile", b"{}"),
            ("POST", "/stop_profile", b"{}"),
            ("POST", "/v1/../pause?mode=wait", None),
        ):
            headers = {"Content-Type": "application/json"} if body is not None else {}
            with _http_connection(self._port, deadline) as channel:
                channel.request(method, path, body=body, headers=headers)
                with channel.getresponse() as resp:
                    _read_bounded(resp)
                    _require(
                        resp.status == 403,
                        f"inference loopback endpoint failed controller isolation on {path} "
                        f"(HTTP {resp.status})",
                    )

    def start(self, deadline: float) -> Identity:
        if self._domain is not None or (
            self.cleanup_proof is not None and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "old frontend process domain has not been proven empty")
        world_size = self._validate_topology_before_launch()
        self._require_worker_extension_cls()

        expected = Identity(uuid4().hex, self.lease_id, "worker-0", 0, uuid4().hex)
        self.launches += 1
        self.startup = None
        self._isolated = False
        self._profiler_active = False
        self._identity = None
        self._participants = None
        self._last_drain_audit = None
        self._pause_supports_clear_cache = True
        self._collective_rpc_path = "/collective_rpc"
        self._control_token = secrets.token_hex(32)
        self._stop_proxy()

        probe_len = len(str(Path(tempfile.gettempdir()) / "bx-h-12345678" / "v.sock").encode())
        temp_base = "/tmp" if probe_len >= 96 and Path("/tmp").is_dir() else None
        self._temporary = TemporaryDirectory(prefix="bx-h-", dir=temp_base)
        directory = Path(self._temporary.name)
        os.chmod(directory, 0o700)
        env_path = directory / "env.json"
        launch_env = dict(self.config.effective_env())
        launch_env[CONTROL_TOKEN_ENV] = self._control_token
        env_path.write_text(
            json.dumps({"env": launch_env}, separators=(",", ":")),
            encoding="utf-8",
        )
        env_path.chmod(0o600)

        self._uds_path = directory / "v.sock"
        self._launch(self._argv(env_path, self._uds_path))

        try:
            while monotonic() < deadline:
                if self._process.poll() is not None:
                    raise BoxError("in_doubt", "native vLLM process exited before becoming healthy")
                if self._uds_path.exists() and self._healthy(deadline):
                    break
                sleep(0.05)
            else:
                raise BoxError("in_doubt", "native vLLM frontend failed to prove readiness")

            self._verify_uds_boundary()
            if not self.private_only:
                self._proxy = _InferenceProxy(
                    self._uds_path, self.port or 0, lambda: self._isolated,
                )
                self._port = self._proxy.port
                self.base_url = f"http://127.0.0.1:{self._port}"
                self._verify_inference_isolation(deadline)

            if self.is_paused(deadline) is not False:
                raise BoxError("in_doubt", "native vLLM server started in paused state")
            self._probe_openapi(deadline)

            boot_payload = json.dumps(
                {
                    "identity": asdict(expected),
                    "config": self.config.to_dict(),
                    "native_http": True,
                    "create_root": None,
                },
                separators=(",", ":"),
            )
            raw_workers = self._collective_rpc(
                "box_boot_json",
                [boot_payload],
                deadline=deadline,
                allow_missing_route=True,
            )
            for item in raw_workers:
                if isinstance(item, dict) and "error" in item:
                    error = item["error"]
                    raise BoxError(error["code"], error["reason"])
            expected_ranks = set(range(world_size))
            indexed: dict[int, dict[str, Any]] = {}
            for item in raw_workers:
                if not isinstance(item, dict):
                    raise BoxError("in_doubt", "worker boot returned malformed reply")
                rank = item.get("rank")
                if type(rank) is not int or rank not in expected_ranks or rank in indexed:
                    raise BoxError("in_doubt", "worker boot did not cover each distinct rank")
                indexed[rank] = item
            if set(indexed) != expected_ranks:
                raise BoxError("in_doubt", "worker boot omitted one or more ranks")
            workers = [indexed[rank] for rank in range(world_size)]
            pids = (self._process.pid, *(worker["pid"] for worker in workers))
            if not self._verify_http_domain(pids) or not all(
                self._verify_worker(worker, expected, rank=rank)
                for rank, worker in enumerate(workers)
            ):
                raise BoxError(
                    "in_doubt", "native HTTP boot did not prove the owned process domain"
                )

            # Verify native /pause and /resume endpoints work end-to-end on the idle server.
            status, _ = self._request_json("POST", self._pause_path("wait"), deadline=deadline)
            if status == 422 and self._pause_supports_clear_cache:
                if self.config.prefix_caching_enabled:
                    raise BoxError(
                        "restart_required",
                        "vLLM /pause rejected clear_cache=false while prefix caching is enabled",
                    )
                self._pause_supports_clear_cache = False
                status, _ = self._request_json(
                    "POST", self._pause_path("wait"), deadline=deadline
                )
            if status in (404, 405, 422):
                raise BoxError(
                    "restart_required",
                    f"vLLM server /pause endpoint incompatible (HTTP {status})",
                )
            if status != 200 or self.is_paused(deadline) is not True:
                raise BoxError("in_doubt", "startup pause probe did not settle in paused state")

            resume_status, _ = self._request_json("POST", "/resume", deadline=deadline)
            if resume_status in (404, 405):
                raise BoxError(
                    "restart_required",
                    f"vLLM server missing /resume endpoint (HTTP {resume_status})",
                )
            if resume_status != 200 or self.is_paused(deadline) is not False:
                raise BoxError("in_doubt", "startup resume probe did not return server to serving")

            pgid = self._owner["process_group_id"]
            group = _HttpWorkerGroup(self, dict(sorted(indexed.items())), pgid, world_size)
            self._participants = Participants.from_workers(group)
            self._identity = expected
            self._record_startup(
                {
                    "pid": self._process.pid,
                    "worker": workers[0],
                    "workers": workers,
                    "control_plane": self.control_plane,
                    "control_transport": "controller_uds",
                },
                workers[0],
                pgid,
            )
            return expected
        except BaseException:
            self._stop_proxy()
            raise

    def cleanup(self, deadline: float) -> bool:
        self._stop_proxy()
        self._port = None
        self._uds_path = None
        self._profiler_active = False
        self._collective_rpc_path = "/collective_rpc"
        self._control_token = None
        return super().cleanup(deadline)

    def isolate(self) -> None:
        self._isolated = True
        if (
            self._uds_path is not None
            and self._process is not None
            and self._process.poll() is None
        ):
            with suppress(OSError, http.client.HTTPException, TimeoutError, BoxError):
                self._request_raw(
                    "POST",
                    self._pause_path("abort"),
                    deadline=monotonic() + 0.5,
                )

    def _pause_and_quiesce(
        self,
        deadline: float,
        cancellation: Event | None,
        *,
        allow_abort_escalation: bool,
    ) -> bool:
        _remaining(deadline, cancellation)
        if self._isolated:
            raise BoxError("in_doubt", "native HTTP control plane is isolated")
        if self._profiler_active:
            raise BoxError(
                "invalid_request", "cannot pause native HTTP engine while profiling is active"
            )
        now = monotonic()
        total_remaining = _remaining(deadline, cancellation)
        if allow_abort_escalation and total_remaining > 0.2:
            abort_reserve = min(self.abort_timeout, total_remaining * 0.3)
            wait_budget = min(self.wait_timeout, max(0.05, total_remaining - abort_reserve))
        else:
            wait_budget = min(self.wait_timeout, total_remaining)
        wait_deadline = min(deadline, now + wait_budget)
        residual_aborted = False
        try:
            status, _ = self._request_json(
                "POST",
                self._pause_path("wait"),
                deadline=wait_deadline,
                cancellation=cancellation,
            )
            if status != 200:
                raise BoxError("in_doubt", f"native /pause?mode=wait returned HTTP {status}")
        except TimeoutError:
            if (cancellation is not None and cancellation.is_set()) or monotonic() >= deadline:
                raise
            if not allow_abort_escalation:
                raise BoxError("in_doubt", "native /pause?mode=wait timed out during drain")
            abort_deadline = min(deadline, monotonic() + self.abort_timeout)
            try:
                status, _ = self._request_json(
                    "POST",
                    self._pause_path("abort"),
                    deadline=abort_deadline,
                    cancellation=cancellation,
                )
            except TimeoutError:
                if cancellation is not None and cancellation.is_set():
                    raise
                raise BoxError(
                    "in_doubt", "native /pause?mode=abort timed out; engine may be wedged"
                ) from None
            if status != 200:
                raise BoxError(
                    "in_doubt", f"native /pause?mode=abort returned HTTP {status}"
                ) from None
            residual_aborted = True
        if self.is_paused(deadline, cancellation) is not True:
            raise BoxError("in_doubt", "native vLLM did not confirm paused state after drain")
        self._last_drain_audit = {
            "mode": "abort" if residual_aborted else "wait",
            "residual_aborted": residual_aborted,
        }
        return residual_aborted

    def _resume(self, deadline: float, cancellation: Event | None) -> None:
        status, _ = self._request_json(
            "POST", "/resume", deadline=deadline, cancellation=cancellation
        )
        if status != 200:
            raise BoxError("in_doubt", f"native /resume returned HTTP {status}")
        if self.is_paused(deadline, cancellation) is not False:
            raise BoxError("in_doubt", "native vLLM remained paused after /resume")

    def _reset_prefix_cache(self, deadline: float, cancellation: Event | None) -> bool:
        status, body = self._request_json(
            "POST",
            "/reset_prefix_cache?reset_running_requests=false",
            deadline=deadline,
            cancellation=cancellation,
        )
        if status != 200 or not isinstance(body, dict):
            raise BoxError("in_doubt", f"native /reset_prefix_cache returned HTTP {status}")
        return body.get("success") is True

    def _error_receipt(self, command: Command, code: str, reason: str) -> bytes:
        assert self._identity is not None
        phase = "in_doubt" if code == "in_doubt" else "rejected"
        return encode(
            receipt(command, self._identity, code, phase=phase, details={"reason": reason})
        )

    def _reject_unsupported_role(self, command: Command) -> bytes | None:
        if command.operation == "source":
            raw_module = command.payload.get("module")
            if isinstance(raw_module, str) and module_role(raw_module)[0] != "worker":
                return self._error_receipt(
                    command,
                    "restart_required",
                    "native HTTP control plane only supports worker role",
                )
        elif command.operation == "install":
            try:
                _, specs = install_specs(command.payload)
            except BoxError as exc:
                return self._error_receipt(command, exc.code, str(exc))
            if any(spec.role != "worker" for spec in specs):
                return self._error_receipt(
                    command,
                    "restart_required",
                    "native HTTP control plane only supports worker role edits",
                )
        elif command.operation == "check":
            try:
                _, options = parse_workload(command, native_http=True)
            except BoxError as exc:
                return self._error_receipt(command, exc.code, str(exc))
            if any(module_role(target)[0] != "worker" for target in options["observe_targets"]):
                return self._error_receipt(
                    command,
                    "restart_required",
                    "native HTTP control plane only supports worker role witnesses",
                )
        return None

    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> bytes:
        command = Command.parse(data)
        if self._isolated or self._participants is None or self._identity is None:
            raise BoxError("in_doubt", "native HTTP control plane is isolated")
        _remaining(deadline, cancellation)
        if command.expected != self._identity:
            return self._error_receipt(command, "stale_instance", "activation changed")
        if self._profiler_active:
            return self._error_receipt(
                command,
                "invalid_request",
                f"cannot run Box {command.operation} while profiling is active",
            )
        rejected = self._reject_unsupported_role(command)
        if rejected is not None:
            return rejected

        self._active_cancellation = cancellation
        check_proxy = self._proxy if command.operation == "check" else None
        check_settled = False
        if check_proxy is not None:
            check_proxy.enter_check_window()
        try:
            if command.operation == "source":
                return self._run_source(command, deadline, cancellation)
            if command.operation in MUTATIONS:
                return self._run_mutation(command, deadline, cancellation)
            if command.operation == "check":
                reply = self._run_check(command, deadline, cancellation)
                check_settled = True
                return reply
            return self._error_receipt(
                command, "invalid_request", f"unsupported Box operation {command.operation!r}"
            )
        except TimeoutError:
            self.isolate()
            raise
        except Exception as exc:
            self.isolate()
            if isinstance(exc, BoxError) and exc.code == "in_doubt":
                raise
            raise BoxError("in_doubt", f"native HTTP control did not settle: {exc}") from exc
        finally:
            self._active_cancellation = None
            if check_proxy is not None:
                if not check_settled:
                    self._isolated = True
                check_proxy.exit_check_window()

    def _run_source(
        self, command: Command, deadline: float, cancellation: Event | None
    ) -> bytes:
        assert self._participants is not None
        residual_aborted = self._pause_and_quiesce(
            deadline, cancellation, allow_abort_escalation=True
        )
        if residual_aborted:
            _require(
                self._reset_prefix_cache(deadline, cancellation) is True,
                "engine did not reset the prefix cache after aborted drain",
            )
        reply, next_identity = self._participants.source(command)
        self._identity = next_identity
        self._resume(deadline, cancellation)
        return reply

    def _run_mutation(
        self, command: Command, deadline: float, cancellation: Event | None
    ) -> bytes:
        assert self._participants is not None
        residual_aborted = self._pause_and_quiesce(
            deadline, cancellation, allow_abort_escalation=True
        )
        reply, next_identity = self._participants.mutate(
            command,
            self.config.prefix_caching_enabled,
            lambda: self._reset_prefix_cache(deadline, cancellation),
            lambda: self._isolated,
            force_reset_cache=residual_aborted,
        )
        self._identity = next_identity
        try:
            self._resume(deadline, cancellation)
        except TimeoutError as error:
            raise LateReceipt(str(error), reply) from error
        except (OSError, BoxError, http.client.HTTPException) as error:
            diagnostic = decode(reply)["details"].get("failure_diagnostics")
            if diagnostic is not None:
                raise BoxError("in_doubt", str(error), failure_diagnostics=diagnostic) from error
            raise
        return reply

    def set_witness_instrumentation(self, enabled, identity, *, deadline, cancellation=None):
        if (
            type(enabled) is not bool or not self.config.auto_bind_modules
            or self.isolated or self._identity != identity
        ):
            raise BoxError("in_doubt", "instrumentation switch does not match the active service")
        workers = self.startup["workers"]
        expected = {worker["rank"]: worker["pid"] for worker in workers}
        activation = asdict(identity)
        try:
            self._pause_and_quiesce(deadline, cancellation, allow_abort_escalation=False)
            if self.config.prefix_caching_enabled:
                _require(self._reset_prefix_cache(deadline, cancellation) is True,
                         "instrumentation switch could not reset prefix cache")
            replies = self._collective_rpc(
                "box_set_instrumentation_json",
                [json.dumps({"identity": activation, "enabled": enabled})],
                deadline=deadline, cancellation=cancellation,
            )
            _require(
                len(replies) == len(expected)
                and all(isinstance(reply, dict)
                        and type(reply.get("rank")) is int
                        and type(reply.get("pid")) is int
                        and reply.get("identity") == activation
                        and type(reply["identity"]["generation"]) is int
                        and reply.get("enabled") is enabled
                        and reply.get("reset_items") == list(self.config.reset_items)
                        for reply in replies)
                and {reply.get("rank"): reply.get("pid") for reply in replies} == expected,
                "instrumentation switch did not verify every worker",
            )
            self._resume(deadline, cancellation)
        except Exception:
            self.isolate()
            raise
        return sorted(replies, key=lambda reply: reply["rank"])

    def _run_check(
        self, command: Command, deadline: float, cancellation: Event | None
    ) -> bytes:
        assert self._participants is not None
        name, options = parse_workload(command, native_http=True)
        proxy = self._proxy
        entered = False
        resumed = False
        if proxy is not None and not proxy.check_window_active:
            proxy.enter_check_window()
            entered = True
        try:
            residual_aborted = self._pause_and_quiesce(
                deadline, cancellation, allow_abort_escalation=True
            )
            if proxy is not None:
                proxy.wait_for_dispatches(deadline, cancellation)
            if residual_aborted:
                _require(
                    self._reset_prefix_cache(deadline, cancellation) is True,
                    "engine did not reset the prefix cache after aborted drain",
                )
            external_ids = tuple(f"box-{uuid4().hex}" for _ in options["prompts"])
            rejected = self._participants.arm(command, external_ids)
            if rejected is not None:
                self._resume(deadline, cancellation)
                resumed = True
                return rejected
            self._resume(deadline, cancellation)
            failed = False
            try:
                output = self._workload(name, options, external_ids, deadline, cancellation)
            except TimeoutError:
                raise
            except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
                output = None
                failed = True
            if cancellation is not None and cancellation.is_set():
                raise TimeoutError("Box check was cancelled")
            post_residual_aborted = self._pause_and_quiesce(
                deadline, cancellation, allow_abort_escalation=failed
            )
            if post_residual_aborted:
                _require(
                    self._reset_prefix_cache(deadline, cancellation) is True,
                    "engine did not reset the prefix cache after aborted drain",
                )
            if failed:
                reply, next_identity = self._participants.abort(command)
            else:
                reply, next_identity = self._participants.finish(
                    command, output, options["witness_policy"]
                )
            self._identity = next_identity
            self._resume(deadline, cancellation)
            resumed = True
            return reply
        finally:
            if entered and proxy is not None:
                if not resumed:
                    self._isolated = True
                proxy.exit_check_window()

    def _workload(
        self,
        name: str,
        options: dict[str, Any],
        external_ids: tuple[str, ...],
        deadline: float,
        cancellation: Event | None,
    ) -> dict[str, Any]:
        prompts = zip(options["prompts"], external_ids, strict=True)

        def run_one(item: tuple[str, str]) -> dict[str, Any]:
            if cancellation is not None and cancellation.is_set():
                raise TimeoutError("Box check was cancelled")
            prompt, request_id = item
            return self._post_workload(name, prompt, request_id, options, deadline, cancellation)

        if options["concurrent"]:
            with ThreadPoolExecutor(max_workers=min(len(options["prompts"]), 32)) as pool:
                outputs = list(pool.map(run_one, prompts))
        else:
            outputs = [run_one(item) for item in prompts]
        return {"outputs": outputs} if options["multi"] else outputs[0]

    def _post_workload(
        self,
        name: str,
        prompt: str,
        request_id: str,
        options: dict[str, Any],
        deadline: float,
        cancellation: Event | None,
    ) -> dict[str, Any]:
        assert self._uds_path is not None
        stream = options["stream"]
        path = "/tokenize" if name == "tokenize" else "/v1/completions"
        body: dict[str, Any] = {"prompt": prompt}
        if name == "generate":
            body = {
                **self.config.default_sampling_params,
                **options["sampling_params"],
                **body,
                "stream": stream,
                "request_id": request_id,
                "return_token_ids": True,
                "n": 1,
            }
        with _uds_http_connection(self._uds_path, deadline, cancellation) as channel:
            channel.request(
                "POST",
                path,
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            with channel.getresponse() as response:
                if response.status != 200:
                    raise http.client.HTTPException(
                        f"native workload returned {response.status}"
                    )
                if stream:
                    identity, tokens, text = _completion_stream(response, deadline, cancellation)
                else:
                    value = json.loads(_read_bounded(response))
                    if name == "tokenize":
                        identity, tokens, text = None, value["tokens"], ""
                    else:
                        (choice,) = value["choices"]
                        identity, tokens, text = (
                            value["id"],
                            choice["token_ids"],
                            choice["text"],
                        )
            return {
                "external_id": request_id,
                "internal_id": identity,
                "token_ids": tokens,
                "text": text,
            }


def _exec_main(argv: list[str]) -> None:
    """Exec ``vllm serve`` with dev mode and the all-DP RPC wrapper when applicable."""
    config_path = Path(argv[1])
    launch = json.loads(config_path.read_text(encoding="utf-8"))
    environment = {**os.environ, **launch["env"]}
    environment.pop(_LEGACY_SOCKET_ENV, None)
    src_root = str(Path(__file__).resolve().parents[4])
    existing = environment.get("PYTHONPATH", "")
    existing_parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    paths = existing_parts if src_root in existing_parts else [*existing_parts, src_root]
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    environment["VLLM_SERVER_DEV_MODE"] = "1"
    environment["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "0"
    target_python = (
        resolve_vllm_python(argv[2], environment.get("PATH"))
        if argv[3:4] == ["serve"] and environment.get(CONTROL_TOKEN_ENV)
        else None
    )
    if target_python is not None:
        os.execvpe(
            target_python,
            [
                target_python,
                "-m",
                "inferrsi.box.repos.vllm_common.vllm_entrypoint",
                *argv[3:],
            ],
            environment,
        )
    else:
        os.execvpe(argv[2], argv[2:], environment)


if __name__ == "__main__":
    _exec_main(sys.argv)
