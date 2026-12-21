"""Single admission point for one generation of a private 1P1D pair."""

from __future__ import annotations

import json
import re
from contextlib import suppress
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

from ...protocol import BoxError
from .http_lab import (
    _is_successful_json_inference_response,
    _read_bounded,
    _read_request_body,
    _SSECompletionTracker,
    _uds_http_connection,
)
from .owned import remaining

COMPLETION = "/v1/completions"
CHAT = "/v1/chat/completions"


def require(condition, reason):
    if not condition:
        raise BoxError("in_doubt", reason)


def matches(native_id, prefix):
    # vLLM may append eight random characters to the single engine request.
    return (
        isinstance(native_id, str)
        and re.fullmatch(re.escape(prefix) + r"(?:-[0-9a-f]{8})?", native_id) is not None
    )


def native_id(path, request_id):
    return f"cmpl-{request_id}-0" if path == COMPLETION else f"chatcmpl-{request_id}"


class _PDStream(_SSECompletionTracker):
    def __init__(self, expected):
        super().__init__()
        self.expected = expected

    def _consume_line(self, line):
        if line.startswith(b"data:") and (data := line[5:].strip()) != b"[DONE]":
            frame = json.loads(data)
            require(isinstance(frame, dict) and frame.get("id") == self.expected, "stale PD stream")
        super()._consume_line(line)


class PDProxy:
    """Finish already admitted requests across both legs. Never replay a leg."""

    def __init__(self, prefill, decode, producer, timeout, healthy):
        self.prefill, self.decode = prefill, decode
        self.producer, self.timeout, self.healthy = producer, timeout, healthy
        self.epoch = uuid4().hex
        self.condition = Condition()
        self.generation = 0
        self.state = "QUIESCED"
        self.stage = self.probe = None
        self.active = self.completed = self.handlers = 0
        self.records = []
        self.server = self.thread = None

    def listen(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def handle(self):
                with proxy.condition:
                    proxy.handlers += 1
                    self.bound_stage = proxy.stage
                    self.connection.settimeout(proxy.timeout)
                try:
                    super().handle()
                finally:
                    with proxy.condition:
                        proxy.handlers -= 1
                        proxy.condition.notify_all()

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path not in ("/health", "/v1/models"):
                    self.send_error(403)
                    return
                if proxy.state != "SERVING" or not proxy.healthy():
                    self.send_error(503)
                    return
                try:
                    status, data = proxy.decode._request_raw(
                        "GET", self.path, deadline=monotonic() + proxy.timeout
                    )
                except (OSError, HTTPException, BoxError):
                    self.send_error(503)
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                if self.path not in (COMPLETION, CHAT):
                    self.send_error(403)
                    return
                if proxy.state != "SERVING" or self.bound_stage is None:
                    self.send_error(503)
                    return
                try:
                    body = json.loads(_read_request_body(self))
                    if (
                        not isinstance(body, dict)
                        or "kv_transfer_params" in body
                        or body.get("n", 1) != 1
                    ):
                        raise ValueError
                except (ValueError, OSError):
                    self.send_error(400)
                    return
                sent = False

                def deliver(data, stream):
                    nonlocal sent
                    if not sent:
                        self.send_response(200)
                        self.send_header(
                            "Content-Type", "text/event-stream" if stream else "application/json"
                        )
                        self.end_headers()
                        sent = True
                    self.wfile.write(data)
                    self.wfile.flush()

                try:
                    proxy.forward(
                        self.path,
                        body,
                        monotonic() + proxy.timeout,
                        deliver,
                        stage=self.bound_stage,
                    )
                except (OSError, HTTPException, BoxError, KeyError, TypeError, ValueError):
                    if not sent:
                        with suppress(OSError):
                            self.send_error(503)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def isolate(self):
        with self.condition:
            self.state = "ISOLATED"
            self.condition.notify_all()

    def close(self, deadline):
        self.isolate()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join(max(0, deadline - monotonic()))
        with self.condition:
            while self.handlers and monotonic() < deadline:
                self.condition.wait(max(0, deadline - monotonic()))
            return (
                not self.handlers
                and not self.active
                and (self.thread is None or not self.thread.is_alive())
            )

    def drain(self, deadline):
        with self.condition:
            require(self.state != "ISOLATED" and self.stage is None, "PD admission not drainable")
            self.state = "DRAINING"
            while self.active:
                self.condition.wait(remaining(deadline))
            require(self.state == "DRAINING" and self.healthy(), "PD request did not settle")
            self.state = "QUIESCED"

    def resume(self, generation, *, serving=False):
        with self.condition:
            require(self.state == "QUIESCED" and self.healthy(), "PD resume while not quiescent")
            self.generation = generation
            self.state = "SERVING" if serving else "PROBING"

    def begin(self, stage):
        with self.condition:
            if self.state != "SERVING" or self.active or self.stage is not None:
                return False
            self.stage = stage
            self.completed = 0
            return True

    def finish(self, stage, deadline):
        with self.condition:
            require(self.stage == stage, "PD stage changed")
            self.stage = None
            self.condition.notify_all()
            while self.active:
                self.condition.wait(remaining(deadline))
            require(self.state == "SERVING", "PD stage lost its generation")
            return self.completed

    def arm(self):
        with self.condition:
            require(self.state == "QUIESCED" and self.probe is None, "overlapping PD probe")
            self.probe = self._request_id()
            return self.probe

    def _request_id(self):
        return f"pd-g{self.generation}-{self.epoch}-{uuid4().hex}"

    def forward(self, path, body, deadline, deliver, *, probe=None, stage=None):
        with self.condition:
            if probe is None:
                require(
                    self.state == "SERVING" and stage is not None and stage == self.stage,
                    "PD admission closed",
                )
                key = self._request_id()
            else:
                require(self.state == "PROBING" and self.probe == probe, "unarmed PD probe")
                key, self.probe = self.probe, None
            require(self.healthy(), "lost PD participant")
            self.active += 1
            generation = self.generation
        try:
            record = self._transfer(path, body, deadline, deliver, key, generation)
            with self.condition:
                require(
                    self.state != "ISOLATED" and self.generation == generation, "late PD result"
                )
                self.records.append(record)
                if probe is None:
                    self.completed += 1
            return record
        except BaseException:
            self.isolate()
            raise
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    def _transfer(self, path, body, deadline, deliver, key, generation):
        prefill = dict(
            body,
            request_id=key,
            max_tokens=1,
            min_tokens=1,
            stream=False,
            kv_transfer_params={"do_remote_decode": True, "do_remote_prefill": False},
        )
        prefill.pop("stream_options", None)
        prefill.pop("max_completion_tokens", None)
        status, reply = self.prefill._request_json("POST", path, payload=prefill, deadline=deadline)
        require(status == 200 and isinstance(reply, dict), "PD prefill failed")
        params = reply.get("kv_transfer_params") or {}
        blocks = params.get("remote_block_ids")
        p_id = params.get("remote_request_id")
        prefix = native_id(path, key)
        require(
            matches(p_id, prefix)
            and params.get("remote_engine_id") == self.producer
            and isinstance(blocks, list)
            and any(blocks)
            and all(
                isinstance(row, list) and all(type(i) is int and i >= 0 for i in row)
                for row in blocks
            )
            and params.get("do_remote_prefill") is True
            and not params.get("do_virtual")
            and params.get("remote_host")
            and type(params.get("remote_port")) is int,
            "missing or stale Mooncake transfer parameters",
        )
        # A drain waits for this admission, including the P-response/D-dispatch gap.
        require(
            self.state != "ISOLATED" and generation == self.generation and self.healthy(),
            "late prefill response",
        )
        payload = json.dumps(dict(body, request_id=key, kv_transfer_params=params)).encode()
        with _uds_http_connection(self.decode._uds_path, deadline) as channel:
            channel.request("POST", path, payload, {"Content-Type": "application/json"})
            with channel.getresponse() as response:
                require(response.status == 200, "PD decode failed")
                expected = ("cmpl-" if path == COMPLETION else "chatcmpl-") + key
                if body.get("stream"):
                    tracker = _PDStream(expected)
                    while chunk := response.read1(65536):
                        tracker.feed(chunk)
                        deliver(chunk, True)
                    tracker.finish()
                    require(tracker.completed, "incomplete PD stream")
                else:
                    raw = _read_bounded(response)
                    require(
                        _is_successful_json_inference_response(path, payload, raw)
                        and json.loads(raw)["id"] == expected,
                        "invalid PD completion",
                    )
                    deliver(raw, False)
        return dict(
            ext_id=key,
            group_generation=generation,
            p_req_id=p_id,
            d_prefix=prefix,
            remote_engine_id=self.producer,
            remote_block_ids=blocks,
        )
