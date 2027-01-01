"""Single admission point for one generation of a private xPyD serving group."""

from __future__ import annotations

import json
import math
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


class _PDThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128


class PDProxy:
    """Finish already admitted requests across both legs. Never replay a leg."""

    def __init__(self, prefill, decode, producer, timeout, healthy, *, observe_sides=False):
        if isinstance(prefill, dict):
            require(bool(prefill), "PDProxy requires at least one prefill instance")
            self.prefills = dict(prefill)
        else:
            self.prefills = {"prefill": prefill}
        if isinstance(decode, dict):
            require(bool(decode), "PDProxy requires at least one decode instance")
            self.decodes = dict(decode)
        else:
            self.decodes = {"decode": decode}
        if isinstance(producer, dict):
            require(
                set(producer) == set(self.prefills),
                "PDProxy producer keys differ from prefills",
            )
            self.producers = dict(producer)
        else:
            require(len(self.prefills) == 1, "PDProxy multi-prefill requires producer mapping")
            self.producers = {next(iter(self.prefills)): producer}
        require(
            set(self.prefills).isdisjoint(self.decodes),
            "PDProxy prefill and decode instance names must be disjoint",
        )
        self._prefill_names = tuple(self.prefills)
        self._decode_names = tuple(self.decodes)
        self._is_legacy_1p1d = (
            self._prefill_names == ("prefill",) and self._decode_names == ("decode",)
        )
        self.prefill = self.prefills[self._prefill_names[0]]
        self.decode = self.decodes[self._decode_names[0]]
        self.producer = self.producers[self._prefill_names[0]]
        self.timeout, self.healthy = timeout, healthy
        self._observe_sides = bool(observe_sides)
        self.epoch = uuid4().hex
        self.condition = Condition()
        self.generation = 0
        self.state = "QUIESCED"
        self.stage = self.probe = None
        self._probe_target: tuple[str, str] | None = None
        self._rr_seq = 0
        self.active = self.admitted = self.completed = self.handlers = 0
        self._stage_handlers = set()
        self.records = []
        self.server = self.thread = None
        self._side_servers: dict[str, tuple[_PDThreadingHTTPServer, Thread]] = {}
        self.side_urls: dict[str, str] = {}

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
                        proxy._stage_handlers.discard(self)
                        proxy.condition.notify_all()

            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path not in ("/health", "/healthcheck", "/v1/models"):
                    self.send_error(403)
                    return
                if proxy.state != "SERVING" or not proxy.healthy():
                    self.send_error(503)
                    return
                try:
                    deadline = monotonic() + proxy.timeout
                    if self.path in ("/health", "/healthcheck"):
                        for side in proxy.prefills.values():
                            if side is None:
                                continue
                            side_status, _ = side._request_raw("GET", "/health", deadline=deadline)
                            if side_status != 200:
                                self.send_error(503)
                                return
                        status = 200
                        data = b""
                        for idx, side in enumerate(proxy.decodes.values()):
                            side_status, side_data = side._request_raw(
                                "GET", "/health", deadline=deadline
                            )
                            if side_status != 200:
                                self.send_error(503)
                                return
                            if idx == 0:
                                status, data = side_status, side_data
                        if self.path == "/healthcheck":
                            data = json.dumps(
                                {
                                    "status": "ok",
                                    "prefill_instances": len(proxy.prefills),
                                    "decode_instances": len(proxy.decodes),
                                },
                                separators=(",", ":"),
                            ).encode("utf-8")
                    else:
                        status, data = proxy.decode._request_raw(
                            "GET", self.path, deadline=deadline
                        )
                except (OSError, HTTPException, BoxError):
                    self.send_error(503)
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                if self.path not in (COMPLETION, CHAT):
                    self.send_error(403)
                    return
                with proxy.condition:
                    admitted = (
                        proxy.state == "SERVING" and self.bound_stage is not None
                        and self.bound_stage == proxy.stage
                    )
                    if admitted:
                        proxy.admitted += 1
                        proxy._stage_handlers.add(self)
                if not admitted:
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

        self.server = _PDThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        if self._observe_sides:
            for side_name, side in (*self.prefills.items(), *self.decodes.items()):
                self._start_side_observer(side_name, side)
        return f"http://127.0.0.1:{self.server.server_port}"

    def _start_side_observer(self, side_name, side):
        proxy = self

        class ObserverHandler(BaseHTTPRequestHandler):
            def handle(self):
                with proxy.condition:
                    proxy.handlers += 1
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
                if self.path not in ("/v1/models", "/metrics"):
                    self.send_error(403)
                    return
                if proxy.state != "SERVING" or not proxy.healthy():
                    self.send_error(503)
                    return
                try:
                    deadline = monotonic() + proxy.timeout
                    status, data = side._request_raw("GET", self.path, deadline=deadline)
                except (OSError, HTTPException, BoxError):
                    self.send_error(503)
                    return
                content_type = (
                    "text/plain; version=0.0.4; charset=utf-8"
                    if self.path == "/metrics"
                    else "application/json"
                )
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                self.send_error(403)

            def do_PUT(self):
                self.send_error(403)

            def do_DELETE(self):
                self.send_error(403)

            def do_PATCH(self):
                self.send_error(403)

        obs_server = _PDThreadingHTTPServer(("127.0.0.1", 0), ObserverHandler)
        obs_thread = Thread(target=obs_server.serve_forever, args=(0.05,), daemon=True)
        obs_thread.start()
        self._side_servers[side_name] = (obs_server, obs_thread)
        self.side_urls[side_name] = f"http://127.0.0.1:{obs_server.server_port}"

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
        for obs_server, obs_thread in self._side_servers.values():
            obs_server.shutdown()
            obs_server.server_close()
            obs_thread.join(max(0, deadline - monotonic()))
        with self.condition:
            while self.handlers and monotonic() < deadline:
                self.condition.wait(max(0, deadline - monotonic()))
            return (
                not self.handlers
                and not self.active
                and (self.thread is None or not self.thread.is_alive())
                and all(not t.is_alive() for _, t in self._side_servers.values())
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
            self.admitted = self.completed = 0
            self._stage_handlers.clear()
            return True

    def finish(self, stage, deadline, *, audit=None):
        with self.condition:
            require(self.stage == stage, "PD stage changed")
            self.stage = None
            self.condition.notify_all()
            while self.active or (audit is not None and self._stage_handlers):
                self.condition.wait(remaining(deadline))
            require(self.state == "SERVING", "PD stage lost its generation")
            if audit is not None:
                audit.update(
                    admitted_requests_delta=self.admitted,
                    failed_requests_delta=self.admitted - self.completed,
                    in_flight=self.active,
                )
            return self.completed

    def arm(self, prefill_name: str | None = None, decode_name: str | None = None):
        p_name = self._prefill_names[0] if prefill_name is None else prefill_name
        d_name = self._decode_names[0] if decode_name is None else decode_name
        require(
            p_name in self.prefills and d_name in self.decodes,
            "PD probe target names unknown instance",
        )
        with self.condition:
            require(self.state == "QUIESCED" and self.probe is None, "overlapping PD probe")
            self.probe = self._request_id()
            self._probe_target = (p_name, d_name)
            return self.probe

    def _request_id(self):
        return f"pd-g{self.generation}-{self.epoch}-{uuid4().hex}"

    def _next_serving_pair(self) -> tuple[str, str]:
        seq = self._rr_seq
        self._rr_seq += 1
        p_count = len(self._prefill_names)
        d_count = len(self._decode_names)
        lcm = math.lcm(p_count, d_count)
        shift = (seq // lcm) % math.gcd(p_count, d_count)
        p_idx = seq % p_count
        d_idx = (seq + shift) % d_count
        return self._prefill_names[p_idx], self._decode_names[d_idx]

    def forward(self, path, body, deadline, deliver, *, probe=None, stage=None):
        with self.condition:
            if probe is None:
                require(
                    self.state == "SERVING" and stage is not None and stage == self.stage,
                    "PD admission closed",
                )
                key = self._request_id()
                p_name, d_name = self._next_serving_pair()
            else:
                require(self.state == "PROBING" and self.probe == probe, "unarmed PD probe")
                key, self.probe = self.probe, None
                target = self._probe_target
                self._probe_target = None
                p_name, d_name = target or (self._prefill_names[0], self._decode_names[0])
            require(self.healthy(), "lost PD participant")
            self.active += 1
            generation = self.generation
        try:
            if len(self._prefill_names) == 1 and len(self._decode_names) == 1:
                record = self._transfer(path, body, deadline, deliver, key, generation)
            else:
                record = self._transfer_pair(
                    p_name, d_name, path, body, deadline, deliver, key, generation
                )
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
        return self._transfer_pair(
            self._prefill_names[0],
            self._decode_names[0],
            path,
            body,
            deadline,
            deliver,
            key,
            generation,
        )

    def _transfer_pair(self, p_name, d_name, path, body, deadline, deliver, key, generation):
        prefill_side = self.prefills[p_name]
        decode_side = self.decodes[d_name]
        producer = self.producers[p_name]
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
        status, reply = prefill_side._request_json(
            "POST", path, payload=prefill, headers={"X-Request-Id": key}, deadline=deadline
        )
        require(status == 200 and isinstance(reply, dict), "PD prefill failed")
        params = reply.get("kv_transfer_params") or {}
        blocks = params.get("remote_block_ids")
        p_id = params.get("remote_request_id")
        prefix = native_id(path, key)
        require(
            matches(p_id, prefix)
            and params.get("remote_engine_id") == producer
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
        with _uds_http_connection(decode_side._uds_path, deadline) as channel:
            channel.request(
                "POST",
                path,
                payload,
                {"Content-Type": "application/json", "X-Request-Id": key},
            )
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
        record = dict(
            ext_id=key,
            group_generation=generation,
            p_req_id=p_id,
            d_prefix=prefix,
            remote_engine_id=producer,
            remote_block_ids=blocks,
        )
        if not self._is_legacy_1p1d:
            record["prefill_name"] = p_name
            record["decode_name"] = d_name
        return record
