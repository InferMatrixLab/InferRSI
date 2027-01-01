"""Offline CPU tests for PDProxy /healthcheck, read-only side observers, and Decode UDS profile."""

from __future__ import annotations

import http.client
import json
import socket
import socketserver
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from inferrsi.box.protocol import BoxError
from inferrsi.box.repos.vllm_common.pd_lab import DisaggregatedPDLab
from inferrsi.box.repos.vllm_common.pd_proxy import PDProxy

POSIX_UNIX = pytest.mark.skipif(
    not hasattr(socket, "AF_UNIX") or not hasattr(socketserver, "UnixStreamServer"),
    reason="POSIX AF_UNIX sockets required",
)


if hasattr(socketserver, "UnixStreamServer"):

    class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True


def _start_fake_side(uds_path, *, role_name: str, model: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": model, "max_model_len": 524288}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/metrics":
                body = f"# role={role_name}\nvllm:prompt_tokens_total 4096\n".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, fmt, *args):
            return

    server = _UnixHTTPServer(str(uds_path), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _http_call(url: str, method: str, path: str, body: bytes | None = None):
    parsed = urlsplit(url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


@POSIX_UNIX
def test_pd_proxy_healthcheck_and_readonly_side_observers():
    uds_base = "/tmp" if sys.platform == "darwin" else None
    with tempfile.TemporaryDirectory(prefix="pd-obs-", dir=uds_base) as uds_dir:
        p_uds = Path(uds_dir) / "p.sock"
        d_uds = Path(uds_dir) / "d.sock"
        p_srv, p_th = _start_fake_side(p_uds, role_name="prefill", model="Qwen4-35B-A3B")
        d_srv, d_th = _start_fake_side(d_uds, role_name="decode", model="Qwen4-35B-A3B")
        def _make_side(uds):
            def _req(method, path, *, deadline, **_kw):
                from inferrsi.box.repos.vllm_common.http_lab import (
                    _read_bounded,
                    _uds_http_connection,
                )

                with _uds_http_connection(uds, deadline) as conn:
                    conn.request(method, path)
                    with conn.getresponse() as resp:
                        return resp.status, _read_bounded(resp)

            return SimpleNamespace(_uds_path=uds, _request_raw=_req)

        prefill = _make_side(p_uds)
        decode = _make_side(d_uds)
        proxy = PDProxy(
            {"prefill": prefill},
            {"decode": decode},
            {"prefill": "eng-p"},
            timeout=5.0,
            healthy=lambda: True,
            observe_sides=True,
        )
        try:
            proxy_url = proxy.listen()
            assert set(proxy.side_urls) == {"prefill", "decode"}

            status, raw = _http_call(proxy_url, "GET", "/healthcheck")
            assert status == 503

            for side_url in proxy.side_urls.values():
                st, _ = _http_call(side_url, "GET", "/v1/models")
                assert st == 503
                for method, path, body in (
                    ("GET", "/is_paused", None),
                    ("GET", "/openapi.json", None),
                    ("POST", "/v1/chat/completions", b"{}"),
                    ("POST", "/pause?mode=wait", None),
                    ("POST", "/resume", None),
                    ("POST", "/reset_prefix_cache", None),
                    ("POST", "/collective_rpc", b"{}"),
                    ("POST", "/start_profile", b"{}"),
                    ("POST", "/stop_profile", b"{}"),
                ):
                    blocked, _ = _http_call(side_url, method, path, body)
                    assert blocked == 403

            proxy.drain(time.monotonic() + 5.0)
            proxy.resume(1, serving=True)

            status, raw = _http_call(proxy_url, "GET", "/healthcheck")
            assert status == 200
            assert json.loads(raw) == {
                "status": "ok",
                "prefill_instances": 1,
                "decode_instances": 1,
            }

            for name, side_url in proxy.side_urls.items():
                st_m, body_m = _http_call(side_url, "GET", "/v1/models")
                assert st_m == 200 and json.loads(body_m)["data"][0]["id"] == "Qwen4-35B-A3B"
                st_p, body_p = _http_call(side_url, "GET", "/metrics")
                assert st_p == 200 and f"# role={name}" in body_p.decode()
                st_post, _ = _http_call(side_url, "POST", "/v1/models", b"{}")
                assert st_post == 403
                st_ctrl, _ = _http_call(side_url, "POST", "/start_profile", b"{}")
                assert st_ctrl == 403

            ports = [
                urlsplit(proxy_url).port,
                urlsplit(proxy.side_urls["prefill"]).port,
                urlsplit(proxy.side_urls["decode"]).port,
            ]
            assert len(set(ports)) == 3
        finally:
            assert proxy.close(time.monotonic() + 5.0) is True
            p_srv.shutdown()
            p_srv.server_close()
            d_srv.shutdown()
            d_srv.server_close()
            p_th.join(timeout=2.0)
            d_th.join(timeout=2.0)

        for port in ports:
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))


def test_disaggregated_pd_lab_profile_routes_to_decode_only():
    calls = []

    class FakeSide:
        def __init__(self, name):
            self.name = name
            self.profiler_active = False
            self.config = SimpleNamespace(
                auto_bind_modules=True,
                allowed_targets=None,
                engine_args={"enforce_eager": True},
            )

        def start_profile(self, deadline, cancellation=None):
            calls.append((self.name, "start"))
            self.profiler_active = True

        def stop_profile(self, deadline, cancellation=None):
            calls.append((self.name, "stop"))
            self.profiler_active = False

    prefill = FakeSide("prefill")
    decode = FakeSide("decode")
    lab = DisaggregatedPDLab(
        {"prefill": prefill},
        {"decode": decode},
        "lease-1",
        timeout=5.0,
        cleanup_resources=lambda _: {},
        observe_sides=True,
    )
    assert lab.profiler_active is False
    lab.start_profile(time.monotonic() + 5.0)
    assert lab.profiler_active is True
    assert prefill.profiler_active is False
    assert decode.profiler_active is True
    with pytest.raises(BoxError, match="already active"):
        lab.start_profile(time.monotonic() + 5.0)
    lab.stop_profile(time.monotonic() + 5.0)
    assert lab.profiler_active is False
    assert calls == [("decode", "start"), ("decode", "stop")]
    with pytest.raises(BoxError, match="not active"):
        lab.stop_profile(time.monotonic() + 5.0)
