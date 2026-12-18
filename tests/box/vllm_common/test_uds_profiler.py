"""CPU fake-UDS contract tests for controller-UDS profiler control in NativeHttpVllmLab."""

from __future__ import annotations

import json
import os
import socketserver
import tempfile
from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import pytest

from inferrsi.box.protocol import BoxError, Command, Identity, decode
from inferrsi.box.repos.vllm_ascend import VllmAscendConfig
from inferrsi.box.repos.vllm_common.http_lab import NativeHttpVllmLab, _InferenceProxy

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(socketserver, "ThreadingUnixStreamServer"),
    reason="UDS profiler tests require POSIX and socketserver.ThreadingUnixStreamServer",
)


def _start_fake_uds_server(
    uds_path: Path,
    *,
    missing_routes: set[str] | None = None,
    stop_status: int = 200,
    stop_oversized: bool = False,
    stop_hang_seconds: float = 0.0,
):
    missing = set(missing_routes or ())
    calls: list[tuple[str, str]] = []
    stop_gate = Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, status: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            calls.append(("GET", self.path))
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            self._send_json(404, {"detail": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            calls.append(("POST", self.path))
            if self.path in missing:
                self._send_json(404, {"detail": "not found"})
                return
            if self.path == "/start_profile":
                self._send_json(200, {"status": "started"})
                return
            if self.path == "/stop_profile":
                if stop_hang_seconds > 0:
                    stop_gate.wait(timeout=stop_hang_seconds)
                if stop_oversized:
                    self._send_json(200, {"pad": "x" * 70000})
                    return
                self._send_json(stop_status, {"status": "stopped"})
                return
            self._send_json(200, {})

    server = socketserver.ThreadingUnixStreamServer(str(uds_path), Handler)
    os.chmod(uds_path, 0o600)
    thread = Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    return server, thread, calls, stop_gate


def _make_lab_with_uds(
    uds_path: Path,
    *,
    start_proxy: bool = True,
) -> tuple[NativeHttpVllmLab, Identity, _InferenceProxy | None]:
    config = VllmAscendConfig(
        model="fixture-model",
        engine_args={"tensor_parallel_size": 1},
        allowed_modules=("dummy_mod",),
    )
    lab = NativeHttpVllmLab(config, "cpu-uds-test", launch=lambda *a, **kw: None)
    ident = Identity("inst-1", "lease-1", "worker-0", 0, "act-0")
    lab._uds_path = uds_path
    lab._identity = ident
    lab._participants = object()
    proxy = None
    if start_proxy:
        proxy = _InferenceProxy(uds_path, 0, lambda: lab._isolated)
        lab._proxy = proxy
        lab._port = proxy.port
        lab.base_url = f"http://127.0.0.1:{proxy.port}"
    return lab, ident, proxy


def test_controller_uds_profiler_lifecycle_guards_and_403_isolation():
    with tempfile.TemporaryDirectory(prefix="bx-p-", dir="/tmp") as td:
        uds_dir = Path(td)
        os.chmod(uds_dir, 0o700)
        uds_path = uds_dir / "v.sock"
        server, thread, calls, _ = _start_fake_uds_server(uds_path)
        lab, ident, proxy = _make_lab_with_uds(uds_path)
        try:
            lab._verify_inference_isolation(monotonic() + 5.0)
            assert ("POST", "/start_profile") not in calls
            assert ("POST", "/stop_profile") not in calls

            assert lab.begin_inference_stage("active-stage")
            try:
                with closing(HTTPConnection("127.0.0.1", lab._port, timeout=5.0)) as conn:
                    for route in ("/start_profile", "/stop_profile"):
                        for extra_headers in ({}, {"X-Inferrsi-Box-Profiler": "active-stage"}):
                            conn.request(
                                "POST",
                                route,
                                body=b"{}",
                                headers={"Content-Type": "application/json", **extra_headers},
                            )
                            resp = conn.getresponse()
                            resp.read()
                            assert resp.status == 403
            finally:
                assert lab.finish_inference_stage("active-stage") == 0

            with pytest.raises(BoxError) as err:
                lab.stop_profile(monotonic() + 5.0)
            assert err.value.code == "invalid_request"
            assert not lab.isolated and not lab.profiler_active

            lab.start_profile(monotonic() + 5.0)
            assert lab.profiler_active is True and not lab.isolated

            with pytest.raises(BoxError) as err:
                lab.start_profile(monotonic() + 5.0)
            assert err.value.code == "invalid_request"
            assert lab.profiler_active is True and not lab.isolated

            with pytest.raises(BoxError) as err:
                lab._pause_and_quiesce(monotonic() + 5.0, None, allow_abort_escalation=False)
            assert err.value.code == "invalid_request"

            for op, payload in (
                ("install", {"module": "dummy_mod", "source": "x = 1\n", "revision": "r1"}),
                ("reset_state", {}),
            ):
                cmd = Command(op, f"op-{op}", f"tx-{op}", monotonic() + 5.0, ident, payload)
                reply = decode(lab.exchange(cmd.wire(), monotonic() + 5.0, None))
                assert reply["code"] == "invalid_request"
                assert "profiling is active" in reply["details"]["reason"]
            assert lab.profiler_active is True and not lab.isolated

            lab.stop_profile(monotonic() + 5.0)
            assert lab.profiler_active is False and not lab.isolated
            assert [c for c in calls if c[1] in ("/start_profile", "/stop_profile")] == [
                ("POST", "/start_profile"),
                ("POST", "/stop_profile"),
            ]
        finally:
            if proxy is not None:
                proxy.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


@pytest.mark.parametrize(
    ("case", "server_kwargs", "expect_exc", "expect_code", "expect_isolated"),
    [
        (
            "missing_start_404",
            {"missing_routes": {"/start_profile"}},
            BoxError,
            "restart_required",
            False,
        ),
        ("stop_http_500", {"stop_status": 500}, BoxError, "in_doubt", True),
        ("stop_oversized_ack", {"stop_oversized": True}, BoxError, "in_doubt", True),
        ("stop_timeout", {"stop_hang_seconds": 3.0}, TimeoutError, None, True),
        ("stop_expired_deadline", {}, TimeoutError, None, True),
        ("stop_cancelled", {}, TimeoutError, None, True),
    ],
)
def test_controller_uds_profiler_error_and_timeout_handling(
    case: str,
    server_kwargs: dict,
    expect_exc: type[Exception],
    expect_code: str | None,
    expect_isolated: bool,
):
    with tempfile.TemporaryDirectory(prefix="bx-e-", dir="/tmp") as td:
        uds_dir = Path(td)
        os.chmod(uds_dir, 0o700)
        uds_path = uds_dir / "v.sock"
        server, thread, calls, stop_gate = _start_fake_uds_server(uds_path, **server_kwargs)
        lab, _, _ = _make_lab_with_uds(uds_path, start_proxy=False)
        try:
            if case == "missing_start_404":
                with pytest.raises(BoxError) as err:
                    lab.start_profile(monotonic() + 5.0)
                assert err.value.code == expect_code
                assert lab.isolated is expect_isolated
                assert lab.profiler_active is False
                return

            lab.start_profile(monotonic() + 5.0)
            assert lab.profiler_active is True
            cancellation = Event() if case == "stop_cancelled" else None
            if cancellation is not None:
                cancellation.set()
            if case == "stop_timeout":
                deadline = monotonic() + 0.15
            elif case == "stop_expired_deadline":
                deadline = monotonic() - 1.0
            else:
                deadline = monotonic() + 5.0
            with pytest.raises(expect_exc) as err:
                lab.stop_profile(deadline, cancellation=cancellation)
            if expect_code is not None:
                assert err.value.code == expect_code
            assert lab.isolated is expect_isolated
            if case in ("stop_expired_deadline", "stop_cancelled"):
                assert ("POST", "/stop_profile") not in calls

            with pytest.raises(BoxError) as err2:
                lab.start_profile(monotonic() + 5.0)
            assert err2.value.code == "in_doubt"
            with pytest.raises(BoxError) as err3:
                lab.stop_profile(monotonic() + 5.0)
            assert err3.value.code == "in_doubt"
        finally:
            stop_gate.set()
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
