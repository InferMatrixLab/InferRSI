"""Cross-process HTTP admission gate and middleware for native vLLM-Omni video serving."""

from __future__ import annotations

import os
from contextlib import contextmanager
from hmac import compare_digest
from pathlib import Path
from time import monotonic, sleep

from .engine_hook import SOCKET_ENV, remaining

WINDOW_HEADER = b"x-inferrsi-box-window"
ALWAYS_OPEN = frozenset({"/health", "/metrics"})
ADMITTED_HEADER = b"x-inferrsi-box-admitted-monotonic"
OMNI_EVAL_PATHS = frozenset({"/v1/videos/sync", "/v1/models"})
OMNI_PUBLIC_READ = frozenset({"/v1/models", "/version", "/load", "/ping"})
# Only synchronous /v1/videos/sync is qualified for ASGI-lease drain in the pilot.
# Async POST /v1/videos spawns background work that outlives the HTTP response and
# is therefore refused (404) before reaching the ASGI app.
OMNI_PUBLIC_POST = frozenset({"/v1/videos/sync"})


class Admission:
    """Atomically switch HTTP mode and drain all flock leases before an engine change."""

    def __init__(self, directory: Path):
        self.mode = directory / "gate.mode"
        self.lock = directory / "gate.lock"
        self.isolation = directory / "gate.isolated"

    def initialize(self) -> None:
        self.lock.touch(mode=0o600, exist_ok=False)
        self.set_mode(b"open")

    def isolate(self) -> None:
        self.isolation.touch(mode=0o600)

    def set_mode(self, mode: bytes) -> None:
        temporary = self.mode.with_suffix(".tmp")
        temporary.write_bytes(mode)
        temporary.replace(self.mode)

    @contextmanager
    def drain(self, deadline: float):
        from fcntl import LOCK_EX, LOCK_NB, flock

        self.set_mode(b"closed")
        with self.lock.open("rb") as lock:
            while True:
                remaining(deadline)
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                    break
                except BlockingIOError:
                    sleep(min(remaining(deadline), 0.01))
            yield

    @contextmanager
    def admit(self, tokens: list[bytes]):
        from fcntl import LOCK_NB, LOCK_SH, flock

        try:
            lock = self.lock.open("rb")
        except FileNotFoundError:
            yield False
            return
        with lock:
            try:
                flock(lock, LOCK_SH | LOCK_NB)
                mode = self.mode.read_bytes()
            except (BlockingIOError, FileNotFoundError):
                yield False
            else:
                yield not self.isolation.exists() and (
                    (not tokens and mode == b"open")
                    or (len(tokens) == 1 and len(mode) == 32 and compare_digest(tokens[0], mode))
                )


def _public_omni_route(method: str, path: str) -> bool:
    if method in {"GET", "HEAD"} and path in OMNI_PUBLIC_READ:
        return True
    if method == "POST" and path in OMNI_PUBLIC_POST:
        return True
    return False


class OmniBoxAdmissionMiddleware:
    """Hold an admission lease across the complete ASGI call for ``/v1/videos/sync``.

    During Box drain (``gate.mode == b"closed"``), new public requests receive
    HTTP ``503`` while already-admitted in-flight requests hold their shared
    flock lease until response completion. Only Box-armed check requests carrying
    the active one-time window token on ``OMNI_EVAL_PATHS`` are admitted during
    the exclusive witness window.
    """

    def __init__(self, app):
        self.app = app
        self.gate = Admission(Path(os.environ[SOCKET_ENV]).parent)

    async def __call__(self, scope, receive, send):
        scope_type = scope["type"]
        path = scope.get("path", "").rstrip("/")
        root = scope.get("root_path", "").rstrip("/")
        if root and (path == root or path.startswith(root + "/")):
            path = path[len(root) :]
        if scope_type not in {"http", "websocket"} or (
            scope_type == "http" and path in ALWAYS_OPEN and scope["method"] in {"GET", "HEAD"}
        ):
            await self.app(scope, receive, send)
            return
        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        headers = scope["headers"]
        tokens = [value for name, value in headers if name == WINDOW_HEADER]
        method = scope["method"]
        public = _public_omni_route(method, path)
        private_check = (
            (method == "POST" and path == "/v1/videos/sync")
            or (method == "GET" and path == "/v1/models")
        )
        if public and (not tokens or private_check):
            with self.gate.admit(tokens) as admitted:
                if admitted:
                    admitted_monotonic = f"{monotonic():.6f}".encode("ascii")
                    if tokens:
                        scope = {
                            **scope,
                            "headers": [
                                (name, value) for name, value in headers if name != WINDOW_HEADER
                            ],
                        }

                    async def send_with_admitted(message):
                        if message.get("type") == "http.response.start":
                            resp_headers = list(message.get("headers") or ())
                            resp_headers.append((ADMITTED_HEADER, admitted_monotonic))
                            message = {**message, "headers": resp_headers}
                        await send(message)

                    await self.app(scope, receive, send_with_admitted)
                    return
        status = 503 if public else 404
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})
