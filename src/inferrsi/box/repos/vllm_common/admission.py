"""Cross-process HTTP admission and full-response leases for native vLLM."""

from __future__ import annotations

import os
from contextlib import contextmanager
from hmac import compare_digest
from pathlib import Path
from time import sleep

from .core_hook import SOCKET_ENV, remaining

WINDOW_HEADER = b"x-inferrsi-box-window"
ALWAYS_OPEN = {"/health", "/metrics"}
EVAL_PATHS = {"/v1/completions", "/tokenize"}
ADMIN_PATHS = {
    "/abort_requests",
    "/collective_rpc",
    "/inference/v1/abort_requests",
    "/release_kv_cache_memory",
    "/pause",
    "/reset_encoder_cache",
    "/reset_mm_cache",
    "/reset_prefix_cache",
    "/resume",
    "/scale_elastic_ep",
    "/sleep",
    "/v1/load_lora_adapter",
    "/v1/unload_lora_adapter",
    "/wake_up",
}


class Admission:
    """Atomically switch HTTP mode and drain all leases before an engine change."""

    def __init__(self, directory):
        self.mode = directory / "gate.mode"
        self.lock = directory / "gate.lock"
        self.isolation = directory / "gate.isolated"

    def initialize(self):
        self.lock.touch(mode=0o600, exist_ok=False)
        self.set_mode(b"open")

    def isolate(self):
        self.isolation.touch(mode=0o600)

    def set_mode(self, mode):
        temporary = self.mode.with_suffix(".tmp")
        temporary.write_bytes(mode)
        temporary.replace(self.mode)

    @contextmanager
    def drain(self, deadline):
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
    def admit(self, tokens):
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


class BoxAdmissionMiddleware:
    """Hold an admission lease for the complete ASGI call, including streaming."""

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
        headers = scope["headers"]
        tokens = [value for name, value in headers if name == WINDOW_HEADER]
        allowed = path not in ADMIN_PATHS and (not tokens or path in EVAL_PATHS)
        if allowed:
            with self.gate.admit(tokens) as admitted:
                if admitted:
                    if tokens:
                        scope = {
                            **scope,
                            "headers": [
                                (name, value) for name, value in headers if name != WINDOW_HEADER
                            ],
                        }
                    await self.app(scope, receive, send)
                    return
        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1013})
            return
        status = 404 if path in ADMIN_PATHS else 503
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})
