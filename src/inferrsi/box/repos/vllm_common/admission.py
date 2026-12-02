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
# Add public routes explicitly when qualifying a new native serving profile.
PUBLIC_READ = {"/load", "/ping", "/tokenizer_info", "/v1/models", "/version"}
PUBLIC_POST = {
    "/classify",
    "/cohere/v2/chat",
    "/cohere/v2/chat/render",
    "/detokenize",
    "/generative_scoring",
    "/inference/v1/generate",
    "/invocations",
    "/ping",
    "/pooling",
    "/rerank",
    "/score",
    "/tokenize",
    "/v1/audio/transcriptions",
    "/v1/audio/translations",
    "/v1/chat/completions",
    "/v1/chat/completions/batch",
    "/v1/chat/completions/derender",
    "/v1/chat/completions/render",
    "/v1/completions",
    "/v1/completions/derender",
    "/v1/completions/render",
    "/v1/decisions",
    "/v1/embeddings",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/messages/render",
    "/v1/rerank",
    "/v1/responses",
    "/v1/responses/render",
    "/v1/score",
    "/v1/systemone",
    "/v2/embed",
    "/v2/rerank",
}


def _public_http_route(method, path):
    if method in {"GET", "HEAD"} and path in PUBLIC_READ:
        return True
    if method == "POST" and path in PUBLIC_POST:
        return True
    # The Responses API also operates on a single response by ID.
    parts = path.split("/")
    if parts[:3] != ["", "v1", "responses"] or len(parts) < 4 or not parts[3]:
        return False
    return (method in {"GET", "HEAD"} and len(parts) == 4) or (
        method == "POST" and parts[4:] == ["cancel"]
    )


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
        if scope_type == "websocket":
            public = path == "/v1/realtime"
        else:
            public = _public_http_route(scope["method"], path)
        private_check = scope_type == "http" and scope["method"] == "POST" and path in EVAL_PATHS
        if public and (not tokens or private_check):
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
            await send({"type": "websocket.close", "code": 1013 if public else 1008})
            return
        status = 503 if public else 404
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})
