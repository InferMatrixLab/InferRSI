"""Cross-process HTTP admission middleware for native vLLM-Omni video serving."""

from __future__ import annotations

import os
from pathlib import Path

from ..vllm_common.admission import ALWAYS_OPEN, WINDOW_HEADER, Admission
from .engine_hook import SOCKET_ENV

OMNI_EVAL_PATHS = frozenset({"/v1/videos/sync", "/v1/models"})
OMNI_PUBLIC_READ = frozenset({"/v1/models", "/version", "/load", "/ping"})
OMNI_PUBLIC_POST = frozenset({"/v1/videos/sync", "/v1/videos"})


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
        if scope_type != "http" or (
            path in ALWAYS_OPEN and scope["method"] in {"GET", "HEAD"}
        ):
            await self.app(scope, receive, send)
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
                    if tokens:
                        scope = {
                            **scope,
                            "headers": [
                                (name, value) for name, value in headers if name != WINDOW_HEADER
                            ],
                        }
                    await self.app(scope, receive, send)
                    return
        status = 503 if public else 404
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})
