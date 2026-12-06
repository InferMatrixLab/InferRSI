"""Cross-process HTTP admission and full-response leases for native vLLM."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from hmac import compare_digest
from pathlib import Path
from time import sleep
from uuid import uuid4

from .core_hook import SOCKET_ENV, remaining

WINDOW_HEADER = b"x-inferrsi-box-window"
STAGE_ID_HEADER = b"x-inferrsi-box-stage-id"
ACTIVATION_ID_HEADER = b"x-inferrsi-box-activation-id"
REQUEST_ID_HEADER = b"x-inferrsi-box-request-id"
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
        self.stage_spec = directory / "stage.active.json"
        self.stage_log = directory / "stage.ledger.jsonl"
        self.stage_lock = directory / "stage.ledger.lock"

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
    def _ledger_lock(self):
        from fcntl import LOCK_EX, LOCK_UN, flock

        with self.stage_lock.open("a+b") as handle:
            flock(handle, LOCK_EX)
            try:
                yield
            finally:
                flock(handle, LOCK_UN)

    def begin_stage(
        self,
        *,
        stage_id: str,
        activation_id: str,
        generation: int,
        limit: int,
        deadline_epoch: float,
    ) -> None:
        with self._ledger_lock():
            self.stage_log.write_bytes(b"")
            payload = json.dumps(
                {
                    "stage_id": stage_id,
                    "activation_id": activation_id,
                    "generation": generation,
                    "limit": limit,
                    "deadline_epoch": deadline_epoch,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            temporary = self.stage_spec.with_suffix(".tmp")
            temporary.write_bytes(payload)
            temporary.replace(self.stage_spec)

    def finish_stage(self, stage_id: str) -> list[dict]:
        with self._ledger_lock():
            self.stage_spec.unlink(missing_ok=True)
            if not self.stage_log.is_file():
                return []
            raw = self.stage_log.read_text(encoding="utf-8")
            self.stage_log.write_bytes(b"")
        records = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and item.get("stage_id") == stage_id:
                records.append(item)
        return records

    def _active_stage(self) -> dict | None:
        try:
            data = json.loads(self.stage_spec.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    def admit_stage_request(self) -> dict | None:
        spec = self._active_stage()
        if spec is None:
            return None
        if time.time() > float(spec.get("deadline_epoch", 0.0)):
            return {"reject": True}
        return {
            "stage_id": str(spec["stage_id"]),
            "activation_id": str(spec["activation_id"]),
            "generation": int(spec["generation"]),
            "limit": int(spec["limit"]),
            "request_id": uuid4().hex,
        }

    def record_stage_request(self, ticket: dict, *, route: str, status: int) -> None:
        if self.isolation.exists():
            return
        with self._ledger_lock():
            spec = self._active_stage()
            if (
                spec is None
                or spec.get("stage_id") != ticket["stage_id"]
                or spec.get("activation_id") != ticket["activation_id"]
                or spec.get("generation") != ticket["generation"]
            ):
                return
            existing = 0
            if self.stage_log.is_file():
                existing = sum(
                    1 for line in self.stage_log.read_text(encoding="utf-8").splitlines() if line
                )
            if existing >= int(ticket["limit"]):
                return
            entry = {
                "stage_id": ticket["stage_id"],
                "activation_id": ticket["activation_id"],
                "generation": ticket["generation"],
                "request_id": ticket["request_id"],
                "route": route,
                "status": status,
            }
            with self.stage_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, separators=(",", ":")) + "\n")
                handle.flush()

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
                    stage_ticket = (
                        self.gate.admit_stage_request() if scope_type == "http" else None
                    )
                    if isinstance(stage_ticket, dict) and stage_ticket.get("reject"):
                        await send({"type": "http.response.start", "status": 503, "headers": []})
                        await send({"type": "http.response.body", "body": b""})
                        return
                    if stage_ticket is None:
                        await self.app(scope, receive, send)
                        return
                    response_status = None
                    recorded = False

                    async def tracked_send(message):
                        nonlocal response_status, recorded
                        msg_type = message.get("type")
                        if msg_type == "http.response.start":
                            response_status = int(message.get("status", 0))
                            extra = [
                                (STAGE_ID_HEADER, stage_ticket["stage_id"].encode("ascii")),
                                (
                                    ACTIVATION_ID_HEADER,
                                    stage_ticket["activation_id"].encode("ascii"),
                                ),
                                (REQUEST_ID_HEADER, stage_ticket["request_id"].encode("ascii")),
                            ]
                            message = {
                                **message,
                                "headers": [*list(message.get("headers", ())), *extra],
                            }
                        elif (
                            msg_type == "http.response.body"
                            and not message.get("more_body", False)
                            and not recorded
                            and response_status is not None
                            and 200 <= response_status < 300
                        ):
                            # Commit server-side stage attribution BEFORE delivering the terminal
                            # HTTP body frame so a client receiving the complete 2xx response
                            # cannot outrace ledger recording when invoking finish_stage().
                            self.gate.record_stage_request(
                                stage_ticket, route=path, status=response_status,
                            )
                            recorded = True
                        await send(message)

                    await self.app(scope, receive, tracked_send)
                    return
        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1013 if public else 1008})
            return
        status = 503 if public else 404
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b""})
