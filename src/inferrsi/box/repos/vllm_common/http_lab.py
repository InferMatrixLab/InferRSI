"""Box Lab for an owned native vLLM service using public HTTP control endpoints."""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Timer
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

from ...patch import install_specs, module_role
from ...protocol import (
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    BoxError,
    Command,
    Identity,
    encode,
    receipt,
)
from .config import parse_workload
from .owned import OwnedLab
from .participants import Participants
from .worker_base import decode_json_rpc_value, encode_json_rpc_value

_MANAGED_OPTIONS = frozenset(
    {
        "--config",
        "--host",
        "--port",
        "--uds",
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
_METRIC_SUCCESS_RE = re.compile(
    r"^vllm:request_success_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$"
)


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


def _read_bounded(response: http.client.HTTPResponse) -> bytes:
    raw = response.read(MAX_MESSAGE_BYTES + 1)
    if len(raw) > MAX_MESSAGE_BYTES:
        raise BoxError("in_doubt", "native vLLM HTTP response exceeded frame limit")
    return raw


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

    def _index(self, values: Any) -> dict[int, dict[str, Any]]:
        _require(isinstance(values, list), "worker replies did not provide a rank list")
        indexed: dict[int, dict[str, Any]] = {}
        for item in values:
            _require(isinstance(item, dict), "worker RPC reply must be a JSON object")
            rank = item.get("rank")
            _require(
                type(rank) is int and rank in self.ranks and rank not in indexed,
                "worker RPC did not cover each distinct rank",
            )
            indexed[rank] = item
        _require(set(indexed) == self.ranks, "worker RPC omitted one or more ranks")
        return dict(sorted(indexed.items()))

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
        replies = self.lab._collective_rpc(
            "box_group_rpc_json",
            [payload_json],
            deadline=command.deadline,
            cancellation=cancellation,
        )
        _remaining(command.deadline, cancellation)
        expected = asdict(command.expected)
        frames = self._index(replies)
        for rank, raw_frame in frames.items():
            boot = self.boot[rank]
            frame = {**raw_frame, "result": decode_json_rpc_value(raw_frame.get("result"))}
            frames[rank] = frame
            pid = frame.get("pid")
            _require(
                pid == boot["pid"]
                and frame.get("device") == boot["device"]
                and frame.get("role") == "worker"
                and type(pid) is int
                and pid > 0
                and os.getpgid(pid) == self.process_group,
                "worker RPC came from an unbound process",
            )
            _require(
                frame.get("phase") == action
                and frame.get("operation_id") == command.operation_id
                and frame.get("transaction_id") == command.transaction_id
                and frame.get("requested") == expected
                and frame.get("identity") in valid_identities,
                "worker RPC returned stale command or activation evidence",
            )
            if frame.get("error") is not None and not (
                action == "commit" and frame["error"] in {"worker_error", "rebuild_failed"}
            ):
                raise BoxError("in_doubt", "participant did not settle its RPC")
        return {f"workers/rank{rank}": frame for rank, frame in frames.items()}


class NativeHttpVllmLab(OwnedLab):
    """Manage one native ``vllm serve`` domain using only vLLM public HTTP control endpoints.

    Replaces EngineCoreProc monkey-patching (``core_hook.py``) and ASGI middleware
    (``admission.py``) with vLLM's native ``/pause``, ``/is_paused``,
    ``/reset_prefix_cache``, ``/collective_rpc``, and ``/resume`` endpoints bound strictly
    to loopback ``127.0.0.1`` under ``VLLM_SERVER_DEV_MODE=1``.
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
        abort_timeout: float = 5.0,
    ):
        super().__init__(config, lease_id, launch)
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
        self.wait_timeout = float(wait_timeout)
        self.abort_timeout = float(abort_timeout)
        self.base_url: str | None = None
        self._port: int | None = None
        self._identity: Identity | None = None
        self._participants: Participants | None = None
        self._isolated = False
        self._pause_supports_clear_cache = True
        self._last_drain_audit: dict[str, Any] | None = None
        self._active_cancellation: Event | None = None

    @property
    def isolated(self) -> bool:
        return self._isolated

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

    def _argv(self, env_path: Path, port: int) -> list[str]:
        engine_args = self.config.effective_engine_args()
        extension = engine_args.pop("worker_extension_cls")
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
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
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
    ) -> tuple[int, bytes]:
        assert self._port is not None
        with _http_connection(self._port, deadline, cancellation) as channel:
            channel.request(method, path, body=body, headers=headers or {})
            with channel.getresponse() as response:
                return response.status, _read_bounded(response)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        deadline: float,
        cancellation: Event | None = None,
    ) -> tuple[int, Any]:
        body = None
        headers: dict[str, str] = {}
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        status, raw = self._request_raw(
            method, path, body=body, headers=headers, deadline=deadline, cancellation=cancellation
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
        args: list[str],
        *,
        deadline: float,
        cancellation: Event | None = None,
        allow_missing_route: bool = False,
    ) -> list[Any]:
        timeout = _remaining(deadline, cancellation)
        status, body = self._request_json(
            "POST",
            "/collective_rpc",
            payload={"method": method, "args": args, "kwargs": {}, "timeout": timeout},
            deadline=deadline,
            cancellation=cancellation,
        )
        if status in (404, 405) and allow_missing_route:
            raise BoxError(
                "restart_required",
                "vLLM server missing public /collective_rpc endpoint "
                "(requires VLLM_SERVER_DEV_MODE=1)",
            )
        if status != 200 or not isinstance(body, dict) or not isinstance(body.get("results"), list):
            raise BoxError(
                "in_doubt", f"native /collective_rpc ({method}) returned HTTP {status}"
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
        try:
            status, spec = self._request_json("GET", "/openapi.json", deadline=deadline)
        except (OSError, http.client.HTTPException, BoxError) as exc:
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /openapi.json unavailable to verify /pause clear_cache=false support "
                    "while prefix caching is enabled",
                ) from exc
            self._pause_supports_clear_cache = False
            return
        if status == 404 or not isinstance(spec, dict):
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
        """Read cumulative ``vllm:request_success_total`` from ``GET /metrics`` if exposed."""
        status, raw = self._request_raw("GET", "/metrics", deadline=deadline)
        if status != 200:
            raise BoxError("in_doubt", f"native /metrics returned HTTP {status}")
        found = False
        total = 0.0
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line or line.startswith("#") or "vllm:request_success_total" not in line:
                continue
            match = _METRIC_SUCCESS_RE.match(line.strip())
            if match:
                total += float(match.group(1))
                found = True
        return total if found else None

    def worker_step_count(
        self, deadline: float, cancellation: Event | None = None
    ) -> int | None:
        """Read minimum monotonic worker step/request count across ranks as /metrics fallback."""
        if self._isolated or self._participants is None:
            raise BoxError("in_doubt", "native HTTP control plane is isolated")
        workers = self._participants.workers
        replies = self._collective_rpc(
            "box_step_count_json", [], deadline=deadline, cancellation=cancellation
        )
        _remaining(deadline, cancellation)
        frames = workers._index(replies)
        counts: list[int] = []
        for rank, frame in frames.items():
            boot = workers.boot[rank]
            pid = frame.get("pid")
            _require(
                pid == boot["pid"]
                and frame.get("device") == boot["device"]
                and frame.get("role") == "worker"
                and type(pid) is int
                and pid > 0
                and os.getpgid(pid) == workers.process_group,
                "worker step counter came from an unbound process",
            )
            steps = frame.get("steps")
            if steps is None:
                return None
            _require(
                type(steps) is int and steps >= 0, "worker step counter returned invalid value"
            )
            counts.append(steps)
        return min(counts) if counts else None

    def start(self, deadline: float) -> Identity:
        if self._domain is not None or (
            self.cleanup_proof is not None and not self.cleanup_proof["domain_empty"]
        ):
            raise BoxError("in_doubt", "old frontend process domain has not been proven empty")
        world_size = self._validate_topology_before_launch()
        port = self.port
        if port is None:
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]

        expected = Identity(uuid4().hex, self.lease_id, "worker-0", 0, uuid4().hex)
        self.launches += 1
        self.startup = None
        self._isolated = False
        self._identity = None
        self._participants = None
        self._last_drain_audit = None
        self._pause_supports_clear_cache = True

        self._temporary = TemporaryDirectory(prefix="bx-http-")
        directory = Path(self._temporary.name)
        env_path = directory / "env.json"
        env_path.write_text(
            json.dumps({"env": self.config.effective_env()}, separators=(",", ":")),
            encoding="utf-8",
        )
        env_path.chmod(0o600)

        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self._launch(self._argv(env_path, port))

        while monotonic() < deadline:
            if self._process.poll() is not None:
                raise BoxError("in_doubt", "native vLLM process exited before becoming healthy")
            if self._healthy(deadline):
                break
            sleep(0.05)
        else:
            raise BoxError("in_doubt", "native vLLM frontend failed to prove readiness")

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
            raise BoxError("in_doubt", "native HTTP boot did not prove the owned process domain")

        # Verify native /pause and /resume endpoints work end-to-end on the idle server.
        status, _ = self._request_json("POST", self._pause_path("wait"), deadline=deadline)
        if status == 422 and self._pause_supports_clear_cache:
            if self.config.prefix_caching_enabled:
                raise BoxError(
                    "restart_required",
                    "vLLM /pause rejected clear_cache=false while prefix caching is enabled",
                )
            self._pause_supports_clear_cache = False
            status, _ = self._request_json("POST", self._pause_path("wait"), deadline=deadline)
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
                "restart_required", f"vLLM server missing /resume endpoint (HTTP {resume_status})"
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
            },
            workers[0],
            pgid,
        )
        return expected

    def isolate(self) -> None:
        self._isolated = True
        if self._port is not None and self._process is not None and self._process.poll() is None:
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
        rejected = self._reject_unsupported_role(command)
        if rejected is not None:
            return rejected

        self._active_cancellation = cancellation
        try:
            if command.operation == "source":
                return self._run_source(command, deadline, cancellation)
            if command.operation in MUTATIONS:
                return self._run_mutation(command, deadline, cancellation)
            if command.operation == "check":
                return self._run_check(command, deadline, cancellation)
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

    def _run_source(
        self, command: Command, deadline: float, cancellation: Event | None
    ) -> bytes:
        assert self._participants is not None
        self._pause_and_quiesce(deadline, cancellation, allow_abort_escalation=True)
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
        self._resume(deadline, cancellation)
        return reply

    def _run_check(
        self, command: Command, deadline: float, cancellation: Event | None
    ) -> bytes:
        assert self._participants is not None
        name, options = parse_workload(command, native_http=True)
        self._pause_and_quiesce(deadline, cancellation, allow_abort_escalation=True)
        external_ids = tuple(f"box-{uuid4().hex}" for _ in options["prompts"])
        rejected = self._participants.arm(command, external_ids)
        if rejected is not None:
            self._resume(deadline, cancellation)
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
        # Pause again before collecting witnesses so SSE [DONE] tails and device sync settle.
        self._pause_and_quiesce(deadline, cancellation, allow_abort_escalation=failed)
        if failed:
            reply, next_identity = self._participants.abort(command)
        else:
            reply, next_identity = self._participants.finish(
                command, output, options["witness_policy"]
            )
        self._identity = next_identity
        self._resume(deadline, cancellation)
        return reply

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
        assert self._port is not None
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
        with _http_connection(self._port, deadline, cancellation) as channel:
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
    """Exec ``vllm serve`` with VLLM_SERVER_DEV_MODE=1 and zero sitecustomize/core_hook."""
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
    os.execvpe(argv[2], argv[2:], environment)


if __name__ == "__main__":
    _exec_main(sys.argv)
