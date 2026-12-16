"""Box Lab for an owned native ``vllm serve --omni`` Diffusion HTTP service."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import socket
import stat
import sys
import tempfile
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from threading import Timer
from uuid import uuid4

from ...protocol import (
    MAX_MESSAGE_BYTES,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
)
from ..vllm_common.owned import OwnedLab, read_frame
from .admission import WINDOW_HEADER, Admission
from .config import VllmOmniConfig, extension_for_device_prefix, parse_omni_workload
from .engine_hook import remaining

_MIDDLEWARE = "inferrsi.box.repos.vllm_omni.admission.OmniBoxAdmissionMiddleware"
_MANAGED_OPTIONS = {
    "--host",
    "--port",
    "--uds",
    "--headless",
    "--api-server-count",
    "--middleware",
    "--omni",
}
_ENGINE_ARG_SKIP = {
    "model",
    "worker_extension_cls",
    "distributed_executor_backend",
    "diffusion_use_graph",
}


def encode_multipart_form(fields: dict[str, object]) -> tuple[bytes, str]:
    """Encode string/JSON form fields as ``multipart/form-data`` for ``/v1/videos/sync``."""
    boundary = f"inferrsi-box-{uuid4().hex}"
    chunks: list[bytes] = []
    for key, value in fields.items():
        if value is None:
            continue
        rendered = (
            json.dumps(value, separators=(",", ":"), ensure_ascii=True)
            if isinstance(value, (dict, list))
            else str(value)
        )
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        chunks.append(rendered.encode("utf-8"))
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


@contextmanager
def _http_connection(port: int, deadline: float):
    with closing(
        http.client.HTTPConnection("127.0.0.1", port, timeout=remaining(deadline))
    ) as channel:
        channel.connect()
        transport = channel.sock

        def interrupt():
            with suppress(OSError):
                transport.shutdown(socket.SHUT_RDWR)

        timer = Timer(remaining(deadline), interrupt)
        timer.daemon = True
        timer.start()
        try:
            yield channel
            remaining(deadline)
        except (OSError, http.client.HTTPException, ValueError):
            remaining(deadline)
            raise
        finally:
            timer.cancel()


class NativeOmniServeLab(OwnedLab):
    """Manage one native ``vllm serve --omni`` process domain using the Box Lab protocol."""

    def __init__(
        self,
        config: VllmOmniConfig,
        lease_id: str,
        launch,
        *,
        port: int | None = None,
        executable: str = "vllm",
        device_prefix: str = "npu",
        serve_args: tuple[str, ...] = (),
        require_distinct_worker_pid: bool = True,
    ):
        super().__init__(config, lease_id, launch)
        if any(arg.split("=", 1)[0].replace("_", "-") in _MANAGED_OPTIONS for arg in serve_args):
            raise ValueError("serve_args overrides a Box-managed native omni serving option")
        extension_for_device_prefix(device_prefix)
        self.device_prefix = device_prefix
        self.port = port
        self.executable = executable
        self.serve_args = tuple(serve_args)
        self.require_distinct_worker_pid = require_distinct_worker_pid
        self.base_url: str | None = None

    def _engine_args(self) -> dict:
        """Engine args for the device this lab was told to launch, not a later guess."""
        return self.config.effective_engine_args(self.device_prefix)

    def _argv(self, launch_config: Path, port: int) -> list[str]:
        engine_args = self._engine_args()
        argv = [
            sys.executable,
            "-m",
            "inferrsi.box.repos.vllm_omni.bootstrap",
            str(launch_config),
            self.executable,
            "serve",
            self.config.model,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-server-count",
            "1",
            "--middleware",
            _MIDDLEWARE,
        ]
        for key, value in engine_args.items():
            if key in _ENGINE_ARG_SKIP:
                continue
            flag = "--" + key.replace("_", "-")
            if flag in _MANAGED_OPTIONS:
                raise ValueError(f"engine_args overrides Box-managed option {flag}")
            if value is True:
                argv.append(flag)
            elif value is not False and value is not None:
                argv.append(flag)
                if isinstance(value, dict):
                    argv.append(json.dumps(value, separators=(",", ":")))
                elif isinstance(value, (list, tuple)):
                    argv.extend(map(str, value))
                else:
                    argv.append(str(value))
        return argv + list(self.serve_args)

    def _verify_diffusion_worker(self, worker: dict, expected: Identity, *, rank: int) -> bool:
        device = worker.get("device")
        prefix = worker.get("device_prefix")
        graph_mode = self.config.dit_graph_profile is not None
        return (
            Identity.parse(worker["identity"]) == expected
            and worker.get("stage_id") == self.config.stage_id
            and worker.get("rank") == rank
            and isinstance(device, str)
            and isinstance(prefix, str)
            and prefix == self.device_prefix
            and device.split(":", 1)[0] == prefix
            and type(worker.get("device_sync_sequence")) is int
            and worker["device_sync_sequence"] >= 1
            and worker.get("enforce_eager") is (not graph_mode)
            and worker.get("diffusion_use_graph") is graph_mode
        )

    def _validate_readiness_pids(self, host_pid: int, worker_pids: tuple[int, ...]) -> bool:
        """Verify all PIDs share the owned process group and every worker PID is distinct.

        In single-stage ``vllm serve --omni``, ``InlineStageDiffusionClient`` hosts
        ``DiffusionEngine`` inside the APIServer process (``host_pid == self._process.pid``),
        whereas multi-stage/out-of-process launches spawn a separate ``StageDiffusionProc``
        (``host_pid != self._process.pid``). Both layouts require every ``mp`` worker PID
        to be distinct from the frontend/host PIDs and from each other.
        """
        all_pids = (self._process.pid, host_pid, *worker_pids)
        if not self._verify_domain(all_pids, distinct=False):
            return False
        if not self.require_distinct_worker_pid:
            return True
        return (
            len(set(worker_pids)) == len(worker_pids)
            and self._process.pid not in worker_pids
            and host_pid not in worker_pids
        )

    def start(self, deadline: float) -> Identity:
        port = self.port
        if port is None:
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
        expected, launch_config = self._prepare(
            f"stage{self.config.stage_id}-rank0",
            env=self.config.effective_env(),
            deadline=deadline,
            device_prefix=self.device_prefix,
        )
        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self._launch(self._argv(launch_config, port))
        expected_ranks = list(range(int(self._engine_args().get("num_gpus", 1))))

        def accept(value: dict):
            self._raise_if_error(value)
            workers = value["workers"]
            worker_pids = tuple(worker["pid"] for worker in workers)
            if (
                not self._validate_readiness_pids(value["pid"], worker_pids)
                or value.get("stage_id") != self.config.stage_id
                or len(workers) != len(expected_ranks)
                or not all(
                    self._verify_diffusion_worker(worker, expected, rank=rank)
                    for rank, worker in zip(expected_ranks, workers, strict=True)
                )
            ):
                raise BoxError("in_doubt", "omni readiness did not prove the owned domain")
            if self._healthy(deadline) and self._process.poll() is None:
                self._record_startup(value, workers[0], self._owner["process_group_id"])
                return expected
            return None

        return self._wait_ready(
            launch_config.with_name("ready.json"),
            deadline,
            accept,
            timeout_reason="native omni diffusion frontend failed to prove readiness",
        )

    def _healthy(self, deadline: float) -> bool:
        channel = http.client.HTTPConnection(
            "127.0.0.1", self._port, timeout=min(remaining(deadline), 0.2)
        )
        try:
            channel.request("GET", "/health")
            return channel.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            channel.close()

    def isolate(self) -> None:
        if self._temporary is not None:
            Admission(self._socket.parent).isolate()

    def exchange(self, data: bytes, deadline: float, cancellation) -> bytes:
        command = Command.parse(data)
        if command.operation != "check":
            return super().exchange(data, deadline, cancellation)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
            channel.settimeout(remaining(deadline))
            channel.connect(str(self._socket))
            channel.sendall(data + b"\n")
            with channel.makefile("rb") as stream:
                reply = read_frame(stream)
                armed = decode(reply)
                if "window" not in armed:
                    return reply
                if armed["transaction_id"] != command.transaction_id:
                    raise BoxError("in_doubt", "check was armed for a different transaction")
                try:
                    result = self._workload(command, armed, cancellation)
                except TimeoutError:
                    raise
                except (OSError, http.client.HTTPException, KeyError, TypeError, ValueError):
                    result = None
                if cancellation is not None and cancellation.is_set():
                    raise TimeoutError("Box check was cancelled")
                channel.settimeout(remaining(deadline))
                channel.sendall(
                    encode(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "transaction_id": command.transaction_id,
                            "output": result,
                            "failed": result is None,
                        }
                    )
                    + b"\n"
                )
                return read_frame(stream)

    def _workload(self, command: Command, armed: dict, cancellation) -> dict:
        if cancellation is not None and cancellation.is_set():
            raise TimeoutError("Box check was cancelled")
        name, options = parse_omni_workload(command)
        window = armed["window"]
        external_id = armed["external_id"]
        if name == "models":
            return self._get_models(external_id, window, command.deadline)
        merged = {**self.config.default_request_fields, **options["fields"]}
        return self._post_video_sync(
            merged,
            external_id=external_id,
            window=window,
            deadline=command.deadline,
            artifact_path=options.get("artifact_path"),
        )

    def _get_models(self, external_id: str, window: str, deadline: float) -> dict:
        with _http_connection(self._port, deadline) as channel:
            channel.request(
                "GET",
                "/v1/models",
                headers={WINDOW_HEADER.decode(): window},
            )
            with channel.getresponse() as response:
                if response.status != 200:
                    raise http.client.HTTPException(f"models check returned {response.status}")
                payload = json.loads(response.read(MAX_MESSAGE_BYTES + 1))
                models = [
                    item.get("id")
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and isinstance(item.get("id"), str)
                ]
                return {"external_id": external_id, "status": 200, "models": models}

    def _post_video_sync(
        self,
        form_fields: dict[str, object],
        *,
        external_id: str,
        window: str,
        deadline: float,
        artifact_path: str | None,
    ) -> dict:
        body, content_type = encode_multipart_form(form_fields)
        with _http_connection(self._port, deadline) as channel:
            channel.request(
                "POST",
                "/v1/videos/sync",
                body=body,
                headers={
                    "Content-Type": content_type,
                    WINDOW_HEADER.decode(): window,
                },
            )
            with channel.getresponse() as response:
                if response.status != 200:
                    raise http.client.HTTPException(f"video_sync returned {response.status}")
                raw = response.read()
                if not raw:
                    raise http.client.HTTPException("video_sync returned empty body")
                # Parse and validate all response metadata before publishing any artifact file
                # so a malformed header never overwrites an existing output path.
                infer_header = response.getheader("X-Inference-Time-S")
                infer_s: float | None = None
                if infer_header is not None:
                    infer_s = float(infer_header)
                    if not math.isfinite(infer_s) or infer_s < 0.0:
                        raise ValueError("X-Inference-Time-S must be a finite non-negative float")
                digest = hashlib.sha256(raw).hexdigest()
                request_id = response.getheader("X-Request-Id")
                resp_content_type = response.getheader("Content-Type")
                saved_path: str | None = None
                if artifact_path is not None:
                    destination = Path(artifact_path)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    existing_mode: int | None = None
                    try:
                        existing_mode = stat.S_IMODE(destination.stat().st_mode)
                    except FileNotFoundError:
                        existing_mode = None
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=".bx-art-", suffix=".tmp", dir=str(destination.parent)
                    )
                    temporary = Path(tmp_name)
                    try:
                        with os.fdopen(fd, "wb") as handle:
                            handle.write(raw)
                        if existing_mode is not None:
                            os.chmod(temporary, existing_mode)
                        os.replace(temporary, destination)
                    except BaseException:
                        with suppress(OSError):
                            temporary.unlink()
                        raise
                    saved_path = str(destination)
                return {
                    "external_id": external_id,
                    "status": response.status,
                    "request_id": request_id,
                    "content_type": resp_content_type,
                    "bytes_len": len(raw),
                    "sha256": digest,
                    "artifact_path": saved_path,
                    "inference_time_s": infer_s,
                }
