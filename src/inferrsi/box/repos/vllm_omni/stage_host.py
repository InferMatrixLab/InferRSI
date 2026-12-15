"""Private Box control server for one enrolled stage of a multi-stage vLLM-Omni pipeline.

A multi-stage coordinator runs in the Box Lab process and drives each enrolled
rank over this channel. Unlike the single-stage
:class:`~inferrsi.box.repos.vllm_omni.host.DiffusionEngineHost`, this server does
not run the prepare/commit/rollback protocol itself: the coordinator owns that
protocol and asks for one rank's group RPC, one rank's live state, or one real
inter-stage connector call at a time.

Each stage gets its own control socket, readiness file and gate directory inside
the shared launch directory, so two stage processes launched by one
``vllm serve --omni`` never bind or initialise the same path.
"""

from __future__ import annotations

import base64
import os
import socket
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread

from ...protocol import SCHEMA_VERSION, BoxError, Command, Identity, decode, encode, fields
from ..vllm_common.owned import read_frame, write_ready
from .admission import Admission
from .engine_hook import remaining
from .host import DiffusionParticipants, _identity_next

_BYTES_MARKER = "__box_bytes__"


def wire(value):
    """Make one stage reply JSON-safe, keeping encoded receipts intact."""
    if isinstance(value, bytes):
        return {_BYTES_MARKER: base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {key: wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    return value


def unwire(value):
    """Restore the encoded receipts :func:`wire` transported."""
    if isinstance(value, dict):
        if set(value) == {_BYTES_MARKER}:
            return base64.b64decode(value[_BYTES_MARKER])
        return {key: unwire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [unwire(item) for item in value]
    return value


def executor_rank_rpc(engine):
    """Rank dispatcher for a stage engine whose executor answers every rank at once.

    vLLM's ``Executor.collective_rpc`` runs the method on every worker of the
    engine and returns one result per rank, so the addressed rank is selected by
    position. The rank is also passed to the worker, because vLLM executes the
    method on every rank regardless of which reply is collected: a stage worker
    that is not the addressed rank answers ``None`` without touching its stage
    service. A stage engine that answers an unexpected number of ranks fails
    closed instead of indexing into a short list.
    """
    executor = engine.model_executor

    def rank_rpc(rank: int, method: str, args: tuple, deadline: float):
        results = executor.collective_rpc(
            method, timeout=remaining(deadline), args=(rank, *args)
        )
        if not isinstance(results, (list, tuple)) or rank >= len(results):
            raise BoxError("in_doubt", "stage executor did not answer every enrolled rank")
        return results[rank]

    return rank_rpc


class StageBoxHost:
    """Serve per-rank Box control envelopes for one stage engine process."""

    def __init__(self, engine, raw: dict, *, stage_id: int, directory, rank_rpc=None):
        self.engine = engine
        self.raw = raw
        self.stage_id = int(stage_id)
        self.directory = Path(directory)
        self.socket = self.directory / f"control-stage{self.stage_id}.sock"
        self.ready_name = f"ready-stage{self.stage_id}.json"
        self.gate_directory = self.directory / f"stage{self.stage_id}"
        self.gate = Admission(self.gate_directory)
        self.isolated = False
        self._rank_rpc = rank_rpc
        self._stopped = Event()
        self._listener: socket.socket | None = None
        self._thread: Thread | None = None

    def start(self) -> None:
        owner = self.directory.stat()
        if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
            raise BoxError("restart_required", "Box control directory must be private")
        self.identity = Identity.parse(self.raw["identity"])
        try:
            self.participants = DiffusionParticipants(
                self.engine, self.raw, rank_rpc=self._rank_rpc
            )
            workers = list(self.participants.boot.values())
            try:
                self.gate_directory.mkdir(mode=0o700, exist_ok=False)
            except FileExistsError as exc:
                # A relaunch into the same directory is a recoverable state, not
                # an engine-init crash.
                raise BoxError(
                    "restart_required",
                    f"stage {self.stage_id} Box gate directory already exists",
                ) from exc
            self.gate.initialize()
        except BoxError as exc:
            write_ready(
                self.directory,
                name=self.ready_name,
                error={"code": exc.code, "reason": str(exc)},
            )
            raise
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(self.socket))
        self.socket.chmod(0o600)
        listener.listen(1)
        listener.settimeout(0.2)
        self._listener = listener
        self._thread = Thread(
            target=self._serve, args=(listener, self._stopped), daemon=True, name="OmniStageBoxHost"
        )
        self._thread.start()
        write_ready(
            self.directory,
            name=self.ready_name,
            stage_id=self.participants.stage_id,
            worker=workers[0],
            workers=workers,
        )

    def stop(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            self._listener = None

    def _serve(self, listener: socket.socket, stopped: Event) -> None:
        while not stopped.is_set():
            try:
                channel, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with channel, channel.makefile("rb") as stream:
                self._connection(channel, stream)

    def _connection(self, channel: socket.socket, stream) -> None:
        channel.settimeout(2.0)
        try:
            data = read_frame(stream)
        except OSError:
            return
        try:
            reply = self._control(data)
        except BoxError as exc:
            reply = encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "box_stage_error": {"code": exc.code, "reason": str(exc)},
                }
            )
        except Exception:
            self.isolated = True
            self.gate.isolate()
            reply = encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "box_stage_error": {
                        "code": "in_doubt",
                        "reason": "stage Box control did not settle",
                    },
                }
            )
        try:
            channel.sendall(reply + b"\n")
        except OSError:
            pass

    def _control(self, data: bytes) -> bytes:
        if self.isolated or self.gate.isolation.exists():
            raise BoxError("in_doubt", "stage Box host is isolated")
        value = decode(data)
        for key, handler in (
            ("box_stage_rpc", self._group_rpc),
            ("box_stage_state", self._state),
            ("box_stage_connector", self._connector),
        ):
            if key in value:
                request = fields(value, {"schema_version", key})[key]
                return encode(
                    {"schema_version": SCHEMA_VERSION, "box_stage_reply": wire(handler(request))}
                )
        raise BoxError("invalid_request", "unknown stage control envelope")

    def _group_rpc(self, request: dict) -> dict:
        request = fields(request, {"rank", "action", "command", "args"})
        command = Command.parse(encode({**request["command"], "schema_version": SCHEMA_VERSION}))
        remaining(command.deadline)
        return self.participants.rank_frame(
            request["rank"],
            request["action"],
            command,
            *request["args"],
            valid_identities=(asdict(command.expected), asdict(_identity_next(command))),
        )

    def _state(self, request: dict) -> dict:
        request = fields(request, {"rank", "module", "deadline"})
        state = self.participants.rank_state(
            request["rank"], request["module"], request["deadline"]
        )
        state["in_flight"] = self._in_flight()
        return state

    def _connector(self, request: dict):
        request = fields(request, {"rank", "connector_id", "action", "request", "deadline"})
        return self.participants.rank_connector(
            request["rank"],
            request["connector_id"],
            request["action"],
            request["request"],
            request["deadline"],
        )

    def _in_flight(self) -> int:
        """Report whether this stage's scheduler still holds queued work.

        A stage that does not expose the scheduler API cannot prove it is idle,
        and ``in_flight`` gates the coordinator's drain, so it fails closed
        instead of reporting zero queued work.
        """
        scheduler = getattr(self.engine, "scheduler", None)
        has_requests = getattr(scheduler, "has_requests", None)
        if not callable(has_requests):
            raise BoxError(
                "restart_required",
                f"stage {self.stage_id} scheduler does not expose has_requests; "
                "the stage cannot prove it holds no queued work",
            )
        return 1 if has_requests() else 0
