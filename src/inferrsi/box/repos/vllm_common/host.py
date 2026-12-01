"""Private Box admin channel in the native vLLM EngineCore process."""

from __future__ import annotations

import json
import os
import socket
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from ...protocol import (
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    receipt,
)
from .admission import Admission
from .core_hook import in_loop, remaining


def read_frame(stream):
    frame = stream.readline(MAX_MESSAGE_BYTES + 2)
    if not frame.endswith(b"\n") or len(frame) > MAX_MESSAGE_BYTES + 1:
        raise BoxError("malformed", "invalid Box control frame")
    return frame[:-1]


def write_ready(directory, **details):
    temporary = directory / "ready.tmp"
    temporary.write_text(json.dumps({"pid": os.getpid(), **details}), encoding="utf-8")
    temporary.replace(directory / "ready.json")


class EngineCoreHost:
    """Serialize admin commands and run worker RPCs on the engine's own thread."""

    def __init__(self, core, path):
        self.core = core
        self.socket = Path(path)
        self.directory = self.socket.parent
        self.gate = Admission(self.directory)
        self.isolated = False

    def rpc(self, method, *args, deadline):
        replies = self.core.collective_rpc(method, args=args, timeout=remaining(deadline))
        if not isinstance(replies, list) or len(replies) != 1:
            raise BoxError("in_doubt", "expected exactly one worker reply")
        return replies[0]

    @contextmanager
    def serve(self):
        owner = self.directory.stat()
        if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
            raise BoxError("restart_required", "Box control directory must be private")
        raw = json.loads((self.directory / "launch.json").read_text(encoding="utf-8"))
        self.identity = Identity.parse(raw["identity"])
        self.drain = raw["drain"]
        try:
            boot = self.rpc(
                "box_boot",
                raw["identity"],
                raw["config"],
                True,
                deadline=raw["deadline"],
            )
            if "error" in boot:
                raise BoxError(boot["error"]["code"], boot["error"]["reason"])
            self.prefix_cache = boot["prefix_cache_enabled"]
            self.gate.initialize()
        except BoxError as exc:
            write_ready(self.directory, error={"code": exc.code, "reason": str(exc)})
            raise
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(self.socket))
            self.socket.chmod(0o600)
            listener.listen(1)
            listener.settimeout(0.2)
            stopped = Event()
            server = Thread(target=self._serve, args=(listener, stopped), daemon=True)
            server.start()
            try:
                write_ready(self.directory, worker=boot)
                yield
            finally:
                stopped.set()
                server.join(timeout=0.25)

    def _serve(self, listener, stopped):
        while not stopped.is_set():
            try:
                channel, _ = listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with channel, channel.makefile("rb") as stream:
                self._connection(channel, stream)

    def _connection(self, channel, stream):
        channel.settimeout(2.0)
        try:
            data = read_frame(stream)
            command = Command.parse(data)
        except BoxError as exc:
            try:
                error = encode({"schema_version": SCHEMA_VERSION, "code": exc.code})
                channel.sendall(error + b"\n")
            except OSError:
                pass
            return
        except OSError:
            return

        try:
            if self.isolated or self.gate.isolation.exists():
                raise BoxError("in_doubt", "engine core is isolated")
            remaining(command.deadline)
            if command.expected != self.identity:
                reply = self._error(command, "stale_instance", "activation changed")
            elif command.operation == "check":
                reply = self._check(command, data, channel, stream)
            elif command.operation in MUTATIONS:
                reply = self._mutate(command, data)
            else:
                reply = in_loop(
                    self.core,
                    lambda: self.rpc("box_exchange", data, False, deadline=command.deadline),
                    deadline=command.deadline,
                )
            value = decode(reply)
            identity = Identity.parse(value["identity"])
            advances = value["code"] == "ok" and command.operation in MUTATIONS
            if (
                value["code"] == "in_doubt"
                or value["operation"] != command.operation
                or value["deadline"] != command.deadline
                or value["operation_id"] != command.operation_id
                or value["transaction_id"] != command.transaction_id
                or value["requested"] != asdict(command.expected)
                or identity.generation != self.identity.generation + int(advances)
                or (identity.activation_id != self.identity.activation_id) != advances
                or (identity.instance_id, identity.lease_id, identity.participant)
                != (self.identity.instance_id, self.identity.lease_id, self.identity.participant)
            ):
                raise BoxError("in_doubt", "worker did not prove the command outcome")
            channel.settimeout(remaining(command.deadline))
            self.identity = identity
            if command.operation != "source":
                self.gate.set_mode(b"open")
            channel.sendall(reply + b"\n")
        except Exception:
            self.isolated = True
            self.gate.isolate()
            try:
                reply = self._error(command, "in_doubt", "native control did not settle")
                channel.sendall(reply + b"\n")
            except OSError:
                pass

    def _error(self, command, code, reason):
        phase = "in_doubt" if code == "in_doubt" else "rejected"
        return encode(
            receipt(command, self.identity, code, phase=phase, details={"reason": reason})
        )

    def _mutate(self, command, data):
        drain = "quiesce" if command.operation == "reset_state" else self.drain

        def change():
            prepared = self.rpc("box_prepare", data, deadline=command.deadline)
            if set(prepared) == {"rejection"}:
                if decode(prepared["rejection"])["phase"] != "rejected":
                    raise BoxError("in_doubt", "worker did not settle preflight")
                return prepared["rejection"]
            if prepared != {"authorized": command.transaction_id}:
                raise BoxError("in_doubt", "worker authorized a different transaction")
            remaining(command.deadline)
            if self.gate.isolation.exists():
                raise BoxError("in_doubt", "mutation control was isolated before commit")
            if self.prefix_cache and self.core.reset_prefix_cache() is not True:
                raise BoxError("in_doubt", "engine did not reset the idle prefix cache")
            reply = self.rpc("box_exchange", data, self.prefix_cache, deadline=command.deadline)
            if decode(reply)["code"] != "ok":
                raise BoxError("in_doubt", "worker did not commit the authorized mutation")
            return reply

        guard = self.gate.drain(command.deadline) if drain == "quiesce" else nullcontext()
        with guard:
            return in_loop(self.core, change, deadline=command.deadline, drain=drain)

    def _check(self, command, data, channel, stream):
        deadline = command.deadline

        def at_idle(method, *args):
            return in_loop(
                self.core,
                lambda: self.rpc(method, data, *args, deadline=deadline),
                deadline=deadline,
                drain="quiesce",
            )

        with self.gate.drain(deadline):
            armed = at_idle("box_arm")
            if set(armed) == {"rejection"}:
                return armed["rejection"]
            window = uuid4().hex
            self.gate.set_mode(window.encode("ascii"))
        channel.settimeout(remaining(deadline))
        channel.sendall(
            encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "transaction_id": command.transaction_id,
                    "window": window,
                    "external_ids": armed["external_ids"],
                }
            )
            + b"\n"
        )
        result = fields(
            decode(read_frame(stream)), {"schema_version", "transaction_id", "output", "failed"}
        )
        if result["transaction_id"] != command.transaction_id:
            raise BoxError("in_doubt", "HTTP workload returned for a different check")
        with self.gate.drain(deadline):
            if result["failed"] is True and result["output"] is None:
                return at_idle("box_abort_arm", "native HTTP workload failed")
            if result["failed"] is not False:
                raise BoxError("in_doubt", "invalid HTTP workload completion")
            return at_idle("box_finish", result["output"])
