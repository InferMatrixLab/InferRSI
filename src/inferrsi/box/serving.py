"""Private Box bridge and request drain for an enrolled managed service frontend."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from threading import Condition
from time import monotonic
from typing import Protocol
from uuid import uuid4

from .patch import PatchSpec, install_specs
from .protocol import (
    MAX_MESSAGE_BYTES,
    MUTATIONS,
    RESULT_CODES,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    identifier,
    source_hash,
)


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def exchange(path, message, deadline, cancellation=None):
    """Exchange one bounded frame over the Executor's private Unix socket."""
    def remaining():
        if cancellation is not None and cancellation.is_set():
            raise TimeoutError("managed Box command cancelled")
        wait = deadline - monotonic()
        if wait <= 0:
            raise TimeoutError("managed Box command expired")
        return wait

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
        channel.settimeout(remaining())
        channel.connect(str(path))
        channel.settimeout(remaining())
        channel.sendall(encode({"schema_version": SCHEMA_VERSION, **message}) + b"\n")
        reply = bytearray()
        while not reply.endswith(b"\n"):
            channel.settimeout(min(remaining(), 0.05))
            try:
                chunk = channel.recv(min(65536, MAX_MESSAGE_BYTES + 2 - len(reply)))
            except TimeoutError:
                continue
            if not chunk:
                raise OSError("managed Box reply ended before the frame")
            reply.extend(chunk)
            if len(reply) > MAX_MESSAGE_BYTES + 1:
                raise OSError("managed Box reply exceeded the frame limit")
    remaining()
    return decode(bytes(reply[:-1]))


@dataclass
class AdmittedRequest:
    """An engine request kept in flight through delivery of its last output."""

    _lineage: dict
    completed: bool = False

    @property
    def lineage(self):
        return deepcopy(self._lineage)

    def complete(self):
        self.completed = True


class ServingEndpoint(Protocol):
    """The concrete worker endpoint, or its verified frontend RPC bridge."""

    identity: Identity

    def handle(self, data: bytes) -> bytes: ...


class ServingAdmission:
    """Join the ordinary and private control routes of one engine instance.

    Wrap ordinary handlers, including the lifetime of their streaming response,
    with `request`. Call `complete` after the final output has been sent. A
    control route must only be available on the Executor-owned private channel.
    """

    def __init__(
        self, endpoint: ServingEndpoint, *, profile, loaded_root, loaded_revision, parent_hash,
    ):
        self.endpoint = endpoint
        self.loaded = {
            "profile": profile,
            "loaded_root": str(loaded_root),
            "loaded_revision": loaded_revision,
        }
        self._baseline = {"revision": loaded_revision, "artifact_id": "sha256:" + parent_hash}
        self._candidate = dict(self._baseline)
        self._stack: list[str] = []
        self._candidates: dict[str, dict[str, str]] = {}
        self._condition = Condition()
        self._blocked = False
        self._isolated = False
        self._active = 0
        self._stage_active = 0
        self._stage = None
        self._stage_accepting = False
        self._stage_incomplete = False
        self._completed = {}
        self._stage_limit = 0

    def isolate(self):
        with self._condition:
            self._isolated = self._blocked = True
            self._condition.notify_all()

    def _provenance(self):
        return {**self.loaded, **self._candidate, "identity": asdict(self.endpoint.identity)}

    @contextmanager
    def request(self, stage_id: str | None = None) -> Iterator[AdmittedRequest]:
        with self._condition:
            if self._blocked or (self._stage is not None and stage_id is None):
                raise BoxError("unsafe_point", "service request admission is closed")
            if stage_id is not None and (
                self._stage != stage_id or not self._stage_accepting
                or self._stage_active + len(self._completed) >= self._stage_limit
            ):
                raise BoxError("stale_instance", "request does not belong to the active stage")
            self._active += 1
            self._stage_active += int(stage_id is not None)
            request = AdmittedRequest(
                {**self._provenance(), "stage_id": stage_id, "request_id": uuid4().hex}
            )
        try:
            yield request
        except BaseException:
            request.completed = False
            raise
        finally:
            with self._condition:
                if stage_id is not None:
                    if request.completed:
                        self._completed[request._lineage["request_id"]] = request._lineage
                    else:
                        self._stage_incomplete = True
                    self._stage_active -= 1
                self._active -= 1
                self._condition.notify_all()

    def _wait(self, active, deadline):
        while active() and not self._isolated:
            wait = deadline - monotonic()
            if wait <= 0:
                self._isolated = self._blocked = True
                raise BoxError("in_doubt", "serving requests did not drain before deadline")
            self._condition.wait(wait)
        if self._isolated or monotonic() >= deadline:
            self._isolated = self._blocked = True
            raise BoxError("in_doubt", "serving admission has been isolated")

    @staticmethod
    def _validate_install(payload: dict) -> PatchSpec:
        _, edits = install_specs(payload)
        if "edits" in payload or len(edits) != 1 or edits[0].role != "worker":
            raise BoxError("invalid_request", "serving install requires a single worker patch")
        if edits[0].candidate_revision is None:
            raise BoxError("invalid_request", "serving install requires candidate provenance")
        return edits[0]

    def _fail_in_doubt(self, reason: str) -> None:
        self._isolated = self._blocked = True
        raise BoxError("in_doubt", reason)

    def _transaction(self, wire):
        command = Command.parse(wire)
        install_patch = None
        with self._condition:
            if self._blocked or self._stage is not None:
                raise BoxError("in_doubt", "cannot control an unverified serving activation")
            if command.expected != self.endpoint.identity:
                raise BoxError("stale_instance", "Box control did not bind the live activation")
            if command.operation == "install":
                install_patch = self._validate_install(command.payload)
            self._blocked = True
            # An engine check must witness only its own request, even on a busy frontend.
            self._wait(lambda: self._active, command.deadline)
        try:
            result = decode(self.endpoint.handle(wire))
        except BaseException:
            with self._condition:
                self._isolated = self._blocked = True
            raise
        with self._condition:
            if (
                result.get("operation") != command.operation
                or result.get("operation_id") != command.operation_id
                or result.get("transaction_id") != command.transaction_id
            ):
                self._fail_in_doubt("Box reply belonged to a different command")
            try:
                identity = Identity.parse(result.get("identity"))
            except BoxError as error:
                self._isolated = self._blocked = True
                raise BoxError("in_doubt", "Box reply did not carry a valid identity") from error
            if identity != self.endpoint.identity:
                self._fail_in_doubt("Box reply and worker identity disagree")
            phase, code, details = result.get("phase"), result.get("code"), result.get("details")
            if not isinstance(details, dict):
                self._fail_in_doubt("Box reply did not carry transaction details")
            prior = command.expected
            fresh_activation = (
                identity.instance_id == prior.instance_id
                and identity.lease_id == prior.lease_id
                and identity.participant == prior.participant
                and identity.generation == prior.generation + 1
                and identity.activation_id != prior.activation_id
            )
            if command.operation in MUTATIONS:
                if code == "ok":
                    if phase != "committed" or not fresh_activation:
                        self._fail_in_doubt("Box mutation did not prove a committed activation")
                elif code == "rolled_back":
                    if (
                        phase != "rolled_back"
                        or not fresh_activation
                        or details.get("patch_stack") != self._stack
                    ):
                        self._fail_in_doubt("Box rollback did not prove the next activation")
                elif code == "in_doubt":
                    self._fail_in_doubt("Box mutation outcome is in doubt")
                elif code not in RESULT_CODES or phase != "rejected" or identity != prior:
                    self._fail_in_doubt("Box rejected mutation did not preserve activation")
            else:
                if code == "in_doubt":
                    self._fail_in_doubt("Box observation outcome is in doubt")
                if (
                    code not in RESULT_CODES
                    or code == "rolled_back"
                    or phase not in ("observed", "rejected")
                    or identity != prior
                ):
                    self._fail_in_doubt("Box observation changed the worker activation")
            if command.operation in ("install", "uninstall") and code == "ok":
                stack = details.get("patch_stack")
                if not isinstance(stack, list) or not all(isinstance(item, str) for item in stack):
                    self._fail_in_doubt("Box mutation did not prove its patch stack")
                if command.operation == "install":
                    sources = details.get("source_hashes")
                    expected_sha = source_hash(install_patch.source)
                    if (
                        install_patch.patch_id in self._stack
                        or details.get("patch_id") != install_patch.patch_id
                        or details.get("candidate_revision") != install_patch.candidate_revision
                        or details.get("module") != install_patch.module
                        or not isinstance(sources, dict)
                        or not all(
                            isinstance(name, str) and _is_sha256(digest)
                            for name, digest in sources.items()
                        )
                        or sources.get(install_patch.module) != expected_sha
                        or stack != [*self._stack, install_patch.patch_id]
                    ):
                        self._fail_in_doubt("Box install did not prove candidate provenance")
                    candidate = {
                        "revision": install_patch.candidate_revision,
                        "artifact_id": "sha256:" + expected_sha,
                    }
                    self._stack = list(stack)
                    self._candidates[install_patch.patch_id] = candidate
                    self._candidate = dict(candidate)
                else:
                    if set(command.payload) != {"patch_id"}:
                        self._fail_in_doubt("Box uninstall did not carry a valid patch target")
                    requested = command.payload["patch_id"]
                    if requested is None:
                        if not self._stack:
                            self._fail_in_doubt("Box uninstall succeeded on an empty patch stack")
                        expected_stack = self._stack[:-1]
                    elif isinstance(requested, str) and requested in self._stack:
                        expected_stack = self._stack[: self._stack.index(requested)]
                    else:
                        self._fail_in_doubt("Box uninstall did not match an installed patch")
                    if stack != expected_stack:
                        self._fail_in_doubt("Box uninstall left an unexpected patch stack")
                    sources = details.get("source_hashes")
                    if sources is not None and (
                        not isinstance(sources, dict)
                        or not all(
                            isinstance(name, str) and _is_sha256(digest)
                            for name, digest in sources.items()
                        )
                    ):
                        self._fail_in_doubt("Box uninstall did not prove valid source hashes")
                    self._stack = list(stack)
                    self._candidates = {pid: self._candidates[pid] for pid in self._stack}
                    self._candidate = (
                        dict(self._baseline)
                        if not self._stack
                        else dict(self._candidates[self._stack[-1]])
                    )
            if not self._isolated and monotonic() < command.deadline:
                self._blocked = False
            else:
                self._isolated = True
            return result

    def _begin(self, message):
        fields(message, {"stage_id", "provenance", "limit", "deadline"})
        stage_id = identifier(message["stage_id"])
        limit = message["limit"]
        with self._condition:
            if (
                self._blocked or self._stage is not None
                or self._provenance() != message["provenance"]
            ):
                raise BoxError("stale_instance", "stage does not match the live engine activation")
            if type(limit) is not int or limit <= 0:
                raise BoxError("invalid_request", "stage request limit is invalid")
            self._blocked = True
            self._wait(lambda: self._active, message["deadline"])
            self._stage = stage_id
            self._stage_accepting = True
            self._blocked = False
            self._stage_limit = limit
        return {"stage_id": stage_id}

    def _finish(self, stage_id, deadline):
        with self._condition:
            if self._blocked or self._stage != stage_id or not self._stage_accepting:
                raise BoxError("stale_instance", "stage is no longer active")
            # Close sampled admission while existing responses finish delivery.
            self._stage_accepting = False
            self._wait(lambda: self._stage_active, deadline)
            if self._stage_incomplete:
                self._isolated = self._blocked = True
                raise BoxError("in_doubt", "a sampled request did not complete delivery")
            self._stage = None
            reply = {"stage_id": stage_id, "requests": list(self._completed.values())}
            self._completed.clear()
            return reply

    def handle(self, data: bytes) -> bytes:
        try:
            message = decode(data)
            action = message["action"]
            if action == "startup":
                with self._condition:
                    if self._blocked:
                        raise BoxError("in_doubt", "serving admission is closed")
                    result = {"pid": os.getpid(), **self._provenance()}
            elif action == "transaction":
                result = self._transaction(encode(message["command"]))
            elif action == "begin":
                result = self._begin(message["stage"])
            elif action == "finish":
                result = self._finish(message["stage_id"], message["deadline"])
            else:
                raise BoxError("invalid_request", "unrecognized managed Box control action")
        except BoxError as error:
            return encode(
                {"schema_version": SCHEMA_VERSION, "error": error.code, "reason": str(error)}
            )
        return encode({"schema_version": SCHEMA_VERSION, "result": result})
