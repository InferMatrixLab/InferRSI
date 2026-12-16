"""Private Box bridge and request drain for an enrolled managed service frontend."""

from __future__ import annotations

import math
import os
import socket
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from threading import Condition
from time import monotonic
from typing import Protocol
from uuid import uuid4

from .kernel.witness import request_witness_scope
from .patch import PatchSpec, edit_summaries, install_specs
from .protocol import (
    MAX_MESSAGE_BYTES,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    decode,
    encode,
    fields,
    identifier,
    is_sha256,
    runtime_manifest_digest,
    source_hash,
    validate_receipt_header,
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
    _hits: dict[str, int] | None = None

    @property
    def lineage(self):
        return deepcopy(self._lineage)

    @property
    def witnesses(self):
        if self._hits is None:
            return {}
        return {
            key: {"hit": calls > 0, "calls": calls}
            for key, calls in sorted(self._hits.items())
        }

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
    Compound profiles enroll their baseline module hashes and record in-process
    target hits for each completed stage request. A separate worker supplies
    execution evidence through Box.check instead of the request ledger.
    """

    def __init__(
        self, endpoint: ServingEndpoint, *, profile, loaded_root, loaded_revision,
        parent_hash: str | None = None, allow_compound: bool = False,
        baseline_modules: Mapping[str, str] | None = None,
        worker_check_evidence: bool = False,
    ):
        self.endpoint = endpoint
        self.loaded = {
            "profile": profile,
            "loaded_root": str(loaded_root),
            "loaded_revision": loaded_revision,
        }
        if type(allow_compound) is not bool:
            raise BoxError("invalid_request", "allow_compound must be a boolean")
        if type(worker_check_evidence) is not bool or (
            worker_check_evidence and not allow_compound
        ):
            raise BoxError("invalid_request", "worker check evidence requires compound serving")
        if worker_check_evidence:
            self.loaded["worker_check_evidence"] = True
        self._allow_compound = allow_compound
        self._request_witnesses = allow_compound and not worker_check_evidence
        self._baseline = {"revision": loaded_revision}
        if allow_compound:
            if not isinstance(baseline_modules, Mapping):
                raise BoxError("invalid_request", "compound serving requires a baseline manifest")
            modules = dict(baseline_modules)
            digest = runtime_manifest_digest(modules)
            if parent_hash is not None and parent_hash != digest:
                raise BoxError("invalid_request", "parent hash does not match the manifest")
            self._baseline["modules"] = dict(sorted(modules.items()))
        else:
            if baseline_modules is not None or not isinstance(parent_hash, str) or not parent_hash:
                raise BoxError("invalid_request", "single-module serving requires a parent hash")
            digest = parent_hash
        self._baseline["artifact_id"] = "sha256:" + digest
        self._candidate = dict(self._baseline)
        self._stack: list[str] = []
        self._candidates: dict[str, dict] = {}
        self._condition = Condition()
        self._blocked = False
        self._isolated = False
        self._active = 0
        self._stage_active = 0
        self._stage = None
        self._stage_phase = None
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
                self._stage != stage_id or self._stage_phase != "accepting"
                or self._stage_active + len(self._completed) >= self._stage_limit
            ):
                raise BoxError("stale_instance", "request does not belong to the active stage")
            self._active += 1
            self._stage_active += int(stage_id is not None)
            request = AdmittedRequest(
                {**self._provenance(), "stage_id": stage_id, "request_id": uuid4().hex}
            )
        try:
            scope = request_witness_scope() if self._request_witnesses else nullcontext()
            with scope as hits:
                request._hits = hits
                yield request
        except BaseException:
            request.completed = False
            raise
        finally:
            with self._condition:
                if stage_id is not None:
                    if request.completed:
                        entry = request._lineage
                        if self._request_witnesses:
                            entry = {**entry, "witnesses": request.witnesses}
                        self._completed[entry["request_id"]] = entry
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

    def _validate_install(self, payload: dict) -> tuple[PatchSpec, ...]:
        _, edits = install_specs(payload)
        first = edits[0]
        if not self._allow_compound:
            if (
                "edits" in payload or first.role != "worker" or first.action != "edit"
                or not is_sha256(first.base_hash)
            ):
                raise BoxError("invalid_request", "serving install requires a single worker patch")
            if first.candidate_revision is None:
                raise BoxError("invalid_request", "serving install requires candidate provenance")
            return edits
        if (
            "edits" not in payload
            or "rebuild" in payload
            or "sizes" in payload
            or "release_old" in payload
        ):
            raise BoxError("invalid_request", "compound serving requires edits without rebuild")
        revisions = {(edit.baseline_revision, edit.candidate_revision) for edit in edits}
        if first.candidate_revision is None or len(revisions) != 1:
            raise BoxError("invalid_request", "serving edits require shared revisions")
        modules = self._candidate["modules"]
        for edit in edits:
            if edit.role != "worker" or (edit.action == "edit" and not is_sha256(edit.base_hash)):
                raise BoxError("invalid_request", "serving requires worker edits with valid bases")
            if edit.action == "create":
                if edit.module in modules:
                    raise BoxError("conflict", "cannot create an active runtime module")
            elif edit.module not in modules:
                raise BoxError("invalid_request", "edit is outside the active runtime manifest")
            elif edit.base_hash != modules[edit.module]:
                raise BoxError("base_mismatch", "edit base does not match the active manifest")
        return edits

    @staticmethod
    def _validate_deadline(value: object) -> float:
        if type(value) not in (int, float):
            raise BoxError("invalid_request", "invalid deadline")
        try:
            deadline = float(value)
        except OverflowError as error:
            raise BoxError("invalid_request", "invalid deadline") from error
        if not math.isfinite(deadline) or deadline <= 0:
            raise BoxError("invalid_request", "invalid deadline")
        return deadline

    def _fail_in_doubt(self, reason: str) -> None:
        self._isolated = self._blocked = True
        raise BoxError("in_doubt", reason)

    def _installed_candidate(self, edits, details):
        edit = edits[0]
        sources = details.get("source_hashes")
        if self._allow_compound:
            # JSON distinguishes repair values such as true and 1 that compare equal in Python.
            if encode(details.get("edits")) != encode(edit_summaries(edits)):
                self._fail_in_doubt("Box install did not prove the requested edits")
            modules = self._candidate["modules"].copy()
            for item in edits:
                modules[item.module] = source_hash(item.source)
            if sources != modules:
                self._fail_in_doubt("Box install did not prove the complete runtime manifest")
            structures = details.get("structure_hashes")
            if any(not item.targets for item in edits) and (
                not isinstance(structures, dict) or structures.keys() != modules.keys()
                or not all(is_sha256(value) for value in structures.values())
            ):
                self._fail_in_doubt("Box install did not prove module structure hashes")
            return {
                "revision": edit.candidate_revision,
                "artifact_id": "sha256:" + runtime_manifest_digest(modules),
                "modules": dict(sorted(modules.items())),
            }
        expected_sha = source_hash(edit.source)
        if (
            details.get("candidate_revision") != edit.candidate_revision
            or details.get("module") != edit.module
            or not isinstance(sources, dict)
            or not all(
                isinstance(name, str) and is_sha256(digest) for name, digest in sources.items()
            )
            or sources.get(edit.module) != expected_sha
        ):
            self._fail_in_doubt("Box install did not prove candidate provenance")
        return {"revision": edit.candidate_revision, "artifact_id": "sha256:" + expected_sha}

    def _transaction(self, wire):
        command = Command.parse(wire)
        edits = ()
        with self._condition:
            if self._blocked or self._stage is not None:
                raise BoxError("in_doubt", "cannot control an unverified serving activation")
            if command.expected != self.endpoint.identity:
                raise BoxError("stale_instance", "Box control did not bind the live activation")
            if command.operation == "install":
                edits = self._validate_install(command.payload)
            self._blocked = True
            # An engine check must witness only its own request, even on a busy frontend.
            self._wait(lambda: self._active, command.deadline)
        try:
            raw = self.endpoint.handle(wire)
        except BaseException:
            with self._condition:
                self._isolated = self._blocked = True
            raise
        with self._condition:
            try:
                result, identity = validate_receipt_header(command, raw)
            except BoxError as error:
                self._isolated = self._blocked = True
                raise BoxError("in_doubt", str(error)) from error
            if identity != self.endpoint.identity:
                self._fail_in_doubt("Box reply and worker identity disagree")
            code, details = result["code"], result["details"]
            if code == "in_doubt":
                self._fail_in_doubt("Box command outcome is in doubt")
            if code == "rolled_back" or (
                self._allow_compound and command.operation == "reset_state" and code == "ok"
            ):
                if details.get("patch_stack") != self._stack:
                    self._fail_in_doubt("Box mutation did not preserve the patch stack")
                sources = details.get("source_hashes")
                if self._allow_compound and sources != self._candidate["modules"]:
                    self._fail_in_doubt("Box mutation did not preserve the runtime manifest")
            elif command.operation in ("install", "uninstall") and code == "ok":
                stack = details.get("patch_stack")
                if not isinstance(stack, list) or not all(isinstance(item, str) for item in stack):
                    self._fail_in_doubt("Box mutation did not prove its patch stack")
                if command.operation == "install":
                    patch_id = edits[0].patch_id
                    if (
                        patch_id in self._stack or details.get("patch_id") != patch_id
                        or stack != [*self._stack, patch_id]
                    ):
                        self._fail_in_doubt("Box install did not prove the requested patch stack")
                    candidate = self._installed_candidate(edits, details)
                    self._stack = list(stack)
                    self._candidates[patch_id] = self._candidate = candidate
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
                    restored = self._candidates[stack[-1]] if stack else self._baseline
                    sources = details.get("source_hashes")
                    if self._allow_compound:
                        if sources != restored["modules"]:
                            self._fail_in_doubt("Box uninstall did not restore the manifest")
                    elif sources is not None and (
                        not isinstance(sources, dict)
                        or not all(
                            isinstance(name, str) and is_sha256(digest)
                            for name, digest in sources.items()
                        )
                    ):
                        self._fail_in_doubt("Box uninstall did not prove valid source hashes")
                    self._stack = list(stack)
                    self._candidates = {pid: self._candidates[pid] for pid in self._stack}
                    self._candidate = restored
            if self._isolated:
                self._fail_in_doubt("serving admission has been isolated")
            if monotonic() >= command.deadline:
                self._fail_in_doubt("Box transaction did not settle before deadline")
            self._blocked = False
            return result

    def _begin(self, message):
        fields(message, {"stage_id", "provenance", "limit", "deadline"})
        stage_id = identifier(message["stage_id"])
        deadline = self._validate_deadline(message["deadline"])
        limit = message["limit"]
        if type(limit) is not int or limit <= 0:
            raise BoxError("invalid_request", "stage request limit is invalid")
        with self._condition:
            if (
                self._blocked or self._stage is not None
                or self._provenance() != message["provenance"]
            ):
                raise BoxError("stale_instance", "stage does not match the live engine activation")
            self._blocked = True
            self._wait(lambda: self._active, deadline)
            self._stage = stage_id
            self._stage_phase = "accepting"
            self._blocked = False
            self._stage_limit = limit
        return {"stage_id": stage_id}

    def _finish(self, stage_id, deadline) -> bytes:
        stage_id = identifier(stage_id)
        deadline = self._validate_deadline(deadline)
        with self._condition:
            if (
                self._blocked or self._stage != stage_id
                or self._stage_phase not in ("accepting", "drained")
            ):
                raise BoxError("stale_instance", "stage is no longer active")
            # Close sampled admission while existing responses finish delivery.
            self._stage_phase = "draining"
            self._wait(lambda: self._stage_active, deadline)
            if self._stage_incomplete:
                self._isolated = self._blocked = True
                raise BoxError("in_doubt", "a sampled request did not complete delivery")
            self._stage_phase = "drained"
            reply = {"stage_id": stage_id, "requests": list(self._completed.values())}
            wire = encode({"schema_version": SCHEMA_VERSION, "result": reply})
            self._completed.clear()
            self._stage = self._stage_phase = None
            return wire

    def handle(self, data: bytes) -> bytes:
        try:
            message = decode(data)
            action = message.get("action")
            if action == "startup":
                fields(message, {"schema_version", "action"})
                with self._condition:
                    if self._blocked:
                        raise BoxError("in_doubt", "serving admission is closed")
                    result = {"pid": os.getpid(), **self._provenance()}
            elif action == "transaction":
                fields(message, {"schema_version", "action", "command"})
                if not isinstance(message["command"], dict):
                    raise BoxError("invalid_request", "transaction command must be an object")
                result = self._transaction(encode(message["command"]))
            elif action == "begin":
                fields(message, {"schema_version", "action", "stage"})
                result = self._begin(message["stage"])
            elif action == "finish":
                fields(message, {"schema_version", "action", "stage_id", "deadline"})
                return self._finish(message["stage_id"], message["deadline"])
            else:
                raise BoxError("invalid_request", "unrecognized managed Box control action")
        except BoxError as error:
            return encode(
                {"schema_version": SCHEMA_VERSION, "error": error.code, "reason": str(error)}
            )
        return encode({"schema_version": SCHEMA_VERSION, "result": result})
