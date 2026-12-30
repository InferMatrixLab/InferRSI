"""Serialized controller for a Box instance owned by its Lab."""

from __future__ import annotations

import math
from collections import ChainMap, deque
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from threading import Event, Lock
from time import monotonic
from typing import Protocol
from uuid import uuid4

from .patch import (
    CompoundPatchSpec,
    PatchSpec,
    SourceDelta,
    install_specs,
    module_key,
    rebuild_sources,
    validate_delta_source,
    validate_source,
)
from .protocol import (
    MUTATIONS,
    BoxError,
    Command,
    Identity,
    LateReceipt,
    PatchHistory,
    decode,
    encode,
    identifier,
    public_failure_diagnostics,
    receipt,
    validate_failure_diagnostics,
    validate_receipt,
    validate_receipt_header,
)

_MAX_IN_DOUBT_REASON_CHARS = 4096


class Lab(Protocol):
    """Own a fixed parent, its process domain and deadline-aware command transport.

    The CPU Lab sends every operation to its worker. A Lab may route a check
    through its engine's admitted request path and return a correlated receipt
    with the participant's actual witnesses.
    """

    reset_items: tuple[str, ...]

    def start(self, deadline: float) -> Identity: ...
    def cleanup(self, deadline: float) -> bool: ...
    def exchange(self, data: bytes, deadline: float, cancellation: Event | None) -> bytes: ...


class Box:
    """Control one admitted participant at a time and quarantine uncertain outcomes."""

    def __init__(
        self, lab: Lab, *, timeout: float = 5.0, source_bases: Mapping[str, str] | None = None
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Box timeout must be finite and positive")
        self._lab = lab
        self._reset_items = tuple(identifier(item) for item in lab.reset_items)
        if len(self._reset_items) != len(set(self._reset_items)):
            raise ValueError("Lab reset items must be unique")
        self._timeout = timeout
        self._lock = Lock()
        self._patches: dict[str, PatchHistory] = {}
        self._source_bases = {
            identifier(key): validate_delta_source(value)
            for key, value in (source_bases or {}).items()
        }
        self._modules: dict[str, tuple[str, dict]] = {}
        self._settled: dict[str, tuple[bytes, bytes, Command | None, Callable | None]] = {}
        self._pending_dispatch = None
        self._pending_settlement = None
        self.transaction_recorder = None
        self._diagnostics: deque[dict] = deque(maxlen=100)
        self._isolated = False
        self._closed = False
        try:
            self._identity = self._start(monotonic() + self._timeout)
        except BaseException:
            self._lab.cleanup(monotonic() + self._timeout)
            raise
        self._instances = {self._identity.instance_id}
        self._activations = {self._identity.activation_id}

    @property
    def identity(self) -> Identity:
        with self._lock:
            return self._identity

    @property
    def isolated(self) -> bool:
        with self._lock:
            return self._isolated or self._pending_settlement is not None

    @property
    def diagnostics(self) -> tuple[dict, ...]:
        with self._lock:
            return tuple(deepcopy(self._diagnostics))

    def close(self) -> bool:
        with self._lock:
            self._closed = True
            self._isolated = True
            return self._lab.cleanup(monotonic() + self._timeout)

    def source(
        self,
        module: str,
        *,
        role: str = "worker",
        stage_id: int | None = None,
        model_role: str | None = None,
        **options,
    ) -> dict:
        """Read one module's registered source.

        ``stage_id`` and ``model_role`` address one stage of a multi-stage
        pipeline; they must be given together, and omitting both keeps the
        single-stage module key.
        """
        key = module_key(role, module, stage_id=stage_id, model_role=model_role)
        payload = {"module": key}
        if isinstance(key, str) and key in self._source_bases:
            payload["delta"] = True
        return self._run("source", payload, **options)

    def install(
        self,
        patch: PatchSpec | CompoundPatchSpec,
        *,
        rebuild=None,
        sizes=None,
        release_old: bool = False,
        **options,
    ) -> dict:
        payload = patch.payload()
        if rebuild is not None:
            payload["rebuild"] = rebuild
        if sizes is not None:
            payload["sizes"] = sizes
        if release_old is not False:
            payload["release_old"] = release_old
        return self._run("install", payload, **options)

    def check(self, workload: str, payload=None, **options) -> dict:
        return self._run("check", {"workload": workload, "input": payload}, **options)

    def uninstall(
        self, patch_id: str | None = None, *, rebuild=None, sizes=None, **options
    ) -> dict:
        payload: dict[str, object] = {"patch_id": patch_id}
        if rebuild is not None:
            payload["rebuild"] = rebuild
        if sizes is not None:
            payload["sizes"] = sizes
        return self._run("uninstall", payload, **options)

    def reset(self, kind: str = "state", **options) -> dict:
        return self._run(f"reset_{kind}", {}, **options)

    def accept_evidence(self, evidence: dict) -> bool:
        """Admit an authentic completed check from the current activation."""
        with self._lock:
            try:
                operation_id = identifier(evidence.get("operation_id"))
                settled = self._settled.get(operation_id)
                if (
                    not self._isolated
                    and self._pending_settlement is None
                    and settled is not None
                    and settled[1] == encode(evidence)
                    and evidence.get("operation") == "check"
                    and evidence.get("code") == "ok"
                    and evidence.get("identity") == asdict(self._identity)
                    and evidence["details"]["completed"] is True
                ):
                    return True
            except (BoxError, KeyError, AttributeError, TypeError):
                pass
            self._record("inadmissible_evidence", evidence)
            return False

    def record_late_receipt(self, data: bytes) -> None:
        """Retain late delivery for diagnosis. Recorder I/O errors propagate and allow retry."""
        with self._lock:
            try:
                value = decode(data)
                operation_id = identifier(value.get("operation_id"))
                command = recorder = None
                if (pending := self._pending_settlement) is not None and (
                    pending[0].operation_id == operation_id and pending[-1]
                ):
                    original, _, _, recorder, _, _ = pending
                    command = replace(original, payload={})
                elif (settled := self._settled.get(operation_id)) is not None:
                    _, _, command, recorder = settled
                if command is None:
                    self._record("unassociated_late_receipt", {})
                    return
                result, _ = validate_receipt_header(command, data)
            except BoxError:
                self._record("malformed_late_receipt", {})
                return
            if recorder is not None:
                recorder("late", command, result)
            self._record("late_receipt", result)

    def _record(self, reason: str, value: dict) -> None:
        details = {"reason": reason}
        if isinstance(value, dict):
            details.update(
                {
                    key: value[key]
                    for key in ("operation_id", "transaction_id", "code", "phase")
                    if isinstance(value.get(key), str) and len(value[key]) <= 256
                }
            )
            try:
                identity = Identity.parse(value.get("identity"))
            except BoxError:
                pass
            else:
                details.update(
                    instance_id=identity.instance_id,
                    generation=identity.generation,
                    activation_id=identity.activation_id,
                )
            if reason in {"late_receipt", "isolation"}:
                diagnostic = value["details"].get("failure_diagnostics")
                if diagnostic is not None:
                    details["failure_diagnostics"] = public_failure_diagnostics(
                        diagnostic, value["phase"],
                    )
        self._diagnostics.append(details)

    def _start(self, deadline: float) -> Identity:
        identity = self._lab.start(deadline)
        if (
            monotonic() >= deadline
            or not isinstance(identity, Identity)
            or Identity.parse(asdict(identity)).generation != 0
        ):
            raise BoxError("in_doubt", "new worker did not prove startup identity")
        return identity

    def _run(
        self,
        operation: str,
        payload: dict,
        *,
        operation_id: str | None = None,
        expected: Identity | None = None,
        cancellation: Event | None = None,
    ) -> dict:
        with self._lock:
            self._publish_settlement()
            current = self._identity
            try:
                op_id = uuid4().hex if operation_id is None else identifier(operation_id)
                if expected is not None:
                    Identity.parse(asdict(expected))
            except (BoxError, TypeError):
                op_id = uuid4().hex
                return receipt(
                    Command(operation, op_id, uuid4().hex, monotonic(), current, {}),
                    current,
                    "invalid_request",
                    details={"reason": "invalid command identity"},
                )
            deadline = monotonic() + self._timeout
            command = Command(operation, op_id, uuid4().hex, deadline, expected or current, payload)
            recorder = late = None
            sent = False
            try:
                if operation == "install":
                    for edit in payload.get("edits", (payload,)):
                        if not isinstance(edit["source"], dict):
                            validate_source(edit["source"])
                key = encode(
                    {
                        "operation": operation,
                        "payload": payload,
                        "expected": asdict(expected) if expected is not None else None,
                    }
                )
            except BoxError as exc:
                return receipt(command, current, exc.code, details={"reason": str(exc)})
            previous = self._settled.get(op_id)
            if previous is not None and previous[0] == key:
                return decode(previous[1])
            pending = self._pending_dispatch
            if previous is not None or (
                pending is not None and pending[0].operation_id == op_id and pending[1] != key
            ):
                return receipt(
                    command,
                    current,
                    "conflict",
                    details={
                        "reason": "operation ID was used with a different request",
                    },
                )
            if pending is not None:
                unsent, unsent_key, original_recorder, implicit = pending
                retry = op_id == unsent.operation_id or (
                    operation_id is None and implicit and key == unsent_key
                    and self.transaction_recorder is original_recorder
                )
                self._write_dispatch(unsent, unsent_key, original_recorder, implicit)
                if retry and not self._closed and (
                    cancellation is None or not cancellation.is_set()
                ):
                    command = replace(command, operation_id=unsent.operation_id,
                                      transaction_id=unsent.transaction_id)
                    recorder = original_recorder
                else:
                    cancelled = receipt(unsent, current, "cancelled")
                    self._settle(unsent, unsent_key, cancelled, original_recorder)
                    if retry:
                        return cancelled
            if self._closed or (self._isolated and operation != "reset_respawn"):
                result = self._in_doubt(command, "worker admission is closed")
            elif expected is not None and expected != current:
                result = receipt(
                    command,
                    current,
                    "stale_instance",
                    details={
                        "reason": "expected identity is no longer active",
                    },
                )
            elif cancellation is not None and cancellation.is_set():
                result = receipt(command, current, "cancelled")
            else:
                record_check = (
                    operation == "check"
                    and getattr(self.transaction_recorder, "record_checks", False) is True
                )
                if recorder is None and (operation in MUTATIONS or operation == "reset_respawn"
                                         or record_check):
                    recorder = self.transaction_recorder
                    if recorder is not None:
                        self._write_dispatch(command, key, recorder, operation_id is None)
                sent = True
                try:
                    if operation == "reset_respawn":
                        result = self._respawn(command, cancellation)
                    else:
                        result, late = self._exchange(command, cancellation)
                except BaseException:
                    result = self._in_doubt(command, "interrupted while a command was in flight")
                    self._settle(command, key, result, recorder, sent=sent)
                    raise
            self._settle(command, key, result, recorder, sent=sent, late=late)
            return result

    def _write_dispatch(self, command, key, recorder, implicit):
        self._pending_dispatch = command, key, recorder, implicit
        recorder("dispatch", command, None)
        self._pending_dispatch = None

    def _settle(self, command, key, result, recorder, *, sent=False, late=None):
        self._pending_settlement = command, key, encode(result), recorder, late, sent
        self._publish_settlement()

    def _publish_settlement(self):
        if self._pending_settlement is None:
            return
        command, key, result, recorder, late, sent = self._pending_settlement
        if recorder is not None:
            if late is not None:
                recorder("late", command, deepcopy(late))
            recorder("settled", command, decode(result))
        binding = replace(command, payload={}) if sent else None
        self._settled[command.operation_id] = key, result, binding, recorder if sent else None
        self._pending_settlement = None

    def _late_outcome(self, command, late, reason):
        self._record("late_receipt", late)
        return self._in_doubt(command, reason, late["details"].get("failure_diagnostics")), late

    def _exchange(self, command: Command, cancellation: Event | None) -> tuple[dict, dict | None]:
        candidates = {}
        parents = self._source_bases
        try:
            data = command.wire()
            Command.parse(data)
            if parents and self._patches:
                parents = ChainMap(
                    *(item.sources for item in reversed(self._patches.values())),
                    self._source_bases,
                )
            if command.operation == "install":
                patch_id, edits = install_specs(command.payload)
                if any(isinstance(edit.source, SourceDelta) for edit in edits):
                    edits = rebuild_sources(edits, parents)
                if parents:
                    candidates = {
                        key: edit.source for edit in edits for key in edit.module_keys()
                        if key in self._source_bases
                    }
        except BoxError as exc:
            return receipt(command, self._identity, exc.code, details={"reason": str(exc)}), None
        try:
            data = self._lab.exchange(data, command.deadline, cancellation)
            result, current = validate_receipt(
                command,
                data,
                self._patches,
                self._modules,
                self._reset_items,
                local_sources=ChainMap(candidates, parents) if candidates else parents,
            )
            if monotonic() >= command.deadline or (
                cancellation is not None and cancellation.is_set()
            ):
                return self._late_outcome(
                    command, result, "deadline or cancellation expired before settlement",
                )
            if result["code"] == "in_doubt":
                return self._in_doubt(
                    command, result["details"].get("reason", "endpoint isolated"),
                    result["details"].get("failure_diagnostics"),
                ), None
            if current != self._identity and current.activation_id in self._activations:
                self._record("reused_activation", result)
                return self._in_doubt(command, "receipt reused an activation identity"), None
        except LateReceipt as exc:
            try:
                late, _ = validate_receipt_header(command, exc.data)
                if exc.failure_diagnostics is not None:
                    late["details"]["failure_diagnostics"] = validate_failure_diagnostics(
                        {"failure_diagnostics": exc.failure_diagnostics},
                        command.operation_id, command.transaction_id,
                    )
            except BoxError:
                return self._in_doubt(command, "invalid late receipt"), None
            return self._late_outcome(command, late, str(exc))
        except TimeoutError:
            reason = (
                "operation cancelled while in flight"
                if cancellation is not None and cancellation.is_set()
                else "operation deadline expired with no receipt"
            )
            return self._in_doubt(command, reason), None
        except (OSError, BoxError) as exc:
            if isinstance(exc, BoxError):
                message = str(exc).strip()
                reason = (
                    message
                    if message and (exc.code == "in_doubt" or message.startswith(f"{exc.code}:"))
                    else f"{exc.code}: {message}" if message else exc.code
                )
            else:
                reason = "transport lost"
            return self._in_doubt(
                command, reason, exc.failure_diagnostics if isinstance(exc, BoxError) else None,
            ), None
        except Exception:
            return self._in_doubt(command, "control transport failed"), None
        details = result["details"]
        if result["code"] == "ok" and command.operation == "install":
            previous, targets = {}, {}
            for edit in edits:
                for name in edit.module_keys():
                    if name in details.get("first_bindings", ()):
                        previous[name] = (None, None)
                        targets[name] = ()
                    else:
                        previous[name] = self._modules.get(name, (edit.base_hash, None))
                        targets[name] = edit.targets
            self._patches[patch_id] = PatchHistory(previous, targets, candidates)
        if result["code"] == "ok":
            if command.operation == "source":
                if details.get("registered", True) is not False:
                    self._modules[details["module"]] = (
                        details["source_hash"],
                        deepcopy(details["bindings"]),
                    )
            elif command.operation != "check":
                self._modules = {
                    module: (details["source_hashes"][module], deepcopy(bindings))
                    for module, bindings in details["bindings"].items()
                }
        if result["code"] == "ok" and command.operation == "uninstall":
            for patch_id in details["removed_patch_ids"]:
                del self._patches[patch_id]
        self._identity = current
        self._activations.add(current.activation_id)
        return result, None

    def _in_doubt(self, command: Command, reason: str, diagnostic=None) -> dict:
        self._isolated = True
        if not isinstance(reason, str):
            reason = "endpoint isolated"
        if len(reason) > _MAX_IN_DOUBT_REASON_CHARS:
            reason = f"{reason[: _MAX_IN_DOUBT_REASON_CHARS - 3]}..."
        isolate = getattr(self._lab, "isolate", None)
        if isolate is not None:
            try:
                isolate()
            except OSError:
                self._lab.cleanup(monotonic() + self._timeout)
        result = receipt(
            command,
            self._identity,
            "in_doubt",
            phase="in_doubt",
            details={
                "reason": reason,
                "cleanup_required": True,
            },
        )
        if diagnostic is not None:
            try:
                result["details"]["failure_diagnostics"] = validate_failure_diagnostics(
                    {"failure_diagnostics": diagnostic}, command.operation_id,
                    command.transaction_id,
                )
            except BoxError:
                pass
        self._record("isolation", result)
        return result

    def _respawn(self, command: Command, cancellation: Event | None) -> dict:
        self._isolated = True
        try:
            if self._lab.cleanup(command.deadline) is not True:
                return self._in_doubt(command, "old process domain cleanup was not verified")
            if monotonic() >= command.deadline or (
                cancellation is not None and cancellation.is_set()
            ):
                return self._in_doubt(command, "respawn expired after old process cleanup")
            current = self._start(command.deadline)
            if (
                current.instance_id in self._instances
                or current.activation_id in self._activations
                or (cancellation is not None and cancellation.is_set())
            ):
                return self._in_doubt(
                    command, "new worker did not prove a fresh instance and activation"
                )
        except (OSError, BoxError):
            return self._in_doubt(command, "startup or cleanup could not be verified")
        self._identity = current
        self._instances.add(current.instance_id)
        self._patches.clear()
        self._modules.clear()
        self._activations.add(current.activation_id)
        self._isolated = False
        return receipt(
            command,
            current,
            "ok",
            phase="committed",
            details={
                "old_domain_empty": True,
                "patch_stack": [],
            },
        )
