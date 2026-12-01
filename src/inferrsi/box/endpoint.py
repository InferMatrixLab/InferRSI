"""Worker-side endpoint for a single exclusively managed Python process."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from threading import Lock
from time import monotonic
from uuid import uuid4

from .kernel.swap import ManagedModule
from .kernel.transaction import RequestState, TransactionLog
from .kernel.witness import observe
from .patch import PatchSpec
from .protocol import (
    MUTATIONS,
    SCHEMA_VERSION,
    BoxError,
    Command,
    Identity,
    encode,
    fields,
    identifier,
    receipt,
)


class Endpoint:
    """Execute only registered operations on a single local participant."""

    def __init__(
        self,
        identity: Identity,
        modules: Mapping[str, ManagedModule],
        workloads: Mapping[str, Callable],
        state: RequestState,
        *,
        module_resolver: Callable[[str], ManagedModule] | None = None,
        observe_check: Callable[[Command, dict], dict] | None = None,
    ):
        if not modules and module_resolver is None:
            raise BoxError("restart_required", "worker requires registered modules")
        self.identity = identity
        self.workloads = dict(workloads)
        self._observe_check = observe_check
        self.log = TransactionLog(dict(modules), state, module_resolver=module_resolver)
        self._lock = Lock()
        self._journal: dict[str, tuple[bytes, bytes]] = {}
        self._isolated = False

    def handle(self, data: bytes) -> bytes:
        """Return a bounded receipt even when the command cannot be correlated."""
        try:
            command = Command.parse(data)
            request = command.wire()
        except BoxError as exc:
            return encode(
                {
                    "schema_version": SCHEMA_VERSION,
                    "code": exc.code,
                    "reason": str(exc),
                }
            )
        with self._lock:
            return self._handle(command, request)

    def preflight_mutation(self, command: Command) -> None:
        """Verify a drained worker command before an adapter resets external state."""
        with self._lock:
            self._require_admission(command, monotonic())
            if command.operation not in MUTATIONS or command.operation_id in self._journal:
                raise BoxError("conflict", "mutation is already recorded or cannot be prepared")
            changes, _, _ = self._plan_mutation(command)
            pending = [
                change.module
                for change in changes
                if change.module.module.__name__ not in self.log.modules
            ]
            self.log.verify(quiescent=True, extra=pending)

    def _require_admission(self, command: Command, started: float) -> None:
        if self._isolated:
            raise BoxError("in_doubt", "endpoint is isolated")
        if command.expected != self.identity:
            raise BoxError("stale_instance", "command does not match active worker identity")
        if started >= command.deadline:
            raise BoxError("deadline_exceeded", "command expired before admission")

    def _handle(self, command: Command, request: bytes) -> bytes:
        previous = self._journal.get(command.operation_id)
        if previous is not None:
            if previous[0] == request:
                return previous[1]
            return encode(
                receipt(
                    command,
                    self.identity,
                    "conflict",
                    details={
                        "reason": "operation ID was used with a different command",
                    },
                )
            )
        started = monotonic()
        code, phase = "ok", "observed"
        try:
            self._require_admission(command, started)
            code, details = self._dispatch(command)
            if command.operation not in {"source", "check"}:
                self.identity = replace(
                    self.identity,
                    generation=self.identity.generation + 1,
                    activation_id=uuid4().hex,
                )
                phase = "committed" if code == "ok" else "rolled_back"
            details["elapsed_seconds"] = details.get("elapsed_seconds", monotonic() - started)
            result = encode(receipt(command, self.identity, code, phase=phase, details=details))
        except BoxError as exc:
            # An encoding failure after a mutation can no longer prove its final outcome.
            code = exc.code
            if phase in {"committed", "rolled_back"}:
                code = "in_doubt"
            if code == "in_doubt":
                self._isolated = True
            result = encode(
                receipt(
                    command,
                    self.identity,
                    code,
                    phase="in_doubt" if self._isolated else "rejected",
                    details={"reason": str(exc), "elapsed_seconds": monotonic() - started},
                )
            )
        self._journal[command.operation_id] = (request, result)
        return result

    def _dispatch(self, command: Command) -> tuple[str, dict]:
        operation, payload = command.operation, command.payload
        if operation == "source":
            name = identifier(fields(payload, {"module"})["module"])
            registered = name in self.log.modules
            details = self.log.inspect_module(name).describe()
            details["patch_stack"] = [entry.patch_id for entry in self.log.stack]
            details["registered"] = registered
            return "ok", details
        if operation == "check":
            fields(payload, {"workload", "input"})
            name = identifier(payload["workload"])
            if name not in self.workloads:
                raise BoxError("invalid_request", "workload is outside the registered profile")
            self.log.verify()
            targets = {
                f"{module_name}:{target}": binding
                for module_name, module in self.log.modules.items()
                for target, binding in module.bindings.items()
            }
            if self._observe_check is None:
                try:
                    observed = observe(self.workloads[name], payload["input"], targets)
                except Exception as exc:
                    raise BoxError("workload_error", "registered workload failed") from exc
            else:
                observed = self._observe_check(command, targets)
            self.log.verify()
            return "ok", {
                "request_id": command.operation_id,
                "completed": True,
                **observed,
            }
        changes, stack, details = self._plan_mutation(command)
        return self.log.execute(changes, stack, details, command.deadline)

    def _plan_mutation(self, command: Command):
        operation, payload = command.operation, command.payload
        if operation == "install":
            patch = PatchSpec.parse(payload)
            if patch.instance_id != self.identity.instance_id:
                raise BoxError("stale_instance", "patch refers to another worker")
            if patch.generation != self.identity.generation:
                raise BoxError("base_mismatch", "patch refers to a stale generation")
            return self.log.install(patch)
        if operation == "uninstall":
            patch_id = fields(payload, {"patch_id"})["patch_id"]
            return self.log.uninstall(identifier(patch_id) if patch_id is not None else None)
        fields(payload, set())
        return [], self.log.stack, {}
