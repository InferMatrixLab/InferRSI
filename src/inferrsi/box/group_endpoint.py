"""Participant-local staging, verification, and undo for a Box group."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from threading import Lock

from .group_protocol import CompoundPatch, GroupCommand, Member, group_receipt
from .kernel.swap import ManagedModule
from .kernel.transaction import Change, RequestState
from .protocol import BoxError, Identity, encode, fields, identifier, source_hash


@dataclass
class Pending:
    command: GroupCommand
    changes: list[Change]
    undo: list[Change]
    stack: dict[str, list[Change]]
    state: object
    before: dict
    attempted: bool = False
    applied: bool = False


class GroupEndpoint:
    """Hold reversible state locally until the whole group decides."""

    def __init__(
        self,
        identity: Identity,
        enrollment: Callable[[], Member],
        modules: dict[str, ManagedModule],
        state: RequestState,
        safe_point: Callable[[], None],
        observe: Callable,
        arm: Callable | None = None,
    ):
        self.identity = identity
        self._enrollment = enrollment
        self.modules = modules
        self._baseline = self._proof()
        self.member = self._member_proof()
        self._state = state
        self._safe_point = safe_point
        self._observe = observe
        self._arm = arm
        self._pending: Pending | None = None
        self._stack: dict[str, list[Change]] = {}
        self._prepare_attempt: GroupCommand | None = None
        self._journal: dict[tuple[str, str], tuple[GroupCommand, bytes, bytes]] = {}
        self._lock = Lock()

    def handle(self, data: bytes, output=None) -> bytes:
        command = GroupCommand.parse(data)
        with self._lock:
            return self._handle(command, output)

    def retained_codes(self, module):
        """Return undo states still owned by a settled adapter."""
        with self._lock:
            if self._prepare_attempt is not None:
                raise BoxError("in_doubt", "adapter cannot retire a prepared generation")
            self._safe_point()
            return {
                code
                for changes in self._stack.values()
                for change in changes
                if change.module is module
                for code in change.codes.values()
            }

    def require_prepared(self, command: GroupCommand) -> None:
        """Prove the participant is staged before an adapter-owned resource write."""
        with self._lock:
            command.require_live()
            pending = self._pending
            if (
                pending is None
                or command.phase not in {"apply", "rollback"}
                or command.expected != self.identity
                or not self._same_transaction(pending.command, command)
                or (command.phase == "apply" and pending.attempted)
            ):
                raise BoxError("in_doubt", "adapter resource write lacks prepared undo state")
            self._safe_point()
            if command.phase == "apply" and self._proof(quiescent=True) != pending.before:
                raise BoxError("in_doubt", "adapter resource write differs from preparation")

    def _handle(self, command: GroupCommand, output) -> bytes:
        journal_key = command.transaction_id, command.phase
        encoded_output = encode(output)
        previous = self._journal.get(journal_key)
        if previous is not None:
            if previous[:2] == (command, encoded_output):
                return previous[2]
            return group_receipt(
                command, self.member, "conflict", {"reason": "phase replay differs"}
            )
        member = self.member
        try:
            command.require_live()
            if command.expected != self.identity:
                raise BoxError("stale_instance", "group command has stale ownership")
            member = self._member_proof()
            if member != self.member:
                raise BoxError("in_doubt", "participant identity or layout changed")
            code, details = "ok", self._dispatch(command, output)
            command.require_live()
        except BoxError as exc:
            code, details = exc.code, {"reason": str(exc)}
        except Exception:
            code, details = "in_doubt", {"reason": "participant phase raised unexpectedly"}
        result = group_receipt(command, member, code, details)
        self._journal[journal_key] = command, encoded_output, result
        return result

    @staticmethod
    def _same_transaction(prepared: GroupCommand, command: GroupCommand) -> bool:
        return replace(prepared, phase=command.phase) == command

    def _dispatch(self, command: GroupCommand, output) -> dict:
        phase = command.phase
        if phase in {"observe", "arm"}:
            if self._prepare_attempt is not None:
                raise BoxError("in_doubt", "participant still has a staged transaction")
            return self._observation(command, output)
        if phase == "prepare":
            return self._prepare(command)
        if self._prepare_attempt is None or not self._same_transaction(
            self._prepare_attempt, command
        ):
            raise BoxError("in_doubt", "phase does not match a locally prepared transaction")
        if phase == "discard":
            return self._discard()
        pending = self._pending
        if pending is None:
            raise BoxError("in_doubt", "participant has no prepared undo state")
        if phase == "apply":
            return self._apply(command, pending)
        if phase == "commit":
            if not pending.applied:
                raise BoxError("in_doubt", "participant has no verified writes to commit")
            return self._finalize(command, pending.stack)
        return self._rollback(command, pending)

    def _member_proof(self) -> Member:
        member = self._enrollment()
        return replace(member, proof={**member.proof, "baseline": self._baseline})

    def _proof(self, *, quiescent=False) -> dict:
        proof = {}
        for name, module in self.modules.items():
            module.verify(quiescent=quiescent)
            proof[name] = {
                "source_hash": source_hash(module.source),
                "bindings": {key: binding.describe() for key, binding in module.bindings.items()},
            }
        return proof

    def _prepare(self, command: GroupCommand) -> dict:
        if self._prepare_attempt is not None:
            raise BoxError("in_doubt", "participant already has a staged transaction")
        self._prepare_attempt = command
        self._safe_point()
        before = self._proof(quiescent=True)
        changes, stack = self._plan(command)
        undo = [
            Change(
                change.module,
                change.module.source,
                {key: change.module.bindings[key].code for key in change.codes},
            )
            for change in changes
        ]
        self._pending = Pending(command, changes, undo, stack, self._state.snapshot(), before)
        return {"bindings": before, "patch_stack": list(self._stack), "writes": len(changes)}

    def _plan(self, command: GroupCommand) -> tuple[list[Change], dict[str, list[Change]]]:
        stack = dict(self._stack)
        if command.operation == "reset_state":
            fields(command.payload, set())
            return [], stack
        if command.operation == "uninstall":
            patch_id = fields(command.payload, {"patch_id"})["patch_id"]
            ids = list(stack)
            if not ids or (patch_id is not None and identifier(patch_id) not in stack):
                raise BoxError("unknown_patch", "patch is outside the active stack")
            keep = len(ids) - 1 if patch_id is None else ids.index(patch_id)
            return [change for key in reversed(ids[keep:]) for change in stack.pop(key)], stack
        compound = CompoundPatch.parse(command.payload)
        if compound.patch_id in stack:
            raise BoxError("conflict", "patch ID is already installed")
        changes, undo = [], []
        for part in compound.parts:
            patch = part.patch
            if (patch.instance_id, patch.generation) != (
                command.expected.instance_id,
                command.expected.generation,
            ):
                raise BoxError("stale_instance", "patch was built for a different activation")
            if part.role != self.member.role:
                continue
            if patch.module not in self.modules:
                raise BoxError("restart_required", "patch module is outside this participant")
            module = self.modules[patch.module]
            codes = module.prepare(patch)
            changes.append(Change(module, patch.source, codes))
            undo.append(
                Change(module, module.source, {name: module.bindings[name].code for name in codes})
            )
        stack[compound.patch_id] = undo
        return changes, stack

    def _apply(self, command: GroupCommand, pending: Pending) -> dict:
        self._safe_point()
        if self._proof(quiescent=True) != pending.before:
            raise BoxError("in_doubt", "active bindings differ from preparation")
        command.require_live()
        pending.attempted = True
        try:
            for change in pending.changes:
                change.module.apply(change.codes)
                change.module.source = change.source
            reset_items = list(self._state.reset())
            if tuple(reset_items) != self._state.reset_items:
                raise ValueError("participant reset proof differs from its profile")
            bindings = self._proof(quiescent=True)
        except Exception as exc:
            # A structured rank response lets the coordinator drain the whole RPC.
            raise BoxError("apply_failed", "local apply failed and reversal is required") from exc
        pending.applied = True
        return {
            "bindings": bindings,
            "reset_items": reset_items,
            "patch_stack": list(pending.stack),
        }

    def _rollback(self, command: GroupCommand, pending: Pending) -> dict:
        try:
            self._safe_point()
            if pending.attempted:
                for change in reversed(pending.undo):
                    change.module.apply(change.codes)
                    change.module.source = change.source
                self._state.restore(pending.state)
            if (
                self._state.snapshot() != pending.state
                or self._proof(quiescent=True) != pending.before
            ):
                raise ValueError("restored state does not match preparation")
        except Exception as exc:
            raise BoxError("in_doubt", "participant cannot verify its reversal") from exc
        return {**self._finalize(command, self._stack), "restored_request_state": True}

    def _discard(self) -> dict:
        if self._pending is not None and self._pending.attempted:
            raise BoxError("in_doubt", "discard cannot release an attempted write")
        self._safe_point()
        bindings = self._proof(quiescent=True)
        self._pending = None
        self._prepare_attempt = None
        return {"bindings": bindings, "patch_stack": list(self._stack)}

    def _finalize(self, command: GroupCommand, stack: dict[str, list[Change]]) -> dict:
        bindings = self._proof(quiescent=True)
        self.identity = replace(
            self.identity,
            generation=self.identity.generation + 1,
            activation_id=command.activation_id,
        )
        self._stack = stack
        self._pending = None
        self._prepare_attempt = None
        return {"bindings": bindings, "patch_stack": list(stack)}

    def _observation(self, command: GroupCommand, output) -> dict:
        if command.operation == "source":
            module = identifier(fields(command.payload, {"module"})["module"])
            if module not in self.modules:
                return {"source": None, "patch_stack": list(self._stack)}
            return {**self.modules[module].describe(), "patch_stack": list(self._stack)}
        targets = {
            f"{name}:{target}": binding
            for name, module in self.modules.items()
            for target, binding in module.bindings.items()
        }
        if command.phase == "arm":
            if self._arm is None:
                raise BoxError("invalid_request", "participant has no separate arm stage")
            return self._arm(command, targets)
        self._proof()
        return self._observe(command, targets, output)
