"""Single-participant undo log for the managed Python profile."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import Protocol

from ..patch import PatchSpec
from ..protocol import BoxError, source_hash
from .swap import CompiledCode, ManagedModule


class RequestState(Protocol):
    """State owned by the profile while its workload admission is closed."""

    reset_items: tuple[str, ...]

    def snapshot(self) -> object: ...
    def reset(self) -> tuple[str, ...]: ...
    def restore(self, snapshot: object) -> None: ...


@dataclass
class Change:
    module: ManagedModule
    source: str
    codes: dict[str, CompiledCode]


@dataclass
class Installed:
    patch_id: str
    undo: Change


class TransactionLog:
    def __init__(
        self,
        modules: dict[str, ManagedModule],
        state: RequestState,
        *,
        module_resolver: Callable[[str], ManagedModule] | None = None,
    ):
        self.modules = modules
        self.state = state
        self.module_resolver = module_resolver
        self.stack: list[Installed] = []

    def module(self, name: str) -> ManagedModule:
        managed = self.modules.get(name)
        if managed is not None:
            return managed
        if self.module_resolver is not None:
            resolved = self.module_resolver(name)
            if not isinstance(resolved, ManagedModule) or resolved.module.__name__ != name:
                raise BoxError("binding_mismatch", "resolver returned an unexpected module")
            self.modules[name] = resolved
            return resolved
        raise BoxError("restart_required", "module is outside the registered profile")

    @staticmethod
    def _snapshot(change: Change) -> Change:
        module = change.module
        codes = {name: module.bindings[name].snapshot() for name in change.codes}
        return Change(module, module.source, codes)

    def install(self, patch: PatchSpec) -> tuple[list[Change], list[Installed], dict]:
        module = self.module(patch.module)
        if any(entry.patch_id == patch.patch_id for entry in self.stack):
            raise BoxError("conflict", "patch ID is already installed")
        change = Change(module, patch.source, module.prepare(patch))
        stack = [*self.stack, Installed(patch.patch_id, self._snapshot(change))]
        return (
            [change],
            stack,
            {
                "patch_id": patch.patch_id,
                "module": patch.module,
                "targets": list(patch.targets),
                "baseline_revision": patch.baseline_revision,
                "candidate_revision": patch.candidate_revision,
            },
        )

    def uninstall(self, patch_id: str | None) -> tuple[list[Change], list[Installed], dict]:
        if patch_id is None:
            if not self.stack:
                raise BoxError("unknown_patch", "patch stack is empty")
            keep = len(self.stack) - 1
        else:
            indices = [i for i, entry in enumerate(self.stack) if entry.patch_id == patch_id]
            if not indices:
                raise BoxError("unknown_patch", "patch is not installed")
            keep = indices[0]
        removed = list(reversed(self.stack[keep:]))
        return (
            [entry.undo for entry in removed],
            self.stack[:keep],
            {
                "removed_patch_ids": [entry.patch_id for entry in removed],
            },
        )

    def verify(self, *, quiescent: bool = False) -> None:
        for module in self.modules.values():
            module.verify(quiescent=quiescent)

    def _bindings(self) -> dict:
        return {
            name: {target: binding.describe() for target, binding in module.bindings.items()}
            for name, module in self.modules.items()
        }

    def _source_hashes(self) -> dict[str, str]:
        return {name: source_hash(module.source) for name, module in self.modules.items()}

    def execute(
        self,
        changes: list[Change],
        stack: list[Installed],
        details: dict,
        deadline: float,
    ) -> tuple[str, dict]:
        try:
            state = self.state.snapshot()
        except Exception as exc:
            raise BoxError("in_doubt", "could not record request state before mutation") from exc
        undo = [self._snapshot(change) for change in changes]
        self.verify(quiescent=True)
        if monotonic() >= deadline:
            raise BoxError("deadline_exceeded", "command expired before mutation")
        try:
            for change in changes:
                change.module.apply(change.codes)
            reset_items = list(self.state.reset())
            if tuple(reset_items) != self.state.reset_items:
                raise ValueError("actual reset items do not match the state profile")
            self.verify(quiescent=True)
            if monotonic() >= deadline:
                raise BoxError("deadline_exceeded", "command expired during mutation")
            bindings = self._bindings()
        except BaseException as exc:
            try:
                for change in reversed(undo):
                    change.module.apply(change.codes)
                self.state.restore(state)
                self.verify(quiescent=True)
                if self.state.snapshot() != state:
                    raise ValueError("state restoration did not verify")
            except BaseException as restore_exc:
                raise BoxError("in_doubt", "could not verify reversal") from restore_exc
            if not isinstance(exc, Exception):
                raise
            return "rolled_back", {
                "reason": exc.code if isinstance(exc, BoxError) else "mutation failed",
                "patch_stack": [entry.patch_id for entry in self.stack],
                "bindings": self._bindings(),
                "source_hashes": self._source_hashes(),
                "restored_request_state": True,
            }
        for change in changes:
            change.module.source = change.source
        self.stack = stack
        return "ok", {
            **details,
            "bindings": bindings,
            "source_hashes": self._source_hashes(),
            "reset_items": reset_items,
            "patch_stack": [entry.patch_id for entry in stack],
        }
