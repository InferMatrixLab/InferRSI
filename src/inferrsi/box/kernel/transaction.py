"""Single-participant undo log for the managed Python profile."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from time import monotonic
from typing import Protocol
from uuid import uuid4, uuid5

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
    undo: tuple[Change, ...]
    effects: dict[str, object] = field(default_factory=dict)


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
        self._id_namespace = uuid4()

    def _assign_binding_ids(self, managed: ManagedModule) -> ManagedModule:
        module_name = managed.module.__name__
        for target, binding in managed.bindings.items():
            binding.binding_id = uuid5(self._id_namespace, f"{module_name}:{target}").hex
        return managed

    def inspect_module(self, name: str) -> ManagedModule:
        """Resolve a module for read-only inspection or preflight without registering it."""
        managed = self.modules.get(name)
        if managed is not None:
            return managed
        if self.module_resolver is not None:
            resolved = self.module_resolver(name)
            if not isinstance(resolved, ManagedModule) or resolved.module.__name__ != name:
                raise BoxError("binding_mismatch", "resolver returned an unexpected module")
            if resolved.instrumented:
                raise BoxError(
                    "binding_mismatch",
                    "module_resolver must return an uninstrumented ManagedModule",
                )
            return self._assign_binding_ids(resolved)
        raise BoxError("restart_required", "module is outside the registered profile")

    def register_module(self, managed: ManagedModule) -> ManagedModule:
        """Formally register and instrument a previously inspected module."""
        name = managed.module.__name__
        existing = self.modules.get(name)
        if existing is not None:
            return existing
        self._assign_binding_ids(managed)
        managed.activate()
        self.modules[name] = managed
        return managed

    @staticmethod
    def _snapshot(change: Change) -> Change:
        module = change.module
        codes = {name: module.bindings[name].snapshot(code) for name, code in change.codes.items()}
        return Change(module, module.source, codes)

    def install(self, patch: PatchSpec) -> tuple[list[Change], list[Installed], dict]:
        return self.install_group(
            patch.patch_id,
            (patch,),
            {
                "patch_id": patch.patch_id,
                "module": patch.module,
                "targets": list(patch.targets),
                "baseline_revision": patch.baseline_revision,
                "candidate_revision": patch.candidate_revision,
            },
        )

    def install_group(
        self, patch_id: str, edits: Iterable[PatchSpec], details: dict
    ) -> tuple[list[Change], list[Installed], dict]:
        if any(entry.patch_id == patch_id for entry in self.stack):
            raise BoxError("conflict", "patch ID is already installed")
        changes = []
        for patch in edits:
            module = self.inspect_module(patch.module)
            changes.append(Change(module, patch.source, module.prepare(patch)))
        stack = [*self.stack, Installed(patch_id, tuple(map(self._snapshot, changes)))]
        return changes, stack, details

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
            [change for entry in removed for change in reversed(entry.undo)],
            self.stack[:keep],
            {
                "removed_patch_ids": [entry.patch_id for entry in removed],
            },
        )

    def verify(
        self,
        *,
        quiescent: bool = False,
        extra: Iterable[ManagedModule] = (),
    ) -> None:
        seen: set[int] = set()
        for module in (*self.modules.values(), *extra):
            if id(module) in seen:
                continue
            seen.add(id(module))
            module.verify(quiescent=quiescent)

    def _bindings(self) -> dict:
        return {
            name: {target: binding.describe() for target, binding in module.bindings.items()}
            for name, module in self.modules.items()
        }

    def _source_hashes(self) -> dict[str, str]:
        return {name: source_hash(module.source) for name, module in self.modules.items()}

    def checkpoint(self, changes: list[Change]):
        return (
            tuple(map(self._snapshot, changes)),
            set(self.modules),
            self.stack,
            self.state.snapshot(),
        )

    def reverse(self, checkpoint) -> dict:
        undo, old_modules, stack, state = checkpoint
        removed = {}
        for change in reversed(undo):
            module = change.module
            name = module.module.__name__
            if name in self.modules:
                module.apply(change.codes)
                module.source = change.source
                if name not in old_modules:
                    module.deactivate()
                    removed[name] = self.modules.pop(name)
        self.stack = stack
        self.state.restore(state)
        self.verify(quiescent=True, extra=removed.values())
        if self.state.snapshot() != state:
            raise BoxError("in_doubt", "group request state reversal did not verify")
        bindings = self._bindings()
        sources = self._source_hashes()
        for change in undo:
            module = change.module
            name = module.module.__name__
            proof = module.describe()
            bindings.setdefault(name, proof["bindings"])
            sources.setdefault(name, proof["source_hash"])
        return {
            "restored_request_state": True,
            "patch_stack": [entry.patch_id for entry in self.stack],
            "bindings": bindings,
            "source_hashes": sources,
            "reason": "group commit reversed",
        }

    def execute(
        self,
        changes: list[Change],
        stack: list[Installed],
        details: dict,
        deadline: float,
    ) -> tuple[str, dict]:
        pending_modules: list[ManagedModule] = []
        seen_names: set[str] = set()
        for change in changes:
            mod_name = change.module.module.__name__
            if mod_name not in self.modules and mod_name not in seen_names:
                seen_names.add(mod_name)
                pending_modules.append(change.module)
        try:
            state = self.state.snapshot()
        except Exception as exc:
            raise BoxError("in_doubt", "could not record request state before mutation") from exc
        undo = [self._snapshot(change) for change in changes]
        self.verify(quiescent=True, extra=pending_modules)
        if monotonic() >= deadline:
            raise BoxError("deadline_exceeded", "command expired before mutation")
        registration_failed = False
        try:
            for managed in pending_modules:
                try:
                    self.register_module(managed)
                except BaseException:
                    registration_failed = True
                    raise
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
            if registration_failed:
                for managed in reversed(pending_modules):
                    self.modules.pop(managed.module.__name__, None)
                    try:
                        managed.deactivate()
                    except BaseException:
                        pass
                try:
                    self.state.restore(state)
                except BaseException:
                    pass
                if not isinstance(exc, Exception):
                    raise
                raise BoxError(
                    "in_doubt",
                    "first-time module registration failed before commit",
                ) from exc
            try:
                for change in reversed(undo):
                    if change.module.module.__name__ not in self.modules:
                        raise ValueError("cannot roll back an unregistered module")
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
