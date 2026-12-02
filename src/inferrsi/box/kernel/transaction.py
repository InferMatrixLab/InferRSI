"""Single-participant undo log for the managed Python profile."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from importlib.machinery import all_suffixes
from pathlib import Path
from time import monotonic
from types import ModuleType
from typing import Protocol
from uuid import uuid4, uuid5

from ..patch import PatchSpec, install_summary
from ..protocol import BoxError, source_hash
from . import syntax
from .journal import Journal
from .swap import ManagedModule, SourcePlan, _has_alias, _parse, _resolve, validate_method_removals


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
    plan: SourcePlan
    creates: bool = False
    structural: bool = True

    @property
    def codes(self):
        return self.plan.codes


@dataclass
class Installed:
    patch_id: str
    changes: tuple[Change, ...]
    undo: tuple = ()
    effects: dict[str, object] = field(default_factory=dict)


@dataclass
class Checkpoint:
    changes: list[Change]
    stack: list[Installed]
    state: object
    modules: dict
    journal: Journal = field(default_factory=Journal)


class TransactionLog:
    def __init__(
        self,
        modules: dict[str, ManagedModule],
        state: RequestState,
        *,
        module_resolver: Callable[[str], ManagedModule] | None = None,
        create_module_policy=None,
        allowed_target=None,
    ):
        self.modules = modules
        self.state = state
        self.module_resolver = module_resolver
        self.create_module_policy = create_module_policy
        self.allowed_target = allowed_target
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
            if self.allowed_target is not None:
                resolved.allow_target = lambda target: self.allowed_target(name, target)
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

    def _created_modules(self, candidates):
        created = {}
        declarations = {}
        for name, patch in candidates.items():
            if self.create_module_policy is None:
                syntax.reject("no module creation policy is enrolled")
            root = Path(self.create_module_policy(name))
            if name in sys.modules:
                syntax.reject("new module would shadow an existing source or module")
            parent, _, leaf = name.rpartition(".")
            if parent not in candidates:
                package = sys.modules.get(parent)
                if not isinstance(package, ModuleType) or "__path__" not in syntax.raw_namespace(
                    package
                ):
                    syntax.reject("new module needs an already loaded or staged parent package")
                if leaf in syntax.raw_namespace(package):
                    syntax.reject("new module would shadow a parent package attribute")
            locations = [root.with_suffix("")]
            if parent not in candidates:
                paths = syntax.raw_namespace(package)["__path__"]
                if type(paths) not in (list, tuple) or not all(
                    isinstance(item, str) for item in paths
                ):
                    syntax.reject("parent import paths cannot be inspected statically")
                locations.extend(Path(item) / leaf for item in paths)
            if any(
                path.exists() or path.is_symlink()
                for location in locations
                for path in (location, *(Path(str(location) + suffix) for suffix in all_suffixes()))
            ):
                syntax.reject("new module would shadow an existing import location")
            package = any(other.startswith(name + ".") for other in candidates)
            created[name] = ManagedModule.staged(
                name,
                root,
                package=package,
                allow_target=(
                    None
                    if self.allowed_target is None
                    else lambda target, name=name: self.allowed_target(name, target)
                ),
            )
            declarations[name] = _parse(patch.source, str(root))

        order = TopologicalSorter()
        for name, tree in declarations.items():
            dependencies = {name.rpartition(".")[0]}
            for statement in tree.body:
                if syntax._key(statement, False) and syntax._key(statement, False)[0] == "import":
                    imports = syntax.imports(statement, created[name].module.__package__)
                    for module, item in imports:
                        dependencies.add(module)
                        if item.member is not None:
                            dependencies.add(f"{item.module}.{item.member}")
            order.add(name, *(dependencies & candidates.keys()))
        try:
            ordered = tuple(order.static_order())
        except CycleError as exc:
            raise BoxError("invalid_request", "new module imports form a cycle") from exc
        return created, ordered

    def install(self, patch: PatchSpec):
        return self.install_group(patch.patch_id, (patch,), install_summary(patch.payload()))

    def install_group(
        self, patch_id: str, edits: Iterable[PatchSpec], details: dict
    ) -> tuple[list[Change], list[Installed], dict]:
        if any(entry.patch_id == patch_id for entry in self.stack):
            raise BoxError("conflict", "patch ID is already installed")
        edits = tuple(edits)
        candidates = {patch.module: patch for patch in edits if patch.action == "create"}
        created, order = self._created_modules(candidates)
        staged = {name: ModuleType(name) for name in order}
        changes = []
        for name in order:
            patch = candidates[name]
            module = created[name]
            plan = module.prepare(patch, staged=staged)
            vars(staged[name]).update(plan.exported)
            changes.append(Change(module, patch.source, plan, creates=True))
        for patch in edits:
            if patch.action == "edit":
                module = self.inspect_module(patch.module)
                changes.append(
                    Change(
                        module,
                        patch.source,
                        module.prepare(patch, staged=staged, enrolled=self.modules.values()),
                        structural=not patch.targets,
                    )
                )
        prospective = {name: (module, None, module.source) for name, module in self.modules.items()}
        prospective.update(
            (change.module.module.__name__, (change.module, change.plan, change.source))
            for change in changes
        )
        validate_method_removals(tuple(prospective.values()))
        stack = [*self.stack, Installed(patch_id, tuple(changes))]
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
            [change for entry in removed for change in reversed(entry.changes)],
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
            if not module.ephemeral or module.module.__name__ in self.modules:
                module.verify(quiescent=quiescent)

    def verify_plan(self, changes, stack):
        try:
            self.verify(quiescent=True, extra=(change.module for change in changes))
        except BoxError as exc:
            if (
                exc.code == "binding_mismatch"
                and len(stack) < len(self.stack)
                and any(change.structural for change in changes)
            ):
                raise BoxError("in_doubt", "uninstall could not prove its live bindings") from exc
            raise

    def checkpoint(self, changes: list[Change]):
        try:
            return Checkpoint(changes, self.stack, self.state.snapshot(), sys.modules.copy())
        except Exception as exc:
            raise BoxError("in_doubt", "could not record request state before mutation") from exc

    def _restore(self, checkpoint):
        checkpoint.journal.undo_to(0)
        self.state.restore(checkpoint.state)
        self.stack = checkpoint.stack
        self.verify(quiescent=True)
        if not self._same_modules(checkpoint.modules):
            raise BoxError("in_doubt", "untracked module changes survived reversal")
        if self.state.snapshot() != checkpoint.state:
            raise BoxError("in_doubt", "request state reversal did not verify")

    def _proof(self, extra=(), *, stack=None):
        modules = {**{module.module.__name__: module for module in extra}, **self.modules}
        return {
            "bindings": {
                name: {target: item.describe() for target, item in module.bindings.items()}
                for name, module in modules.items()
            },
            "source_hashes": {name: source_hash(module.source) for name, module in modules.items()},
            "structure_hashes": {name: module.fingerprint() for name, module in modules.items()},
            "patch_stack": [entry.patch_id for entry in (self.stack if stack is None else stack)],
        }

    def _reverse_proof(self, checkpoint, reason):
        # Older clients expect the base proof of dynamically resolved edits after rejection.
        extra = [change.module for change in checkpoint.changes if not change.creates]
        self.verify(quiescent=True, extra=extra)
        return {**self._proof(extra), "reason": reason, "restored_request_state": True}

    def reverse(self, checkpoint) -> dict:
        try:
            self._restore(checkpoint)
            return self._reverse_proof(checkpoint, "group commit reversed")
        except BaseException as exc:
            raise BoxError("in_doubt", "could not verify group reversal") from exc

    @staticmethod
    def _same_modules(expected):
        return sys.modules.keys() == expected.keys() and all(
            sys.modules[name] is value for name, value in expected.items()
        )

    @staticmethod
    def _activate(journal, module):
        try:
            journal.change(
                lambda: module.instrumented,
                lambda live: module.activate() if live else module.deactivate(),
                module.activate,
            )
        except BaseException as exc:
            raise BoxError("in_doubt", "first-time module activation failed") from exc

    def execute(
        self,
        changes: list[Change],
        stack: list[Installed],
        details: dict,
        deadline: float,
        *,
        checkpoint=None,
    ) -> tuple[str, dict]:
        checkpoint = checkpoint or self.checkpoint(changes)
        journal = checkpoint.journal
        self.verify_plan(changes, stack)
        if monotonic() >= deadline:
            raise BoxError("deadline_exceeded", "command expired before mutation")
        modules = checkpoint.modules
        try:
            if len(stack) > len(self.stack):
                for change in changes:
                    module = change.module
                    name = module.module.__name__
                    if not change.creates and name not in self.modules:
                        self._activate(journal, module)
                        journal.mapping(self.modules, name, module)
                mark = journal.mark()
                for change in changes:
                    module = change.module
                    if change.creates:
                        name = module.module.__name__
                        parent, _, leaf = name.rpartition(".")
                        package = sys.modules[parent]
                        if name in sys.modules or leaf in syntax.raw_namespace(package):
                            raise BoxError("in_doubt", "new module slot changed after prepare")
                        journal.mapping(sys.modules, name, module.module)
                        journal.mapping(syntax.raw_namespace(package), leaf, module.module)
                        self._activate(journal, module)
                        journal.mapping(self.modules, name, module)
                        journal.attr(module, "source", change.source)
                    module.apply(change.plan, change.source, journal)
                    if not change.creates:
                        journal.attr(module, "source", change.source)
                stack[-1].undo = journal.commit_slice(mark)
            elif len(stack) < len(self.stack):
                for entry in reversed(self.stack[len(stack) :]):
                    retired, exports = [], []
                    for change in entry.changes:
                        module = change.module.module
                        definitions = [
                            _resolve(module, name)
                            for name in (*change.plan.additions, *change.plan.classes)
                        ]
                        retired.extend(definitions)
                        if change.creates:
                            exports.extend((module, *definitions))
                            exports.extend(
                                value
                                for name in change.plan.writes
                                if name not in change.plan.imports
                                and isinstance(
                                    value := vars(module).get(name), (list, dict, set, frozenset)
                                )
                            )
                    journal.revert(entry.undo)
                    if retired:
                        identities = {id(value) for value in retired}
                        if any(
                            module.retains_definition(identities)
                            for module in self.modules.values()
                        ):
                            raise BoxError(
                                "in_doubt", "retired definitions escaped the transaction"
                            )
                    if any(_has_alias(value, None, "") for value in exports):
                        raise BoxError("in_doubt", "created module exports escaped the transaction")
            reset_items = list(self.state.reset())
            if tuple(reset_items) != self.state.reset_items:
                raise ValueError("actual reset items do not match the state profile")
            self.verify(quiescent=True)
            expected_modules = modules.copy()
            for change in changes:
                module = change.module
                if change.creates:
                    name = module.module.__name__
                    if name in self.modules:
                        expected_modules[name] = module.module
                    else:
                        expected_modules.pop(name, None)
            proof = {**details, **self._proof(stack=stack), "reset_items": reset_items}
            if not self._same_modules(expected_modules):
                raise BoxError("in_doubt", "mutation made unjournaled changes to sys.modules")
            if monotonic() >= deadline:
                raise BoxError("deadline_exceeded", "command expired during mutation")
        except BaseException as exc:
            try:
                self._restore(checkpoint)
                if isinstance(exc, BoxError) and exc.code == "in_doubt":
                    raise exc
                proof = self._reverse_proof(
                    checkpoint,
                    exc.code if isinstance(exc, BoxError) else "mutation failed",
                )
            except BaseException as restore_exc:
                raise BoxError("in_doubt", "could not verify reversal") from restore_exc
            if not isinstance(exc, Exception):
                raise
            return "rolled_back", proof
        self.stack = stack
        return "ok", proof
