"""Single-participant undo log for the managed Python profile."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from graphlib import CycleError, TopologicalSorter
from importlib.machinery import all_suffixes
from itertools import chain
from pathlib import Path
from time import monotonic
from types import ModuleType
from typing import Protocol
from uuid import uuid4, uuid5

from ..patch import PatchSpec, install_summary
from ..protocol import BoxError, source_hash
from . import jit, syntax
from .journal import MISSING, Journal, same_mapping
from .swap import (
    ManagedModule,
    SourcePlan,
    _has_alias,
    _resolve,
    validate_method_removals,
)


def _contents(value):
    if type(value) is dict:
        return tuple(chain.from_iterable(value.items()))
    if type(value) is set:
        return tuple(sorted(value, key=id))
    return tuple(value)


def _mutable_containers(roots):
    pending, seen = list(roots), set()
    while pending:
        value = pending.pop()
        kind = type(value)
        if kind not in (dict, list, set, tuple, frozenset) or id(value) in seen:
            continue
        seen.add(id(value))
        pending.extend(_contents(value))
        if kind in (dict, list, set):
            yield value


def _verify_contents(snapshots):
    if any(
        tuple(map(id, _contents(value))) != tuple(map(id, before)) for value, before in snapshots
    ):
        raise BoxError("in_doubt", "native effects changed a live container")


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
    imports: frozenset[str] = frozenset()


@dataclass
class Installed:
    patch_id: str
    changes: tuple[Change, ...]
    undo: tuple = ()
    effects: dict[str, object] = field(default_factory=dict)
    closures: tuple = ()


@dataclass
class Checkpoint:
    changes: list[Change]
    stack: list[Installed]
    state: object
    mappings: tuple
    registry: dict | None
    container_mappings: tuple
    containers: tuple
    journal: Journal = field(default_factory=Journal)
    closures: tuple = ()
    construction_complete: bool = False


class TransactionLog:
    def __init__(
        self,
        modules: dict[str, ManagedModule],
        state: RequestState,
        *,
        module_resolver: Callable[[str], ManagedModule] | None = None,
        create_module_policy=None,
        allowed_target=None,
        allowed_import=None,
    ):
        self.modules = modules
        self.state = state
        self.module_resolver = module_resolver
        self.create_module_policy = create_module_policy
        self.allowed_target = allowed_target
        self.allowed_import = allowed_import or (lambda _: False)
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
        for name in candidates:
            if self.create_module_policy is None:
                syntax.reject("no module creation policy is enrolled")
            root = Path(self.create_module_policy(name))
            if name in sys.modules:
                syntax.reject("new module would shadow an existing source or module")
            parent, _, leaf = name.rpartition(".")
            locations = [root.with_suffix("")]
            if parent not in candidates:
                package = sys.modules.get(parent)
                parent_namespace = (
                    syntax.raw_namespace(package) if isinstance(package, ModuleType) else {}
                )
                if "__path__" not in parent_namespace:
                    syntax.reject("new module needs an already loaded or staged parent package")
                if leaf in parent_namespace:
                    syntax.reject("new module would shadow a parent package attribute")
                paths = parent_namespace["__path__"]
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
        return created

    def _order_changes(self, changes, created):
        order = TopologicalSorter()

        def allowed(name):
            return (
                sys.modules.get(name) is not None
                or name in created
                or name.partition(".")[0] in sys.stdlib_module_names
                or self.allowed_import(name)
            )

        for name, change in changes.items():
            names = set()
            for source, members in change.plan.requested_imports:
                names.add(source)
                loaded = sys.modules.get(source)
                namespace = syntax.raw_namespace(loaded) if loaded is not None else {}
                exports = changes[source].plan.exports if source in changes else ()
                for member in members:
                    child = f"{source}.{member}"
                    if child in changes or (
                        "__path__" in namespace
                        and member not in namespace
                        and member not in exports
                    ):
                        names.add(child)
            if any(not allowed(item) for item in names):
                syntax.reject(
                    "import needs an already loaded or staged module or an allowed source"
                )
            change.imports = frozenset(names)
            dependencies = (names | {name.rpartition(".")[0]}) & changes.keys()
            if not change.creates:
                dependencies.discard(name)
            order.add(name, *sorted(dependencies))
        try:
            return [changes[name] for name in order.static_order()]
        except CycleError as exc:
            raise BoxError("invalid_request", "compound patch imports form a cycle") from exc

    def install(self, patch: PatchSpec):
        return self.install_group(patch.patch_id, (patch,), install_summary(patch.payload()))

    def install_group(
        self, patch_id: str, edits: Iterable[PatchSpec], details: dict
    ) -> tuple[list[Change], list[Installed], dict]:
        if any(entry.patch_id == patch_id for entry in self.stack):
            raise BoxError("conflict", "patch ID is already installed")
        edits = {patch.module: patch for patch in edits}
        created = self._created_modules(
            {name for name, patch in edits.items() if patch.action == "create"}
        )
        modules = {
            name: created[name] if name in created else self.inspect_module(name) for name in edits
        }
        enrolled = (*self.modules.values(), *modules.values())
        changes = self._order_changes(
            {
                name: Change(
                    module,
                    edits[name].source,
                    module.prepare(edits[name], enrolled=enrolled),
                    creates=name in created,
                    structural=not edits[name].targets,
                )
                for name, module in modules.items()
            },
            created,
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
        modules = {id(module): module for module in (*self.modules.values(), *extra)}
        for module in modules.values():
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

    def _namespaces(self, changes):
        modules = {name: module.module for name, module in self.modules.items()}
        for change in changes:
            module = change.module.module
            name = module.__name__
            modules[name] = module
            parent = module.__package__
            if parent in sys.modules:
                modules[parent] = sys.modules[parent]
        return tuple(syntax.raw_namespace(module) for module in modules.values())

    def checkpoint(self, changes: list[Change]):
        try:
            registry = jit.registry()
            namespaces = self._namespaces(changes)
            spaces = (sys.modules, *namespaces)
            if registry is not None:
                spaces = (*spaces, registry)
            containers = ()
            if any(change.structural for change in changes):
                visible = (
                    value
                    for space in namespaces
                    for key, value in space.items()
                    if key != "__builtins__"
                )
                retained = (entry.before for installed in self.stack for entry in installed.undo)
                containers = tuple(_mutable_containers(chain(visible, retained)))
            return Checkpoint(
                changes,
                self.stack,
                self.state.snapshot(),
                tuple((space, space.copy()) for space in spaces),
                registry,
                tuple((value, value.copy()) for value in containers if type(value) is dict),
                tuple((value, _contents(value)) for value in containers if type(value) is not dict),
            )
        except Exception as exc:
            raise BoxError("in_doubt", "could not record request state before mutation") from exc

    def _closure_owners(self, checkpoint):
        return checkpoint.journal.owned_references(
            chain.from_iterable(entry.undo for entry in self.stack),
            (*checkpoint.mappings, *checkpoint.container_mappings),
            checkpoint.containers,
        )

    def _restore(self, checkpoint):
        if checkpoint.closures and not checkpoint.construction_complete:
            checkpoint.journal.undo_to(0)
        try:
            if checkpoint.closures:
                owners = self._closure_owners(checkpoint)
                for closure in checkpoint.closures:
                    closure.restore(Journal(), owners)
        finally:
            checkpoint.journal.undo_to(0)
        self.state.restore(checkpoint.state)
        self.stack = checkpoint.stack
        self.verify(quiescent=True)
        if (
            sys.modules is not checkpoint.mappings[0][0]
            or jit.registry() is not checkpoint.registry
            or any(
                not same_mapping(space, before)
                for space, before in (*checkpoint.mappings, *checkpoint.container_mappings)
            )
        ):
            raise BoxError("in_doubt", "untracked bindings survived reversal")
        _verify_contents(checkpoint.containers)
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

    def _run_source(self, code, namespace, scratch, *, change, journal):
        cold = change.imports - sys.modules.keys()
        modules = sys.modules.copy() if cold else {}
        packages = {
            name: space.copy()
            for name, module in modules.items()
            if isinstance(module, ModuleType)
            and "__path__" in (space := syntax.raw_namespace(module))
        }
        fresh = namespace.copy() if namespace is scratch else None
        registered = jit.registry()
        before = registered.copy() if registered is not None else None
        try:
            exec(code, namespace, scratch)
        finally:
            if fresh is not None:
                journal.track_mapping(namespace, fresh)
            for name in sys.modules.keys() - modules.keys() if cold else ():
                module = sys.modules[name]
                space = syntax.raw_namespace(module) if isinstance(module, ModuleType) else {}
                spec = space.get("__spec__")
                if spec is None or spec.name != name or spec.loader is None:
                    continue
                journal.record_mapping(sys.modules, name, MISSING)
                parent, _, leaf = name.rpartition(".")
                if parent in packages:
                    space = syntax.raw_namespace(modules[parent])
                    if space.get(leaf) is module:
                        journal.record_mapping(space, leaf, packages[parent].get(leaf, MISSING))
            jit.record_registrations(journal, registered, before, namespace, change.plan.additions)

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
        try:
            if len(stack) > len(self.stack):
                for change in changes:
                    module = change.module
                    name = module.module.__name__
                    if not change.creates and name not in self.modules:
                        self._activate(journal, module)
                        journal.mapping(self.modules, name, module)
                stack[-1].closures = checkpoint.closures = tuple(
                    closure
                    for change in changes
                    for compiled in (*change.plan.codes.values(), *change.plan.additions.values())
                    for closure in compiled.reversals
                )
                for closure in checkpoint.closures:
                    closure.arm()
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
                    module.apply(
                        change.plan,
                        change.source,
                        journal,
                        partial(self._run_source, change=change, journal=journal),
                    )
                    journal.attr(module, "source", change.source)
                stack[-1].undo = journal.commit_slice(mark)
                if checkpoint.closures:
                    owners = self._closure_owners(checkpoint)
                    for closure in checkpoint.closures:
                        closure.settle_construction(owners)
                    checkpoint.construction_complete = True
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
                                for name, value in change.module._declarations.items()
                                if name not in change.plan.imports
                                and isinstance(value, (list, dict, set, frozenset))
                            )
                    if entry.closures:
                        owners = self._closure_owners(checkpoint)
                        for closure in entry.closures:
                            closure.restore(journal, owners)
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
            journal.verify_mappings(checkpoint.container_mappings)
            _verify_contents(checkpoint.containers)
            reset_items = list(self.state.reset())
            if tuple(reset_items) != self.state.reset_items:
                raise ValueError("actual reset items do not match the state profile")
            self.verify(quiescent=True)
            proof = {**details, **self._proof(stack=stack), "reset_items": reset_items}
            journal.verify_mappings(checkpoint.mappings)
            if sys.modules is not checkpoint.mappings[0][0]:
                raise BoxError("in_doubt", "sys.modules identity changed")
            if checkpoint.registry is not None and jit.registry() is not checkpoint.registry:
                raise BoxError("in_doubt", "JIT registry identity changed")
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
