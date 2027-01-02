"""Single-participant undo log for the managed Python profile."""

from __future__ import annotations

import builtins
import os
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache, partial
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from importlib.machinery import ExtensionFileLoader, PathFinder, all_suffixes
from itertools import chain
from pathlib import Path
from time import monotonic
from types import ModuleType
from typing import Protocol
from uuid import uuid4, uuid5

from ..patch import PatchSpec, SourceDelta, install_summary, rebuild_sources
from ..protocol import BoxError, encode, source_hash
from . import context_managers, frozen, jit, syntax
from .buffer_repair import BufferRepair
from .dataclass_repair import DataclassRepair
from .field_annotations import publish_annotations
from .journal import MISSING, Journal, walk_containers
from .swap import (
    ManagedModule,
    SourcePlan,
    _has_alias,
    _resolve,
    arm_closures,
    restore_closures,
    validate_method_removals,
    verify_captures,
)
from .witness import HIT_HOOK, ensure_hook, record_hit

_IMPORT_AUDIT_STATE = threading.local()
_IMPORT_AUDIT_LOCK = threading.Lock()
_IMPORT_AUDIT_STATUS: str | None = None
_AUDIT_HANDSHAKE_EVENT = "inferrsi.box.import_audit_ready"
_MAX_ROLLBACK_REASON_CHARS = 256


def _rollback_reason(exc: BaseException) -> str:
    try:
        msg = " ".join(str(exc).split())
    except Exception:
        msg = ""
    if isinstance(exc, BoxError):
        detail = f"{exc.code}: {msg}" if msg and msg != exc.code else exc.code
    else:
        name = type(exc).__name__
        detail = f"{name}: {msg}" if msg else name
    if len(detail) <= _MAX_ROLLBACK_REASON_CHARS:
        return detail
    return f"{detail[: _MAX_ROLLBACK_REASON_CHARS - 3]}..."


def _ensure_import_audit_hook() -> None:
    global _IMPORT_AUDIT_STATUS
    if _IMPORT_AUDIT_STATUS == "ready":
        return
    if _IMPORT_AUDIT_STATUS == "failed":
        raise BoxError("restart_required", "import audit hook could not be activated")
    with _IMPORT_AUDIT_LOCK:
        if _IMPORT_AUDIT_STATUS == "ready":
            return
        if _IMPORT_AUDIT_STATUS == "failed":
            raise BoxError("restart_required", "import audit hook could not be activated")
        token = object()
        confirmed = False

        def hook(event: str, args: tuple) -> None:
            nonlocal confirmed
            if event == "import":
                checkpoint = getattr(_IMPORT_AUDIT_STATE, "checkpoint", None)
                if checkpoint is not None:
                    checkpoint.unverified_cold_imports = True
            elif not confirmed and event == _AUDIT_HANDSHAKE_EVENT and args and args[0] is token:
                confirmed = True

        try:
            sys.addaudithook(hook)
            sys.audit(_AUDIT_HANDSHAKE_EVENT, token)
        except Exception as exc:
            _IMPORT_AUDIT_STATUS = "failed"
            raise BoxError("restart_required", "import audit hook could not be activated") from exc
        if not confirmed:
            _IMPORT_AUDIT_STATUS = "failed"
            raise BoxError("restart_required", "import audit hook could not be activated")
        _IMPORT_AUDIT_STATUS = "ready"


def _path_finder(entry: str, finder_cache: dict[str, object]):
    if entry in finder_cache:
        return finder_cache[entry]
    finder = None
    for hook in sys.path_hooks:
        try:
            finder = hook(entry)
            break
        except ImportError:
            continue
    finder_cache[entry] = finder
    return finder


def _find_spec_in_paths(
    fullname: str, locations: tuple[str, ...] | None, finder_cache: dict[str, object]
) -> tuple[bool, tuple[str, ...] | None]:
    namespace_path: list[str] = []
    entries = sys.path if locations is None else locations
    for entry in entries:
        if not isinstance(entry, str):
            continue
        if entry == "":
            try:
                entry = os.getcwd()
            except OSError:
                continue
        finder = _path_finder(entry, finder_cache)
        if finder is None or not hasattr(finder, "find_spec"):
            continue
        spec = finder.find_spec(fullname)
        if spec is None:
            continue
        if spec.loader is not None:
            sub_locs = spec.submodule_search_locations
            return True, tuple(sub_locs) if sub_locs is not None else None
        if spec.submodule_search_locations:
            namespace_path.extend(spec.submodule_search_locations)
    if namespace_path:
        return True, tuple(namespace_path)
    return False, None


def _static_find_spec(
    fullname: str, locations: tuple[str, ...] | None, finder_cache: dict[str, object]
) -> tuple[bool, tuple[str, ...] | None]:
    search = None if locations is None else list(locations)
    for finder in sys.meta_path:
        if finder is PathFinder:
            found, sub_locs = _find_spec_in_paths(fullname, locations, finder_cache)
            if found:
                return True, sub_locs
            continue
        if not hasattr(finder, "find_spec"):
            continue
        try:
            spec = finder.find_spec(fullname, search)
        except ImportError:
            return False, None
        if spec is not None:
            sub_locs = spec.submodule_search_locations
            return True, tuple(sub_locs) if sub_locs is not None else None
    return False, None


def _package_search_locations(name: str, finder_cache: dict[str, object]) -> tuple[str, ...] | None:
    locations: tuple[str, ...] | None = None
    prefix = ""
    for part in name.split("."):
        prefix = f"{prefix}.{part}" if prefix else part
        if prefix in sys.modules:
            existing = sys.modules[prefix]
            if not isinstance(existing, ModuleType):
                return None
            namespace = syntax.raw_namespace(existing)
            if "__path__" not in namespace:
                return None
            paths = namespace["__path__"]
            is_ns_path = (
                type(paths).__module__ == "_frozen_importlib_external"
                and type(paths).__name__ == "_NamespacePath"
            )
            if not syntax.exact_type(paths, list, tuple) and not is_ns_path:
                syntax.reject("parent import paths cannot be inspected statically")
            items = tuple(paths)
            if not all(isinstance(item, str) for item in items):
                syntax.reject("parent import paths cannot be inspected statically")
            locations = items
            continue
        _, locations = _static_find_spec(prefix, locations, finder_cache)
        if locations is None:
            return None
        if not all(isinstance(item, str) for item in locations):
            syntax.reject("parent import paths cannot be inspected statically")
    return locations


def class_witness(plan):
    changes, _, details = plan
    bindings = []
    for change in changes:
        if change.plan.class_guards or change.plan.field_annotations:
            bindings.append((change.module.module.__name__, {
                "guards": {name: [guard.evidence(), [decision for _, decision in guard.steps]]
                           for name, guard in change.plan.class_guards.items()},
                "annotations": {name: update.evidence()
                                for name, update in change.plan.field_annotations.items()},
            }))
    if bindings:
        proof = {key: details[key] for key in ("class_branches", "annotation_writes")
                 if key in details}
        return sha256(encode((bindings, proof))).hexdigest()
    return None


def _annotation_writes(changes):
    writes = {}
    for change in changes:
        for update in change.plan.field_annotations.values():
            writes.setdefault(change.module.module.__name__, {}).update(update.writes())
    return writes


def _class_branches(changes):
    proofs = {}
    for change in changes:
        plan = change.plan
        for target, witness in plan.class_guards.items():
            _, line, code_hash = plan.guarded[target]
            proofs.setdefault(change.module.module.__name__, {}).setdefault(target, {
                "path": witness.evidence(), "line": line, "code_hash": code_hash,
            })
    return proofs


def _verify_annotation_publication(changes, *, undo):
    seen = set()
    for change in reversed(changes) if undo else changes:
        for update in change.plan.field_annotations.values():
            values = update.parent if undo else update.candidate
            if undo:
                # A stacked field returns to the earliest removed patch's parent.
                values = {name: value for name, value in values.items()
                          if (update.owner, name) not in seen}
                seen.update((update.owner, name) for name in values)
            update.verify_published(values)


def _buffer_repairs(changes):
    return tuple(repair for change in changes for repair, _ in change.plan.buffer_repairs.values())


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
    delta_parent: str | None = None
    frozen: tuple = field(init=False)
    helper_edges: tuple = field(init=False, default=())

    def __post_init__(self):
        self.frozen = self.plan.frozen
        if self.module.allow_frozen_captures and (
            self.plan.enumerated_helpers or self.plan.additions
        ):
            self.helper_edges = tuple(frozen.plan_edges(self.plan))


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
    instances: tuple = ()
    installed_repairs: tuple = ()
    journal: Journal = field(default_factory=Journal)
    closures: tuple = ()
    unverified_cold_imports: bool = False
    annotation_states: tuple = ()
    installed_buffers: tuple[BufferRepair, ...] = ()
    retired_buffers: tuple[BufferRepair, ...] = ()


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
        repair_root=None,
        pristine_field=None,
        auto_bind_modules: bool = False,
        allow_buffer_attachments: bool = False,
    ):
        self.auto_bind_modules = auto_bind_modules
        self.repair_root = repair_root
        self.pristine_field = pristine_field
        self.allow_buffer_attachments = allow_buffer_attachments
        self.modules = modules
        self.state = state
        self.module_resolver = module_resolver
        self.create_module_policy = create_module_policy
        self.allowed_target = allowed_target
        self.allowed_created_target = allowed_target
        self.allowed_import = allowed_import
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
            if self.auto_bind_modules:
                resolved._witness_targets = frozenset()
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
                if not syntax.exact_type(paths, list, tuple) or not all(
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
                    if self.allowed_created_target is None
                    else lambda target, name=name: self.allowed_created_target(name, target)
                ),
            )
            if self.auto_bind_modules:
                created[name]._witness_targets = frozenset()
        return created

    def _order_changes(self, changes, created):
        order = TopologicalSorter()
        finder_cache: dict[str, object] = {}

        def allowed(name):
            return (
                self.allowed_import is None
                or sys.modules.get(name) is not None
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
                locations = None
                if (
                    self.allowed_import is not None
                    and loaded is None
                    and source not in created
                    and members
                    and allowed(source)
                ):
                    locations = _package_search_locations(source, finder_cache)
                for member in members:
                    child = f"{source}.{member}"
                    if (
                        child in changes
                        or (
                            "__path__" in namespace
                            and member not in namespace
                            and member not in exports
                        )
                        or (
                            locations is not None
                            and _static_find_spec(child, locations, finder_cache)[0]
                        )
                    ):
                        names.add(child)
            if self.allowed_import is not None and any(not allowed(item) for item in names):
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
        requested_buffers = any(patch.attach_buffers for patch in edits.values())
        if requested_buffers and self.allow_buffer_attachments is not True:
            syntax.reject("buffer attachments are disabled")
        created = self._created_modules(
            {name for name, patch in edits.items() if patch.action == "create"}
        )
        modules = {
            name: created[name] if name in created else self.inspect_module(name) for name in edits
        }
        parents = {
            name: module.source for name, module in modules.items()
            if module.allow_source_deltas and isinstance(edits[name].source, SourceDelta)
        }
        if any(isinstance(edit.source, SourceDelta) for edit in edits.values()):
            edits = {e.module: e for e in rebuild_sources(edits.values(), parents, worker=True)}
        enrolled = (*self.modules.values(), *modules.values())
        changes = self._order_changes(
            {
                name: Change(
                    module,
                    edits[name].source,
                    module.prepare(
                        edits[name],
                        enrolled=enrolled,
                        repair_root=self.repair_root,
                        pristine_field=self.pristine_field,
                    ),
                    creates=name in created,
                    structural=not edits[name].targets,
                    delta_parent=parents.get(name),
                )
                for name, module in modules.items()
            },
            created,
        )
        if any(change.plan.guarded for change in changes) and any(
            change.creates
            or change.plan.removals
            or change.plan.repairs
            or change.plan.buffer_repairs
            or change.plan.deleted
            or any(key[0] != "definition" or code is not None for key, code in change.plan.units)
            or any(edit.stub is not None for edit in change.plan.codes.values())
            for change in changes
        ):
            syntax.reject("a guarded body edit requires a body-only transaction")
        if requested_buffers and any(
            change.plan.additions or change.plan.removals or change.plan.class_guards
            or change.plan.field_annotations or change.plan.repairs or change.plan.captures
            or any(key[0] != "definition" or code is not None for key, code in change.plan.units)
            or any(code.native is not None or code.stub is not None
                   for code in change.plan.codes.values())
            for change in changes
        ):
            syntax.reject("buffer attachments require an existing Python body-only edit")
        guard_inputs = {item for module in enrolled for item in module.class_guard_inputs}
        if guard_inputs:
            for change in changes:
                writes = change.plan.global_writes | change.plan.codes.keys()
                writes.update(f"{key[1]}.__doc__" for key, _ in change.plan.units
                              if key[0] == "class_doc")
                if any((change.module.module.__name__, name) in guard_inputs for name in writes):
                    syntax.reject("class guard inputs require restart")
        prospective = {name: (module, None, module.source) for name, module in self.modules.items()}
        prospective.update(
            (change.module.module.__name__, (change.module, change.plan, change.source))
            for change in changes
        )
        validate_method_removals(tuple(prospective.values()))
        # No repair may certify a constructor path that another edit is about to change.
        repairs = [
            repair
            for change in chain(changes, *(entry.changes for entry in self.stack))
            for repair, _ in change.plan.repairs.values()
        ]
        if repairs:
            for change in changes:
                plan = change.plan
                globals_changed = plan.global_writes
                if any(r.uses_class_bindings(change.module, globals_changed) for r in repairs):
                    syntax.reject("constructor proof requires stable module bindings")
                for target in (*plan.repairs, *plan.codes, *plan.additions, *plan.removals):
                    top, dot, member = target.partition(".")
                    if dot and top not in plan.classes:
                        cls = _resolve(change.module.module, top)
                        own = plan.repairs.get(target, (None,))[0]
                        if any(r is not own and r.protects(cls, member) for r in repairs):
                            syntax.reject("overlapping edits to a repaired constructor path")
        annotation_writes = _annotation_writes(changes)
        repaired_dataclasses = {
            repair.owner for repair in repairs if isinstance(repair, DataclassRepair)
        }
        if repaired_dataclasses and any(
            update.owner in repaired_dataclasses
            for change in chain(changes, *(entry.changes for entry in self.stack))
            for update in change.plan.field_annotations.values()
        ):
            syntax.reject("annotation updates and tail field repair overlap")
        if annotation_writes:
            details = {**details, "annotation_writes": annotation_writes}
        if self.auto_bind_modules:
            targets = {
                change.module.module.__name__: sorted(change.plan.runtime_targets)
                for change in changes
            }
            if any(not names and module not in annotation_writes
                   for module, names in targets.items()):
                raise BoxError("restart_required", "the edit has no provable execution target")
            details = {
                **details,
                "runtime_targets": targets,
                "first_bindings": sorted(modules.keys() - self.modules.keys() - created.keys()),
            }
        if guards := _class_branches(changes):
            details = {**details, "class_branches": guards}
        stack = [*self.stack, Installed(patch_id, tuple(changes))]
        frozen.verify(changes, self.stack)
        return changes, stack, details

    def uninstall(self, patch_id: str | None) -> tuple[list[Change], list[Installed], dict]:
        keep = next(
            (i for i, entry in enumerate(self.stack) if entry.patch_id == patch_id),
            len(self.stack) - 1 if patch_id is None else -1,
        )
        if keep < 0:
            reason = "patch stack is empty" if patch_id is None else "patch is not installed"
            raise BoxError("unknown_patch", reason)
        removed = list(reversed(self.stack[keep:]))
        changes = [change for entry in removed for change in reversed(entry.changes)]
        details = {"removed_patch_ids": [entry.patch_id for entry in removed]}
        if writes := _annotation_writes(changes):
            details["annotation_writes"] = writes
        if guards := _class_branches(changes):
            details["class_branches"] = guards
        return changes, self.stack[:keep], details

    @staticmethod
    def _require_hook_binding():
        hook = vars(builtins).get(HIT_HOOK, MISSING)
        if hook is not MISSING and hook is not record_hit:
            raise BoxError("binding_mismatch", "witness hook binding changed")
        return hook

    def verify(
        self,
        *,
        quiescent: bool = False,
        extra: Iterable[ManagedModule] = (),
        quiescent_targets=None,
    ) -> None:
        self._require_hook_binding()
        modules = {id(module): module for module in (*self.modules.values(), *extra)}
        for module in modules.values():
            if not module.ephemeral or module.module.__name__ in self.modules:
                module.verify(
                    quiescent=quiescent,
                    quiescent_targets=(None if quiescent_targets is None
                                       else quiescent_targets.get(module, frozenset())),
                )

    def _verify_transaction(self, changes):
        targets = {}
        if not self.auto_bind_modules:
            modules = chain(self.modules.values(), (change.module for change in changes))
            targets = {module: set(module.registered_bindings) for module in modules}
        for change in changes:
            plan = change.plan
            changed_globals = plan.global_writes
            changed_globals.update(
                name for key, _ in plan.units if key[0] == "import" for name in key[1]
            )
            names = targets.setdefault(change.module, set())
            names.update(plan.runtime_targets, plan.removals, plan.repairs, plan.buffer_repairs)
            names.update(
                name for name, binding in change.module.bindings.items()
                if changed_globals & binding.globals.keys()
            )
        self.verify(quiescent=True, extra=targets, quiescent_targets=targets)

    def _verify_branches(self, changes):
        for change in changes:
            branch = change.plan.branch
            if branch is not None:
                if change.module.branch is not branch:
                    raise BoxError("binding_mismatch", "prepared guard evidence changed")
                branch.verify(change.module.module)
            for target, witness in change.plan.class_guards.items():
                if change.module.class_branches.get(target) is not witness:
                    raise BoxError("binding_mismatch", "prepared class guard changed")
                witness.verify(change.module.module, target)

    @staticmethod
    def _verify_captures(changes, proved, *, undo):
        captures = tuple(
            capture for change in changes for name, capture in change.plan.captures.items()
            if not proved or id(change.plan.codes[name].live) not in proved
        )
        verify_captures(captures, undo=undo, changes=changes)

    def verify_plan(self, changes, stack, *, snapshots=()):
        undo = len(stack) < len(self.stack)
        try:
            self._verify_transaction(changes)
            self._verify_branches(changes)
            if undo:
                context_managers.verify_generators(
                    code for change in changes for code in change.plan.contextmanager_codes
                )
            for change in changes:
                for update in change.plan.field_annotations.values():
                    update.verify(undo=undo)
                for repair, _ in change.plan.repairs.values():
                    if undo:
                        repair.verify_uninstall()
                    else:
                        repair.resolve()
            for repair in _buffer_repairs(changes):
                if undo:
                    repair.verify_attached()
                else:
                    repair.verify_install()
            proved = frozen.verify(changes, self.stack, undo=undo, snapshots=snapshots)
            self._verify_captures(changes, proved, undo=undo)
            if not undo:
                for change in changes:
                    if (
                        change.delta_parent is not None
                        and change.module.source != change.delta_parent
                    ):
                        raise BoxError("base_mismatch", "delta parent changed after prepare")
                    if change.plan.retained_imports:
                        change.module.verify_retained_imports(change.plan.retained_imports)
                    for target, expected in change.plan.guarded.items():
                        binding = change.module.bindings[target]
                        if binding.source_identity() != expected:
                            raise BoxError(
                                "binding_mismatch", "prepared guarded definition changed"
                            )
            return proved
        except BoxError as exc:
            if exc.code == "unsafe_point" and any(map(frozen.active, changes)):
                raise BoxError("in_doubt" if undo else "restart_required", str(exc)) from exc
            if (
                exc.code == "binding_mismatch"
                and undo
                and any(
                    change.structural or change.plan.guarded or change.plan.captures
                    or frozen.active(change)
                    or change.plan.field_annotations or change.plan.buffer_repairs
                    or any(change.plan.contextmanager_codes)
                    for change in changes
                )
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
        if not any(module.instrumented for module in self.modules.values()):
            if self._require_hook_binding() is MISSING:
                try:
                    ensure_hook()
                except Exception as exc:
                    raise BoxError(
                        "in_doubt", "could not record request state before mutation"
                    ) from exc
        try:
            registry = jit.registry()
            namespaces = self._namespaces(changes)
            spaces = (sys.modules, *namespaces, *(() if registry is None else (registry,)))
            containers, instances = (), []
            if any(change.structural for change in changes):
                visible = (v for s in namespaces for k, v in s.items() if k != "__builtins__")
                retained = (entry.before for installed in self.stack for entry in installed.undo)
                # Sample live attribute dicts too: commit and reversal must both leave them intact.
                containers = tuple(
                    value
                    for value, _ in walk_containers(chain(visible, retained), instances=instances)
                    if syntax.exact_type(value, dict, list, set)
                )
            return Checkpoint(
                changes,
                self.stack,
                self.state.snapshot(),
                tuple((space, space.copy()) for space in spaces),
                registry,
                tuple((value, value.copy()) for value in containers if type(value) is dict),
                tuple((value, tuple(value)) for value in containers if type(value) is not dict),
                instances,
                annotation_states=tuple(
                    (update, *update.snapshot())
                    for change in changes for update in change.plan.field_annotations.values()
                ),
            )
        except Exception as exc:
            raise BoxError("in_doubt", "could not record request state before mutation") from exc

    def _owned_references(self, checkpoint):
        return checkpoint.journal.owned_references(
            chain.from_iterable(entry.undo for entry in self.stack),
            (*checkpoint.mappings, *checkpoint.container_mappings),
            (*checkpoint.containers, *((obj, ()) for obj, _, _ in checkpoint.instances)),
        )

    def _verify_constructor_ownership(self, change, checkpoint):
        for target, (repair, _) in change.plan.repairs.items():
            if isinstance(repair, DataclassRepair):
                repair.verify_ownership(self._owned_references(checkpoint))
                continue
            if not repair.adding_init:
                continue
            function = syntax.raw_namespace(repair.owner).get("__init__", MISSING)
            if function is MISSING:
                continue
            # The class slot is journaled. A completed enrollment also holds value and function.
            binding = change.module.bindings.get(target)
            internal = 2  # This local and the getrefcount argument.
            if binding is not None:
                internal += (binding.value is function) + (binding.function is function)
            owners = self._owned_references(checkpoint)
            if owners.escaped(id(function), sys.getrefcount(function) - internal):
                raise BoxError("in_doubt", "added constructor escaped")

    def _restore_closures(self, closures, checkpoint, journal, changes, proved):
        if proved:
            closures = tuple(item for item in closures if id(item.code) not in proved)
        owners = cache(lambda: self._owned_references(checkpoint))
        restore_closures(closures, journal, owners, changes=changes)

    def _restore(self, checkpoint):
        mutated = bool(checkpoint.journal.mark())
        checkpoint.retired_buffers = ()
        proved = ()
        try:
            if mutated:
                proved = frozen.verify(
                    checkpoint.changes, checkpoint.stack, undo=True,
                    journal=checkpoint.journal, snapshots=checkpoint.instances,
                )
                context_managers.verify_generators(
                    code for change in checkpoint.changes
                    for code in change.plan.contextmanager_codes
                )
            if checkpoint.installed_repairs:
                for change in checkpoint.changes:
                    self._verify_constructor_ownership(change, checkpoint)
            for repair in checkpoint.installed_repairs:
                repair.revert(Journal(), existing=False)
            if mutated and checkpoint.closures:
                self._verify_captures(checkpoint.changes, proved, undo=True)
            self._restore_closures(
                checkpoint.closures, checkpoint, Journal(), checkpoint.changes, proved
            )
        finally:
            checkpoint.journal.undo_to(0)
        if checkpoint.unverified_cold_imports:
            raise BoxError(
                "in_doubt",
                "failed install attempted cold imports whose side effects cannot be verified",
            )
        if mutated:
            self._verify_branches(checkpoint.changes)
        self.state.restore(checkpoint.state)
        self.stack = checkpoint.stack
        self._verify_transaction(checkpoint.changes)
        for update, values, cached in checkpoint.annotation_states:
            update.verify_published(values, cached)
        checkpoint.journal.verify_mappings(checkpoint.mappings)
        checkpoint.journal.verify_mappings(checkpoint.container_mappings, ordered=True)
        if (
            sys.modules is not checkpoint.mappings[0][0]
            or jit.registry() is not checkpoint.registry
        ):
            raise BoxError("in_doubt", "untracked bindings survived reversal")
        checkpoint.journal.verify_live(checkpoint.containers, checkpoint.instances, jit.JitSnapshot)
        if self.state.snapshot() != checkpoint.state:
            raise BoxError("in_doubt", "request state reversal did not verify")

    def _proof(self, extra=(), *, stack=None):
        modules = {**{module.module.__name__: module for module in extra}, **self.modules}
        return {
            "bindings": {
                name: {
                    target: item.describe() for target, item in module.registered_bindings.items()
                }
                for name, module in modules.items()
            },
            "source_hashes": {name: source_hash(module.source) for name, module in modules.items()},
            "structure_hashes": {name: module.fingerprint() for name, module in modules.items()},
            "patch_stack": [entry.patch_id for entry in (self.stack if stack is None else stack)],
        }

    def _reverse_proof(self, checkpoint, reason):
        # Older clients expect the base proof of dynamically resolved edits after rejection.
        extra = [change.module for change in checkpoint.changes if not change.creates]
        self._verify_transaction(checkpoint.changes)
        return {**self._proof(extra), "reason": reason, "restored_request_state": True}

    def reverse(self, checkpoint) -> dict:
        try:
            self._restore(checkpoint)
            for repair in checkpoint.installed_buffers:
                repair.verify_released()
            return self._reverse_proof(checkpoint, "group commit reversed")
        except BaseException as exc:
            raise BoxError("in_doubt", "could not verify group reversal") from exc

    def _run_source(self, code, namespace, scratch, *, change, journal, checkpoint=None):
        track_imports = bool(change.imports)
        modules = sys.modules.copy() if track_imports else {}
        packages = {
            name: space.copy()
            for name, module in modules.items()
            if isinstance(module, ModuleType)
            and "__path__" in (space := syntax.raw_namespace(module))
        }
        fresh = namespace.copy() if namespace is scratch else None
        registered = jit.registry() if (change.plan.additions or track_imports) else None
        before = registered.copy() if registered is not None else None
        prev_checkpoint = getattr(_IMPORT_AUDIT_STATE, "checkpoint", None)
        if checkpoint is not None and self.allowed_import is None:
            _ensure_import_audit_hook()
            _IMPORT_AUDIT_STATE.checkpoint = checkpoint
        try:
            exec(code, namespace, scratch)
        finally:
            _IMPORT_AUDIT_STATE.checkpoint = prev_checkpoint
            if fresh is not None:
                journal.track_mapping(namespace, fresh)
            imported_spaces = []
            import_mark = journal.mark()
            for name in sorted(sys.modules.keys() - modules.keys()) if track_imports else ():
                module = sys.modules[name]
                if not isinstance(module, ModuleType):
                    continue
                space = syntax.raw_namespace(module)
                spec = space.get("__spec__")
                is_namespace = (
                    spec is not None
                    and spec.loader is None
                    and spec.origin is None
                    and spec.submodule_search_locations is not None
                )
                if spec is None or spec.name != name or (spec.loader is None and not is_namespace):
                    continue
                if checkpoint is not None and (
                    self.allowed_import is None
                    or isinstance(spec.loader, ExtensionFileLoader)
                    or (
                        isinstance(spec.loader, type)
                        and issubclass(spec.loader, ExtensionFileLoader)
                    )
                ):
                    checkpoint.unverified_cold_imports = True
                imported_spaces.append(space)
                journal.record_mapping(sys.modules, name, MISSING)
                parent, _, leaf = name.rpartition(".")
                if parent in packages:
                    parent_space = syntax.raw_namespace(modules[parent])
                    if parent_space.get(leaf) is module:
                        journal.record_mapping(
                            parent_space, leaf, packages[parent].get(leaf, MISSING)
                        )
            if imported_spaces and registered is not None and before is not None:
                jit.record_imported_registrations(journal, registered, before, imported_spaces)
            if journal.mark() > import_mark:
                journal.checkpoint_only(import_mark)
            if change.plan.additions:
                jit.record_registrations(
                    journal, registered, before, namespace, change.plan.additions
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

    def _reconcile_jit_scopes(self, journal, prior_scopes):
        for module in self.modules.values():
            for binding in module.bindings.values():
                if binding.kernel is not None and binding.jit_scope is not None:
                    updated = jit.reconcile_scope(
                        journal, binding, prior_scope=prior_scopes.get(id(binding))
                    )
                    if updated is not None and updated is not binding.jit_scope:
                        journal.attr(binding, "jit_scope", updated)
                        journal.attr(binding, "jit_user_hooks", jit.user_hooks(updated))

    def execute(
        self,
        changes: list[Change],
        stack: list[Installed],
        details: dict,
        deadline: float,
        *,
        checkpoint=None,
    ) -> tuple[str, dict]:
        owns_checkpoint = checkpoint is None
        checkpoint = checkpoint or self.checkpoint(changes)
        journal = checkpoint.journal
        proved = self.verify_plan(changes, stack, snapshots=checkpoint.instances)
        if monotonic() >= deadline:
            raise BoxError("deadline_exceeded", "command expired before mutation")
        if len(stack) > len(self.stack) and self.allowed_import is None:
            _ensure_import_audit_hook()
        rolled_back = False
        try:
            if len(stack) > len(self.stack):
                checkpoint.installed_repairs = tuple(
                    repair for change in changes for repair, _ in change.plan.repairs.values()
                )
                checkpoint.installed_buffers = _buffer_repairs(changes)
                mark = journal.mark()
                for change in changes:
                    module = change.module
                    name = module.module.__name__
                    if not change.creates and name not in self.modules:
                        self._activate(journal, module)
                        journal.mapping(self.modules, name, module)
                stack[-1].closures = checkpoint.closures = tuple(
                    chain.from_iterable(change.plan.reversals for change in changes)
                )
                arm_closures(changes)
                if not self.auto_bind_modules:
                    # Legacy lazy registrations outlive the installed patch.
                    mark = journal.mark()
                prior_jit_scopes = {
                    id(binding): binding.jit_scope
                    for module in self.modules.values()
                    for binding in module.bindings.values()
                    if binding.jit_scope is not None
                }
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
                        partial(
                            self._run_source,
                            change=change,
                            journal=journal,
                            checkpoint=checkpoint,
                        ),
                    )
                    if module._witness_targets is not None:
                        targets = (module._witness_targets | change.plan.runtime_targets) - set(
                            change.plan.removals
                        )
                        journal.attr(module, "_witness_targets", frozenset(targets))
                    journal.attr(module, "source", change.source)
                self._reconcile_jit_scopes(journal, prior_jit_scopes)
                publish_annotations(
                    [update for change in changes
                     for update in change.plan.field_annotations.values()],
                    journal,
                )
                counts = {
                    f"{change.module.module.__name__}:{target}": repair.counts
                    for change in changes
                    for target, (repair, _) in change.plan.repairs.items()
                }
                if counts:
                    details = {**details, "instance_repairs": counts}
                if checkpoint.installed_buffers:
                    details = {
                        **details,
                        "buffer_attachments": {
                            f"{change.module.module.__name__}:{target}": repair.counts
                            for change in changes
                            for target, (repair, _) in change.plan.buffer_repairs.items()
                        },
                    }
                stack[-1].undo = journal.commit_slice(mark)
            elif len(stack) < len(self.stack):
                for entry in reversed(self.stack[len(stack) :]):
                    retired, exports = set(), set()
                    for change in entry.changes:
                        module = change.module.module
                        self._verify_constructor_ownership(change, checkpoint)
                        definitions = {
                            id(_resolve(module, name))
                            for name in (*change.plan.additions, *change.plan.classes)
                        }
                        retired.update(definitions)
                        if change.creates:
                            exports.update(definitions)
                            exports.add(id(module))
                            exports.update(
                                id(value)
                                for name, value in change.module._declarations.items()
                                if name not in change.plan.imports
                                and isinstance(value, (list, dict, set, frozenset))
                            )
                    self._restore_closures(
                        entry.closures, checkpoint, journal, entry.changes, proved
                    )
                    for change in reversed(entry.changes):
                        for update in change.plan.field_annotations.values():
                            update.invalidate(journal)
                        for repair, _ in change.plan.repairs.values():
                            repair.revert(journal, existing=True)
                        for repair, _ in change.plan.buffer_repairs.values():
                            repair.revert(journal)
                    journal.revert(entry.undo)
                    if retired and any(
                        module.retains_definition(retired) for module in self.modules.values()
                    ):
                        raise BoxError("in_doubt", "retired definitions escaped the transaction")
                    if exports and _has_alias(exports):
                        raise BoxError("in_doubt", "created module exports escaped the transaction")
                checkpoint.retired_buffers = _buffer_repairs(changes)
            journal.verify_mappings(checkpoint.container_mappings, ordered=True)
            journal.verify_live(checkpoint.containers, checkpoint.instances, jit.JitSnapshot)
            reset_items = list(self.state.reset())
            if tuple(reset_items) != self.state.reset_items:
                raise ValueError("actual reset items do not match the state profile")
            self._verify_transaction(changes)
            self._verify_branches(changes)
            for repair in checkpoint.installed_buffers:
                repair.verify_attached()
            _verify_annotation_publication(changes, undo=len(stack) < len(self.stack))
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
                proof = self._reverse_proof(checkpoint, _rollback_reason(exc))
            except BaseException as restore_exc:
                raise BoxError("in_doubt", "could not verify reversal") from restore_exc
            if not isinstance(exc, Exception):
                raise
            rolled_back = True
        if rolled_back:
            # The failing frame can retain a staged tensor in its traceback until the
            # exception handler exits. Verify lifetime after the journal and frame let go.
            for repair in checkpoint.installed_buffers:
                repair.verify_released()
            return "rolled_back", proof
        self.stack = stack
        if owns_checkpoint and checkpoint.retired_buffers:
            retired = checkpoint.retired_buffers
            del journal, checkpoint
            for repair in retired:
                repair.verify_released()
        return "ok", proof
