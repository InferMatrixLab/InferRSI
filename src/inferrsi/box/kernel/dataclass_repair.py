"""Hot-install tail defaults on an enrolled, ordinary dataclass."""

import ast
import builtins
import dataclasses
import gc
import sys
from collections import ChainMap
from copy import copy
from functools import wraps
from inspect import signature
from types import FunctionType, GenericAlias, ModuleType, UnionType
from weakref import ref

from ..protocol import BoxError
from . import syntax
from .journal import MISSING, instance_dict, same_mapping
from .repair import InstanceFieldHistory, _frames, _instances, _snapshot

_GENERATED = ("__init__", "__eq__", "__repr__")
_METADATA = ("__annotations__", "__dataclass_fields__", "__match_args__", "__doc__")
_CUSTOM_LAYOUT = {
    "__slots__",
    "__new__",
    "__post_init__",
    "__getattribute__",
    "__getattr__",
    "__setattr__",
    "__delattr__",
}
_LAYOUT = _CUSTOM_LAYOUT | {"__dict__", "__weakref__", "__hash__", "__dataclass_params__"}


def _reference(node, names):
    if isinstance(node, ast.Name):
        return names.get(node.id, MISSING)
    if isinstance(node, ast.Attribute):
        module = _reference(node.value, names)
        if type(module) is ModuleType:
            return vars(module).get(node.attr, MISSING)
    return MISSING


def _annotation(node, names):
    if isinstance(node, ast.Constant) and (node.value is None or type(node.value) is str):
        return node.value
    if isinstance(node, ast.Tuple):
        return tuple(_annotation(item, names) for item in node.elts)
    if isinstance(node, ast.Subscript):
        origin = _reference(node.value, names)
        if any(origin is kind for kind in (dict, list, set, frozenset, tuple, type)):
            return GenericAlias(origin, _annotation(node.slice, names))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left, right = (_annotation(item, names) for item in (node.left, node.right))
        if (left is not None or right is not None) and all(
            value is None or syntax.exact_type(value, type, GenericAlias, UnionType)
            for value in (left, right)
        ):
            return (type(None) if left is None else left) | right
    if type(value := _reference(node, names)) is type:
        return value
    syntax.reject("dataclass repair cannot evaluate a dynamic annotation")


def _snapshot_members(space):
    return {name: value.copy() for name, value in space.items() if type(value) is dict}


def _generated_state(members):
    return tuple(
        (fn.__code__, fn.__defaults__, fn.__kwdefaults__) for fn in map(members.get, _GENERATED)
    )


def _plain_default(value):
    if value is dataclasses.MISSING or syntax.exact_type(
        value, type(None), bool, int, float, complex, str, bytes
    ):
        return True
    return syntax.exact_type(value, tuple, frozenset) and all(map(_plain_default, value))


def _plain_annotation(value):
    if value is None or value is Ellipsis or syntax.exact_type(value, type, str):
        return True
    if type(value) is GenericAlias and type(value.__origin__) is not type:
        return False
    return syntax.exact_type(value, GenericAlias, UnionType) and all(
        map(_plain_annotation, value.__args__)
    )


def verify_generated_idle(owner, functions):
    codes = {id(code) for code, _, _ in functions}
    if any(
        id(frame.f_code) in codes
        and type(frame.f_locals.get(frame.f_code.co_varnames[0])) is owner
        for top in sys._current_frames().values()
        for frame in _frames(top)
    ):
        raise BoxError("unsafe_point", "dataclass has an active generated method")


class DataclassRepair(InstanceFieldHistory):
    """Track generated class bindings and instance defaults as one repair."""

    adding_init = False

    def __init__(self, cls, module, before, after, added, root, imports, *, deferred_annotations):
        self.owner, self.module, self.root = cls, module, root
        if root is None:
            syntax.reject("participant has no enrolled instance root")
        self.owners = {}
        self.hook_name = "__inferrsi_box_dataclass_fields__"
        self.counts = {}
        space = syntax.raw_namespace(cls)
        self._verify_layout(space)
        annotation_nodes = [node for node in before.body if isinstance(node, ast.AnnAssign)]
        original = space.get("__dataclass_fields__")
        annotations = space.get("__annotations__", {})
        if (
            type(original) is not dict
            or type(annotations) is not dict
            or any(type(name) is not str for name in (*original, *annotations))
            or any(not node.simple for node in annotation_nodes)
            or tuple(original) != tuple(node.target.id for node in annotation_nodes)
            or tuple(original) != tuple(annotations)
            or any(
                type(f) is not dataclasses.Field
                or type(f.name) is not str
                or f.name != name
                or f.type is not annotations[name]
                or f.init is not True
                or f.kw_only is not False
                or type(f.repr) is not bool
                or type(f.compare) is not bool
                or (f.hash is not None and type(f.hash) is not bool)
                or not _plain_default(f.default)
                or not _plain_annotation(f.type)
                for name, f in original.items()
            )
            or tuple(f.name for f in dataclasses.fields(cls)) != tuple(original)
            or space.get("__hash__", MISSING) is not None
        ):
            syntax.reject("live dataclass fields do not match the plain source class")

        self.decorator = syntax.dataclass_decorator(after)
        self.added = added
        self.deferred_annotations = deferred_annotations
        self.imports = {
            name: dataclasses if member is None else vars(dataclasses)[member]
            for name, (source, member) in imports.items()
            if source == "dataclasses" and member in (None, "dataclass", "field")
        }
        self.inputs = self._inputs(space)
        self.dependencies = {
            node.id
            for tree in (self.decorator, *added)
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
        }
        self.defaults = {}
        suffix = []
        for node, annotation in zip(added, self.inputs, strict=True):
            name = node.target.id
            if name in original or name in self.defaults or name in space or hasattr(object, name):
                syntax.reject("dataclass repair needs a missing ordinary field")
            factory = dict if isinstance(node.value, ast.Call) else None
            self.defaults[name] = factory
            suffix.append(
                (name, annotation, dataclasses.field(default_factory=dict) if factory else None)
            )

        def build(fields, node):
            try:
                return dataclasses.make_dataclass(
                    cls.__name__,
                    fields,
                    namespace={
                        "__module__": module.__name__,
                        "__doc__": syntax.docstring(node.body),
                    },
                )
            except (TypeError, ValueError) as exc:
                raise BoxError("restart_required", "invalid dataclass field layout") from exc

        prefix = [(name, item.type, copy(item)) for name, item in original.items()]
        baseline = vars(build(prefix, before))
        match_args = space.get("__match_args__")
        if (
            type(match_args) is not tuple
            or any(type(name) is not str for name in match_args)
            or match_args != tuple(original)
            or any(
                type(space.get(name)) is not FunctionType
                or space[name].__code__ != baseline[name].__code__
                for name in _GENERATED
            )
        ):
            syntax.reject("custom or unverified dataclass methods require restart")
        live_init, cold_init = space["__init__"], baseline["__init__"]
        if (
            live_init.__kwdefaults__ is not None
            or len(live_init.__defaults__ or ()) != len(cold_init.__defaults__ or ())
            or any(
                a is not b
                for a, b in zip(
                    live_init.__defaults__ or (), cold_init.__defaults__ or (), strict=True
                )
            )
            or any(
                a.cell_contents is not b.cell_contents
                for a, b in zip(
                    live_init.__closure__ or (), cold_init.__closure__ or (), strict=True
                )
            )
        ):
            syntax.reject("live dataclass constructor defaults differ from the registered fields")
        self.previous = {
            name: space.get(name, MISSING) for name in (*_METADATA, *_GENERATED, *self.defaults)
        }
        self.old_maps = _snapshot_members(self.previous)
        self.old_functions = _generated_state(self.previous)
        model = build(
            [(name, item.type, copy(item)) for name, item in original.items()] + suffix, after
        )
        if tuple(f.name for f in dataclasses.fields(model)) != (*original, *self.defaults):
            syntax.reject("dataclass repair requires ordinary appended fields")
        self.members = {name: vars(model).get(name, MISSING) for name in self.previous}
        self.members["__dataclass_fields__"].update(original)
        for name in _GENERATED:
            delattr(model, name)
        generated = self.members["__init__"]
        original_count = len(original)
        # A discarded plan must release the old methods without waiting for cyclic GC.
        repair_ref = ref(self)

        @wraps(generated)
        def init(obj, *args, **kwargs):
            repair = repair_ref()
            if (
                repair is None
                or type(obj) is not cls
                or syntax.raw_namespace(cls).get("__init__") is not repair.members["__init__"]
            ):
                syntax.reject("dataclass constructor has an unverified receiver or lifetime")
            generated(obj, *args, **kwargs)
            state = instance_dict(obj)
            history = repair._history(obj, state, None)
            for index, (name, factory) in enumerate(repair.defaults.items(), original_count):
                value = state[name]
                if name in history.constructed:
                    previous = history.constructed[name][0]
                elif name in history.existing:
                    previous = history.existing[name][1]
                else:
                    previous = MISSING
                defaulted = (value is None and factory is None) or (
                    factory is dict and name not in kwargs and index >= len(args)
                )
                history.constructed[name] = (
                    previous,
                    value,
                    _snapshot(value) if defaulted else MISSING,
                )

        init.__signature__ = signature(generated)
        del init.__wrapped__
        self.members["__init__"] = init
        self.new_maps = _snapshot_members(self.members)
        self.new_functions = _generated_state(self.members)

    def _inputs(self, space):
        namespace = syntax.raw_namespace(self.module)
        builtin_names = namespace.get("__builtins__", builtins)
        if type(builtin_names) is ModuleType:
            builtin_names = vars(builtin_names)
        if type(builtin_names) is not dict:
            syntax.reject("dataclass repair needs ordinary builtin bindings")
        factories = ChainMap(space, self.imports, namespace, builtin_names)
        if (
            _reference(self.decorator, ChainMap(namespace, builtin_names))
            is not dataclasses.dataclass
        ):
            syntax.reject("dataclass decorator must be the standard library decorator")
        annotations = []
        for node in self.added:
            if isinstance(node.value, ast.Call) and (
                _reference(node.value.func, factories) is not dataclasses.field
                or factories.get("dict") is not dict
            ):
                syntax.reject("dataclass factory must be the builtin dict")
            annotations.append(
                ast.unparse(node.annotation)
                if self.deferred_annotations
                else _annotation(node.annotation, factories)
            )
        return annotations

    def _verify_layout(self, space):
        cls = self.owner
        if (
            type(cls) is not type
            or cls.__bases__ != (object,)
            or cls.__subclasses__()
            or syntax.raw_namespace(self.module).get(cls.__name__) is not cls
            or _CUSTOM_LAYOUT & space.keys()
        ):
            syntax.reject("dataclass repair requires an ordinary class without subclasses")

    def _verify_members(self, members, maps, functions):
        space = syntax.raw_namespace(self.owner)
        self._verify_layout(space)
        if any(space.get(name, MISSING) is not value for name, value in members.items()) or any(
            not same_mapping(space[name], old) for name, old in maps.items()
        ):
            syntax.reject("dataclass bindings changed since staging")
        if any(
            a is not b
            for old, current in zip(functions, _generated_state(members), strict=True)
            for a, b in zip(old, current, strict=True)
        ):
            syntax.reject("a generated dataclass method changed since staging")
        verify_generated_idle(self.owner, functions)

    def _live(self):
        objects = gc.get_objects()
        # A freeze can hide the class and its live instances from the census.
        if gc.get_freeze_count() and not any(obj is self.owner for obj in objects):
            syntax.reject("cannot verify dataclass instances in a frozen heap")
        return {id(obj) for obj in objects if type(obj) is self.owner}

    def resolve(self, *, applying=False):
        self._verify_members(self.previous, self.old_maps, self.old_functions)
        # The class, the plan and the getrefcount argument are the only owners before install.
        if any(sys.getrefcount(self.previous[name]) > 3 for name in _GENERATED):
            syntax.reject("a generated dataclass method is retained outside the class")
        if self._inputs(syntax.raw_namespace(self.owner)) != self.inputs:
            syntax.reject("dataclass field inputs changed after prepare")
        instances = list(_instances(self.root, self.owner))
        if {id(obj) for obj in instances} != self._live():
            syntax.reject("participant cannot account for every live dataclass instance")
        writes = []
        for obj in instances:
            state = instance_dict(obj)
            if state is None or any(name in state for name in (*self.defaults, self.hook_name)):
                syntax.reject("dataclass field or repair metadata is already bound")
            writes.extend(
                (obj, name, dict() if factory is dict else None)
                for name, factory in self.defaults.items()
            )
        if applying:
            self.counts = {"instances": len(instances), "field_writes": len(writes)}
        return writes

    def apply_field(self, journal, obj, name, value):
        state = instance_dict(obj)
        self._history(obj, state, journal).existing[name] = MISSING, value, _snapshot(value)
        journal.mapping(state, name, value)

    def publish(self, journal):
        for name, value in self.members.items():
            if self.previous[name] is not value:
                journal.member(self.owner, name, value)

    def verify_imports(self):
        namespace = syntax.raw_namespace(self.module)
        if any(namespace.get(name) is not value for name, value in self.imports.items()):
            raise BoxError(
                "binding_mismatch", "dataclass library import changed during installation"
            )

    def verify_uninstall(self):
        try:
            self._verify_members(self.members, self.new_maps, self.new_functions)
            if any(
                not same_mapping(self.previous[name], old) for name, old in self.old_maps.items()
            ):
                syntax.reject("the previous dataclass field metadata was changed")
            if self._live() != {
                key for key, (weak, _) in self.owners.items() if weak() is not None
            }:
                syntax.reject("a dataclass instance escaped the repair ledger")
        except BoxError as exc:
            if exc.code == "unsafe_point":
                raise
            raise BoxError("in_doubt", "cannot prove dataclass reversal") from exc

    def verify_ownership(self, owners):
        space = syntax.raw_namespace(self.owner)
        for name in _GENERATED:
            value = self.members[name]
            # Exclude the plan, this local and the getrefcount argument.
            if space.get(name) is value and owners.escaped(id(value), sys.getrefcount(value) - 3):
                raise BoxError("in_doubt", "a generated dataclass method escaped the transaction")

    def protects(self, cls, member):
        return cls is self.owner and member in self.previous.keys() | _LAYOUT

    def uses_class_bindings(self, module, changes):
        if module.module is not self.module:
            return False
        if syntax.raw_namespace(self.owner).get("__init__") is self.previous["__init__"]:
            changes = changes - self.imports.keys()
        return bool(self.dependencies & changes)
