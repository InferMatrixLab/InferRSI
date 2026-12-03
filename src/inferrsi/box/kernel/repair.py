"""Reversible additions to the instance dictionaries owned by a participant."""

from __future__ import annotations

import ast
import builtins
import marshal
import sys
from collections import OrderedDict, deque
from copy import copy, deepcopy
from types import FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType
from weakref import ref

from ..protocol import BoxError
from . import syntax
from .journal import MISSING, Slot


def _mro(cls):
    return type.__dict__["__mro__"].__get__(cls)


def _dict_descriptor(cls):
    return next(
        (s["__dict__"] for s in map(syntax.raw_namespace, _mro(cls)) if "__dict__" in s), None
    )


def _instance_dict(obj):
    getter = _dict_descriptor(type(obj))
    if type(getter) in (GetSetDescriptorType, MemberDescriptorType):
        state = getter.__get__(obj)
        if type(state) is dict:
            return state
    return None


def _instances(root, owner):
    """Walk Python storage from the enrolled worker root without calling object hooks."""
    seen = set()
    pending = [root]
    while pending:
        obj = pending.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        kind = type(obj)
        if any(cls is owner for cls in _mro(kind)):
            if kind is not owner:
                syntax.reject("repair of a class with live derived instances requires restart")
            yield obj
        if kind in (dict, OrderedDict):
            pending.extend(obj.keys())
            pending.extend(obj.values())
        elif kind in (list, tuple, set, frozenset, deque):
            pending.extend(obj)
        elif not any(
            base is type or base is ModuleType or base is FunctionType for base in _mro(kind)
        ):
            # Read Python slots through their built-in storage descriptors.
            for cls in _mro(kind):
                space = syntax.raw_namespace(cls)
                if "__slots__" in space:
                    for name, descriptor in space.items():
                        if type(descriptor) is MemberDescriptorType and name not in (
                            "__dict__",
                            "__weakref__",
                        ):
                            try:
                                pending.append(descriptor.__get__(obj))
                            except AttributeError:
                                pass  # An uninitialized slot holds no instance.
            state = _instance_dict(obj)
            if state is not None:
                pending.extend(state.values())


def _added_fields(before, after):
    """Keep all original statements in order; isolate new top-level self.field writes."""
    if before.decorator_list or after.decorator_list:
        syntax.reject("instance repair requires a plain constructor")
    args = after.args.posonlyargs + after.args.args
    if not args:
        syntax.reject("instance repair requires a self parameter")
    receiver = args[0].arg
    if any(
        isinstance(node, ast.Name)
        and node.id == receiver
        and isinstance(node.ctx, (ast.Store, ast.Del))
        for node in ast.walk(after)
    ):
        syntax.reject("constructor rebinds its instance argument")
    # Additional optional keyword-only parameters preserve existing calls.
    old, new = before.args, copy(after.args)
    count = len(old.kwonlyargs)
    if any(item is None for item in new.kw_defaults[count:]):
        syntax.reject("new constructor parameters need defaults")
    new.kwonlyargs, new.kw_defaults = new.kwonlyargs[:count], new.kw_defaults[:count]
    if syntax.shape(old) != syntax.shape(new) or syntax.shape(before.returns) != syntax.shape(
        after.returns
    ):
        syntax.reject("incompatible constructor signature")
    original = iter(before.body)
    current = next(original, None)
    added = {}
    may_return = False
    for stmt in after.body:
        if current is not None and syntax.shape(stmt) == syntax.shape(current):
            if added:
                writes = {
                    id(node.value)
                    for node in ast.walk(stmt)
                    if isinstance(node, ast.Attribute)
                    and isinstance(node.ctx, ast.Store)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == receiver
                }
                if any(
                    isinstance(node, ast.Name)
                    and (node.id == receiver and id(node) not in writes or node.id == "super")
                    for node in ast.walk(stmt)
                ):
                    syntax.reject("remaining constructor code may depend on newly installed fields")
            may_return |= any(isinstance(node, ast.Return) for node in ast.walk(stmt))
            current = next(original, None)
            continue
        if may_return:
            syntax.reject("a return can bypass the new constructor field")
        target = (
            stmt.targets[0]
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            else stmt.target
            if isinstance(stmt, ast.AnnAssign)
            else None
        )
        if (
            not isinstance(target, ast.Attribute)
            or not isinstance(target.value, ast.Name)
            or target.value.id != receiver
            or target.attr.startswith("__")
            or target.attr in added
            or stmt.value is None
        ):
            syntax.reject("constructor repair only adds direct instance field assignments")
        added[target.attr] = stmt
    if current is not None or not added:
        syntax.reject("constructor repair must preserve all existing statements")
    new_targets = {
        id(stmt.targets[0] if isinstance(stmt, ast.Assign) else stmt.target)
        for stmt in added.values()
    }
    for child in ast.walk(after):
        if (
            isinstance(child, ast.Attribute)
            and child.attr in added
            and isinstance(child.value, ast.Name)
            and child.value.id == receiver
            and id(child) not in new_targets
        ):
            syntax.reject("a repaired field is used elsewhere in the constructor")
    return receiver, added


def _literal(node, function, code, declared):
    if isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in ("list", "tuple", "dict", "set", "frozenset")
            or node.args
            or node.keywords
            or node.func.id in declared
            or node.func.id in function.__globals__
            or function.__builtins__.get(node.func.id) is not getattr(builtins, node.func.id)
            or node.func.id in (*code.co_varnames, *code.co_freevars)
        ):
            syntax.reject("a computed field needs an explicit repair")
        return getattr(builtins, node.func.id)()
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError):
        syntax.reject("a computed field needs an explicit repair")


def _torch_setter(cls):
    module = sys.modules.get("torch.nn.modules.module")
    if module is None:
        return None
    base = vars(module).get("Module")
    if base is not None and any(parent is base for parent in _mro(cls)):
        return base
    return None


def _setter(cls):
    # A custom setter can transform values, populate registries, or make writes observable.
    # nn.Module delegates ordinary Python fields to object.__setattr__ after registry checks.
    setter = next(
        s["__setattr__"] for s in map(syntax.raw_namespace, _mro(cls)) if "__setattr__" in s
    )
    if setter is object.__setattr__:
        return None
    base = _torch_setter(cls)
    if base is None or setter is not vars(base).get("__setattr__"):
        syntax.reject("custom instance field storage requires restart")
    return base


def _state(obj, name, value, module_type):
    state = _instance_dict(obj)
    if state is None or any(name in syntax.raw_namespace(cls) for cls in _mro(type(obj))):
        syntax.reject("repair needs an ordinary, unshadowed instance field")
    if module_type is not None:
        tensor_type = vars(sys.modules["torch"])["Tensor"]
        registries = (state.get(key, {}) for key in ("_modules", "_buffers", "_parameters"))
        if any(
            type(registry) not in (dict, OrderedDict) or name in registry for registry in registries
        ) or isinstance(value, (module_type, tensor_type)):
            syntax.reject("module, parameter or tensor registration requires restart")
    return state


def _snapshot(value):
    # Literal data has no application-level equality hooks. Format 2 does not encode
    # incidental reference sharing when another consumer begins retaining a value.
    try:
        return marshal.dumps(value, 2)
    except (ValueError, TypeError, RecursionError):
        raise BoxError("in_doubt", "a repaired default contains unsupported state") from None


class InstanceRepair:
    """The constructor hook observes future writes; the transaction owns every reversal."""

    def __init__(self, cls, function, before, after, rules, root, *, code, declared):
        if root is None:
            syntax.reject("participant has no enrolled instance root")
        self.owner, self.function, self.root = cls, function, root
        if not type.__dict__["__weakrefoffset__"].__get__(cls) or not type.__dict__[
            "__dictoffset__"
        ].__get__(cls):
            syntax.reject("instance repair requires weak references and an attribute dictionary")
        getter = _dict_descriptor(cls)
        if type(getter) not in (MemberDescriptorType, GetSetDescriptorType):
            syntax.reject("custom attribute dictionary requires restart")
        self.module_type = _setter(cls)
        lookup = next(
            space["__getattribute__"]
            for space in map(syntax.raw_namespace, _mro(cls))
            if "__getattribute__" in space
        )
        if lookup is not object.__getattribute__:
            syntax.reject("custom instance field lookup requires restart")
        self.receiver, self.statements = _added_fields(before, after)
        if any(
            name in syntax.raw_namespace(base) for base in _mro(cls) for name in self.statements
        ):
            syntax.reject("repair needs an unshadowed instance field")
        if rules.keys() - self.statements.keys():
            syntax.reject("explicit repair names a field outside the constructor change")
        self.rules = rules
        self.defaults = {
            name: _literal(stmt.value, function, code, declared)
            for name, stmt in self.statements.items()
            if name not in rules
        }
        self.hook_name = f"__inferrsi_box_repair_{before.name}_{cls.__name__}__"
        if self.hook_name in function.__globals__ or any(
            isinstance(node, ast.Name) and node.id == self.hook_name for node in ast.walk(after)
        ):
            syntax.reject("constructor repair hook is already bound")
        self.code = function.__code__
        self.new_instances = {}
        self.counts = {}

    def instrument(self):
        for name, stmt in self.statements.items():
            stmt.value = ast.copy_location(
                ast.Call(
                    ast.Name(self.hook_name, ast.Load()),
                    [ast.Name(self.receiver, ast.Load()), ast.Constant(name), stmt.value],
                    [],
                ),
                stmt.value,
            )
        for stmt in self.statements.values():
            ast.fix_missing_locations(stmt)

    def _value(self, obj, name):
        if name in self.defaults:
            return deepcopy(self.defaults[name])
        rule = self.rules[name]
        if "value" in rule:
            return rule["value"]
        first, *parts = rule["from"].split(".")
        obj = obj if first == "instance" else self.root
        for part in parts:
            state = obj if type(obj) in (dict, OrderedDict) else _instance_dict(obj)
            if state is None or part not in state:
                syntax.reject("repair source field is unavailable on this participant")
            obj = state[part]
        return obj

    def resolve(self, *, applying=False):
        if self.function.__code__ is not self.code:
            raise BoxError("binding_mismatch", "constructor changed after prepare")
        if any(
            frame.f_code is self.code
            for stack in sys._current_frames().values()
            for frame in _frames(stack)
        ):
            raise BoxError("unsafe_point", "constructor has an active frame")
        writes = []
        matched = 0
        for obj in _instances(self.root, self.owner):
            matched += 1
            for name in self.statements:
                value = self._value(obj, name)
                state = _state(obj, name, value, self.module_type)
                if name in self.defaults and name in state:
                    continue
                writes.append((obj, name, value))
        if applying:
            self.counts = {"instances": matched, "field_writes": len(writes)}
        return writes

    def apply_field(self, journal, obj, name, value):
        state = _state(obj, name, value, self.module_type)
        weak = ref(obj)
        initial = _snapshot(value) if name in self.defaults else None

        def read(mapping, field):
            live = weak()
            if live is not None and _instance_dict(live) is not mapping:
                raise BoxError("in_doubt", "a repaired instance replaced its attribute dictionary")
            item = mapping.get(field, MISSING)
            if item is value and initial is not None and _snapshot(item) != initial:
                raise BoxError("in_doubt", "a repaired default holds live state")
            return item

        def put(mapping, field, item):
            if item is MISSING:
                mapping.pop(field, None)
            else:
                mapping[field] = item

        journal.set(Slot(state, name, read, put), value)

    def record(self, obj, name, value):
        # Invoked just before the candidate's native STORE_ATTR. A weak owner
        # lets ordinary short-lived instances disappear between transactions.
        state = _state(obj, name, value, self.module_type)
        key = id(obj)
        if key not in self.new_instances:
            self.new_instances[key] = (ref(obj, lambda _: self.new_instances.pop(key, None)), {})
        fields = self.new_instances[key][1]
        before = fields[name][0] if name in fields else state.get(name, MISSING)
        initial = _snapshot(value) if name in self.defaults else None
        fields[name] = (before, value, id(state), initial)
        return value

    def revert_new(self, journal):
        for weak, fields in tuple(self.new_instances.values()):
            obj = weak()
            if obj is not None:
                for name, (before, after, dictionary_id, initial) in fields.items():
                    state = _instance_dict(obj)
                    if (
                        id(state) != dictionary_id
                        or state.get(name, MISSING) is not after
                        or initial is not None
                        and _snapshot(after) != initial
                    ):
                        raise BoxError(
                            "in_doubt", "a constructed instance changed its repaired binding"
                        )
                    journal.mapping(state, name, before)


def _frames(frame):
    while frame is not None:
        yield frame
        frame = frame.f_back
