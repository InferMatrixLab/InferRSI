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
from .journal import MISSING, container_members, slot_members


def _mro(cls):
    return type.__dict__["__mro__"].__get__(cls)


def _dict_descriptor(cls):
    return next(
        (s["__dict__"] for s in map(syntax.raw_namespace, _mro(cls)) if "__dict__" in s), None
    )


def _instance_storage(obj):
    getter = _dict_descriptor(type(obj))
    if syntax.exact_type(getter, GetSetDescriptorType, MemberDescriptorType):
        state = getter.__get__(obj)
        if issubclass(type(state), dict):
            return state
    return None


def _instance_dict(obj):
    # Only write dictionaries with the standard binding semantics.
    state = _instance_storage(obj)
    return state if type(state) is dict else None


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
        if kind is _FieldHistory:
            continue
        if any(cls is owner for cls in _mro(kind)):
            if kind is not owner:
                syntax.reject("repair of a class with live derived instances requires restart")
            yield obj
        # Read built-in storage directly. A subclass may redefine its public
        # iterator, and its own dictionary or slots can hold additional layers.
        children = container_members(obj)
        if children is not None:
            pending.extend(children)
        if syntax.exact_type(obj, dict, list, tuple, set, frozenset, deque) or any(
            base is type or base is ModuleType or base is FunctionType for base in _mro(kind)
        ):
            continue
        pending.extend(slot_members(obj))
        state = _instance_storage(obj)
        if state is not None:
            pending.append(state)


def _check_keyword_prefix(before, receiver, cls):
    # A new parameter is present even when omitted by the caller. Calls and
    # descriptors can inspect this frame, and **kwargs used to receive its name.
    if before.args.kwarg or _setter(cls) is not None:
        syntax.reject("new constructor keywords need ordinary unambiguous field storage")
    arguments = {
        arg.arg for arg in (*before.args.posonlyargs, *before.args.args, *before.args.kwonlyargs)
    }
    for stmt in before.body:
        if isinstance(stmt, ast.Pass) or syntax.docstring([stmt]) is not None:
            continue
        target = (
            stmt.targets[0] if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 else None
        )
        if not (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == receiver
            and not target.attr.startswith("__")
            and all(target.attr not in syntax.raw_namespace(base) for base in _mro(cls))
            and (
                isinstance(stmt.value, ast.Constant)
                or isinstance(stmt.value, ast.Name)
                and stmt.value.id in arguments
            )
        ):
            syntax.reject(
                "new constructor keywords need a prefix of plain argument or literal stores"
            )


def added_keyword_stub(before, after):
    """Evaluate only newly introduced defaults and annotations at commit."""
    stub = copy(after)
    count = len(before.args.kwonlyargs)
    stub.args = ast.arguments(
        posonlyargs=[],
        args=[],
        vararg=None,
        kwonlyargs=after.args.kwonlyargs[count:],
        kw_defaults=after.args.kw_defaults[count:],
        kwarg=None,
        defaults=[],
    )
    stub.returns = None
    return stub


def _added_fields(before, after, cls):
    """Require the original constructor as a prefix, followed by direct field writes."""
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
    if new.kwonlyargs[count:]:
        _check_keyword_prefix(before, receiver, cls)
    new.kwonlyargs, new.kw_defaults = new.kwonlyargs[:count], new.kw_defaults[:count]
    if syntax.shape(old) != syntax.shape(new) or syntax.shape(before.returns) != syntax.shape(
        after.returns
    ):
        syntax.reject("incompatible constructor signature")
    original_length = len(before.body)
    if len(after.body) <= original_length or any(
        syntax.shape(original) != syntax.shape(candidate)
        for original, candidate in zip(before.body, after.body)
    ):
        syntax.reject("append repaired fields after all original constructor statements")
    if any(isinstance(node, ast.Return) for stmt in before.body for node in ast.walk(stmt)):
        syntax.reject("a return can bypass the new constructor field")
    added = {}
    for stmt in after.body[original_length:]:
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
        if any(
            isinstance(node, (ast.NamedExpr, ast.Lambda, ast.comprehension))
            for node in ast.walk(stmt)
        ):
            syntax.reject("a repaired field expression must preserve constructor local bindings")
        added[target.attr] = stmt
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
    for call in (child for child in ast.walk(node) if isinstance(child, ast.Call)):
        if (
            not isinstance(call.func, ast.Name)
            or call.func.id not in ("list", "tuple", "dict", "set", "frozenset")
            or call.args
            or call.keywords
            or call.func.id in declared
            or call.func.id in function.__globals__
            or function.__builtins__.get(call.func.id) is not getattr(builtins, call.func.id)
            or call.func.id in (*code.co_varnames, *code.co_freevars, *code.co_cellvars)
        ):
            syntax.reject("a computed field needs an explicit repair")
    if isinstance(node, ast.Call):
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
            not syntax.exact_type(registry, dict, OrderedDict) or name in registry
            for registry in registries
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


class _FieldHistory:
    """Undo values share the owner's lifetime, even when a value points back to it."""

    __slots__ = ("state", "existing", "constructed", "__weakref__")

    def __init__(self, state):
        self.state = state
        self.existing = {}
        self.constructed = {}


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
        if not syntax.exact_type(getter, MemberDescriptorType, GetSetDescriptorType):
            syntax.reject("custom attribute dictionary requires restart")
        self.module_type = _setter(cls)
        lookup = next(
            space["__getattribute__"]
            for space in map(syntax.raw_namespace, _mro(cls))
            if "__getattribute__" in space
        )
        if lookup is not object.__getattribute__:
            syntax.reject("custom instance field lookup requires restart")
        self.receiver, self.statements = _added_fields(before, after, cls)
        self.after = after
        self.prefix_length = len(before.body)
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
        self.owners = {}
        self.counts = {}

    def instrument(self):
        guard = ast.copy_location(
            ast.Expr(
                ast.Call(
                    ast.Name(self.hook_name, ast.Load()),
                    [ast.Name(self.receiver, ast.Load())],
                    [],
                )
            ),
            self.after.body[self.prefix_length],
        )
        for name, stmt in self.statements.items():
            stmt.value = ast.copy_location(
                ast.Call(
                    ast.Name(self.hook_name, ast.Load()),
                    [ast.Name(self.receiver, ast.Load()), ast.Constant(name), stmt.value],
                    [],
                ),
                stmt.value,
            )
        self.after.body.insert(self.prefix_length, guard)
        ast.fix_missing_locations(guard)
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
            state = obj if issubclass(type(obj), dict) else _instance_storage(obj)
            obj = MISSING if state is None else dict.get(state, part, MISSING)
            if obj is MISSING:
                syntax.reject("repair source field is unavailable on this participant")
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
                if self.hook_name in state:
                    syntax.reject("instance repair metadata is already bound")
                if name in self.defaults and name in state:
                    continue
                writes.append((obj, name, value))
        if applying:
            self.counts = {"instances": matched, "field_writes": len(writes)}
        return writes

    def _history(self, obj, state, journal):
        key = id(obj)
        registered = self.owners.get(key)
        if registered is not None:
            history = registered[1]()
            if (
                registered[0]() is not obj
                or history is None
                or (history.state is not state or state.get(self.hook_name) is not history)
            ):
                raise BoxError("in_doubt", "instance repair metadata changed")
            return history
        if self.hook_name in state:
            raise BoxError("in_doubt", "instance repair metadata is already bound")
        history = _FieldHistory(state)
        if journal is None:
            state[self.hook_name] = history
        else:
            journal.mapping(state, self.hook_name, history)

        def expired(weak):
            current = self.owners.get(key)
            if current is not None and current[0] is weak:
                del self.owners[key]

        self.owners[key] = (ref(obj, expired), ref(history))
        return history

    def _remember(self, fields, state, name, value):
        previous = fields[name][0] if name in fields else state.get(name, MISSING)
        initial = _snapshot(value) if name in self.defaults else None
        fields[name] = (previous, value, initial)

    def apply_field(self, journal, obj, name, value):
        state = _state(obj, name, value, self.module_type)
        history = self._history(obj, state, journal)
        self._remember(history.existing, state, name, value)
        journal.mapping(state, name, value)

    def record(self, obj, name=MISSING, value=MISSING):
        # The constructor's following STORE_ATTR uses native field semantics.
        if type(obj) is not self.owner:
            syntax.reject("repair of a class with live derived instances requires restart")
        if name is MISSING:
            return None
        state = _state(obj, name, value, self.module_type)
        history = self._history(obj, state, None)
        self._remember(history.constructed, state, name, value)
        return value

    def revert(self, journal, *, existing):
        for weak, history_ref in tuple(self.owners.values()):
            obj = weak()
            if obj is None:
                continue
            if type(obj) is not self.owner:
                raise BoxError("in_doubt", "repaired instance changed its class")
            state = _instance_dict(obj)
            history = history_ref()
            if (
                history is None
                or history.state is not state
                or state.get(self.hook_name) is not history
            ):
                raise BoxError("in_doubt", "instance repair metadata changed")
            for group in (history.constructed, history.existing):
                for name, (before, after, initial) in reversed(group.items()):
                    if state.get(name, MISSING) is not after or (
                        initial is not None and _snapshot(after) != initial
                    ):
                        raise BoxError("in_doubt", "an instance changed its repaired binding")
                    # A failed install still owns its original physical journal. Validate
                    # those writes here and let that journal restore their previous bindings.
                    if group is history.constructed or existing:
                        journal.mapping(state, name, before)
            if existing or not history.existing:
                journal.mapping(state, self.hook_name, MISSING)


def _frames(frame):
    while frame is not None:
        yield frame
        frame = frame.f_back
