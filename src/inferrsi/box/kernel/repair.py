"""Reversible field repairs on the instance dictionaries owned by a participant."""

from __future__ import annotations

import ast
import dis
import marshal
import sys
from collections import OrderedDict, deque
from copy import copy, deepcopy
from itertools import chain
from types import CodeType, FunctionType, GetSetDescriptorType, MemberDescriptorType, ModuleType
from weakref import WeakKeyDictionary, ref

from ..protocol import BoxError
from . import syntax
from .journal import MISSING, container_members, slot_members

_FACTORIES = {factory.__name__: factory for factory in (list, tuple, dict, set, frozenset)}


def _builtin_factory(function, name):
    return name not in function.__globals__ and function.__builtins__.get(name) is _FACTORIES[name]


def _stable_literal(value):
    # A cold constructor can share constants across fields, functions and instances.
    if type(value) is dict:
        return all(_stable_literal(k) and _stable_literal(v) for k, v in value.items())
    if type(value) in (list, set):
        return all(_stable_literal(item) for item in value)
    if type(value) is frozenset:
        return not value
    if type(value) in (str, bytes):
        return compile(repr(value), "<repair literal>", "eval").co_consts[0] is value
    return marshal.loads(_snapshot(value)) is value


def _compiled_numbers(value):
    if type(value) is CodeType:
        value = value.co_consts
    if type(value) in (tuple, frozenset):
        for item in value:
            yield from _compiled_numbers(item)
    elif type(value) in (int, float):
        yield _snapshot(value)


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


def _target(stmt):
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return stmt.targets[0]
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return stmt.target
    return None


def _field(node, receiver):
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == receiver
        and not node.attr.startswith("__")
    ):
        return node.attr
    return None


def _check_independent(statements, receiver, cls, fields, function, code, declared):
    """Admit only ordinary stores whose evaluation cannot observe a repaired field."""
    spaces = tuple(map(syntax.raw_namespace, _mro(cls)))
    if _setter(cls) is not None:
        syntax.reject("downstream constructor field storage can invoke application hooks")

    def ordinary(node):
        name = _field(node, receiver)
        return name and name not in fields and all(name not in space for space in spaces)

    def value(node):
        if isinstance(node, ast.Name) and node.id in code.co_varnames and node.id != receiver:
            return
        if ordinary(node) and all("__getattr__" not in space for space in spaces):
            return
        _literal(node, function, code, declared)

    def independent(stmt):
        if isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        ):
            return
        if isinstance(stmt, ast.If):
            # Testing an arbitrary argument directly can call its __bool__ or __len__.
            cond = stmt.test
            if isinstance(cond, ast.Compare) and all(
                isinstance(op, (ast.Is, ast.IsNot)) for op in cond.ops
            ):
                for operand in (cond.left, *cond.comparators):
                    value(operand)
            else:
                _literal(cond, function, code, declared)
            for child in (*stmt.body, *stmt.orelse):
                independent(child)
            return
        target = _target(stmt)
        if ordinary(target) or (
            isinstance(target, ast.Name) and target.id in code.co_varnames and target.id != receiver
        ):
            value(stmt.value)
            return
        syntax.reject("downstream constructor statements may observe a repaired field")

    for stmt in statements:
        independent(stmt)


def _added_fields(before, after, cls, function, code, declared, rules, thin_keywords):
    """Align top-level field edits while preserving every other constructor statement."""
    if before.decorator_list or after.decorator_list:
        syntax.reject("instance repair requires a plain constructor")
    args = after.args.posonlyargs + after.args.args
    if not args:
        syntax.reject("instance repair requires a self parameter")
    receiver = args[0].arg
    if any(
        op.argval == receiver
        and op.opname in {"STORE_FAST", "DELETE_FAST", "STORE_DEREF", "DELETE_DEREF"}
        for op in dis.get_instructions(code)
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
    if syntax.docstring(before.body) != syntax.docstring(after.body):
        syntax.reject("constructor repair must preserve the original docstring")

    changed, replaced, insertions, downstream = {}, {}, {}, []
    i = 0
    can_return = False
    for stmt in after.body:
        original = before.body[i] if i < len(before.body) else None
        if original is not None and syntax.shape(original) == syntax.shape(stmt):
            i += 1
            can_return |= any(isinstance(node, ast.Return) for node in ast.walk(stmt))
            if changed:
                downstream.append(stmt)
            continue

        name = _field(_target(stmt), receiver)
        if not name or name in changed:
            syntax.reject("constructor repair requires unique direct instance field assignments")
        if can_return:
            syntax.reject("a return can bypass the repaired constructor field")
        if any(
            isinstance(node, (ast.NamedExpr, ast.Lambda, ast.comprehension))
            for node in ast.walk(stmt)
        ):
            syntax.reject("a repaired field expression must preserve constructor local bindings")
        if _field(_target(original), receiver) == name:
            previous = copy(stmt)
            previous.value = original.value
            if syntax.shape(previous) != syntax.shape(original):
                syntax.reject("field replacement must preserve the target and annotation")
            replaced[name] = original.value
            i += 1
        elif original is not None:
            insertions[name] = i
        changed[name] = stmt

    if i != len(before.body) or not changed:
        syntax.reject("constructor repair must preserve all original statements in order")
    targets = {_target(stmt) for stmt in changed.values()}
    if any(_field(node, receiver) in changed and node not in targets for node in ast.walk(after)):
        syntax.reject("a repaired field is used elsewhere in the constructor")

    strict_added = {}
    if insertions:
        # A hidden earlier write would make a later store an invalid insertion-order anchor.
        if any("__new__" in syntax.raw_namespace(base) for base in _mro(cls) if base is not object):
            syntax.reject("field insertion order needs ordinary instance allocation")
        _check_independent(before.body, receiver, cls, (), function, code, declared)
        field_order = [_field(_target(stmt), receiver) for stmt in before.body]
        writes = [
            node.attr
            for stmt in before.body
            for node in ast.walk(stmt)
            if _field(node, receiver) and isinstance(node.ctx, ast.Store)
        ]
        top_level = [name for name in field_order if name]
        if len(writes) != len(set(writes)) or writes != top_level:
            syntax.reject("field insertion order needs unique unconditional field stores")
        strict_added = {
            name: tuple(field for field in field_order[index:] if field)
            for name, index in insertions.items()
        }

    numeric_literals = {}
    if insertions or replaced or thin_keywords is not None:
        _check_independent(downstream, receiver, cls, changed, function, code, declared)
        new_keywords = (
            thin_keywords
            if thin_keywords is not None
            else {
                arg.arg: default
                for arg, default in zip(
                    after.args.kwonlyargs[count:], after.args.kw_defaults[count:]
                )
            }
        )
        for name, stmt in changed.items():
            # The old tail-only protocol permits an explicit migration from a worker-owned
            # reference. A new position also needs proof of what cold construction computes.
            expr = stmt.value
            if isinstance(expr, ast.Name) and expr.id in new_keywords and name in rules:
                expr = new_keywords[expr.id]
            initial = _literal(expr, function, code, declared)
            if name in rules and (
                "value" not in rules[name]
                or type(rules[name]["value"]) is not type(initial)
                or _snapshot(rules[name]["value"]) != _snapshot(initial)
            ):
                syntax.reject("explicit repair must reproduce the candidate constructor value")
            if (
                not _stable_literal(initial)
                or name in rules
                and initial is not rules[name]["value"]
            ):
                if expr is not stmt.value or type(initial) not in (int, float):
                    syntax.reject("cannot preserve the candidate's shared literal identity")
                numeric_literals[name] = initial
    return receiver, changed, replaced, strict_added, numeric_literals


def _literal(node, function, code, declared):
    for call in (child for child in ast.walk(node) if isinstance(child, ast.Call)):
        if (
            not isinstance(call.func, ast.Name)
            or call.func.id not in _FACTORIES
            or call.args
            or call.keywords
            or call.func.id in declared
            or not _builtin_factory(function, call.func.id)
            or call.func.id in (*code.co_varnames, *code.co_freevars, *code.co_cellvars)
        ):
            syntax.reject("a computed field needs an explicit repair")
    if isinstance(node, ast.Call):
        return _FACTORIES[node.func.id]()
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

    __slots__ = ("state", "owner_type", "existing", "constructed", "__weakref__")

    def __init__(self, state, owner_type):
        self.state = state
        self.owner_type = owner_type
        self.existing = {}
        self.constructed = {}


class InstanceRepair:
    """The constructor hook observes future writes; the transaction owns every reversal."""

    def __init__(
        self,
        cls,
        function,
        before,
        after,
        rules,
        root,
        *,
        code,
        declared,
        pristine_field,
        thin_keywords,
        namespace,
        modules,
        baseline_init,
        verify_parent=None,
    ):
        if root is None:
            syntax.reject("participant has no enrolled instance root")
        self.owner, self.function, self.root = cls, function, root
        self.adding_init = thin_keywords is not None
        self.modules = modules
        self.verify_parent = verify_parent
        self.parent_init = baseline_init, function, function.__code__
        self.derived = WeakKeyDictionary()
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
        # Resolve candidate factories in the class's module even for an inherited initializer.
        scope = FunctionType(_literal.__code__, namespace) if self.adding_init else function
        self.scope = scope
        self.receiver, self.statements, replaced, self.anchors, self.numeric_literals = (
            _added_fields(before, after, cls, scope, code, declared, rules, thin_keywords)
        )
        self.after = after
        self.inherited_fields = {
            field for node in ast.walk(after) if (field := _field(node, self.receiver))
        }
        self.pristine_field = pristine_field
        self.layout_names = self.inherited_fields | {
            "__dict__",
            "__new__",
            "__getattr__",
            "__getattribute__",
            "__setattr__",
        }
        self.layout = self._layout()
        self.original_order = tuple(
            name for stmt in before.body if (name := _field(_target(stmt), self.receiver))
        )
        self.old_defaults = {}
        for name, expr in replaced.items():
            old = _literal(expr, function, function.__code__, declared)
            if not (
                syntax.exact_type(old, int, bool, float, str, bytes, type(None))
                or syntax.exact_type(old, tuple, frozenset)
                and not old
            ):
                syntax.reject("cannot establish ownership of the previous constructor default")
            # A newly constructed object's parent binding may be a shared code constant.
            self.old_defaults[name] = next(
                (
                    c
                    for c in function.__code__.co_consts
                    if type(c) is type(old) and _snapshot(c) == _snapshot(old)
                ),
                old,
            )
        if any(
            name in syntax.raw_namespace(base) for base in _mro(cls) for name in self.statements
        ):
            syntax.reject("repair needs an unshadowed instance field")
        if rules.keys() - self.statements.keys():
            syntax.reject("explicit repair names a field outside the constructor change")
        self.rules = rules
        self.defaults = {
            name: _literal(stmt.value, scope, code, declared)
            for name, stmt in self.statements.items()
            if name not in rules
        }
        checked = (
            (before, after)
            if self.anchors or replaced
            else (self.statements[name].value for name in self.defaults)
        )
        self.factories = {
            node.func.id
            for tree in checked
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FACTORIES
            and _builtin_factory(scope, node.func.id)
        }
        self.hook_name = f"__inferrsi_box_repair_{before.name}_{cls.__name__}__"
        if self.hook_name in namespace or any(
            isinstance(node, ast.Name) and node.id == self.hook_name for node in ast.walk(after)
        ):
            syntax.reject("constructor repair hook is already bound")
        self.code = function.__code__
        self.owners = {}
        self.counts = {}

    def bind_numbers(self, parent, live):
        # An old field can still reference any constant interned in the parent compilation.
        old_numbers = set(_compiled_numbers(parent))
        for field, number in self.numeric_literals.items():
            key = _snapshot(number)
            matches = [c for c in live.co_consts if type(c) is type(number) and _snapshot(c) == key]
            if key in old_numbers or len(matches) != 1:
                syntax.reject("cannot preserve the candidate's shared literal identity")
            self.defaults[field] = matches[0]

    def _layout(self):
        spaces = tuple(map(syntax.raw_namespace, _mro(self.owner)))
        return {
            name: next((s[name] for s in spaces if name in s), MISSING)
            for name in self.layout_names
        }

    def instrument(self):
        instrumented = {id(stmt) for stmt in self.statements.values()}
        first = min(i for i, stmt in enumerate(self.after.body) if id(stmt) in instrumented)
        guard = ast.copy_location(
            ast.Expr(
                ast.Call(
                    ast.Name(self.hook_name, ast.Load()),
                    [ast.Name(self.receiver, ast.Load())],
                    [],
                )
            ),
            self.after.body[first],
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
        self.after.body.insert(first, guard)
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

    def _check_previous(self, obj, state, name):
        if name in self.old_defaults:
            old = self.old_defaults[name]
            current = state.get(name, MISSING)
            if (
                type(current) is not type(old)
                or syntax.exact_type(old, tuple, frozenset)
                and len(current) != 0
                or _snapshot(current) != _snapshot(old)
            ):
                syntax.reject("instance field differs from the previous constructor default")
            # Only the participant can attest to writes before Box attached to this object.
            try:
                pristine = self.pristine_field is not None and self.pristine_field(obj, name)
            except Exception:
                syntax.reject("participant cannot verify the instance field history")
            if pristine is not True:
                syntax.reject("instance field lacks a pristine history since construction")
        elif name in self.anchors or self.adding_init or type(obj) is not self.owner:
            if name in state or any(type(key) is not str for key in state):
                syntax.reject("constructor insertion requires a missing ordinary field")
            keys = tuple(key for key in state if key not in self.anchors and key != self.hook_name)
            prefix, suffix = self._derived_order(type(obj))
            if name in self.anchors:
                order = prefix + self.original_order
                if keys[: len(order)] != order:
                    syntax.reject("the original constructor field order has changed")
            if tuple(key for key in keys if key in suffix) != suffix:
                syntax.reject("the downstream subclass field order has changed")

    def _verify_derived(self, kind):
        from .repair_subclasses import verify_subclass

        self.derived[kind] = verify_subclass(
            kind,
            self.owner,
            self.statements,
            self.modules,
            inherited_fields=self.inherited_fields,
            parent_init=self.parent_init,
            adding_init=self.adding_init,
        )

    def _derived_order(self, kind):
        if kind is self.owner:
            return (), ()
        if (
            type(kind) is not type
            or kind not in self.derived
            or not any(base is self.owner for base in _mro(kind))
        ):
            syntax.reject("constructor called on an uncertified receiver")
        return self.derived[kind]

    def protects(self, cls, member):
        if (
            member != "__init__"
            and member not in self.layout_names
            and not any(member in pre or member in post for pre, post in self.derived.values())
        ):
            return False
        return any(base is self.owner for base in _mro(cls)) or any(
            base is cls for kind in (self.owner, *self.derived) for base in _mro(kind)
        )

    def uses_class_bindings(self, module, changes):
        if not changes or not self.derived and not self.adding_init:
            return False
        enrolled = {id(weak()) for weak, _ in module.repair_classes.values()}
        bases = {id(base): base for kind in (self.owner, *self.derived) for base in _mro(kind)}
        if enrolled.isdisjoint(bases):
            return False
        if module.branch or changes.intersection({"super", *self.factories}):
            return True
        namespace = syntax.raw_namespace(module.module)
        for name in changes:
            value = namespace.get(name)
            if id(value) in bases or type(value) is ModuleType:
                return True
        return any(
            type(fn := syntax.raw_namespace(base).get("__init__")) is FunctionType
            and fn.__globals__ is namespace
            and changes.intersection(fn.__code__.co_names)
            for base in bases.values()
        )

    def quiescent(self):
        for stack in sys._current_frames().values():
            for frame in _frames(stack):
                code = frame.f_code
                if code is self.code:
                    raise BoxError("unsafe_point", "constructor has an active frame")
                if code.co_name != "__init__" or not code.co_argcount:
                    continue
                obj = frame.f_locals.get(code.co_varnames[0])
                path = _mro(type(obj))
                if any(base is self.owner for base in path) and any(
                    type(fn := syntax.raw_namespace(base).get("__init__")) is FunctionType
                    and fn.__code__ is code
                    for base in path
                ):
                    raise BoxError("unsafe_point", "derived constructor has an active frame")

    def resolve(self, *, applying=False):
        if any(self.layout[name] is not value for name, value in self._layout().items()):
            syntax.reject("constructor field lookup changed after prepare")
        if (
            not self.adding_init
            and syntax.raw_namespace(self.owner).get("__init__") is not self.function
        ):
            syntax.reject("constructor binding changed after prepare")
        if any(not _builtin_factory(self.scope, name) for name in self.factories):
            syntax.reject("a constructor field factory changed after prepare")
        self.quiescent()
        self.derived.clear()
        # The installed constructor also serves types without instances in the worker root.
        pending = type.__subclasses__(self.owner)
        while pending:
            kind = pending.pop()
            if type(kind) is not type or kind not in self.derived:
                self._verify_derived(kind)
                pending.extend(type.__subclasses__(kind))
        if self.verify_parent is not None:
            self.verify_parent()
        if self.function.__code__ is not self.code:
            raise BoxError("binding_mismatch", "constructor changed after prepare")
        writes = []
        matched = 0
        for obj in _instances(self.root, self.owner):
            self._derived_order(type(obj))
            matched += 1
            for name in self.statements:
                value = self._value(obj, name)
                state = _state(obj, name, value, self.module_type)
                if self.hook_name in state:
                    syntax.reject("instance repair metadata is already bound")
                self._check_previous(obj, state, name)
                if name in self.defaults and name not in self.old_defaults and name in state:
                    continue
                writes.append((obj, name, value))
        if applying:
            self.counts = {"instances": matched, "field_writes": len(writes)}
        return writes

    def verify_uninstall(self):
        self.quiescent()
        tracked = []
        for weak, history_ref in tuple(self.owners.values()):
            obj = weak()
            if obj is None:
                continue
            history = history_ref()
            if history is None:
                raise BoxError("in_doubt", "instance repair metadata changed")
            if type(obj) is not history.owner_type:
                raise BoxError("in_doubt", "repaired instance changed its class")
            tracked.append(obj)
        try:
            if self.adding_init:
                inherited = next(
                    syntax.raw_namespace(base)["__init__"]
                    for base in _mro(self.owner)[1:]
                    if "__init__" in syntax.raw_namespace(base)
                )
                if inherited is not self.function or self.function.__code__ is not self.code:
                    syntax.reject("inherited constructor changed during repair")
            checked = set()
            for obj in chain(_instances(self.root, self.owner), tracked):
                kind = type(obj)
                if kind is not self.owner and id(kind) not in checked:
                    self._verify_derived(kind)
                    checked.add(id(kind))
        except BoxError as exc:
            raise BoxError(
                "in_doubt", "cannot prove the live constructor path on uninstall"
            ) from exc

    def _history(self, obj, state, journal):
        key = id(obj)
        registered = self.owners.get(key)
        if registered is not None:
            history = registered[1]()
            if (
                registered[0]() is not obj
                or history is None
                or history.owner_type is not type(obj)
                or (history.state is not state or state.get(self.hook_name) is not history)
            ):
                raise BoxError("in_doubt", "instance repair metadata changed")
            return history
        if self.hook_name in state:
            raise BoxError("in_doubt", "instance repair metadata is already bound")
        history = _FieldHistory(state, type(obj))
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

    def _remember(self, fields, state, name, value, *, installed_fields=None):
        if name in fields:
            previous = fields[name][0]
        elif installed_fields is not None and name in self.old_defaults:
            # A rerun on a migrated instance unwinds before its original migration does.
            if name in installed_fields:
                previous = installed_fields[name][1]
            else:
                old = self.old_defaults[name]
                previous = frozenset() if type(old) is frozenset else old
        else:
            previous = state.get(name, MISSING)
        initial = _snapshot(value) if name in self.defaults else None
        fields[name] = (previous, value, initial)

    def apply_field(self, journal, obj, name, value):
        state = _state(obj, name, value, self.module_type)
        self._check_previous(obj, state, name)
        history = self._history(obj, state, journal)
        self._remember(history.existing, state, name, value)
        prefix, suffix = self._derived_order(type(obj))
        if name in self.anchors or suffix and name not in self.old_defaults:
            anchors = self.anchors.get(name, ()) + suffix
            anchor = (
                anchors[0]
                if anchors
                else next(
                    (
                        k
                        for k in state
                        if k not in prefix
                        and k not in self.original_order
                        and k not in self.anchors
                    ),
                    MISSING,
                )
            )
            journal.field_before(state, name, value, anchor)
        else:
            journal.mapping(state, name, value)

    def record(self, obj, name=MISSING, value=MISSING):
        # The constructor's following STORE_ATTR uses native field semantics.
        self._derived_order(type(obj))
        if name is MISSING:
            return None
        state = _state(obj, name, value, self.module_type)
        history = self._history(obj, state, None)
        self._remember(history.constructed, state, name, value, installed_fields=history.existing)
        return value

    def revert(self, journal, *, existing):
        for weak, history_ref in tuple(self.owners.values()):
            obj = weak()
            if obj is None:
                continue
            history = history_ref()
            if history is None:
                raise BoxError("in_doubt", "instance repair metadata changed")
            if type(obj) is not history.owner_type:
                raise BoxError("in_doubt", "repaired instance changed its class")
            state = _instance_dict(obj)
            if history.state is not state or state.get(self.hook_name) is not history:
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
                        journal.field_before(state, name, before)
            if existing or not history.existing:
                journal.field_before(state, self.hook_name, MISSING)


def _frames(frame):
    while frame is not None:
        yield frame
        frame = frame.f_back
