"""Prove that an added constructor delegates the original call before adding fields."""

import ast
from copy import copy
from types import FunctionType

from . import syntax
from .repair import _mro, _snapshot
from .repair_subclasses import class_source, constructor_source


def _names(nodes):
    return [node.arg for node in nodes]


def _is_name(node, name):
    return isinstance(node, ast.Name) and node.id == name


def _forwarding(args, parent, function, call):
    positional = _names([*args.posonlyargs, *args.args])
    inherited = _names([*parent.posonlyargs, *parent.args])
    vararg = args.vararg and args.vararg.arg
    kwarg = args.kwarg and args.kwarg.arg
    keywords = _names(args.kwonlyargs)
    old_kwonly = _names(parent.kwonlyargs)
    if (
        not positional
        or not inherited
        or (not args.posonlyargs and (positional[0] != inherited[0] or parent.posonlyargs))
    ):
        syntax.reject("thin constructor changes how the instance argument binds")
    passthrough = len(positional) == 1 and vararg and kwarg
    if passthrough:
        forwarded = []
        if set(keywords).intersection(inherited[1:] + old_kwonly) or (keywords and parent.kwarg):
            syntax.reject("thin constructor consumes a parent keyword")
    else:
        if (
            positional[1:] != inherited[1:]
            or len(args.posonlyargs) != len(parent.posonlyargs)
            or bool(vararg) != bool(parent.vararg)
            or bool(kwarg) != bool(parent.kwarg)
            or keywords[: len(old_kwonly)] != old_kwonly
            or (parent.kwarg and keywords != old_kwonly)
        ):
            syntax.reject("thin constructor changes its inherited signature")
        # Recreating a mutable or otherwise distinct default can change the
        # object received by the inherited constructor on omitted arguments.
        defaults = list(function.__defaults__ or ())
        if len(args.defaults) != len(defaults):
            syntax.reject("thin constructor changes an inherited default")
        inherited_defaults = list(zip(args.defaults, defaults, strict=True))
        live_kw = function.__kwdefaults__ or {}
        for name, value in zip(old_kwonly, args.kw_defaults):
            if (value is None) != (name not in live_kw):
                syntax.reject("thin constructor changes a required keyword")
            if value is not None:
                inherited_defaults.append((value, live_kw[name]))
        for value, original in inherited_defaults:
            if not isinstance(value, ast.Constant) or value.value is not original:
                syntax.reject("thin constructor cannot preserve an inherited default")
        forwarded = old_kwonly
    extras = args.kw_defaults[len(forwarded) :]
    if any(not isinstance(default, ast.Constant) for default in extras):
        syntax.reject("additional constructor keywords need literal defaults")
    regular = positional[1:]
    if (
        len(call.args) != len(regular) + bool(vararg)
        or any(not _is_name(arg, name) for arg, name in zip(call.args, regular))
        or vararg
        and not (isinstance(call.args[-1], ast.Starred) and _is_name(call.args[-1].value, vararg))
        or len(call.keywords) != len(forwarded) + bool(kwarg)
        or any(
            item.arg != name or not _is_name(item.value, name)
            for item, name in zip(call.keywords, forwarded)
        )
        or kwarg
        and not (call.keywords[-1].arg is None and _is_name(call.keywords[-1].value, kwarg))
    ):
        syntax.reject("thin constructor must forward the inherited arguments unchanged")
    return dict(zip(keywords[len(forwarded) :], (node.value for node in extras), strict=True))


def _inherited(owner, modules):
    managed, _, _ = class_source(owner, modules)
    if "__init__" in syntax.raw_namespace(owner):
        syntax.reject("thin constructor requires an inherited initializer")
    parent = next(base for base in _mro(owner)[1:] if "__init__" in syntax.raw_namespace(base))
    if parent is object:
        syntax.reject("thin constructor needs a source-backed parent initializer")
    parent_managed, definition, compiled = class_source(parent, modules)
    return managed, constructor_source(parent_managed, definition, compiled, parent)


def thin_constructor(owner, after, rules, modules, code, declared):
    """Prove parent dispatch and prepare the unchanged prefix for field repair."""
    managed, (function, original) = _inherited(owner, modules)
    namespace = syntax.raw_namespace(managed.module)
    if after.decorator_list:
        syntax.reject("thin constructor requires an undecorated method")
    positional = after.args.posonlyargs + after.args.args
    index = int(syntax.docstring(after.body) is not None)
    prefix = after.body[: index + 1]
    stmt = prefix[-1]
    if not (
        positional
        and isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "__init__"
        and isinstance(stmt.value.func.value, ast.Call)
    ):
        syntax.reject("thin constructor must start with an unconditional super initializer")
    call = stmt.value
    dispatch = call.func.value
    local_names = code.co_varnames + code.co_cellvars + code.co_freevars
    explicit = dispatch.args

    def forwarding():
        # A new function uses the candidate module's builtins, including across modules.
        builtins = FunctionType(thin_constructor.__code__, namespace).__builtins__
        if (
            not _is_name(dispatch.func, "super")
            or dispatch.keywords
            or "super" in local_names
            or "super" in declared
            or namespace.get("super", builtins.get("super")) is not super
            or explicit
            and not (
                len(explicit) == 2
                and _is_name(explicit[0], owner.__name__)
                and owner.__name__ not in local_names
                and namespace.get(owner.__name__) is owner
                and _is_name(explicit[1], positional[0].arg)
            )
        ):
            syntax.reject("thin constructor must use the live owner's builtin super")
        return _forwarding(after.args, original.args, function, call)

    def verify_parent():
        _, (live, _) = _inherited(owner, modules)
        if live is not function:
            syntax.reject("inherited constructor identity changed after prepare")
        forwarding()

    if any(
        annotation is not None and not isinstance(annotation, (ast.Name, ast.Constant))
        for annotation in (
            after.returns,
            *(arg.annotation for arg in ast.walk(after.args) if isinstance(arg, ast.arg)),
        )
    ):
        syntax.reject("thin constructor cannot evaluate dynamic annotations")
    keywords = forwarding()
    # The repair diff verifies direct unique stores and validates literal RHSs.
    # An explicit rule must not mask a computed RHS or a different cold default.
    for stmt in after.body[len(prefix) :]:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
        elif isinstance(stmt, ast.AnnAssign):
            target = stmt.target
        else:
            syntax.reject("thin constructor only appends direct field assignments")
        if isinstance(target, ast.Attribute) and target.attr in rules:
            rule = rules[target.attr]
            value = stmt.value
            if isinstance(value, ast.Name) and value.id in keywords:
                value = ast.Constant(keywords[value.id])
            if (
                not isinstance(value, ast.Constant)
                or "value" not in rule
                or type(value.value) is not type(rule["value"])
                or _snapshot(value.value) != _snapshot(rule["value"])
            ):
                syntax.reject("thin constructor repair must match the cold literal default")
    before = copy(after)
    before.body = prefix
    return function, before, original, verify_parent
