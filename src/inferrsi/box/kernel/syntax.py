"""Static policy for declarative source changes. This module never imports candidate code."""

from __future__ import annotations

import ast
from collections import Counter
from importlib.util import resolve_name
from types import ModuleType

from ..protocol import BoxError
from .witness import HIT_HOOK


def reject(reason):
    raise BoxError("restart_required", reason)


def shape(node):
    return ast.dump(node) if node is not None else None


def docstring(body):
    if body and isinstance(body[0], ast.Expr):
        value = body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return None


def _constant_names(node):
    if isinstance(node, ast.Assign) and all(
        isinstance(target, ast.Name) for target in node.targets
    ):
        return tuple(target.id for target in node.targets)
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    ):
        return (node.target.id,)
    return ()


def _import_names(node):
    return tuple(
        alias.asname
        or (alias.name.split(".", 1)[0] if isinstance(node, ast.Import) else alias.name)
        for alias in node.names
    )


def _key(node, methods):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ("function", node.name)
    if not methods:
        if isinstance(node, ast.ClassDef):
            return ("class", node.name)
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            kind = "future" if getattr(node, "module", None) == "__future__" else "import"
            return (kind, _import_names(node))
        if names := _constant_names(node):
            return ("constant", names)
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
            and not node.orelse
        ):
            return ("typing",)
    return None


def _declarations(body, methods):
    counts = Counter(_key(node, methods) for node in body)
    names = {}
    protected = []
    order = []
    for index, node in enumerate(body):
        key = ("doc",) if index == 0 and docstring(body) is not None else _key(node, methods)
        if key is None or counts[key] > 1:
            order.append(("protected", len(protected)))
            protected.append(shape(node))
        else:
            order.append(key)
            names[key] = node
    return names, protected, order


def differences(before, after, *, methods=False):
    previous, old_protected, old_order = _declarations(before, methods)
    current, new_protected, new_order = _declarations(after, methods)
    if old_protected != new_protected:
        reject("candidate changes a non-declarative statement or an existing class field")
    shared = previous.keys() & current.keys()
    if [key for key in old_order if key[0] == "protected" or key in shared] != [
        key for key in new_order if key[0] == "protected" or key in shared
    ]:
        reject("candidate reorders existing declarations or top-level effects")

    def anchors(order):
        positions = {}
        protected = 0
        for key in order:
            if key[0] == "protected":
                protected += 1
            elif key[0] in ("constant", "import"):
                for name in key[1]:
                    positions.setdefault(name, []).append(protected)
        return positions

    old_anchors, new_anchors = anchors(old_order), anchors(new_order)
    if any(
        old_anchors[name] != new_anchors[name] for name in old_anchors.keys() & new_anchors.keys()
    ):
        reject("candidate moves a declaration across a top-level effect")
    for key in dict.fromkeys((*current, *previous)):
        old, new = previous.get(key), current.get(key)
        if shape(old) != shape(new):
            yield key, old, new


def names(node):
    return (
        _import_names(node)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        else _constant_names(node)
    )


def declarations(nodes):
    return Counter(name for node in nodes for name in names(node))


def raw_namespace(obj):
    """Read a real module or class dictionary without descriptor lookup on its type."""
    owner = ModuleType if isinstance(obj, ModuleType) else type
    return owner.__dict__["__dict__"].__get__(obj)


def import_sources(node, package):
    """Yield the source module and, for from-imports, its requested members."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name, ()
        return
    if any(alias.name == "*" for alias in node.names):
        reject("star imports require restart")
    try:
        name = resolve_name("." * node.level + (node.module or ""), package)
    except ImportError as exc:
        raise BoxError("restart_required", "relative import is outside its package") from exc
    yield name, tuple(alias.name for alias in node.names)


def additions(before, after, *, old_typing, new_typing):
    """Find imports added to a lexical scope."""

    def imports(node, inactive, scope=()):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "module", None) != "__future__":
                yield (scope, shape(node)), node
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            scope = (*scope, node.name)
        for child in ast.iter_child_nodes(node):
            if inactive and isinstance(node, ast.Module) and _key(child, False) == ("typing",):
                continue
            yield from imports(child, inactive, scope)

    old = Counter(key for key, _ in imports(before, old_typing))
    for key, node in imports(after, new_typing):
        if old[key]:
            old[key] -= 1
        else:
            yield node


_LEGACY_MUTATORS = frozenset(
    "setattr delattr __dict__ __setattr__ __delattr__ __getattribute__ "
    "vars getattr exec eval globals locals __import__".split()
)


def legacy_body_changes(before, after):
    """The explicit-target wire form keeps its original body-only admission."""

    def constrained(node):
        return Counter(
            shape(child)
            for statement in node.body
            for child in ast.walk(statement)
            if isinstance(
                child, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Attribute)
            )
            or isinstance(child, ast.Call)
            and isinstance(child.func, ast.Name)
            and child.func.id in _LEGACY_MUTATORS
            or isinstance(child, ast.Name)
            and child.id in _LEGACY_MUTATORS
            or isinstance(child, ast.Subscript)
            and isinstance(child.ctx, (ast.Store, ast.Del))
        )

    return constrained(after) - constrained(before)


def check_name(name):
    if name == HIT_HOOK or (name.startswith("__") and name.endswith("__")):
        reject("candidate writes a reserved binding")
