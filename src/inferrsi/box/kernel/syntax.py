"""Static policy for declarative source changes. This module never imports candidate code."""

from __future__ import annotations

import ast
import builtins
import dataclasses
import functools
import sys
from collections import Counter
from dataclasses import dataclass
from importlib.util import resolve_name
from types import GenericAlias, ModuleType

from ..protocol import BoxError
from .journal import MISSING
from .witness import HIT_HOOK

DEFERRED = object()
_CONSTRUCTORS = {
    name: vars(builtins)[name]
    for name in (
        "frozenset",
        "tuple",
        "list",
        "set",
        "dict",
        "int",
        "float",
        "str",
        "bytes",
        "bool",
        "complex",
        "slice",
    )
}
_SCALAR = (int, float, bool, str, bytes, complex, type(None), type(Ellipsis))


def reject(reason):
    raise BoxError("restart_required", reason)


def shape(node):
    return ast.dump(node) if node is not None else None


def docstring(node):
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return isinstance(node.value.value, str)
    return False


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
        key = ("doc",) if index == 0 and docstring(node) else _key(node, methods)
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
    return _constant_names(node) or _import_names(node)


def declarations(nodes):
    return Counter(
        name
        for node in nodes
        if isinstance(
            node,
            (
                ast.Assign,
                ast.AnnAssign,
                ast.Import,
                ast.ImportFrom,
            ),
        )
        for name in (
            _constant_names(node)
            if not isinstance(node, (ast.Import, ast.ImportFrom))
            else _import_names(node)
        )
    )


def raw_namespace(obj):
    """Read a real module or class dictionary without descriptor lookup on its type."""
    owner = ModuleType if isinstance(obj, ModuleType) else type
    return owner.__dict__["__dict__"].__get__(obj)


def _lookup(node, namespace):
    if isinstance(node, ast.Name):
        result = namespace.get(node.id, vars(builtins).get(node.id, MISSING))
    elif isinstance(node, ast.Attribute):
        base = _lookup(node.value, namespace)
        result = (
            DEFERRED
            if base is DEFERRED
            else (
                raw_namespace(base).get(node.attr, MISSING)
                if isinstance(base, (ModuleType, type))
                else MISSING
            )
        )
    else:
        reject("expression needs a static name")
    if result is MISSING:
        reject("expression has an unresolved binding")
    return result


def _data(value):
    if type(value) in _SCALAR:
        return True
    if type(value) in (tuple, list, set, frozenset):
        return all(_data(item) for item in value)
    if type(value) is dict:
        return all(_data(k) and _data(v) for k, v in value.items())
    if type(value) is slice:
        return all(_data(x) for x in (value.start, value.stop, value.step))
    return False


def expression(node, namespace, *, reference=False):
    """Return a constant or a late lookup of a proven name or module member."""
    if reference and isinstance(node, (ast.Name, ast.Attribute)):
        _lookup(node, namespace)
        return lambda live: _lookup(node, live)

    values = {}

    def check(expr):
        if isinstance(expr, ast.Constant):
            if not _data(expr.value):
                reject("expression is not pure data")
        elif isinstance(expr, ast.Name):
            value = _lookup(expr, namespace)
            if not _data(value):
                reject("constant expression refers to non-data state")
            values[expr.id] = value
        elif isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            for element in expr.elts:
                check(element)
        elif isinstance(expr, ast.Dict):
            for value in (*expr.keys, *expr.values):
                check(value)
        elif isinstance(expr, ast.UnaryOp):
            check(expr.operand)
        elif isinstance(expr, ast.BinOp):
            check(expr.left)
            check(expr.right)
        elif (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and _CONSTRUCTORS.get(expr.func.id) is _lookup(expr.func, namespace)
        ):
            for value in (*expr.args, *(keyword.value for keyword in expr.keywords)):
                check(value)
        else:
            reject("expression is outside the pure data grammar")

    try:
        check(node)
        literal = eval(
            compile(ast.Expression(node), "<Box declaration>", "eval"),
            {"__builtins__": _CONSTRUCTORS},
            values,
        )
    except (ValueError, ArithmeticError, TypeError, RecursionError) as exc:
        raise BoxError("restart_required", "constant expression could not be evaluated") from exc
    if not _data(literal):
        reject("declaration did not produce pure data")
    return lambda _: literal


def annotation(node, namespace, *, future):
    if future:
        value = ast.unparse(node)
        return lambda _: value
    if isinstance(node, ast.Subscript):
        target = _lookup(node.value, namespace)
        if not any(target is item for item in (list, dict, tuple, set, frozenset, type)):
            reject("annotation subscript does not name a trusted generic type")
        subscripts = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
        members = [annotation(part, namespace, future=False) for part in subscripts]
        return lambda live: GenericAlias(target, tuple(item(live) for item in members))
    return expression(node, namespace, reference=True)


@dataclass(frozen=True)
class Import:
    binding: str
    module: str
    member: str | None = None

    def read(self, modules):
        obj = modules.get(self.module)
        if not isinstance(obj, ModuleType):
            reject("import needs an already loaded or staged module")
        if self.member is None:
            return obj
        value = raw_namespace(obj).get(self.member, MISSING)
        if value is MISSING:
            reject("import member is not statically available")
        return value


def imports(node, package):
    if isinstance(node, ast.Import):
        for alias in node.names:
            # The complete target must be loaded even when Python binds its root name.
            yield (
                alias.name,
                Import(
                    alias.asname or alias.name.split(".")[0],
                    alias.name if alias.asname else alias.name.split(".")[0],
                ),
            )
        return
    if any(alias.name == "*" for alias in node.names):
        reject("star imports are outside the declarative profile")
    try:
        name = resolve_name("." * node.level + (node.module or ""), package)
    except ImportError as exc:
        raise BoxError("restart_required", "relative import is outside its package") from exc
    for alias in node.names:
        yield name, Import(alias.asname or alias.name, name, alias.name)


def decorators(nodes, namespace, *, classes=False):
    """Resolve decorator identity from the current namespace without running it."""
    allowed = (
        (dataclasses.dataclass,)
        if classes
        else (
            staticmethod,
            classmethod,
            property,
            functools.lru_cache,
            functools.cache,
        )
    )
    triton = sys.modules.get("triton")
    native = raw_namespace(triton).get("jit") if triton is not None else None
    result = []
    for node in nodes:
        target = node.func if isinstance(node, ast.Call) else node
        value = _lookup(target, namespace)
        args, kwargs = (), {}
        if not classes and native is not None and value is native:
            if isinstance(node, ast.Call):
                reject("parameterized JIT decorators are outside the structural profile")
        elif not any(value is choice for choice in allowed):
            reject("decorator has no enrolled construction semantics")
        elif isinstance(node, ast.Call):
            if value not in (dataclasses.dataclass, functools.lru_cache):
                reject("decorator arguments are outside the structural profile")
            args = tuple(expression(arg, namespace)(namespace) for arg in node.args)
            kwargs = {
                item.arg: expression(item.value, namespace)(namespace) for item in node.keywords
            }
            if None in kwargs:
                reject("decorator cannot expand keyword arguments")
        result.append((value, args, kwargs, isinstance(node, ast.Call)))
    return result


def native_decorator(decorator):
    triton = sys.modules.get("triton")
    return triton is not None and decorator[0] is raw_namespace(triton).get("jit")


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
