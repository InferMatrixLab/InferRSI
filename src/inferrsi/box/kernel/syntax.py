"""Static policy for declarative source changes. This module never imports candidate code."""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from importlib.util import resolve_name
from itertools import chain
from types import ModuleType

from ..protocol import BoxError
from .witness import HIT_HOOK

CONSTRUCTOR_NAMES = frozenset({"__init__", "__new__", "__post_init__"})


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


@dataclass(frozen=True)
class ImportBinding:
    local: str
    source: str
    member: str | None = None
    binds_root: bool = False


def _ordinary_imports(node):
    if isinstance(node, ast.Import):
        for local, alias in zip(_import_names(node), node.names, strict=True):
            binds_root = alias.asname is None and "." in alias.name
            yield ImportBinding(local, alias.name, binds_root=binds_root)
    elif (
        isinstance(node, ast.ImportFrom)
        and node.module != "__future__"
        and all(alias.name != "*" for alias in node.names)
    ):
        source = "." * node.level + (node.module or "")
        for local, alias in zip(_import_names(node), node.names, strict=True):
            yield ImportBinding(local, source, alias.name)


def _eager_expression_writes(node):
    """Find module names that declaration-time expressions may rebind."""
    pending = [(node, True)]
    while pending:
        node, module_scope = pending.pop()
        if isinstance(node, ast.NamedExpr) and module_scope:
            yield node.target.id
        elif isinstance(node, ast.Global):
            # An eager class body can write to these names instead of its own namespace.
            yield from node.names

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            children = [*node.decorator_list, node.args]
            if node.returns is not None:
                children.append(node.returns)
        elif isinstance(node, ast.Lambda):
            children = (node.args,)
        elif isinstance(node, ast.ClassDef):
            pending.extend((child, False) for child in node.body)
            children = chain(node.decorator_list, node.bases, node.keywords)
        else:
            children = ast.iter_child_nodes(node)
        pending.extend((child, module_scope) for child in children)


def _import_history(body):
    keys = [_key(node, False) for node in body]
    counts = Counter(keys)
    sites, writes, last = {}, defaultdict(list), {}
    segment = 0
    for index, (node, key) in enumerate(zip(body, keys, strict=True)):
        if bindings := tuple(_ordinary_imports(node)):
            events = sites[node] = []
            for binding in bindings:
                effective = last.get(binding.local) != binding
                events.append((binding, effective))
                if effective:
                    writes[binding.local].append((segment, binding))
                    last[binding.local] = binding
        elif index == 0 and docstring(body) is not None:
            continue
        elif key is None or counts[key] > 1 or key[0] in ("import", "typing"):
            last.clear()
            segment += 1
        elif last and key[0] in ("function", "class", "constant"):
            names = key[1] if key[0] == "constant" else (key[1],)
            for name in chain(names, _eager_expression_writes(node)):
                last.pop(name, None)
    return sites, writes


def _project_imports(tree, sites, retained):
    projected = copy(tree)
    projected.body = []
    for node in tree.body:
        events = sites.get(node)
        if not events or events[0][0].local not in retained:
            projected.body.append(node)
            continue
        for alias, (binding, effective) in zip(node.names, events, strict=True):
            if effective:
                singleton = copy(node)
                asname = None if alias.name == binding.local else alias.asname
                singleton.names = [ast.alias(name=alias.name, asname=asname)]
                projected.body.append(singleton)
    return projected


def equivalent_imports(before, after):
    """Project import-only syntax edits for comparison, never for execution."""
    old, old_writes = _import_history(before.body)
    new, new_writes = _import_history(after.body)
    forms = {node: shape(node) for node in chain(old, new)}
    old_forms, new_forms = (Counter(forms[node] for node in sites) for sites in (old, new))
    changed = (old_forms - new_forms) | (new_forms - old_forms)
    if not changed:
        return before, after, ()

    linked, pending = defaultdict(set), set()
    for node, events in chain(old.items(), new.items()):
        names = {binding.local for binding, _ in events}
        if forms[node] in changed:
            pending.update(names)
        first = events[0][0].local
        linked[first].update(names)
        for name in names:
            linked[name].add(first)

    # A statement with a real change must still execute with its original fromlist.
    retained = set()
    while pending:
        first = pending.pop()
        component, visit = {first}, [first]
        while visit:
            neighbors = linked[visit.pop()] - component
            component.update(neighbors)
            visit.extend(neighbors)
        pending.difference_update(component)
        if all(old_writes.get(name) == new_writes.get(name) for name in component):
            retained.update(component)
    if not retained:
        return before, after, ()

    bindings = tuple(dict.fromkeys(
        binding for events in new.values() for binding, _ in events if binding.local in retained
    ))
    return _project_imports(before, old, retained), _project_imports(after, new, retained), bindings


def _declarations(body, methods):
    counts = Counter(_key(node, methods) for node in body)
    names, anchors, protected, order = {}, {}, [], []
    for index, node in enumerate(body):
        key = ("doc",) if index == 0 and docstring(body) is not None else _key(node, methods)
        if key is None or counts[key] > 1:
            key = ("protected", len(protected))
            protected.append(shape(node))
        else:
            names[key] = node
            if key[0] in ("constant", "import"):
                for name in key[1]:
                    anchors.setdefault(name, []).append(len(protected))
        order.append(key)
    return names, protected, order, anchors


def differences(before, after, *, methods=False):
    previous, old_protected, old_order, old_anchors = _declarations(before, methods)
    current, new_protected, new_order, new_anchors = _declarations(after, methods)
    if old_protected != new_protected:
        reject("candidate changes a non-declarative statement or an existing class field")
    shared = previous.keys() & current.keys()
    if [key for key in old_order if key[0] == "protected" or key in shared] != [
        key for key in new_order if key[0] == "protected" or key in shared
    ]:
        reject("candidate reorders existing declarations or top-level effects")

    if any(
        old_anchors[name] != new_anchors[name] for name in old_anchors.keys() & new_anchors.keys()
    ):
        reject("candidate moves a declaration across a top-level effect")
    for key in dict.fromkeys((*current, *previous)):
        old, new = previous.get(key), current.get(key)
        if shape(old) != shape(new):
            yield key, old, new


def check_existing_class(before, after):
    if after is None:
        reject("removing a class requires restart")
    if any(
        tuple(map(shape, getattr(before, field, ())))
        != tuple(map(shape, getattr(after, field, ())))
        for field in ("bases", "keywords", "decorator_list", "type_params")
    ):
        reject("existing class bases, metaclass and decorators are fixed")


def check_existing_method(name):
    if name in CONSTRUCTOR_NAMES:
        reject("constructors of existing classes require restart")


def dataclass_decorator(node):
    if len(node.decorator_list) != 1:
        return None
    decorator = node.decorator_list[0]
    if isinstance(decorator, ast.Call):
        if decorator.args or decorator.keywords:
            return None
        decorator = decorator.func
    if isinstance(decorator, ast.Name) and decorator.id == "dataclass" or (
        isinstance(decorator, ast.Attribute) and decorator.attr == "dataclass"
    ):
        return decorator
    return None


def class_changes(before, after, *, old_body=None, new_body=None):
    """Project supported field edits out of the existing class body comparison."""
    old_body = before.body if old_body is None else old_body
    new_body = after.body if new_body is None else new_body
    old = [node for node in before.body if isinstance(node, ast.AnnAssign)]
    new = [node for node in after.body if isinstance(node, ast.AnnAssign)]
    added = new[len(old) :] if dataclass_decorator(after) is not None else []
    if not added:
        fields = {}
        if len(old) == len(new):
            names = Counter(n.target.id for n in old if n.simple)
            for before_field, after_field in zip(old, new, strict=True):
                if not (before_field.simple and after_field.simple
                        and before_field.target.id == after_field.target.id
                        and names[before_field.target.id] == 1
                        and shape(before_field.annotation) != shape(after_field.annotation)):
                    continue
                parent = copy(after_field)
                parent.annotation = before_field.annotation
                if shape(parent) != shape(before_field):
                    reject("a field annotation edit cannot change its declaration or default")
                fields[after_field] = parent
        projected = [fields.get(node, node) for node in new_body]
        annotations = {node.target.id: (parent.annotation, node.annotation)
                       for node, parent in fields.items()}
        return (), annotations, differences(old_body, projected, methods=True)
    if (
        before.bases or before.keywords
        or list(map(shape, old)) != list(map(shape, new[: len(old)]))
    ):
        reject("dataclass repair requires tail fields on a plain class")
    for node in added:
        if not node.simple or node.target.id.startswith("__"):
            reject("dataclass repair requires an ordinary field name")
        value = node.value
        if not (isinstance(value, ast.Constant) and value.value is None) and not (
            isinstance(value, ast.Call)
            and not value.args
            and len(value.keywords) == 1
            and value.keywords[0].arg == "default_factory"
            and isinstance(value.keywords[0].value, ast.Name)
            and value.keywords[0].value.id == "dict"
        ):
            reject("dataclass repair requires None or a dict default factory")
    new_body = [node for node in new_body if node not in added]
    if not new_body and len(old_body) == 1 and isinstance(old_body[0], ast.Pass):
        old_body = []
    return tuple(added), {}, differences(old_body, new_body, methods=True)


def check_unstarted_edit(before, after):
    """Reject source changes provable without a live module or instance repair."""
    try:
        old, new = ast.parse(before), ast.parse(after)
    except (SyntaxError, ValueError, RecursionError):
        # The worker may use a different Python version.
        return
    if (
        [shape(node) for node in old.body if isinstance(node, ast.If)]
        != [shape(node) for node in new.body if isinstance(node, ast.If)]
    ):
        # Guarded definitions require the worker's active branch.
        return
    old, new, _ = equivalent_imports(old, new)
    for key, previous, current in differences(old.body, new.body):
        if key[0] == "class" and previous is not None:
            check_existing_class(previous, current)
            if [shape(n) for n in previous.body if isinstance(n, ast.If)] != [
                shape(n) for n in current.body if isinstance(n, ast.If)
            ]:
                # Only the worker can attest which class method was loaded.
                continue
            _, _, changes = class_changes(previous, current)
            for member, _, _ in changes:
                if member[0] == "function":
                    check_existing_method(member[1])


def names(node):
    return (
        _import_names(node)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        else _constant_names(node)
    )


def declarations(nodes):
    return Counter(name for node in nodes for name in names(node))


def exact_type(value, *types):
    """Compare runtime types by identity without calling application metaclasses."""
    kind = type(value)
    return any(kind is base for base in types)


def raw_namespace(obj):
    """Read a real module or class dictionary without descriptor lookup on its type."""
    owner = ModuleType if issubclass(type(obj), ModuleType) else type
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
