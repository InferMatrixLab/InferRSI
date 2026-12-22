"""Classify changes to host KV bookkeeping without importing candidate code."""

import ast
import symtable
from collections import Counter
from copy import copy

from inferrsi.harness.manager.stream_pool.admission import require

# The task owns the edit surface. The reference supplies its actual declarations.
METHODS = {
    "_get_num_evictable_blocks", "_has_partial_local_hit", "get_num_blocks_to_allocate",
    "add_local_computed_blocks", "allocate_external_computed_blocks", "allocate_new_blocks",
    "_apply_cow", "cache_blocks", "pop_blocks_for_free", "free", "_remove_blocks_in_range",
    "remove_skipped_blocks", "get_num_skipped_tokens", "take_new_block_ids",
}
FUNCTIONS = {
    "abs", "all", "any", "bool", "cdiv", "dict", "divmod", "enumerate", "int", "len",
    "list", "max", "min", "range", "reversed", "set", "sorted", "sum", "tuple", "zip",
}
GLOBALS = FUNCTIONS | {"KVCacheBlock", "str"}
COLLECTIONS = {
    "append", "clear", "copy", "count", "extend", "get", "index", "insert", "items",
    "keys", "pop", "remove", "reverse", "setdefault", "sort", "update", "values",
}


def _split(data):
    """Retain the complete module structure, including decorators and signatures."""
    module = ast.parse(data)
    managers = [n for n in module.body if isinstance(n, ast.ClassDef)
                and n.name == "SingleTypeKVCacheManager"]
    require(len(managers) == 1, "missing or ambiguous KV manager")
    bodies = {}
    for method in managers[0].body:
        if isinstance(method, ast.FunctionDef) and method.name in METHODS:
            require(method.name not in bodies, "ambiguous KV method")
            bodies[method.name] = copy(method)
            method.body = []
    require(bodies, "missing host KV methods")
    return ast.dump(module), bodies


def _check_binding(name):
    require(name not in FUNCTIONS, "unclassified KV call")
    require(name not in GLOBALS, "shadowed KV global")


def _validate_scope(scope):
    """Reserve approved names for global lookup in every lexical scope."""
    for symbol in scope.get_symbols():
        name = symbol.get_name()
        if symbol.is_global():
            require(not symbol.is_referenced() or name in GLOBALS, "unclassified KV global")
        else:
            _check_binding(name)
    for child in scope.get_children():
        _validate_scope(child)


def _nodes(method):
    for statement in method.body:
        yield from ast.walk(statement)


def _receiver(expr, aliases):
    """Identify manager paths and host collections without evaluating expressions."""
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id)
    if isinstance(expr, ast.Attribute) and _receiver(expr.value, aliases) == "self":
        return "self." + expr.attr
    if isinstance(expr, ast.Subscript) and _receiver(expr.value, aliases) == "self.req_to_blocks":
        return "collection"
    if isinstance(expr, (ast.List, ast.Dict, ast.Set, ast.Tuple, ast.ListComp,
                         ast.DictComp, ast.SetComp)):
        return "collection"
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        if expr.func.id in {"dict", "list", "set", "sorted", "tuple"}:
            return "collection"
    return None


def _aliases(method):
    """A second binding on any path invalidates a receiver proof for the whole method."""
    bindings = Counter()
    assignments = []
    for node in ast.walk(method):
        match node:
            case ast.arg(arg=name) | ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                bindings[name] += 1
            case (ast.ExceptHandler(name=name) | ast.MatchAs(name=name)
                  | ast.MatchStar(name=name) | ast.MatchMapping(rest=name)) if name:
                bindings[name] += 1
            case (ast.Assign(targets=[ast.Name(id=name)], value=value)
                  | ast.AnnAssign(target=ast.Name(id=name), value=value)):
                assignments.append((name, value))

    aliases = {}
    positional = method.args.posonlyargs + method.args.args
    if positional and positional[0].arg == "self" and bindings["self"] == 1:
        aliases["self"] = "self"
    for name, value in assignments:
        if bindings[name] == 1:
            aliases[name] = _receiver(value, aliases)
    return aliases


def _attribute_calls(method):
    """Apply the same receiver analysis to the reference and the candidate."""
    aliases = _aliases(method)
    for node in _nodes(method):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            yield _receiver(node.func.value, aliases), node.func.attr


def validate(original, candidate):
    """Limit edited methods to local computation and the reference's host KV operations."""
    surface, methods = _split(original)
    changed, proposed = _split(candidate)
    require(surface == changed, "change outside KV method bodies")
    nodes = [n for method in methods.values() for n in _nodes(method)]
    fields = COLLECTIONS | {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    writes = {n.attr for n in nodes if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store)}
    calls = {("collection", name) for name in COLLECTIONS}
    calls.update((receiver, op) for method in methods.values()
                 for receiver, op in _attribute_calls(method) if receiver is not None)
    symbols = symtable.symtable(candidate, "<kv>", "exec")
    manager, = [c for c in symbols.get_children() if c.get_name() == "SingleTypeKVCacheManager"]
    scopes = {s.get_name(): s for s in manager.get_children()}
    for name, method in proposed.items():
        if ast.dump(methods[name]) == ast.dump(method):
            continue
        _validate_scope(scopes[name])
        require(all(call in calls for call in _attribute_calls(method)), "unclassified KV call")
        for node in _nodes(method):
            require(not isinstance(node, (
                ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.With, ast.AsyncWith,
                ast.Yield, ast.YieldFrom, ast.Await,
            )), "unclassified KV operation")
            # Python 3.12+ can inline a comprehension and report only the outer
            # global binding when the same name is also its iteration target.
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                _check_binding(node.id)
            if isinstance(node, ast.Attribute):
                allowed = fields if isinstance(node.ctx, ast.Load) else writes
                require(node.attr in allowed, "unclassified KV attribute")
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
                require(isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS,
                        "unclassified KV call")
