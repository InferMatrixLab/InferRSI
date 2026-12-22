"""Classify changes to host KV bookkeeping without importing candidate code."""

import ast
import symtable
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


def _globals(scope):
    """Resolve comprehension bindings in their own lexical scopes."""
    for symbol in scope.get_symbols():
        if symbol.is_global() and symbol.is_referenced():
            yield symbol.get_name()
    for child in scope.get_children():
        yield from _globals(child)


def _nodes(method):
    for statement in method.body:
        yield from ast.walk(statement)


def validate(original, candidate):
    """Limit edited methods to local computation and the reference's host KV operations."""
    surface, methods = _split(original)
    changed, proposed = _split(candidate)
    require(surface == changed, "change outside KV method bodies")
    nodes = [n for method in methods.values() for n in _nodes(method)]
    fields = COLLECTIONS | {n.attr for n in nodes if isinstance(n, ast.Attribute)}
    writes = {n.attr for n in nodes if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store)}
    # Caching a block-pool reference in a local must preserve its host operations.
    calls = COLLECTIONS | {n.func.attr for n in nodes if isinstance(n, ast.Call)
                           and isinstance(n.func, ast.Attribute)}
    symbols = symtable.symtable(candidate, "<kv>", "exec")
    manager, = [c for c in symbols.get_children() if c.get_name() == "SingleTypeKVCacheManager"]
    scopes = {s.get_name(): s for s in manager.get_children()}
    for name, method in proposed.items():
        if ast.dump(methods[name]) == ast.dump(method):
            continue
        for node in _nodes(method):
            require(not isinstance(node, (
                ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.With, ast.AsyncWith,
                ast.Yield, ast.YieldFrom, ast.Await,
            )), "unclassified KV operation")
            if isinstance(node, ast.Attribute):
                allowed = fields if isinstance(node.ctx, ast.Load) else writes
                require(node.attr in allowed, "unclassified KV attribute")
            if isinstance(node, ast.Call):
                fn = node.func
                require((isinstance(fn, ast.Name) and fn.id in FUNCTIONS)
                        or (isinstance(fn, ast.Attribute) and fn.attr in calls),
                        "unclassified KV call")
        # A local that shadows a global in a comprehension cannot authorize a
        # reference to that global elsewhere in the method.
        require(set(_globals(scopes[name])) <= FUNCTIONS | {"KVCacheBlock", "str"},
                "unclassified KV global")
