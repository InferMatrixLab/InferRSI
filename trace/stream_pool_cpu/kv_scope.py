import ast
import builtins
import symtable
from collections import Counter
from copy import copy

from inferrsi.harness.manager.stream_pool.admission import require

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


def _receiver(expr, aliases, rows="self.req_to_blocks"):
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id)
    if isinstance(expr, ast.Attribute) and _receiver(expr.value, aliases, rows) == "self":
        return "self." + expr.attr
    if rows and isinstance(expr, ast.Subscript) and _receiver(expr.value, aliases, rows) == rows:
        return "collection"
    if isinstance(expr, (ast.List, ast.Dict, ast.Set, ast.Tuple, ast.ListComp,
                         ast.DictComp, ast.SetComp)):
        return "collection"
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        if expr.func.id in {"dict", "list", "set", "sorted", "tuple"}:
            return "collection"
    return None


def _aliases(method, rows="self.req_to_blocks"):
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
            aliases[name] = _receiver(value, aliases, rows)
    return aliases


def _attribute_calls(method):
    aliases = _aliases(method)
    for node in _nodes(method):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            yield _receiver(node.func.value, aliases), node.func.attr


def validate(original, candidate):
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
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                _check_binding(node.id)
            if isinstance(node, ast.Attribute):
                allowed = fields if isinstance(node.ctx, ast.Load) else writes
                require(node.attr in allowed, "unclassified KV attribute")
            if isinstance(node, ast.Call) and not isinstance(node.func, ast.Attribute):
                require(isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS,
                        "unclassified KV call")


def _host_functions(module, original=None):
    bodies = {}
    owners = [("", module)] + [(c.name, c) for c in module.body if isinstance(c, ast.ClassDef)]
    for owner, container in owners:
        methods = [f for f in container.body if isinstance(f, ast.FunctionDef)]
        counts = Counter(f.name for f in methods)
        for method in methods:
            if method.name.startswith("__") or counts[method.name] != 1:
                continue
            key = owner, method.name
            bodies[key] = copy(method)
            method.body = []
            if original is not None and key not in original:
                args = method.args
                positional = args.posonlyargs + args.args
                defaults = args.defaults + args.kw_defaults
                types = {"bool", "bytes", "dict", "float", "int", "list", "set", "str", "tuple"}
                require(not method.decorator_list and not getattr(method, "type_params", ())
                        and (not owner or positional and positional[0].arg == "self")
                        and all(isinstance(v, ast.Constant) for v in defaults if v is not None)
                        and all(isinstance(n, (ast.FunctionDef, ast.arguments, ast.arg, ast.Load,
                                               ast.Constant, ast.Subscript, ast.Tuple))
                                or isinstance(n, ast.Name) and n.id in types
                                for n in ast.walk(method)), "unverified host helper")
                container.body.remove(method)
    return bodies


def _host_receivers(module, targets):
    imports = {a.asname or a.name: (n.module, a.name) for n in module.body
               if isinstance(n, ast.ImportFrom) and not n.level for a in n.names}
    receivers = {}
    for owner in module.body:
        if not isinstance(owner, ast.ClassDef):
            continue
        peers = receivers[owner.name] = {}
        writes = Counter(n.attr for n in ast.walk(owner)
                         if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load)
                         and isinstance(n.value, ast.Name) and n.value.id == "self")
        for init in owner.body:
            if not isinstance(init, ast.FunctionDef) or init.name != "__init__":
                continue
            types = {a.arg: a.annotation for a in init.args.args + init.args.kwonlyargs}
            for node in init.body:
                match node:
                    case ast.Assign(targets=[target]) | ast.AnnAssign(target=target):
                        pass
                    case _:
                        continue
                if not (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id == "self" and writes[target.attr] == 1):
                    continue
                value = node.value
                if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
                    factory = value.func.id
                    peers["self." + target.attr] = (
                        COLLECTIONS if factory in {"list", "dict", "set", "defaultdict"}
                        else targets.get(imports.get(factory))
                    )
                elif isinstance(value, ast.Name) and isinstance(types.get(value.id), ast.Name):
                    peers["self." + target.attr] = targets.get(imports.get(types[value.id].id))
    return receivers


def _host_bindings(nodes, receivers):
    bindings = Counter()
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id in receivers and isinstance(t.ctx, ast.Store)
                   for target in targets for t in ast.walk(target)):
                bindings[ast.dump(n)] += 1
        elif isinstance(n, (ast.For, ast.comprehension)):
            if any(isinstance(t, ast.Name) and t.id in receivers for t in ast.walk(n.target)):
                bindings[ast.dump(n.target), ast.dump(n.iter)] += 1
        elif isinstance(n, ast.Name) and n.id in receivers and not isinstance(n.ctx, ast.Load):
            bindings[n.id] += 1
    return bindings


def _host_body(method, baseline, scope, functions, peers, fields):
    nodes = list(_nodes(method))
    old = list(_nodes(baseline)) if baseline else []
    aliases = _aliases(method, rows=None)
    inherited = Counter(ast.dump(n) for n in old if isinstance(n, ast.Call))
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    receivers = set()
    for call in calls:
        target = call.func
        key = ast.dump(call)
        if inherited[key]:
            inherited[key] -= 1
            receivers.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
            continue
        require(all(kw.arg not in (None, "key") for kw in call.keywords),
                "unclassified host callback")
        if isinstance(target, ast.Name):
            require(target.id in functions, "unclassified host function")
        else:
            require(isinstance(target, ast.Attribute), "unclassified host call")
            receiver = _receiver(target.value, aliases, rows=None)
            operations = COLLECTIONS if receiver == "collection" else peers.get(receiver)
            require(operations and target.attr in operations, "unclassified host receiver")
    require(_host_bindings(old, receivers) == _host_bindings(nodes, receivers),
            "unverified host receiver bindings")
    names = Counter(n.id for n in old if isinstance(n, ast.Name))
    uses = Counter(n.id for n in nodes if isinstance(n, ast.Name))
    frozen = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
              ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.withitem, ast.Yield,
              ast.YieldFrom, ast.Await, ast.ExceptHandler, ast.Match)
    unchanged = Counter(ast.dump(n) for n in old if isinstance(n, frozen + (ast.Attribute,)))
    writes = {ast.dump(n) for n in old if isinstance(n, ast.Attribute)
              and isinstance(n.ctx, ast.Store)}
    data = [n for n in old if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
            and isinstance(n.value, ast.Name) and n.value.id != "self"]
    data_fields = {n.attr for n in data if not n.attr.startswith("__")}
    records = {n.value.id for n in data}
    targets = {call.func for call in calls}
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            require(node.id not in functions, "shadowed host function")
        if isinstance(node, frozen + (ast.Attribute,)):
            key = ast.dump(node)
            if unchanged[key]:
                unchanged[key] -= 1
            else:
                require(key in writes or isinstance(node, ast.Attribute)
                        and isinstance(node.ctx, ast.Load)
                        and (node in targets or _receiver(node, aliases, rows=None) in fields
                             or node.attr in data_fields and isinstance(node.value, ast.Name)
                             and node.value.id in records), "unverified host operation")
    pending = [scope]
    while pending:
        block = pending.pop()
        pending.extend(block.get_children())
        for symbol in block.get_symbols():
            name = symbol.get_name()
            if symbol.is_global() and symbol.is_referenced():
                require(name in functions or uses[name] <= names[name], "unclassified host global")
            else:
                require(name not in functions, "shadowed host function")


def validate_host(originals, changes):
    modules = {}
    targets = {}
    for path, data in originals.items():
        module = path.removesuffix(".py").replace("/", ".")
        source = ast.parse(data)
        proposed = ast.parse(changes[path]) if path in changes else source
        for cls in proposed.body:
            if isinstance(cls, ast.ClassDef):
                targets[module, cls.name] = {n.name for n in cls.body
                                             if isinstance(n, ast.FunctionDef)
                                             and not n.name.startswith("__")}
        if path in changes:
            modules[path] = module, source, proposed
    for path, (module, source, proposed) in modules.items():
        compile(proposed, path, "exec", dont_inherit=True)
        symbols = symtable.symtable(changes[path], path, "exec")
        peers = _host_receivers(source, targets)
        fields = {cls.name: {"self." + n.attr for n in ast.walk(cls)
                             if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                             and n.value.id == "self" and not n.attr.startswith("__")}
                  for cls in source.body if isinstance(cls, ast.ClassDef)}
        occupied = {n.id for n in ast.walk(source) if isinstance(n, ast.Name)} | set(dir(builtins))
        original = _host_functions(source)
        edited = _host_functions(proposed, original)
        require(ast.dump(source) == ast.dump(proposed), "change outside host functions")
        helpers = edited.keys() - original.keys()
        for owner, name in helpers:
            require(name not in occupied
                    and "self." + name not in fields.get(owner, ()), "shadowed host name")
        bound = {s.get_name() for s in symbols.get_symbols() if s.is_local() or s.is_imported()}
        functions = (FUNCTIONS - {"cdiv"} - bound) | {name for owner, name in helpers if not owner}
        for (owner, name), method in edited.items():
            baseline = original.get((owner, name))
            if baseline and ast.dump(baseline) == ast.dump(method):
                continue
            parent = symbols.lookup(owner).get_namespace() if owner else symbols
            scope = parent.lookup(name).get_namespace()
            operations = dict(peers.get(owner, {}), self=targets.get((module, owner)))
            _host_body(method, baseline, scope, functions, operations, fields.get(owner, set()))
