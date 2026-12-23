import ast
import builtins
import symtable
from collections import Counter
from copy import copy, deepcopy

from inferrsi.harness.manager.stream_pool.admission import require

if __package__:
    from . import host_effects
else:
    import host_effects

COLLECTIONS = host_effects.COLLECTIONS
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
            if (rows is None and isinstance(value, ast.Subscript)
                    and isinstance(value.slice, ast.Slice)
                    and _receiver(value.value, aliases, rows) == "collection"):
                aliases[name] = "collection"
            else:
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


def _forwarded_method(method):
    args = method.args
    if (len(method.body) != 1 or not isinstance(method.body[0], ast.Return)
            or args.vararg or args.kwarg or args.kwonlyargs or args.defaults):
        return None
    call = method.body[0].value
    params = (args.posonlyargs + args.args)[1:]
    if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name) and call.func.value.id == "self"
            and not call.keywords and len(call.args) == len(params)
            and all(isinstance(v, ast.Name) and v.id == p.arg
                    for v, p in zip(call.args, params, strict=True))):
        return call.func.attr
    return None


def _local_operations(method, helpers, functions, bindings):
    """Identify calls on values confined to a local scope, without evaluating their contents."""
    pure = set()
    allowed = functions & FUNCTIONS

    def closed(nodes, names):
        targets = {n.func for n in nodes if isinstance(n, ast.Call)}
        receivers = {t.value for t in targets if isinstance(t, ast.Attribute)
                     and isinstance(t.value, ast.Name) and t.value.id == "self"
                     and "self." + t.attr in pure}
        receivers.update(n.annotation for n in nodes if isinstance(n, ast.AnnAssign))
        receivers.update(n.value for n in nodes if isinstance(n, ast.keyword) and n.arg == "key"
                         and isinstance(n.value, ast.Name) and n.value.id in allowed)
        receivers.update(t.value for t in targets if isinstance(t, ast.Attribute)
                         and isinstance(t.value, ast.Name)
                         and t.value.id in {"list", "dict", "set"} & allowed)
        for target in targets:
            if isinstance(target, ast.Lambda):
                params = {a.arg for a in ast.walk(target.args) if isinstance(a, ast.arg)}
                receivers.update(n for n in ast.walk(target.body)
                                 if isinstance(n, ast.Name) and n.id in params)
        return all(n.id in names or n in receivers or n in targets and n.id in allowed | pure
                   for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))

    pending = {}
    for name, helper in helpers.items():
        body = list(_nodes(helper))
        params = {n.arg for n in ast.walk(helper.args) if isinstance(n, ast.arg)}
        bound = {n.id for n in body if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        pending[name] = body, (params | bound) - {"self"}
    while resolved := {name for name, data in pending.items() if closed(*data)}:
        pure.update(resolved)
        for name in resolved:
            del pending[name]

    parameters = {n.arg for n in ast.walk(method.args) if isinstance(n, ast.arg)}
    known, local = set(), set()
    for statement in method.body:
        nodes = list(ast.walk(statement))
        if not closed(nodes, known):
            if any(isinstance(n, ast.Name) and n.id in known for n in nodes):
                known.clear()
            continue
        local.update(n for n in nodes if isinstance(n, ast.Call))
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value:
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            known.update(t.id for t in targets if isinstance(t, ast.Name)
                         and t.id not in parameters and len(bindings[t.id]) == 1)
    return local


def _bindings(nodes):
    """Keep the sources of inherited receivers fixed when the receiver is not a known peer."""
    result = {}
    for n in nodes:
        if isinstance(n, (ast.Assign, ast.Delete)):
            sites = n.targets
        elif isinstance(n, (ast.AnnAssign, ast.NamedExpr, ast.AugAssign,
                            ast.For, ast.comprehension)):
            sites = [n.target]
        else:
            continue
        for site in sites:
            for target in ast.walk(site):
                if isinstance(target, ast.Name) and not isinstance(target.ctx, ast.Load):
                    value = n.iter if isinstance(n, (ast.For, ast.comprehension)) else n
                    sources = {x.id for x in ast.walk(value) if isinstance(x, ast.Name)
                               and isinstance(x.ctx, ast.Load)}
                    result.setdefault(target.id, []).append((ast.dump(site), ast.dump(value),
                                                             sources))
    return result


def _host_calls(nodes, aliases, functions, peers, wrappers, local):
    for call in nodes:
        if not isinstance(call, ast.Call):
            continue
        target = call.func
        callback = any(kw.arg is None or kw.arg == "key" and not (
            isinstance(kw.value, ast.Name) and kw.value.id in functions & FUNCTIONS
        ) for kw in call.keywords)
        if not callback and isinstance(target, ast.Name) and target.id in functions:
            continue
        if not callback and call in local and isinstance(target, ast.Lambda):
            continue
        receiver = (_receiver(target.value, aliases, rows=None)
                    if isinstance(target, ast.Attribute) else None)
        operations = COLLECTIONS if receiver == "collection" else peers.get(receiver)
        if (not callback and isinstance(target, ast.Attribute) and target.attr in COLLECTIONS
                and (operations is COLLECTIONS or call in local)):
            continue
        callee = operations.get(target.attr) if isinstance(operations, dict) else None
        canonical = copy(call)
        if receiver and receiver != "collection":
            canonical.func = copy(target)
            canonical.func.value = ast.parse(receiver, mode="eval").body
            if callee in wrappers and not call.keywords:
                canonical.func.attr = wrappers[callee]
        yield call, canonical, callee, callback


def _host_body(method, baseline, scope, functions, peers, fields, helpers,
               wrappers, forwarded, reachable, originals):
    nodes = list(_nodes(method))
    old = list(_nodes(baseline)) if baseline else []
    aliases = _aliases(method, rows=None)
    prior = _aliases(baseline, rows=None) if baseline else {}
    inherited, origins = {}, {}
    for site, call, callee, _ in _host_calls(old, prior, functions, peers, {}, set()):
        if callee is not None:
            origins[site] = callee
        elif isinstance(site.func, ast.Name) and site.func.id in helpers:
            origins[site] = helpers[site.func.id]
        inherited.setdefault(ast.dump(call), []).append((site, call))
    bindings, original = _bindings(nodes), _bindings(old)
    require("self" not in bindings, "unverified host receiver bindings")
    own = peers.get("self") or {}
    called = {"self." + n.func.attr: own[n.func.attr] for n in nodes
              if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and isinstance(n.func.value, ast.Name) and n.func.value.id == "self"
              and n.func.attr in own}
    local = _local_operations(method, helpers | called, functions, bindings)
    retained = set()
    pairs = []
    origins.update({"self." + name: callee for name, callee in own.items()})
    for site, call, callee, callback in _host_calls(
        nodes, aliases, functions, peers, wrappers, local,
    ):
        if callee is not None:
            origins[site] = callee
        elif isinstance(site.func, ast.Name) and site.func.id in helpers:
            origins[site] = helpers[site.func.id]
        key = ast.dump(call)
        if inherited.get(key):
            pairs.append((inherited[key].pop(0), (site, call)))
            retained.update(n.id for n in ast.walk(call.func) if isinstance(n, ast.Name))
            if callee in wrappers:
                forwarded.add(callee)
            continue
        require(callee is not None and not callback, "unclassified host receiver")
        reachable.add(callee)
    if pairs:
        host_effects.verify_guards(method, baseline, pairs, helpers | origins, originals)
    checked = set()
    while retained:
        name = retained.pop()
        checked.add(name)
        require(bindings.get(name) == original.get(name), "unverified host receiver bindings")
        for _, _, sources in bindings.get(name, ()):
            retained.update(sources - checked)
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
    targets = {n.func for n in nodes if isinstance(n, ast.Call)}
    inline = {n.func for n in local if isinstance(n.func, ast.Lambda)}
    for node in nodes:
        if node in inline:
            continue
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


def _flag_fields(cls, *, frozen=False):
    """Identify plain Boolean fields initialized once on the trusted record type."""
    methods = {fn.name: fn for fn in cls.body if isinstance(fn, ast.FunctionDef)}
    if "__init__" not in methods or "__getattribute__" in methods or cls.decorator_list:
        return set()
    init = methods["__init__"]
    flags = {p.arg for p in init.args.args + init.args.kwonlyargs
             if isinstance(p.annotation, ast.Name) and p.annotation.id == "bool"}
    writes = Counter(n.attr for n in ast.walk(cls) if isinstance(n, ast.Attribute)
                     and isinstance(n.value, ast.Name) and n.value.id == "self"
                     and not isinstance(n.ctx, ast.Load))
    result = set()
    for stmt in init.body:
        match stmt:
            case ast.Assign(targets=[ast.Attribute(value=ast.Name(id="self"), attr=attr)]):
                value = stmt.value
            case _:
                continue
        if writes[attr] != 1 or attr in methods:
            continue
        if isinstance(value, ast.Name) and value.id in flags:
            result.add(attr)
        elif (frozen and isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
              and isinstance(value.func.value, ast.Name) and value.func.value.id == "self"
              and (fn := methods.get(value.func.attr)) and isinstance(fn.returns, ast.Name)
              and fn.returns.id == "bool"):
            result.add(attr)
    return result


def _affected_callers(contexts, edits, unchanged, wrappers, predicates):
    """Close the reverse call graph before comparing guards, including recursive components."""
    callers, values = {}, set()
    for method, (_, _, _, peers, _, local) in contexts.items():
        aliases = _aliases(method, rows=None)
        negated = {n.operand for n in _nodes(method) if isinstance(n, ast.UnaryOp)
                   and isinstance(n.op, ast.Not)}
        for node in _nodes(method):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if isinstance(target, ast.Name):
                callee = local.get(target.id)
            elif isinstance(target, ast.Attribute):
                owner = peers.get(_receiver(target.value, aliases, rows=None))
                callee = owner.get(target.attr) if isinstance(owner, dict) else None
            else:
                continue
            if callee is not None:
                callers.setdefault(callee, set()).add(method)
                if node not in negated or method in edits:
                    values.add(callee)

    def key(method, context, forwarding):
        _, _, functions, peers, _, _ = contexts[context]
        normalized = deepcopy(method)
        aliases = _aliases(normalized, rows=None)
        for site, call, _, _ in _host_calls(
            _nodes(normalized), aliases, functions, peers, forwarding, set(),
        ):
            site.func = call.func
        used = {n.id for n in _nodes(normalized) if isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)}
        folded = {name for name, owner in aliases.items()
                  if owner and owner.startswith("self.") and name not in used}
        return host_effects.result_key(normalized, folded)

    affected = {fn for fn, old in edits.items() if key(fn, fn, wrappers) != key(old, fn, {})
                and (fn in values or fn not in callers or fn not in predicates)}
    pending = list(affected)
    while pending:
        for method in callers.get(pending.pop(), ()):
            if method not in affected:
                affected.add(method)
                pending.append(method)
    return {fn: old for fn, old in (edits | unchanged).items() if fn in affected}


def validate_host(originals, changes, *, request_source=None):
    """Verify the whole host scope and return changed code for executable line checks."""
    modules, targets, wrappers, compiled = {}, {}, {}, {}
    predicates, request_flags = set(), set()
    if request_source is not None:
        for cls in ast.parse(request_source).body:
            if isinstance(cls, ast.ClassDef) and cls.name == "Request":
                request_flags = _flag_fields(cls, frozen=True)
    for path, data in originals.items():
        module = path.removesuffix(".py").replace("/", ".")
        source = ast.parse(data)
        proposed = ast.parse(changes[path]) if path in changes else source
        code = compile(proposed, path, "exec", dont_inherit=True)
        if path in changes:
            compiled[path] = code
        for cls in proposed.body:
            if isinstance(cls, ast.ClassDef):
                targets[module, cls.name] = {}
        modules[path] = module, source, proposed
    pending, contexts, edits, forwarded, unchanged = set(), {}, {}, set(), {}
    for path, (module, source, proposed) in modules.items():
        symbols = symtable.symtable(changes.get(path, originals[path]), path, "exec")
        peers = _host_receivers(source, targets)
        record_flags = {cls.name: _flag_fields(cls) for cls in source.body
                        if isinstance(cls, ast.ClassDef)}
        imports_request = any(isinstance(n, ast.ImportFrom) and n.module == "vllm.v1.request"
                              and not n.level
                              and any(a.name == "Request" and not a.asname for a in n.names)
                              for n in source.body)
        fields = {cls.name: {"self." + n.attr for n in ast.walk(cls)
                             if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                             and n.value.id == "self" and not n.attr.startswith("__")}
                  for cls in source.body if isinstance(cls, ast.ClassDef)}
        occupied = {n.id for n in ast.walk(source) if isinstance(n, ast.Name)} | set(dir(builtins))
        original = _host_functions(source)
        # Extraction strips bodies from the tree. Unchanged modules need only one
        # extraction, but still participate in cross-module caller verification.
        edited = original
        if proposed is not source:
            edited = _host_functions(proposed, original)
            require(ast.dump(source) == ast.dump(proposed), "change outside host functions")
        helpers = edited.keys() - original.keys()
        for owner, name in helpers:
            require(name not in occupied
                    and "self." + name not in fields.get(owner, ()), "shadowed host name")
        bound = {s.get_name() for s in symbols.get_symbols() if s.is_local() or s.is_imported()}
        functions = (FUNCTIONS - {"cdiv"} - bound) | {name for owner, name in helpers if not owner}
        module_functions = {fn: body for (cls, fn), body in edited.items()
                            if not cls and not body.decorator_list}
        for (owner, name), method in edited.items():
            if owner and not method.decorator_list:
                targets[module, owner][name] = method
            operations = dict(peers.get(owner, {}), self=targets.get((module, owner)))
            local = {("self." if cls else "") + fn: edited[cls, fn]
                     for cls, fn in helpers if not cls or cls == owner}
            local.update({node.func.id: module_functions[node.func.id] for node in _nodes(method)
                          if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                          and node.func.id in module_functions})
            contexts[method] = (symbols, owner, functions, operations,
                                fields.get(owner, set()), local)
            baseline = original.get((owner, name))
            if baseline is None:
                wrapped = _forwarded_method(method) if owner else None
                if wrapped and (owner, wrapped) in original:
                    wrappers[method] = wrapped
                else:
                    pending.add(method)
            elif baseline is not method and ast.dump(baseline) != ast.dump(method):
                edits[method] = baseline
                flags = {"self." + field for field in record_flags.get(owner, ())}
                if imports_request:
                    for p in method.args.args:
                        if isinstance(p.annotation, ast.Name) and p.annotation.id == "Request":
                            flags.update(f"{p.arg}.{field}" for field in request_flags)
                if flags and host_effects.predicate_swap(baseline, method, flags):
                    predicates.add(method)
            else:
                unchanged[method] = baseline

    affected = _affected_callers(contexts, edits, unchanged, wrappers, predicates)

    def verify(method, baseline=None):
        symbols, owner, functions, peers, fields, helpers = contexts[method]
        parent = symbols.lookup(owner).get_namespace() if owner else symbols
        scope = parent.lookup(method.name).get_namespace()
        _host_body(method, baseline, scope, functions, peers, fields, helpers,
                   wrappers, forwarded, pending, affected)

    for method, baseline in (edits | affected).items():
        verify(method, baseline)
    pending.update(wrappers.keys() - forwarded)
    checked = set()
    while pending:
        method = pending.pop()
        if method not in checked:
            checked.add(method)
            verify(method)
    return compiled
