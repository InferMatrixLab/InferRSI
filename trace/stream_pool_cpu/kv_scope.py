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
COLLECTION_WRITES = {
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "setdefault", "sort",
    "update",
}
COLLECTIONS = COLLECTION_WRITES | {"copy", "count", "get", "index", "items", "keys", "values"}
MUTATING_METHODS = COLLECTION_WRITES | {
    "add", "discard", "popitem", "difference_update", "intersection_update",
    "symmetric_difference_update",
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


def _aliases(method, rows="self.req_to_blocks", returned=None):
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
            value = (returned or {}).get(value, value)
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


def _root_name(expr):
    while isinstance(expr, (ast.Attribute, ast.Subscript)):
        expr = expr.value
    return expr.id if isinstance(expr, ast.Name) else None


def _object_name(expr):
    while isinstance(expr, ast.Subscript):
        expr = expr.value
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        return f"{expr.value.id}.{expr.attr}"
    return _root_name(expr)


def _host_reads(expr):
    for node in ast.walk(expr):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            yield node.id, (node.lineno, node.col_offset)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            yield _object_name(node), (node.lineno, node.col_offset)


def _copies_on_slice(expr, sequences):
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Slice):
        return _copies_on_slice(expr.value, sequences)
    return (isinstance(expr, (ast.List, ast.ListComp, ast.Tuple))
            or isinstance(expr, ast.Name) and expr.id in sequences
            or isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id in {"list", "tuple", "sorted"})


def _alias_values(expr, sequences, member=False):
    """Separate a collection from the references shared by its shallow copies."""
    if isinstance(expr, ast.IfExp):
        yield from _alias_values(expr.body, sequences, member)
        yield from _alias_values(expr.orelse, sequences, member)
    elif isinstance(expr, ast.BoolOp):
        for value in expr.values:
            yield from _alias_values(value, sequences, member)
    elif isinstance(expr, ast.NamedExpr):
        yield from _alias_values(expr.target, sequences, member)
    elif isinstance(expr, ast.Subscript):
        if member or not isinstance(expr.slice, ast.Slice):
            yield from _alias_values(expr.value, sequences, True)
        elif not _copies_on_slice(expr.value, sequences):
            yield from _alias_values(expr.value, sequences)
    elif isinstance(expr, ast.Starred):
        yield from _alias_values(expr.value, sequences, True)
    elif member and isinstance(expr, (ast.ListComp, ast.GeneratorExp, ast.DictComp)):
        item = expr.value if isinstance(expr, ast.DictComp) else expr.elt
        yield from _alias_values(item, sequences)
    elif isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            if expr.func.attr in {"get", "pop", "setdefault"}:
                yield from _alias_values(expr.func.value, sequences, True)
                if len(expr.args) > 1:
                    yield from _alias_values(expr.args[1], sequences, member)
            elif member and expr.func.attr in {"copy", "values"}:
                yield from _alias_values(expr.func.value, sequences, True)
        elif (member and isinstance(expr.func, ast.Name) and expr.args
              and expr.func.id in {"list", "tuple", "dict", "sorted", "reversed"}):
            yield from _alias_values(expr.args[0], sequences, True)
    elif member and isinstance(expr, (ast.Tuple, ast.List, ast.Dict)):
        for item in expr.values if isinstance(expr, ast.Dict) else expr.elts:
            yield from _alias_values(item, sequences)
    elif source := _object_name(expr):
        yield source, member


def _alias_sources(target, value, member=False):
    """Match explicit unpacking by position while retaining ambiguous iterable sources."""
    if isinstance(target, ast.Starred) and isinstance(target.value, (ast.Tuple, ast.List)):
        target = target.value
    if isinstance(target, (ast.Tuple, ast.List)):
        if (not member and isinstance(value, (ast.Tuple, ast.List))
                and len(target.elts) == len(value.elts)
                and not any(isinstance(t, ast.Starred) for t in target.elts + value.elts)):
            for site, item in zip(target.elts, value.elts, strict=True):
                yield from _alias_sources(site, item)
        else:
            for site in target.elts:
                yield from _alias_sources(site, value, True)
    else:
        yield target, value, member


def _mutates_object(site, node):
    return not isinstance(site, ast.Name) or isinstance(node, ast.AugAssign)


def _helper_returns(nodes, helpers):
    """Project single-return helpers onto caller expressions for alias analysis only."""
    results = {}
    for call in nodes:
        if not isinstance(call, ast.Call) or len(call.args) + len(call.keywords) != 1:
            continue
        if not isinstance(call.func, (ast.Name, ast.Attribute)):
            continue
        helper = helpers.get(_object_name(call.func))
        if not helper or len(helper.body) != 1 or not isinstance(helper.body[0], ast.Return):
            continue
        args = helper.args
        params = args.posonlyargs + args.args
        if isinstance(call.func, ast.Attribute):
            params = params[1:]
        if len(params) != 1 or args.kwonlyargs or args.vararg or args.kwarg:
            continue
        name = params[0].arg
        if call.keywords and (params[0] in args.posonlyargs or call.keywords[0].arg != name):
            continue
        arg = call.args[0] if call.args else call.keywords[0].value
        if isinstance(arg, ast.Starred):
            continue
        value = helper.body[0].value
        match value:
            case ast.Name(id=param) if param == name:
                results[call] = arg
            case ast.Call(func=ast.Name(id="list"), args=[ast.Name(id=param)],
                          keywords=[]) if param == name:
                results[call] = copy(value)
                results[call].args = [arg]
            case ast.Subscript(value=ast.Name(id=param), slice=ast.Slice()) if param == name:
                results[call] = copy(value)
                results[call].value = arg
    return results


def _host_writes(nodes, body=(), returned=None):
    """Identify mutable references, splitting local lifetimes at unconditional rebindings."""
    aliases, bindings, mutations = {}, {}, []
    unconditional, sequences = set(body), set()

    def roots(expr, member=False):
        return {(name, inner, bindings.get(name))
                for name, inner in _alias_values(expr, sequences, member)}

    def link(target, sources):
        for source in sources:
            aliases.setdefault(target, set()).add(source)
            aliases.setdefault(source, set()).add(target)

    def mutate(site, node):
        obj = site if isinstance(site, ast.Name) else site.value
        pending = roots(obj)
        if isinstance(node, ast.AugAssign) or (
            isinstance(site, ast.Attribute) and not isinstance(node, ast.Call)
        ):
            pending.update(roots(site))
        if pending and (name := _root_name(site)):
            pending.add((name, False, bindings.get(name)))
        mutations.append((site, node, pending))

    for node in nodes:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            op = node.func.attr
            if op in MUTATING_METHODS:
                mutate(node.func, node)
                if op in {"append", "insert", "extend", "update"} and node.args:
                    for owner in roots(node.func.value, True):
                        link(owner, roots(node.args[-1], op in {"extend", "update"}))
            continue
        loop = isinstance(node, (ast.For, ast.comprehension))
        if isinstance(node, ast.AnnAssign) and node.value is None:
            continue
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = node.targets
        elif loop or isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = (node.target,)
        else:
            continue
        value = node.iter if loop else getattr(node, "value", None)
        value = (returned or {}).get(value, value)
        for target in targets:
            for site, item, member in _alias_sources(target, value, loop):
                starred = isinstance(site, ast.Starred)
                if starred:
                    site = site.value
                if _mutates_object(site, node):
                    mutate(site, node)
                    if isinstance(site, ast.Subscript) and isinstance(node, ast.Assign):
                        for owner in roots(site.value, True):
                            link(owner, roots(item, member or isinstance(site.slice, ast.Slice)))
                    continue
                name = site.id
                direct = set() if starred else roots(item, member)
                nested = roots(item, True)
                rebind = node in unconditional and not loop and site is target and len(targets) == 1
                if rebind:
                    bindings[name] = site
                if rebind and _copies_on_slice(item, sequences):
                    sequences.add(name)
                else:
                    sequences.discard(name)
                if len(targets) > 1:
                    for other in targets:
                        if isinstance(other, ast.Name):
                            direct.update(roots(other))
                link((name, False, bindings.get(name)), direct)
                link((name, True, bindings.get(name)), nested - direct)
                yield name, site, node
    for site, node, pending in mutations:
        seen = set()
        while pending:
            key = pending.pop()
            if key not in seen:
                seen.add(key)
                name, member, binding = key
                if member:
                    pending.add((name, False, binding))
                else:
                    yield name, site, node
                pending.update(aliases.get(key, ()))


def _host_bindings(paths, receivers, guards, retained, method, returned=None):
    assignments = {}
    for name, site, node in _host_writes(paths, method.body if method else (), returned):
        if name not in guards and (name not in receivers or not isinstance(site, ast.Name)):
            continue
        match node:
            case ast.Assign(targets=[ast.Name()], value=value) | ast.AnnAssign(
                target=ast.Name(), value=ast.expr() as value
            ):
                signature = ast.dump(retained.get(value, value))
            case ast.Call():
                signature = ast.dump(retained.get(node, node))
            case ast.For() | ast.comprehension():
                signature = (ast.dump(node.target), ast.dump(node.iter))
            case _:
                signature = ast.dump(node)
        position = site.lineno, site.col_offset
        branches = tuple((kind, test) for kind, test, _ in paths[node]
                         if not kind.startswith("exit-"))
        assignments.setdefault(name, []).append((position, (signature, branches)))
    result = {}
    for name, writes in assignments.items():
        limit = None if name in receivers else guards.get(name)
        history = sorted(writes, key=lambda item: item[0])[:limit]
        if history:
            result[name] = [value for _, value in history]
    return result


def _host_paths(method, returned=None):
    """Associate calls and the writes that can affect them with their control conditions."""
    exits = (ast.Return, ast.Raise, ast.Break, ast.Continue)
    stores, sources, derived = {}, {}, {}
    writes, first_mutation = set(), {}
    for name, site, node in _host_writes(_nodes(method), method.body, returned):
        writes.add(node)
        position = site.lineno, site.col_offset
        stores.setdefault(name, []).append(position)
        if _mutates_object(site, node):
            first_mutation[name] = min(position, first_mutation.get(name, position))
            obj = site.value if isinstance(node, ast.Call) else site
            if _root_name(site) == name and _object_name(obj) != name:
                continue
            if isinstance(node, ast.Call):
                for arg in (*node.args, *node.keywords):
                    sources.setdefault(name, []).extend(_host_reads(arg))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and node.value:
                sources.setdefault(name, []).extend(_host_reads(node.value))
            if isinstance(site, ast.Subscript):
                sources.setdefault(name, []).extend(_host_reads(site))
        if isinstance(site, ast.Name) and isinstance(node, (ast.Assign, ast.AnnAssign,
                                                           ast.NamedExpr)) and node.value:
            value = node.value
            inputs = list(_host_reads(value))
            derived.setdefault(name, []).extend(inputs)
            if (isinstance(value, (ast.Name, ast.Tuple, ast.List, ast.UnaryOp, ast.Compare,
                                   ast.Subscript))
                    or isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id in {"bool", "len"}):
                sources.setdefault(name, []).extend(inputs)

    boundaries = [(s.end_lineno, s.end_col_offset) for s in method.body]
    delayed = {end for end, statement in zip(boundaries, method.body, strict=True)
               if any(isinstance(n, ast.GeneratorExp) for n in ast.walk(statement))}

    def dependencies(roots, graph, end):
        pending = list(roots)
        seen = set()
        while pending:
            read = pending.pop()
            if read not in seen:
                seen.add(read)
                pending.extend(dep for dep in graph.get(read[0], ()) if dep[1] < end)
        return seen

    def guard(kind, test):
        roots = list(_host_reads(test))
        last = max((pos for _, pos in roots), default=(0, 0))
        end = next(bound for bound in boundaries if bound > last)
        if end in delayed:
            end = boundaries[-1]
        reads = dependencies(roots, sources, end)
        if first_mutation:
            reads.update((name, pos) for name, pos in dependencies(reads, derived, end)
                         if name in first_mutation and first_mutation[name] < pos)
        versions = set()
        for name, position in reads:
            writes = stores.get(name, ())
            versions.add((name, sum(pos < position for pos in writes),
                          sum(pos < end for pos in writes)))
        return kind, ast.dump(test), sorted(versions)

    def transfers(statement, kinds=exits, conditions=()):
        if isinstance(statement, kinds):
            test = ast.Tuple(elts=[expr for _, expr in conditions], ctx=ast.Load())
            branches = ".".join(branch for branch, _ in conditions)
            yield guard(f"exit-{type(statement).__name__}.{branches}", test)
        elif isinstance(statement, (ast.If, ast.For, ast.While)):
            if not isinstance(statement, ast.If):
                kinds = (ast.Return, ast.Raise)
            test = statement.iter if isinstance(statement, ast.For) else statement.test
            for branch in ("body", "orelse"):
                path = conditions + ((type(statement).__name__ + branch, test),)
                for child in getattr(statement, branch):
                    yield from transfers(child, kinds, path)
        elif isinstance(statement, ast.Assert):
            yield guard("exit-assert", statement.test)
        elif isinstance(statement, ast.Try) and any(
            isinstance(child, kinds) for child in ast.walk(statement)
        ):
            yield guard("exit-try", statement)

    def visit(node, guards, parent=None):
        if isinstance(node, ast.Call) or node in writes:
            yield node, guards
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if isinstance(node, ast.GeneratorExp):
                guards += (guard("generator-use", parent),)
                if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    names = {n.id for n in ast.walk(parent) if isinstance(n, ast.Name)
                             and isinstance(n.ctx, ast.Store)}
                    for statement in method.body:
                        if any(name in names for name, _ in _host_reads(statement)):
                            guards += (guard("generator-read", statement),)
            for generator in node.generators:
                yield generator, guards
                yield from visit(generator.iter, guards, generator)
                guards += (guard(type(node).__name__, generator.iter),)
                for test in generator.ifs:
                    yield from visit(test, guards, generator)
                    guards += (guard("filter", test),)
            results = (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)
            for result in results:
                yield from visit(result, guards, node)
            return
        for field, value in ast.iter_fields(node):
            path = guards
            if isinstance(node, ast.Assert) and field == "msg":
                path += (guard("assert-message", node.test),)
            if isinstance(node, ast.Try) and field in ("handlers", "orelse"):
                path += (guard("try-" + field, ast.Module(body=node.body, type_ignores=[])),)
            if isinstance(node, (ast.If, ast.IfExp)) and field in ("body", "orelse"):
                path += (guard(field, node.test),)
            if isinstance(node, ast.While) and field in ("body", "orelse"):
                path += (guard("while-" + field, node.test),)
            if isinstance(node, ast.For) and field in ("body", "orelse"):
                path += (guard("for-" + field, node.iter),)
            if isinstance(node, (ast.For, ast.While)) and field == "body":
                for statement in node.body:
                    path += tuple(transfers(statement, (ast.Break, ast.Return, ast.Raise)))
            if isinstance(node, (ast.For, ast.While)) and field == "orelse" and value:
                path += (guard("loop-completion", ast.Module(body=node.body, type_ignores=[])),)
            if isinstance(value, ast.AST):
                yield from visit(value, path, node)
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    if isinstance(item, ast.AST):
                        if isinstance(node, ast.Compare) and field == "comparators" and index:
                            prefix = ast.Compare(left=node.left, ops=node.ops[:index],
                                                 comparators=value[:index])
                            path += (guard("comparison", prefix),)
                        yield from visit(item, path, node)
                        if isinstance(node, ast.BoolOp):
                            path += (guard(type(node.op).__name__, item),)
                        if isinstance(item, ast.stmt):
                            path += tuple(transfers(item))

    yield from visit(ast.Module(body=method.body, type_ignores=[]), ())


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


def _retains_guards(original, current):
    """Additional conditions may narrow execution without removing an existing guard."""
    index = 0
    for guard in current:
        if index < len(original) and guard == original[index]:
            index += 1
        elif guard[0] not in ("body", "orelse") and not guard[0].startswith("exit-"):
            return False
    return index == len(original)


def _host_body(method, baseline, scope, functions, peers, fields, helpers,
               wrappers, forwarded, reachable):
    nodes = list(_nodes(method))
    old = list(_nodes(baseline)) if baseline else []
    returned = _helper_returns(nodes, helpers)
    aliases = _aliases(method, rows=None, returned=returned)
    inherited = {}
    old_paths = dict(_host_paths(baseline)) if baseline else {}
    for call, guards in old_paths.items():
        if isinstance(call, ast.Call):
            inherited.setdefault(ast.dump(call), []).append(guards)
    paths = dict(_host_paths(method, returned))
    calls = {node: path for node, path in paths.items() if isinstance(node, ast.Call)}
    receivers = set()
    guard_names = {}
    retained = {}
    for call, guards in calls.items():
        target = call.func
        receiver = None
        if isinstance(target, ast.Attribute):
            receiver = _receiver(target.value, aliases, rows=None)
        operations = COLLECTIONS if receiver == "collection" else peers.get(receiver)
        callee = operations.get(target.attr) if isinstance(operations, dict) else None
        original = call
        if receiver and receiver != "collection":
            original = copy(call)
            original.func = copy(target)
            original.func.value = ast.parse(receiver, mode="eval").body
            if callee in wrappers and not call.keywords:
                original.func.attr = wrappers[callee]
        previous = inherited.get(ast.dump(original), ())
        path = next((p for p in previous if _retains_guards(p, guards)), None)
        if path is not None:
            previous.remove(path)
            retained[call] = original
            if callee in wrappers:
                forwarded.add(callee)
            receivers.update(n.id for n in ast.walk(original.func) if isinstance(n, ast.Name))
            for _, _, reads in path:
                for name, _, limit in reads:
                    guard_names[name] = max(guard_names.get(name, 0), limit)
            continue
        require(all(kw.arg not in (None, "key") for kw in call.keywords),
                "unclassified host callback")
        if isinstance(target, ast.Name):
            require(target.id in functions, "unclassified host function")
        else:
            require(isinstance(target, ast.Attribute), "unclassified host call")
            if operations is COLLECTIONS:
                require(target.attr in COLLECTIONS, "unclassified collection operation")
            else:
                require(callee is not None, "unclassified host receiver")
                reachable.add(callee)
    require(_host_bindings(old_paths, receivers, guard_names, {}, baseline)
            == _host_bindings(paths, receivers, guard_names, retained, method, returned),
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
    modules, targets, wrappers = {}, {}, {}
    for path, data in originals.items():
        module = path.removesuffix(".py").replace("/", ".")
        source = ast.parse(data)
        proposed = ast.parse(changes.get(path, data))
        compile(proposed, path, "exec", dont_inherit=True)
        for cls in proposed.body:
            if isinstance(cls, ast.ClassDef):
                targets[module, cls.name] = {}
        modules[path] = module, source, proposed
    pending, contexts, edits, forwarded = set(), {}, [], set()
    for path, (module, source, proposed) in modules.items():
        symbols = symtable.symtable(changes.get(path, originals[path]), path, "exec")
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
            if owner and not method.decorator_list:
                targets[module, owner][name] = method
            operations = dict(peers.get(owner, {}), self=targets.get((module, owner)))
            local = {("self." if cls else "") + fn: edited[cls, fn]
                     for cls, fn in helpers if not cls or cls == owner}
            contexts[method] = (symbols, owner, functions, operations,
                                fields.get(owner, set()), local)
            baseline = original.get((owner, name))
            if baseline is None:
                wrapped = _forwarded_method(method) if owner else None
                if wrapped and (owner, wrapped) in original:
                    wrappers[method] = wrapped
                else:
                    pending.add(method)
            elif ast.dump(baseline) != ast.dump(method):
                edits.append((method, baseline))

    def verify(method, baseline=None):
        symbols, owner, functions, peers, fields, helpers = contexts[method]
        parent = symbols.lookup(owner).get_namespace() if owner else symbols
        scope = parent.lookup(method.name).get_namespace()
        _host_body(method, baseline, scope, functions, peers, fields, helpers,
                   wrappers, forwarded, pending)

    for method, baseline in edits:
        verify(method, baseline)
    pending.update(wrappers.keys() - forwarded)
    checked = set()
    while pending:
        method = pending.pop()
        if method not in checked:
            checked.add(method)
            verify(method)
