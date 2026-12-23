"""Track shared state only where an existing boundary call needs its entry conditions.

The analysis compares the original and proposed call sites. It never executes
candidate code. Both condition versions and binding histories derive from one
sequence of writes per method, so alias lifetimes agree between the two checks.
"""

import ast
from copy import deepcopy
from itertools import islice

from inferrsi.harness.manager.stream_pool.admission import require

COLLECTION_WRITES = {
    "append", "clear", "extend", "insert", "pop", "remove", "reverse", "setdefault", "sort",
    "update",
}
COLLECTIONS = COLLECTION_WRITES | {"copy", "count", "get", "index", "items", "keys", "values"}
MUTATING_METHODS = COLLECTION_WRITES | {
    "add", "discard", "popitem", "difference_update", "intersection_update",
    "symmetric_difference_update",
}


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


def _helper_arguments(args, positional, keywords):
    """Bind a statically known call without executing the helper or its defaults."""
    params = args.posonlyargs + args.args
    allowed = {p.arg for p in args.args + args.kwonlyargs}
    if (args.vararg or args.kwarg or len(positional) > len(params)
            or any(isinstance(arg, ast.Starred) for arg in positional)):
        return None
    bound = {p.arg: value for p, value in zip(params, positional, strict=False)}
    for name, value in keywords.items():
        if name not in allowed or name in bound:
            return None
        bound[name] = value
    defaults = [None] * (len(params) - len(args.defaults)) + args.defaults + args.kw_defaults
    for param, default in zip(params + args.kwonlyargs, defaults, strict=True):
        if bound.setdefault(param.arg, default) is None:
            return None
    return bound


def helper_returns(nodes, helpers):
    """Propagate argument origins through straight-line assignments on detached expressions.

    Each helper expands at most once per projection. Unknown paths retain the union of
    possible argument aliases, using the same value selection as a Boolean expression.
    Call and scope admission always inspect the unmodified source tree.
    """
    if not helpers:
        return {}
    results = {}

    def project(call, seen):
        helper = helpers.get(_object_name(call.func))
        if helper is None:
            return call
        positional = [results.get(arg, arg) for arg in call.args]
        keywords = {kw.arg: results.get(kw.value, kw.value) for kw in call.keywords}
        unknown = ast.BoolOp(op=ast.Or(), values=positional + list(keywords.values()))
        if isinstance(call.func, ast.Attribute):
            positional.insert(0, call.func.value)
        bound = _helper_arguments(helper.args, positional, keywords)
        if bound is None or helper in seen or len(seen) >= 16:
            return unknown
        seen.add(helper)

        class Resolve(ast.NodeTransformer):
            def visit_Name(self, node):
                return bound.get(node.id, node)

            def visit_Call(self, node):
                return project(self.generic_visit(node), seen)

        resolve = Resolve()
        for statement in helper.body:
            if isinstance(statement, ast.Return) and statement.value:
                result = resolve.visit(deepcopy(statement.value))
                if next(islice(ast.walk(result), 512, None), None) is None:
                    return result
                break
            if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or not statement.value:
                break
            value = resolve.visit(deepcopy(statement.value))
            targets = (statement.targets if isinstance(statement, ast.Assign)
                       else (statement.target,))
            for target in targets:
                for site, item, member in _alias_sources(target, value):
                    if member or not isinstance(site, ast.Name):
                        return unknown
                    bound[site.id] = item
        return unknown

    calls = [node for node in nodes if isinstance(node, ast.Call)
             and isinstance(node.func, (ast.Name, ast.Attribute))]
    for call in reversed(calls):
        value = project(call, set())
        if value is not call:
            results[call] = value
    return results


def _host_writes(method, returned):
    """Identify mutable references, splitting local lifetimes at unconditional rebindings."""
    aliases, bindings, mutations = {}, {}, []
    unconditional, sequences = set(method.body), set()

    def roots(expr, member=False):
        expr = returned.get(expr, expr)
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

    for node in (n for statement in method.body for n in ast.walk(statement)):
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
        value = returned.get(value, value)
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


def _host_bindings(paths, receivers, guards, retained, writes):
    assignments = {}
    for name, site, node in writes:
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


def _host_paths(method, history):
    """Associate calls and the writes that can affect them with their control conditions."""
    exits = (ast.Return, ast.Raise, ast.Break, ast.Continue)
    stores, sources, derived = {}, {}, {}
    writes, first_mutation = set(), {}
    for name, site, node in history:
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
        # A single conditional return and the complementary branch impose
        # the same precondition on subsequent calls in the same block.
        if kind in ("exit-Return.Ifbody", "exit-Return.Iforelse"):
            kind = "orelse" if kind.endswith("body") else "body"
            test, = test.elts
        while kind in ("body", "orelse") and isinstance(test, ast.UnaryOp) and isinstance(
            test.op, ast.Not
        ):
            kind = "orelse" if kind == "body" else "body"
            test = test.operand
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


def _retains_guards(original, current):
    """Additional conditions may narrow execution without removing an existing guard."""
    index = 0
    for guard in current:
        if index < len(original) and guard == original[index]:
            index += 1
        elif guard[0] not in ("body", "orelse") and not guard[0].startswith("exit-"):
            return False
    return index == len(original)


def verify_boundaries(method, baseline, boundaries, returned, wrappers, forwarded, reachable):
    """Resolve a new edge transitively or retain it with its original entry conditions."""
    if not boundaries:
        return
    inherited = {}
    prior = list(_host_writes(baseline, {})) if baseline else []
    old_paths = dict(_host_paths(baseline, prior)) if baseline else {}
    for call, guards in old_paths.items():
        if isinstance(call, ast.Call):
            inherited.setdefault(ast.dump(call), []).append(guards)
    writes = list(_host_writes(method, returned))
    paths = dict(_host_paths(method, writes))
    receivers, guard_names, retained = set(), {}, {}
    for call, original, callee, callback in boundaries:
        previous = inherited.get(ast.dump(original), ())
        path = next((p for p in previous if _retains_guards(p, paths[call])), None)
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
        require(not callback, "unclassified host callback")
        require(callee is not None, "unclassified host receiver")
        reachable.add(callee)
    require(_host_bindings(old_paths, receivers, guard_names, {}, prior)
            == _host_bindings(paths, receivers, guard_names, retained, writes),
            "unverified host receiver bindings")
