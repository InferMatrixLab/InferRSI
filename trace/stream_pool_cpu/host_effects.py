"""Compare entry conditions only for inherited calls that cross the host boundary."""

import ast
from copy import deepcopy
from functools import cache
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


def _alias_values(returned, expr, sequences, member=False):
    """Separate a collection from the references shared by its shallow copies."""
    expr = returned.get(expr, expr)
    if isinstance(expr, ast.IfExp):
        yield from _alias_values(returned, expr.body, sequences, member)
        yield from _alias_values(returned, expr.orelse, sequences, member)
    elif isinstance(expr, ast.BoolOp):
        for value in expr.values:
            yield from _alias_values(returned, value, sequences, member)
    elif isinstance(expr, ast.NamedExpr):
        yield from _alias_values(returned, expr.target, sequences, member)
    elif isinstance(expr, ast.Subscript):
        if member or not isinstance(expr.slice, ast.Slice):
            yield from _alias_values(returned, expr.value, sequences, True)
        elif not _copies_on_slice(expr.value, sequences):
            yield from _alias_values(returned, expr.value, sequences)
    elif isinstance(expr, ast.Starred):
        yield from _alias_values(returned, expr.value, sequences, True)
    elif member and isinstance(expr, (ast.ListComp, ast.GeneratorExp, ast.DictComp)):
        item = expr.value if isinstance(expr, ast.DictComp) else expr.elt
        yield from _alias_values(returned, item, sequences)
    elif isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Attribute):
            if expr.func.attr in {"get", "pop", "setdefault"}:
                yield from _alias_values(returned, expr.func.value, sequences, True)
                if len(expr.args) > 1:
                    yield from _alias_values(returned, expr.args[1], sequences, member)
            elif (expr.func.attr == "copy" and not (expr.args or expr.keywords)
                  and _copies_on_slice(expr.func.value, sequences)):
                if member:
                    yield from _alias_values(returned, expr.func.value, sequences, True)
                return
            else:
                yield from _alias_values(returned, expr.func.value, sequences, member)
        elif isinstance(expr.func, ast.Name) and expr.func.id in {
            "list", "tuple", "dict", "sorted", "reversed", "set"
        }:
            if member and expr.args:
                yield from _alias_values(returned, expr.args[0], sequences, True)
            return
        for arg in (*expr.args, *(kw.value for kw in expr.keywords)):
            yield from _alias_values(returned, arg, sequences, member)
    elif member and isinstance(expr, (ast.Tuple, ast.List, ast.Dict)):
        for item in expr.values if isinstance(expr, ast.Dict) else expr.elts:
            yield from _alias_values(returned, item, sequences)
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


def _receiver_sources(call, helpers):
    """Include the bound object and the fields accessed by its implementation."""
    if not isinstance(call.func, ast.Attribute):
        return
    receiver = call.func.value
    yield receiver
    if not isinstance(receiver, ast.Name) or receiver.id != "self":
        return
    pending = [helpers.get(call, helpers.get(_object_name(call.func)))]
    seen, fields = set(), set()
    while pending:
        fn = pending.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        for node in ast.walk(fn):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id == "self" and node.attr not in fields):
                fields.add(node.attr)
                yield node
                pending.append(helpers.get(_object_name(node)))


def helper_returns(nodes, helpers):
    """Propagate argument origins through straight-line assignments on detached expressions.

    Each helper expands at most once per projection. Unknown paths retain the union of
    possible argument aliases, using the same value selection as a Boolean expression.
    Call and scope admission always inspect the unmodified source tree.
    """
    results, uncertain = {}, set()

    def project(call, seen):
        helper = call.func if isinstance(call.func, ast.Lambda) else helpers.get(
            call, helpers.get(_object_name(call.func))
        )
        if helper is None:
            if seen and not (isinstance(call.func, ast.Name) and call.func.id in
                             {"list", "tuple", "sorted", "dict", "set", "len", "bool"}):
                uncertain.add(origin)
            return call
        positional = [results.get(arg, arg) for arg in call.args]
        keywords = {kw.arg: results.get(kw.value, kw.value) for kw in call.keywords}
        if isinstance(call.func, ast.Attribute):
            positional.insert(0, call.func.value)

        def unknown():
            uncertain.add(origin)
            sources = [*call.args, *(kw.value for kw in call.keywords)]
            sources.extend(_receiver_sources(call, helpers))
            return ast.BoolOp(op=ast.Or(), values=[results.get(x, x) for x in sources])

        bound = _helper_arguments(helper.args, positional, keywords)
        if bound is None or helper in seen or len(seen) >= 16:
            return unknown()
        seen.add(helper)

        class Resolve(ast.NodeTransformer):
            def visit_Name(self, node):
                return bound.get(node.id, node)

            def visit_Call(self, node):
                return project(self.generic_visit(node), seen)

        resolve = Resolve()
        if isinstance(helper, ast.Lambda):
            return resolve.visit(deepcopy(helper.body))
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
                        return unknown()
                    bound[site.id] = item
        return unknown()

    calls = [node for node in nodes if isinstance(node, ast.Call)
             and isinstance(node.func, (ast.Name, ast.Attribute, ast.Lambda))]
    for origin in reversed(calls):
        value = project(origin, set())
        if value is not origin:
            results[origin] = value
    return results, uncertain


def _host_writes(method, returned, uncertain, helpers):
    """Find aliases sharing a possible origin without merging independent call arguments."""
    parents, aliases, bindings, mutations = {}, {}, {}, []
    unconditional, sequences = set(method.body), set()

    def roots(expr, member=False):
        return {(name, inner, bindings.get(name))
                for name, inner in _alias_values(returned, expr, sequences, member)}

    def link(target, sources):
        for source in sources:
            parents.setdefault(target, set()).add(source)
            aliases.setdefault(source, set()).add(target)

    def mutate(site, node, obj=None):
        if obj is None:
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
        if node in uncertain:
            for receiver in _receiver_sources(node, helpers):
                mutate(node.func.value, node, receiver)
            for arg in [*node.args, *(kw.value for kw in node.keywords)]:
                mutate(arg, node, arg)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            op = node.func.attr
            if op in MUTATING_METHODS:
                receiver = node.func.value
                if (isinstance(receiver, ast.Name) and receiver.id in {"list", "dict", "set"}
                        and node.args):
                    receiver = node.args[0]
                mutate(node.func, node, receiver)
                if op in {"append", "insert", "extend", "update"} and node.args:
                    for owner in roots(receiver, True):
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
                    if isinstance(site, ast.Attribute) and isinstance(node, ast.Assign):
                        for owner in roots(site):
                            link(owner, roots(item, member))
                            for other in targets:
                                if isinstance(other, ast.Name):
                                    link(owner, roots(other))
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
        origins = set()
        while pending:
            key = pending.pop()
            if key not in origins:
                origins.add(key)
                pending.update(parents.get(key, ()))
        pending = origins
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


def _conditions(method):
    """Index lexical guards and preceding transfers, without deciding which path executes."""
    exits = (ast.Return, ast.Raise, ast.Break, ast.Continue, ast.Assert)
    loops = (ast.For, ast.While)

    def branch(kind, test):
        while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            kind = "orelse" if kind == "body" else "body"
            test = test.operand
        return kind, test

    def visit(node, path, parent=None):
        yield node, path
        for field, values in ast.iter_fields(node):
            prefix = path
            if field in ("body", "orelse"):
                if isinstance(node, (ast.If, ast.IfExp)):
                    prefix += (branch(field, node.test),)
                elif isinstance(node, loops):
                    source = node.iter if isinstance(node, ast.For) else node.test
                    prefix += (("loop-" + field, source),)
                    for step in node.body:
                        if any(isinstance(n, (ast.Break, ast.Return, ast.Raise))
                               for n in ast.walk(step)):
                            prefix += (("loop-exit", step),)
            if isinstance(node, ast.Assert) and field == "msg":
                prefix += (("assert", node.test),)
            if isinstance(node, (ast.Try, ast.ListComp, ast.DictComp, ast.SetComp)):
                prefix += ((type(node).__name__, node),)
            if isinstance(node, ast.GeneratorExp):
                prefix += (("deferred", parent),)
                if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                    names = {n.id for n in ast.walk(parent) if isinstance(n, ast.Name)
                             and isinstance(n.ctx, ast.Store)}
                    prefix += tuple(("consume", stmt) for stmt in method.body
                                    if any(name in names for name, _ in _host_reads(stmt)))
            if isinstance(values, ast.AST):
                yield from visit(values, prefix, node)
            elif isinstance(values, list):
                for index, value in enumerate(values):
                    if not isinstance(value, ast.AST):
                        continue
                    if index and isinstance(node, ast.Compare):
                        prefix += (("comparison", node),)
                    yield from visit(value, prefix, node)
                    if isinstance(node, ast.BoolOp):
                        prefix += ((type(node.op).__name__, value),)
                    if isinstance(value, ast.stmt):
                        if (isinstance(value, ast.If) and len(value.body) == 1
                                and isinstance(value.body[0], (ast.Return, ast.Continue))
                                and not value.orelse):
                            prefix += (branch("orelse", value.test),)
                        elif any(isinstance(n, exits) and not (
                            isinstance(value, loops) and isinstance(n, (ast.Continue, ast.Break))
                        ) for n in ast.walk(value)):
                            prefix += (("transfer", value),)

    yield from visit(method, ())


def predicate_swap(original, candidate, fields):
    """Compare two plain flag reads only at call sites consuming a truth value."""
    def flags(fn):
        if not isinstance(fn.returns, ast.Name) or fn.returns.id != "bool":
            return None
        body = [n for n in fn.body if not isinstance(n, ast.Expr)
                or not isinstance(n.value, ast.Constant)]
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            return None
        value = body[0].value
        if not isinstance(value, ast.BoolOp) or len(value.values) != 2:
            return None
        for term in value.values:
            if isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not):
                term = term.operand
            if not isinstance(term, ast.Attribute) or _object_name(term) not in fields:
                return None
        return type(value.op), tuple(map(ast.dump, value.values))

    before, after = flags(original), flags(candidate)
    return before is not None and after == (before[0], before[1][::-1])


def result_key(helper, folded):
    """Summarize return expressions, their branch conditions and local definitions."""
    statements = [n for n in helper.body if not isinstance(n, ast.Expr)
                  or not isinstance(n.value, ast.Constant)]
    if all(isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return)) for n in statements):
        return ast.dump(helper)
    integers = {arg.arg for arg in helper.args.args if isinstance(arg.annotation, ast.Name)
                and arg.annotation.id == "int"}
    keys = []
    for node, path in _conditions(helper):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            if not any(isinstance(n, (ast.Name, ast.Subscript, ast.Attribute))
                       and isinstance(n.ctx, (ast.Store, ast.Del)) for n in ast.walk(node)):
                continue
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr not in MUTATING_METHODS:
                continue
        elif not isinstance(node, (ast.Return, ast.Raise, ast.Assert, ast.Break, ast.Continue)):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Name) and targets[0].id in folded:
                continue
            node = ast.Assign(targets=targets, value=node.value)
        guards = []
        for kind, test in path:
            if kind == "transfer":
                continue
            if (isinstance(test, ast.Compare) and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq) and isinstance(test.left, ast.Name)
                    and test.left.id in integers and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == 0 and kind in {"body", "orelse"}):
                kind = "orelse" if kind == "body" else "body"
                test = test.left
            guards.append((kind, ast.dump(test)))
        keys.append((guards, ast.dump(node)))
    return keys


def _guards(method, helpers, canonical, changed):
    paths = dict(_conditions(method))
    writes = {}
    dump = cache(ast.dump)
    receivers = {n.value for n in paths if isinstance(n, ast.Attribute)}
    fixed_self = all(n in receivers for n in paths if isinstance(n, ast.Name) and n.id == "self")

    @cache
    def reads(node):
        last = {}
        for name, position in _host_reads(node):
            if fixed_self and name == "self":
                continue
            last[name] = max(last.get(name, (0, 0)), position)
        return tuple(last.items())

    returned, uncertain = helper_returns(paths, helpers)

    revised = {site for site in paths if helpers.get(site) in changed}

    @cache
    def dependencies(node):
        return tuple(helpers[n] for n in ast.walk(node) if n in revised) if revised else ()

    mutable = uncertain - canonical.keys()
    mutable.update(site for site in uncertain if helpers.get(site) in changed)
    for name, site, node in _host_writes(method, returned, mutable, helpers):
        if isinstance(node, (ast.For, ast.comprehension)):
            value = node.iter
        elif isinstance(node, (ast.AnnAssign, ast.Assign)) and isinstance(site, ast.Name):
            value = node.value
        else:
            value = node
        expression = canonical.get(value, returned.get(value, value))
        key = (name, dump(site), dump(expression), dependencies(value))
        writes.setdefault(name, []).append(((site.lineno, site.col_offset), key, value, node))

    @cache
    def signature(condition):
        """Compare writes reaching the condition under its enclosing preconditions."""
        pending = [condition]
        shared = set(paths.get(condition, ()))
        seen, history, limits = set(), [], {}
        while pending:
            source = pending.pop()
            if source in seen:
                continue
            seen.add(source)
            for name, limit in reads(source):
                previous = limits.get(name, (0, 0))
                if limit <= previous:
                    continue
                limits[name] = limit
                for position, key, value, node in writes.get(name, ()):
                    if previous <= position < limit:
                        branches = tuple((k, dump(test)) for k, test in paths[node]
                                         if (k, test) not in shared)
                        history.append((position, key, branches))
                        pending.append(canonical.get(value, value))
                        pending.extend(test for k, test in paths[node] if (k, test) not in shared)
        return (dump(condition), dependencies(condition),
                tuple((key, branch) for _, key, branch in sorted(history)))

    return {site: tuple((kind, signature(test)) for kind, test in paths[site])
            for site in canonical}


def verify_guards(method, baseline, pairs, helpers, originals):
    """Require each inherited boundary call to retain its original preconditions."""
    if not pairs:
        return
    original, current = (dict(side) for side in zip(*pairs, strict=True))
    prior = {key: originals.get(fn, fn) for key, fn in helpers.items()}
    before = _guards(baseline, prior, original, set(originals.values()))
    after = _guards(method, helpers, current, originals)
    for previous, site in zip(original, current, strict=True):
        guards = iter(after[site])
        for required in before[previous]:
            for condition in guards:
                if condition == required:
                    break
                require(condition[0] in ("body", "orelse"), "unverified host call guard")
            else:
                require(False, "unverified host call guard")
        require(all(k in ("body", "orelse") for k, *_ in guards), "unverified host call guard")
