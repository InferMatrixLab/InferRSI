"""Count operations without importing or executing either model source."""

import ast
import json
import operator
import sys
from collections import ChainMap, Counter, defaultdict, namedtuple
from enum import IntFlag


def _functions(source, entrypoint, constants=None):
    functions = {}

    def collect(body, prefix=""):
        scope = ChainMap({}, constants) if prefix and constants is not None else constants
        for node in body:
            if isinstance(node, ast.ClassDef):
                collect(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if entrypoint is None or entrypoint in (name, node.name):
                    functions[name] = node
            if constants is not None:
                _define(node, scope)

    tree = source if isinstance(source, ast.Module) else ast.parse(source)
    collect(tree.body)
    return functions


_OPS = {
    "clone", "contiguous", "copy_", "add", "mul", "rms_norm", "fused_add_rms_norm",
    "silu", "silu_and_mul", "gelu", "relu", "layer_norm", "softmax", "rotary_embedding",
}


_MAX_TERMS = 16
_MAX_CALLS = 512


def _value(node, bindings, depth=0):
    if depth > 7:
        return "?"

    def child(item):
        return _value(item, bindings, depth + 1)

    if isinstance(node, ast.Name):
        value = bindings.get(node.id, node.id[:96])
        return "?" if isinstance(value, tuple) else value
    if isinstance(node, ast.NamedExpr):
        return child(node.value)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int) and node.value.bit_length() <= 63:
            return node.value
    if isinstance(node, ast.Attribute):
        owner = child(node.value)
        if isinstance(owner, str):
            return f"{owner}.{node.attr}"[:128]
    if isinstance(node, ast.Subscript):
        name, index = child(node.value), child(node.slice)
        if isinstance(name, str) and type(index) is int:
            return f"{name}[{index}]"
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "type" and len(node.args) == 1):
        return f"type({child(node.args[0])})"[:128]
    if isinstance(node, ast.Compare) and len(node.ops) <= 8:
        parts = [child(node.left), *map(child, node.comparators)]
        tests = [[type(op).__name__, a, b] for op, a, b in zip(node.ops, parts, parts[1:])]
        return tests[0] if len(tests) == 1 else ["And", *tests]
    if isinstance(node, ast.BoolOp) and len(node.values) <= _MAX_TERMS:
        return [type(node.op).__name__, *(child(arg) for arg in node.values)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ["Not", child(node.operand)]
    return "?"


def _assignment(node, bindings):
    if node is None:
        return ("unbound",)
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    value = _value(node, bindings)
    if value == "?" or isinstance(value, list):
        return (ast.dump(node),)
    return value


def _targets(*nodes):
    """Names a statement can rebind in the enclosing scope."""
    for node in nodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id
        elif isinstance(node, ast.alias):
            yield node.asname or node.name.split(".")[0]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name
            yield from _targets(*node.decorator_list)
            if isinstance(node, ast.ClassDef):
                yield from _targets(*node.bases, *node.keywords)
            else:
                yield from _targets(node.args)
        elif isinstance(node, ast.Lambda):
            yield from _targets(node.args)
        elif isinstance(node, ast.comprehension):
            yield from _targets(node.iter, *node.ifs)
        elif isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
            yield from _targets(*(node.body if node.test.value else node.orelse))
        else:
            if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                yield node.name
            elif isinstance(node, ast.MatchMapping) and node.rest:
                yield node.rest
            yield from _targets(*ast.iter_child_nodes(node))


def _pattern(subject, pattern, bindings):
    if isinstance(pattern, ast.MatchValue):
        return ["Eq", subject, _value(pattern.value, bindings)]
    if isinstance(pattern, ast.MatchOr) and len(pattern.patterns) <= _MAX_TERMS:
        return ["Or", *(_pattern(subject, p, bindings) for p in pattern.patterns)]
    if isinstance(pattern, ast.MatchAs):
        return _pattern(subject, pattern.pattern, bindings) if pattern.pattern else True
    return "?"


def _assignments(node, bindings):
    assigned = {}

    def unpack(target, value):
        if isinstance(target, ast.Name):
            assigned[target.id] = _assignment(value, bindings)
        elif isinstance(target, (ast.Tuple, ast.List)):
            if (isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(value.elts)
                    and not any(isinstance(t, ast.Starred) for t in target.elts + value.elts)):
                for item, expr in zip(target.elts, value.elts):
                    unpack(item, expr)
                return
            assigned.update(dict.fromkeys(_targets(target), (ast.dump(value),)))
            if isinstance(value, ast.Attribute) and value.attr == "shape":
                for index, item in enumerate(target.elts):
                    if isinstance(item, ast.Starred):
                        break
                    unpack(item, ast.Subscript(value, ast.Constant(index), ast.Load()))

    targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
    for target in targets:
        unpack(target, node.value)
    return assigned


def _register(call, bindings, registration):
    registrar, name_arg, func_arg, namespace = registration
    target = _value(call.func, bindings)
    if not isinstance(target, str) or target.rsplit(".", 1)[-1] != registrar:
        return
    kw = {item.arg: item.value for item in call.keywords}
    args = [*call.args[:2], None, None]
    key = kw.get(name_arg, args[0])
    if not (isinstance(key, ast.Constant) and isinstance(key.value, str)
            and key.value.isidentifier() and len(key.value) <= 96):
        return
    name = namespace + key.value
    impl = _value(kw.get(func_arg, args[1]), bindings)
    if name in bindings or not isinstance(impl, str) or not impl.isidentifier():
        impl = None
    bindings[name] = impl


def _bindings(body, registration):
    bindings = {}
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if isinstance(stmt, ast.ImportFrom):
                    name = f"{stmt.module or ''}.{alias.name}"
                else:
                    name = alias.name if alias.asname else alias.name.split(".")[0]
                bindings[alias.asname or alias.name.split(".")[0]] = name[:128]
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.pop(stmt.name, None)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            bindings.update(_assignments(stmt, bindings))
        elif registration and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            _register(stmt.value, bindings, registration)
    return bindings


_Guard = namedtuple("_Guard", "node side scope when")


def _event(node, path, bindings, **fields):
    record = dict(line=node.lineno, **fields)
    nodes = [(node, bindings), *((g.node, g.scope) for g in path)]
    record["_syntax"] = (
        tuple(ast.dump(expr) for expr, _ in nodes),
        tuple(g.side for g in path),
        tuple((n.id, scope[n.id]) for expr, scope in nodes for n in ast.walk(expr)
              if isinstance(n, ast.Name) and n.id in scope),
    )
    if path:
        guards = [g.when for g in path[:6]]
        if len(path) > 6:
            guards.append("?")
        record["when"] = guards
    return record


def _positional(args):
    for arg in args:
        if isinstance(arg, ast.Starred) and isinstance(arg.value, (ast.Tuple, ast.List)):
            yield from _positional(arg.value.elts)
        else:
            yield arg


def _keywords(keywords):
    for kw in keywords:
        value = kw.value
        if kw.arg is None and isinstance(value, ast.Dict) and all(
            isinstance(k, ast.Constant) and isinstance(k.value, str)
            and len(k.value) <= 96 and k.value.isidentifier() for k in value.keys
        ):
            yield from {k.value: v for k, v in zip(value.keys, value.values)}.items()
        else:
            yield (kw.arg or "**")[:96], value


def _call(node, path, bindings):
    name = _value(node.func, bindings)
    record = _event(node, path, bindings, call=name if isinstance(name, str) else "?")
    target = record["call"].removesuffix(".default")
    if "." in target and (impl := bindings.get(target)):
        record["implementation"] = impl

    def argument(item):
        if (isinstance(item, ast.Constant) and isinstance(item.value, str)
                and len(item.value) <= 96 and item.value.isidentifier()
                and ("register" in record["call"] or record["call"] == "getattr")):
            return {"literal": item.value}
        return _value(item, bindings)

    args = []
    for arg in _positional(node.args):
        args.append(argument(arg))
        if isinstance(arg, ast.Starred) or len(args) > 16:
            break
    kwargs = list(_keywords(node.keywords))
    if args:
        record["args"] = args[:16]
    if kwargs:
        record["kwargs"] = [[k, argument(v)] for k, v in kwargs[:16]]
    if len(args) > 16 or len(kwargs) > 16:
        record["truncated"] = True
    return record


def operator_name(call, registration):
    name = call.get("call", "").removesuffix(".default")
    if registration and name.startswith(registration[-1]):
        return call.get("implementation") or name.removeprefix(registration[-1])
    return name


def _same_operands(left, right):
    if left.get("truncated") or right.get("truncated"):
        return None
    args, other = left.get("args", ()), right.get("args", ())
    kwargs, named = dict(left.get("kwargs", ())), dict(right.get("kwargs", ()))
    if len(args) != len(other) or kwargs.keys() != named.keys() or "**" in kwargs:
        return None
    equal = True
    values = [*args, *kwargs.values()]
    compared = [*other, *(named[k] for k in kwargs)]
    for v, w in zip(map(repr, values), map(repr, compared)):
        if "?" in v or "?" in w:
            equal = None
        elif v != w:
            return False
    return equal


def _distinct(rows, other, registration, retained_ops):
    def event_key(row):
        return tuple((k, repr(v)) for k, v in row.items() if k != "line")

    def match_key(row):
        name = operator_name(row, registration)
        if name in retained_ops:
            return name
        return name, repr((row.get("args"), row.get("kwargs")))

    left = Counter(map(event_key, other))
    kept = []
    changes = []
    for row in rows:
        token = event_key(row)
        if left[token]:
            left[token] -= 1
            if "call" in row:
                kept.append(row)
        else:
            changes.append({k: v for k, v in row.items() if k != "_syntax"})
    unchanged = defaultdict(list)
    for call in kept:
        unchanged[match_key(call)].append(call)
    for row in changes:
        key = match_key(row)
        for call in unchanged.get(key, ()):
            match = _same_operands(row, call) if key in retained_ops else True
            if match is not False:
                guards = call.get("when", [])
                row.setdefault("unchanged_when", []).append(guards if match else [*guards, "?"])
    return changes


def _expand_calls(root, functions, module, registration, retained_ops, reached):
    external = []
    if root.owner is None:
        return external, False
    pending = [(root, [], {root.owner}, functions, {})]
    count = 0
    while pending:
        current, guards, stack, scope, closures = pending.pop()
        fn = current.owner
        if current.nested:
            scope = ChainMap(current.nested, scope)
        for call in current.calls:
            path = guards + call.get("when", [])
            if operator_name(call, registration) in retained_ops:
                if current is not root:
                    root.calls.append(dict(call, via=fn.qualified[:192], when=path))
                continue
            target, supplied = _local_call(call, fn.qualified, fn.parameters, scope)
            if target is None or target in stack or supplied is None:
                key = call.get("call", "").partition(".")[0]
                if (target is not None or key in fn.parameters or key in fn.imports
                        or key in ("?", "self", "cls") or key.startswith("type(")):
                    external.append(dict(call, when=path))
                continue
            reached.add(target)
            visitor = _Operations(False, {}, target)
            visible = closures
            if id(call) in current.captures:
                visible = ChainMap(dict.fromkeys(current.nested, current.captures[id(call)]),
                                   closures)
            env = visible.get(target.qualified, module)
            visitor.bindings = ChainMap(supplied, dict.fromkeys(target.parameters, "?"), env)
            visitor._block(target.body)
            count += len(visitor.calls)
            if count > _MAX_CALLS:
                return external, True
            pending.append((visitor, path, stack | {target}, scope, visible))
    return external, False


def _arguments(call):
    return [*call.get("args", ()), *(v for _, v in call.get("kwargs", ()))]


def _may_forward(call, target):
    if call.get("truncated") or "**" in dict(call.get("kwargs", ())):
        return True
    supplied, inputs = _arguments(call), _arguments(target)
    if not supplied or len(supplied) < len(inputs) or _same_operands(target, call) is False:
        return False
    if any(isinstance(v, str) and "?" in v for v in supplied):
        return True
    return all(v in supplied for v in inputs if isinstance(v, str) and "?" not in v)


def _operand_root(name):
    return name.partition(".")[0].partition("[")[0]


def _align_positions(before, after, calls, registration, retained_ops):
    def position(slot):
        return ("positional", slot[1]) if slot[0] == "posonly" else slot[:2]

    slots = {position(slot): k for k, slot in after.items()}
    renames = {k: slots.get(position(slot), "?") for k, slot in before.items()
               if k not in after or position(slot) != position(after[k])}
    if renames:
        for call in calls:
            if operator_name(call, registration) in retained_ops and any(
                isinstance(v, str) and _operand_root(v) in renames for v in _arguments(call)
            ):
                call["_syntax"] = (call["_syntax"], "rebound")
    return renames


def _aligned(call, renames):
    if not renames:
        return call

    def bind(value):
        if isinstance(value, list):
            return [value[0], *map(bind, value[1:])]
        if not isinstance(value, str):
            return value
        name = _operand_root(value)
        return renames.get(name, name) + value[len(name):]

    return dict(call, args=list(map(bind, call.get("args", ()))),
                kwargs=[(k, bind(v)) for k, v in call.get("kwargs", ())],
                when=list(map(bind, call.get("when", ()))))


def _match_dispatch(changes, external, registration, retained_ops, renames):
    external = [_aligned(call, renames) for call in external]
    targets = defaultdict(list)
    for row in changes["candidate"]:
        name = operator_name(row, registration)
        if name not in retained_ops:
            continue
        targets[name].append(row)
        if guards := [c["when"] for c in external if _may_forward(c, row)]:
            row["external_when"] = guards
    for row in changes["parent"]:
        matches = targets.get(operator_name(row, registration))
        if matches:
            parent = _aligned(row, renames)
            states = [_same_operands(parent, c) for c in matches]
            if True not in states:
                row["operand_match"] = None if None in states else False


def hazard(call):
    func = call.func
    if isinstance(func, ast.Name) and func.id in ("synchronize", "graph_break"):
        return func.id
    if not isinstance(func, ast.Attribute):
        return None
    if func.attr in ("item", "synchronize", "cpu", "numpy", "tolist", "graph_break"):
        return func.attr
    if func.attr == "to":
        devices = list(call.args[:1]) + [kw.value for kw in call.keywords if kw.arg == "device"]
        if any(isinstance(d, ast.Constant) and d.value == "cpu" for d in devices):
            return "cpu"
    return None


def site(node):
    return f"{node.end_lineno}:{node.end_col_offset}"


class _Flow(IntFlag):
    NEXT = 1
    EXIT = 2
    BREAK = 4
    CONTINUE = 8


_TERMINATORS = {
    ast.Return: _Flow.EXIT,
    ast.Raise: _Flow.EXIT,
    ast.Break: _Flow.BREAK,
    ast.Continue: _Flow.CONTINUE,
}
_COMPARISONS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class _Operations(ast.NodeVisitor):
    def __init__(self, contiguous_is_noop, trace, owner=None):
        self.owner = owner
        self.nested = {}
        self.captures = {}
        self.calls = []
        self.bindings = {}
        self.ops = Counter()
        self.required = defaultdict(list)
        self.conditional = Counter()
        self.path = ()
        self.traceable = False
        self.contiguous_is_noop = contiguous_is_noop
        self.trace = trace
        self.tensors = set()

    def _tensor_call(self, call):
        func = call.func
        name = getattr(func, "attr", getattr(func, "id", ""))
        if name not in ("add", "mul"):
            return name in _OPS
        # Collections and other Python objects also implement add().
        if isinstance(func, ast.Attribute):
            receiver = func.value
        elif call.args:
            receiver = call.args[0]
        else:
            return False
        if isinstance(receiver, ast.Name):
            return receiver.id == "torch" or receiver.id in self.tensors
        return isinstance(receiver, ast.Call) and self._tensor_call(receiver)

    def analyze(self, node):
        for decorator in node.decorator_list:
            if len(self.calls) > _MAX_CALLS:
                break
            if isinstance(decorator, ast.Call):
                self.calls.append(dict(_call(decorator, (), self.bindings), unmodeled=True))
            else:
                name = _value(decorator, self.bindings)
                self.calls.append(dict(call=name if isinstance(name, str) else "?",
                                       line=decorator.lineno, unmodeled=True))
        names = {n.arg for n in ast.walk(node.args) if isinstance(n, ast.arg)}
        self.bindings = {k: v for k, v in self.bindings.items() if k not in names}
        self.tensors = {
            a.arg for a in node.args.args if a.annotation and "Tensor" in ast.unparse(a.annotation)
        }
        # The input to a known tensor operator also establishes tensor data flow.
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and self._tensor_call(child):
                receiver = getattr(child.func, "value", None)
                if isinstance(receiver, ast.Name) and receiver.id != "torch":
                    self.tensors.add(receiver.id)
                elif child.args and isinstance(child.args[0], ast.Name):
                    self.tensors.add(child.args[0].id)
        self._block(node.body)
        self.ops.update({name: len(groups) for name, groups in self.required.items()})

    def _block(self, body):
        """After a conditional exit, the rest of this block is itself conditional."""
        for i, stmt in enumerate(body):
            if (
                isinstance(stmt, ast.If)
                and not stmt.orelse
                and type(stmt.body[-1]) in _TERMINATORS
                and not isinstance(stmt.test, ast.Constant)
            ):
                # A guard that exits makes the remaining statements its implicit else.
                self.visit(stmt.test)
                return self._branches(stmt.test, stmt.body, body[i + 1 :])
            flow = self.visit(stmt) or _TERMINATORS.get(type(stmt), _Flow.NEXT)
            if flow == _Flow.NEXT:
                continue
            if not flow & _Flow.NEXT or i + 1 == len(body):
                return flow
            rest = self._branches(stmt, body[i + 1 :], [])
            return (flow & ~_Flow.NEXT) | rest
        return _Flow.NEXT

    def _branches(self, guard, yes, no):
        entry = self.bindings
        test = _value(guard, entry)
        inverse = ["Not", test] if isinstance(guard, ast.expr) else "?"
        return self._alternatives([
            (_Guard(guard, 0, entry, test), {}, yes),
            (_Guard(guard, 1, entry, inverse), {}, no),
        ])

    def _alternatives(self, choices):
        """Merge mutually exclusive sites before counting guaranteed and observed calls."""
        outer, path, entry = self.required, self.path, self.bindings
        branches, flow = [], _Flow(0)
        continuing = []
        for guard, local, body in choices:
            self.required = defaultdict(list)
            self.path = path + (guard,)
            self.bindings = ChainMap(local, entry)
            branch = self._block(body)
            if branch != _Flow.EXIT:
                continuing.append(local)
            flow |= branch
            # Freeze only paths with sites, before the next case extends its prefix.
            key = tuple((ast.dump(g.node), g.side) for g in self.path) if self.required else ()
            branches.append((key, self.required))
        self.required, self.path, self.bindings = outer, path, entry
        for name in set().union(*continuing):
            values = tuple(local.get(name, entry.get(name)) for local in continuing)
            entry[name] = values[0] if all(v == values[0] for v in values) else values
        for name in set().union(*(branch for _, branch in branches)):
            groups = [branch[name] for _, branch in branches]
            # The nth event is mandatory if every alternative has an nth event.
            common = [set.union(*sites) for sites in zip(*groups)]
            self.required[name].extend(common)
            for (key, _), group in zip(branches, groups):
                for sites in group[len(common) :]:
                    if sites.intersection(self.trace):
                        self.ops[name] += 1
                    else:
                        self.conditional[name, key] += 1
        return flow

    def visit_FunctionDef(self, node):
        if self.owner is not None and not isinstance(node, ast.Lambda):
            node.qualified = f"{self.owner.qualified}.<locals>.{node.name}"
            node.imports = self.owner.imports
            node.parameters = _parameters(node, {})
            self.nested[node.qualified] = node
            self.bindings[node.name] = node.qualified

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_Return(self, node):
        if len(self.calls) <= _MAX_CALLS and isinstance(
            node.value, (ast.BoolOp, ast.Compare, ast.UnaryOp)
        ):
            self.calls.append(_event(node, self.path, self.bindings,
                                     predicate=_value(node.value, self.bindings), unmodeled=True))
        self.generic_visit(node)

    def visit_If(self, node):
        self.visit(node.test)
        if isinstance(node.test, ast.Constant):
            return self._block(node.body if node.test.value else node.orelse)
        return self._branches(node.test, node.body, node.orelse)

    def visit_IfExp(self, node):
        self.visit(node.test)
        if isinstance(node.test, ast.Constant):
            self.visit(node.body if node.test.value else node.orelse)
        else:
            self._branches(node.test, [node.body], [node.orelse])

    def visit_BoolOp(self, node):
        guards = []
        for value in node.values:
            if guards:
                guard = ast.BoolOp(node.op, guards)
                if isinstance(node.op, ast.Or):
                    self._branches(guard, [], [value])
                else:
                    self._branches(guard, [value], [])
            else:
                self.visit(value)
            if isinstance(value, ast.Constant):
                if bool(value.value) == isinstance(node.op, ast.Or):
                    break
            else:
                guards.append(value)

    def visit_Compare(self, node):
        left = node.left
        self.visit(left)
        conditional = False
        for i, (op, right) in enumerate(zip(node.ops, node.comparators)):
            if conditional:
                prefix = ast.Compare(node.left, node.ops[:i], node.comparators[:i])
                self._branches(prefix, [right], [])
            else:
                self.visit(right)
            compare = _COMPARISONS.get(type(op))
            if compare and isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                try:
                    if not compare(left.value, right.value):
                        break
                except TypeError:
                    break
            else:
                conditional = True
            left = right

    def visit_Assert(self, node):
        self.visit(node.test)
        if isinstance(node.test, ast.Constant):
            if node.test.value:
                return _Flow.NEXT
            if node.msg:
                self.visit(node.msg)
            return _Flow.EXIT
        if node.msg:
            self._branches(node.test, [], [node.msg])
        return _Flow.NEXT | _Flow.EXIT

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars:
                self.bindings.update(dict.fromkeys(_targets(item.optional_vars), ("with",)))
        return self._block(node.body)

    visit_AsyncWith = visit_With

    def visit_For(self, node):
        guard = node.test if isinstance(node, ast.While) else node.iter
        self.visit(guard)
        carried = dict.fromkeys(_targets(*node.body), ("loop",))
        when = _value(guard, self.bindings) if isinstance(node, ast.While) else "?"
        if not isinstance(node, ast.While):
            carried.update(dict.fromkeys(_targets(node.target), ("loop",)))
        if isinstance(node, ast.While) and isinstance(guard, ast.Constant):
            if not guard.value:
                return self._block(node.orelse)
            self.bindings.update(carried)
            flow = self._block(node.body)
            return (flow & _Flow.EXIT) | (_Flow.NEXT if flow & _Flow.BREAK else _Flow.EXIT)
        flow = self._alternatives([
            (_Guard(guard, 0, self.bindings, when), carried, node.body),
            (_Guard(guard, 1, self.bindings, "?"), {}, []),
        ])
        # Only function exits cross a loop boundary. A break also skips its else suite.
        if flow & (_Flow.BREAK | _Flow.EXIT):
            return (flow & _Flow.EXIT) | self._branches(node, [], node.orelse)
        return self._block(node.orelse)

    visit_AsyncFor = visit_While = visit_For

    def visit_Try(self, node):
        body = node.body + node.orelse
        # An exception can interrupt the suite before its last assignment.
        interrupted = dict.fromkeys(_targets(*node.body), ("try",))
        if node.handlers:
            choices = [(_Guard(node, 0, self.bindings, "?"), {}, body)]
            for i, handler in enumerate(node.handlers, 1):
                choices.append((_Guard(node, i, self.bindings, "?"), interrupted.copy(), [handler]))
                if not isinstance(node, ast.Try):  # except* handlers can run in sequence.
                    interrupted.update(dict.fromkeys(_targets(handler), ("try",)))
            flow = self._alternatives(choices)
        else:
            flow = self._block(body)
        if not node.finalbody:
            return flow
        interrupted.update(dict.fromkeys(_targets(*node.handlers, *node.orelse), ("try",)))
        # Finally also runs on exits that never reach the next statement.
        entry = self.bindings
        self.bindings = ChainMap({}, interrupted, entry)
        final = self._block(node.finalbody)
        entry.update(self.bindings.maps[0])
        self.bindings = entry
        return (final & ~_Flow.NEXT) | flow if final & _Flow.NEXT else final

    visit_TryStar = visit_Try

    def visit_ExceptHandler(self, node):
        if node.name:
            self.bindings[node.name] = ("exception",)
        return self._block(node.body)

    def visit_Match(self, node):
        self.visit(node.subject)
        return self._alternatives(self._cases(node))

    def _cases(self, node):
        entry = self.bindings
        subject = _value(node.subject, entry)
        prior, captured = [], {}
        syntax = ast.Match(node.subject, [])
        for i, case in enumerate(node.cases):
            pattern = case.pattern
            test = _pattern(subject, pattern, ChainMap(captured, entry))
            missed = ["Not", ["Or", *prior]] if len(prior) <= _MAX_TERMS else "?"
            when = ["And", missed, test] if prior else test
            syntax.cases.append(ast.match_case(pattern, None, []))
            local = captured.copy()
            local.update(dict.fromkeys(_targets(pattern), ("pattern",)))
            if isinstance(pattern, ast.MatchAs) and pattern.name:
                local[pattern.name] = _assignment(node.subject, entry)
            yield _Guard(syntax, i, entry, when), local, [case]
            if case.guard:
                # Reuse the guard evaluated before the body, with its captures in scope.
                test = ["And", test, self.path[-1].when]
                syntax.cases[-1].guard = case.guard
                captured.update(dict.fromkeys(_targets(pattern, case.guard), ("pattern",)))
            elif test is True:
                return
            prior.append(test)
        yield _Guard(node, len(node.cases), entry, "?"), captured, []

    def visit_match_case(self, node):
        if node.guard:
            self.visit(node.guard)
            test = _value(node.guard, self.bindings)
            self.path += (_Guard(node.guard, 0, self.bindings.copy(), test),)
        return self._block(node.body)

    def visit_ListComp(self, node):
        names = {name for gen in node.generators for name in _targets(gen.target)}
        saved = {name: self.bindings[name] for name in names if name in self.bindings}
        result = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
        self._branches(node.generators[0], [*node.generators, *result], [])
        for name in names:
            self.bindings.pop(name, None)
        self.bindings.update(saved)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def visit_comprehension(self, node):
        self.visit(node.iter)
        self.bindings.update(dict.fromkeys(_targets(node.target), ("loop",)))
        for test in node.ifs:
            self.visit(test)

    def visit_Import(self, node):
        self.bindings.update(_bindings([node], None))

    visit_ImportFrom = visit_Import

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and self._tensor_call(node.value):
            self.tensors.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if any(isinstance(t, ast.Name) and t.id in self.tensors for t in node.targets):
            if isinstance(node.value, ast.BinOp):
                node.value.tensor_result = True
        self.visit(node.value)
        self.bindings.update(_assignments(node, self.bindings))

    def visit_AnnAssign(self, node):
        self.generic_visit(node)
        self.bindings.update(_assignments(node, self.bindings))

    visit_NamedExpr = visit_AnnAssign

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if isinstance(node.target, ast.Name):
            self.bindings[node.target.id] = (ast.dump(node),)

    def visit_BinOp(self, node):
        if getattr(node, "tensor_result", False) or any(
            (isinstance(operand, ast.Name) and operand.id in self.tensors)
            or (isinstance(operand, ast.Call) and self._tensor_call(operand))
            for operand in (node.left, node.right)
        ):
            if isinstance(node.op, ast.Add):
                self.ops["add"] += 1
            elif isinstance(node.op, ast.Mult):
                self.ops["mul"] += 1
        self.generic_visit(node)

    def visit_Call(self, node):
        self.generic_visit(node)
        name = getattr(node.func, "attr", getattr(node.func, "id", ""))
        known = self._tensor_call(node)
        if len(self.calls) <= _MAX_CALLS:
            record = _call(node, self.path, self.bindings)
            if record["call"] in self.nested:
                self.captures[id(record)] = self.bindings.copy()
            if not known and not hazard(node):
                record["unmodeled"] = True
            self.calls.append(record)
        if known:
            if name == "contiguous":
                self.traceable = True
                skipped = self.contiguous_is_noop or self.trace.get("__complete__")
                if self.trace.get(site(node), skipped):
                    return
            self.ops[name] += 1
        elif name := hazard(node):
            self.traceable = True
            self.required[name].append({site(node)})


_UNKNOWN = object()
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def _constant(node, scope):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return scope.get(node.id, _UNKNOWN)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _constant(node.operand, scope)
        if type(value) in (int, float):
            return -value
    if isinstance(node, ast.BinOp) and (op := _ARITHMETIC.get(type(node.op))):
        left, right = _constant(node.left, scope), _constant(node.right, scope)
        if all(type(v) is int and v.bit_length() <= 63 for v in (left, right)):
            return op(left, right)
    return _UNKNOWN


def _define(stmt, scope):
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        stmt.parameters = _parameters(stmt, scope)
    if isinstance(stmt, ast.AnnAssign) and stmt.value is None:
        return
    updates = dict.fromkeys(_targets(stmt), _UNKNOWN)
    if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
        value = _constant(stmt.value, scope)
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for target in targets:
            if isinstance(target, ast.Name):
                updates[target.id] = value
    scope.update(updates)


def _parameters(fn, bindings):
    args = fn.args
    positional = args.posonlyargs + args.args
    slots = {a.arg: ("positional", i) for i, a in enumerate(positional)}
    slots.update({a.arg: ("posonly", i) for i, a in enumerate(args.posonlyargs)})
    slots.update({a.arg: ("keyword", a.arg) for a in args.kwonlyargs})
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for param, default in zip(positional + args.kwonlyargs, defaults + args.kw_defaults):
        if default is not None:
            value = _constant(default, bindings)
            slots[param.arg] += (None if value is _UNKNOWN else repr(value),)
    if args.vararg:
        slots[args.vararg.arg] = ("args", len(positional))
    if args.kwarg:
        slots[args.kwarg.arg] = ("kwargs",)
    return slots


def _local_call(call, owner, parameters, functions):
    name = call.get("call", "")
    if name in parameters:
        return None, {}
    bound = "." in owner and name.startswith(("self.", "cls."))
    if bound:
        name = owner.rpartition(".")[0] + "." + name.partition(".")[2]
    fn = functions.get(name)
    if fn is None:
        return None, {}
    args = call.get("args", ())
    decorators = {d.id for d in fn.decorator_list if isinstance(d, ast.Name)}
    if "classmethod" in decorators or (bound and "staticmethod" not in decorators):
        args = [call["call"].partition(".")[0], *args]
    supplied = {k: args[v[1]] for k, v in fn.parameters.items()
                if v[0] in ("posonly", "positional") and v[1] < len(args)}
    if not fn.args.vararg and len(args) > len(supplied):
        return fn, None
    for key, value in call.get("kwargs", ()):
        slot = fn.parameters.get(key)
        if not slot or slot[0] not in ("positional", "keyword"):
            if not fn.args.kwarg:
                return fn, None
        elif key in supplied:
            return fn, None
        else:
            supplied[key] = value
    if any(k not in supplied and len(slot) == 2 and slot[0] != "args"
           for k, slot in fn.parameters.items()):
        return fn, None
    return fn, supplied


def _bind_arguments(item, owner, params, functions, changed, groups):
    callee, supplied = _local_call(item, owner, params, functions)
    if callee is not None and supplied is not None:
        defaults = tuple(sorted(v for k, v in callee.parameters.items()
                                if len(v) == 3 and k not in supplied))
        if any(slot[-1] is None for slot in defaults):
            item["argument_rebound"] = True
        else:
            item["default_group"] = groups.setdefault(defaults, len(groups))
    if supplied is None or changed and any(
        isinstance(v, str) and _operand_root(v) in changed for v in _arguments(item)
    ):
        item["argument_rebound"] = True


def _capture(owner, callback, install, module, constants):
    names = owner.parameters.keys() | set(_targets(*owner.body))
    local = dict.fromkeys(names, ("unknown",))
    scope = ChainMap(dict.fromkeys(names, _UNKNOWN), constants)
    before = True
    for stmt in owner.body:
        if stmt is install:
            before = False
        if before:
            _define(stmt, scope)
        if before and isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            local.update(_assignments(stmt, ChainMap(local, module)))
        else:
            local.update(dict.fromkeys(_targets(stmt), ("unknown",)))
    return {n.id: local[n.id] for n in ast.walk(callback)
            if isinstance(n, ast.Name) and n.id in local}


def _callbacks(functions, module, callbacks, constants):
    captures = {}
    for owner, function in list(functions.items()):
        local = {}
        for stmt in function.body:
            if local:
                for name in _targets(stmt):
                    local.pop(name, None)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                local[stmt.name] = stmt
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    if not isinstance(target, ast.Attribute) or target.attr not in callbacks:
                        continue
                    key = owner + "." + target.attr
                    functions.pop(key, None)
                    captures.pop(key, None)
                    if isinstance(stmt.value, ast.Name) and stmt.value.id in local:
                        functions[key] = local[stmt.value.id]
                        captures[key] = _capture(function, functions[key], stmt, module, constants)
    return captures


def _index(source, entrypoint, registration, callbacks, retained_ops):
    tree = ast.parse(source)
    constants = {}
    functions = _functions(tree, entrypoint, constants)
    module = [s for s in tree.body if not isinstance(
        s, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    )]
    bindings = _bindings(tree.body, registration)
    captures = _callbacks(functions, bindings, callbacks, constants) if callbacks else {}
    if entrypoint is None:
        functions["<module>"] = ast.Module(body=module, type_ignores=[])
        functions["<module>"].parameters = {}
    if retained_ops:
        namespaces = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                namespaces.add((node.module or "").partition(".")[0])
            elif isinstance(node, ast.Import):
                namespaces.update(a.name.partition(".")[0] for a in node.names)
        for name, fn in functions.items():
            fn.qualified = name
            fn.imports = namespaces
    return functions, bindings, captures


def changed_ops(parent_source, candidate_source, entrypoint, contiguous_is_noop, traces=None,
                registration=None, callbacks=(), retained_ops=()):
    if not any(op in parent_source or op in candidate_source for op in retained_ops):
        retained_ops = ()
    try:
        label = "parent"
        options = entrypoint, registration, callbacks, retained_ops
        old, left, old_captures = _index(parent_source, *options)
        label = "candidate"
        new, right, new_captures = _index(candidate_source, *options)
    except (SyntaxError, ValueError, RecursionError):
        return {"error": label + "_syntax_error"}
    delta, risks, targets = Counter(), set(), set()
    rebound = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
    attributes = {key.rsplit(".", 1)[-1] for key in rebound if "." in key}
    facts, truncated, remaining = [], False, 32768
    reached, definitions = set(), []
    for name in sorted(old.keys() | new.keys()):
        root = bool(retained_ops) and (entrypoint is not None or
                                       name.rsplit(".", 1)[-1] in ("forward", "<module>"))
        same = name in old and name in new and ast.dump(old[name]) == ast.dump(new[name])
        skip = not root and same and old_captures.get(name) == new_captures.get(name)
        if skip and not (rebound and any(
            (isinstance(n, ast.Name) and n.id in rebound)
            or (isinstance(n, ast.Attribute) and n.attr in attributes)
            for n in ast.walk(old[name])
        )):
            continue
        conditional = Counter()
        pair = []
        for functions, scope, captures, sign, trace in zip(
            (old, new), (left, right), (old_captures, new_captures), (-1, 1), traces or ({}, {})
        ):
            visitor = _Operations(contiguous_is_noop, trace, functions.get(name) if root else None)
            pair.append(visitor)
            if name not in functions:
                continue
            fn = functions[name]
            visitor.bindings = scope | captures.get(name, {})
            if name == "<module>":
                visitor._block(fn.body)
                continue
            visitor.analyze(fn)
            if same:
                continue
            if visitor.traceable:
                targets.add(name)
            for counts, total in ((visitor.ops, delta), (visitor.conditional, conditional)):
                total.update({op: sign * n for op, n in counts.items()})
        risks.update(op for (op, _), n in conditional.items() if n > 0)
        before, after = pair[0].calls, pair[1].calls
        if not truncated:
            row = {"symbol": name[:192]}
            a, b = {}, {}
            if name in old and name in new and name != "<module>":
                a, b = old[name].parameters, new[name].parameters
            changed_params = a.keys() ^ b.keys()
            changed_params.update(k for k in a.keys() & b.keys()
                                  if a[k] != b[k] or a[k][-1] is None)
            groups = {}
            if root:
                external, partial = _expand_calls(pair[0], old, left, registration,
                                                  retained_ops, reached)
                _, missing = _expand_calls(pair[1], new, right, registration, retained_ops, reached)
                renames = _align_positions(a, b, before, registration, retained_ops)
            changes = {"parent": _distinct(before, after, registration, retained_ops),
                       "candidate": _distinct(after, before, registration, retained_ops)}
            if root:
                _match_dispatch(changes, external, registration, retained_ops, renames)
            for key, params, functions in (("parent", a, old), ("candidate", b, new)):
                row[key] = []
                for item in changes[key]:
                    if operator_name(item, registration) in retained_ops:
                        if not root:
                            item["definition"] = True
                            definitions.append((functions[name], item))
                        elif partial or missing:
                            item["truncated"] = True
                    _bind_arguments(item, name, params, functions, changed_params, groups)
                    remaining -= len(json.dumps(item))
                    if remaining < 0 or len(row[key]) >= 64:
                        truncated = True
                        break
                    row[key].append(item)
            if row["parent"] or row["candidate"] or not same:
                facts.append(row)
            truncated |= len(facts) >= 64 or max(len(before), len(after)) > _MAX_CALLS
    for fn, item in definitions:
        if fn not in reached:
            del item["definition"]
            item.setdefault("when", []).append("?")
    target = next(iter(targets)) if len(targets) == 1 else None
    return {
        "delta": {op: n for op, n in delta.items() if n},
        "risks": sorted(risks),
        "trace_entry": target if target in old and target in new else None,
        "symbols": facts,
        "truncated": truncated or any(c.get("truncated") for row in facts
                                      for side in ("parent", "candidate") for c in row[side]),
    }


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or soft > 512 << 20:
            resource.setrlimit(resource.RLIMIT_AS, (512 << 20, hard))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    json.dump(changed_ops(*json.load(sys.stdin.buffer)), sys.stdout)
