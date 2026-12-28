"""Count operations without importing or executing either model source."""

import ast
import json
import operator
import sys
from collections import Counter, defaultdict
from enum import IntFlag


def _functions(source, entrypoint):
    functions = {}

    def collect(body, prefix=""):
        for node in body:
            if isinstance(node, ast.ClassDef):
                collect(node.body, prefix + node.name + ".")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = prefix + node.name
                if entrypoint is None or entrypoint in (name, node.name):
                    functions[name] = node

    collect(ast.parse(source).body)
    return functions


# Coefficients per hidden element. Traffic counts both inputs and outputs.
_COSTS = {
    "clone": (2, 0),
    "contiguous": (2, 0),
    "copy_": (2, 0),
    "add": (3, 1),
    "mul": (3, 1),
    "rms_norm": (2, 5),
    "fused_add_rms_norm": (4, 6),
    "silu": (2, 4),
    "silu_and_mul": (3, 5),
    "gelu": (2, 8),
    "relu": (2, 1),
    "layer_norm": (2, 8),
    "softmax": (2, 5),
    "rotary_embedding": (2, 4),
}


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
    def __init__(self, contiguous_is_noop, trace):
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
            return name in _COSTS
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

    def _branches(self, guard, *bodies):
        """Merge mutually exclusive sites before counting guaranteed and observed calls."""
        outer, path = self.required, self.path
        branches, flow = [], _Flow(0)
        for i, body in enumerate(bodies):
            self.required = defaultdict(list)
            self.path = path + ((guard, i),)
            flow |= self._block(body)
            branches.append(self.required)
        self.required, self.path = outer, path
        for name in set().union(*branches):
            groups = [branch[name] for branch in branches]
            # The nth event is mandatory if every alternative has an nth event.
            common = [set.union(*sites) for sites in zip(*groups)]
            self.required[name].extend(common)
            for i, group in enumerate(groups):
                for sites in group[len(common) :]:
                    if sites.intersection(self.trace):
                        self.ops[name] += 1
                    else:
                        # Positions identify sites locally. Only guards survive source edits.
                        guards = path + ((guard, i),)
                        key = tuple((ast.dump(test), side) for test, side in guards)
                        self.conditional[name, key] += 1
        return flow

    def visit_FunctionDef(self, node):
        # A nested function definition does not execute its body.
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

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
                self._branches(ast.BoolOp(node.op, guards), [value], [])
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
            self.visit(item)
        return self._block(node.body)

    visit_AsyncWith = visit_With

    def visit_For(self, node):
        guard = node.test if isinstance(node, ast.While) else node.iter
        self.visit(guard)
        if isinstance(node, ast.While) and isinstance(guard, ast.Constant):
            if not guard.value:
                return self._block(node.orelse)
            flow = self._block(node.body)
            return (flow & _Flow.EXIT) | (_Flow.NEXT if flow & _Flow.BREAK else _Flow.EXIT)
        flow = self._branches(guard, node.body, [])
        # Only function exits cross a loop boundary. A break also skips its else suite.
        if flow & (_Flow.BREAK | _Flow.EXIT):
            return (flow & _Flow.EXIT) | self._branches(guard, [], node.orelse)
        return self._block(node.orelse)

    visit_AsyncFor = visit_While = visit_For

    def visit_Try(self, node):
        body = node.body + node.orelse
        flow = (
            self._branches(node, body, *(h.body for h in node.handlers))
            if node.handlers
            else self._block(body)
        )
        final = self._block(node.finalbody)
        return (final & ~_Flow.NEXT) | flow if final & _Flow.NEXT else final

    visit_TryStar = visit_Try

    def visit_Match(self, node):
        self.visit(node.subject)
        branches = []
        for case in node.cases:
            guard = [case.guard] if case.guard else []
            branches.append(guard + case.body)
        return self._branches(node.subject, *branches, [])

    def visit_ListComp(self, node):
        self._branches(node.generators[0], list(ast.iter_child_nodes(node)), [])

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call) and self._tensor_call(node.value):
            self.tensors.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if any(isinstance(t, ast.Name) and t.id in self.tensors for t in node.targets):
            if isinstance(node.value, ast.BinOp):
                node.value.tensor_result = True
        self.visit(node.value)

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
        if self._tensor_call(node):
            if name == "contiguous":
                self.traceable = True
                skipped = self.contiguous_is_noop or self.trace.get("__complete__")
                if self.trace.get(site(node), skipped):
                    return
            self.ops[name] += 1
        elif name := hazard(node):
            self.traceable = True
            self.required[name].append({site(node)})


def changed_ops(parent_source, candidate_source, entrypoint, contiguous_is_noop, traces=None):
    try:
        label = "parent"
        old = _functions(parent_source, entrypoint)
        label = "candidate"
        new = _functions(candidate_source, entrypoint)
    except (SyntaxError, ValueError, RecursionError):
        return {"error": label + "_syntax_error"}
    delta, risks, targets = Counter(), set(), set()
    for name in sorted(old.keys() | new.keys()):
        if name in old and name in new and ast.dump(old[name]) == ast.dump(new[name]):
            continue
        # Conditional sites in different methods have unrelated execution frequencies.
        conditional = Counter()
        for functions, sign, trace in zip((old, new), (-1, 1), traces or ({}, {})):
            if name in functions:
                visitor = _Operations(contiguous_is_noop, trace)
                visitor.analyze(functions[name])
                if visitor.traceable:
                    targets.add(name)
                for counts, total in ((visitor.ops, delta), (visitor.conditional, conditional)):
                    total.update({op: sign * n for op, n in counts.items()})
        risks.update(op for (op, _), n in conditional.items() if n > 0)
    target = next(iter(targets)) if len(targets) == 1 else None
    return {
        "delta": {op: n for op, n in delta.items() if n},
        "risks": sorted(risks),
        "trace_entry": target if target in old and target in new else None,
    }


if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if soft == resource.RLIM_INFINITY or soft > 512 << 20:
            resource.setrlimit(resource.RLIMIT_AS, (512 << 20, hard))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    json.dump(changed_ops(*json.load(sys.stdin.buffer)), sys.stdout)
