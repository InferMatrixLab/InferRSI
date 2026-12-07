"""Lower supported tensor operations without importing a submitted module."""

import ast
import math
import operator
from dataclasses import dataclass

_NEW_STREAM = object()
_ON_STREAM_ENTER = object()


class CoverageGap(ValueError):
    """A frozen input or a backend cannot support an assigned check."""


@dataclass(frozen=True)
class Entry:
    mode: str
    statements: tuple
    result: object

    def bind(self, torch, api, op, *, new_stream=None, on_stream_enter=None):
        def run(x):
            values = {
                "x": x,
                "op": op,
                "torch": torch,
                "api": api,
                _NEW_STREAM: api.Stream if new_stream is None else new_stream,
                _ON_STREAM_ENTER: on_stream_enter,
            }
            try:
                for execute in self.statements:
                    execute(values)
                return self.result(values)
            except (ArithmeticError, LookupError) as error:
                raise CoverageGap("entry_execution_error:" + type(error).__name__) from error

        return run


def load_entry(source: bytes, backend: str, probe: str) -> Entry:
    # Lower a typed tensor-only subset. Names can refer only to known runtime values. No
    # submitted bytecode runs and no Python object lookup is available to the submission.
    if len(source) > 65536:
        raise CoverageGap("entry_too_large")
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError) as error:
        raise CoverageGap("invalid_tensor_entry_syntax") from error
    if sum(1 for _ in ast.walk(module)) > 256:
        raise CoverageGap("entry_too_complex")
    body = module.body
    imported = bool(body and ast.dump(body[0]) == ast.dump(ast.parse("import torch").body[0]))
    if imported:
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise CoverageGap("unsupported_entry_module")
    function = body[0]
    statements = function.body
    header = ast.parse("def forward(op, x):\n    pass").body[0]
    function.body = header.body
    if ast.dump(function) != ast.dump(header) or not isinstance(statements[-1], ast.Return):
        raise CoverageGap("unsupported_entry_signature")
    types = {"x": "tensor"}
    stream_used = False
    prefix = f"torch.{backend}."

    def expr(node):
        nonlocal stream_used
        if isinstance(node, ast.Name) and node.id in types:
            return types[node.id], lambda v: v[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            try:
                finite = math.isfinite(node.value)
            except OverflowError as error:
                raise CoverageGap("nonfinite_entry_constant") from error
            if not finite:
                raise CoverageGap("nonfinite_entry_constant")
            return "scalar", lambda v: node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            kind, value = expr(node.operand)
            if kind in ("scalar", "tensor"):
                return kind, lambda v: -value(v)
        if isinstance(node, ast.BinOp):
            lt, left = expr(node.left)
            rt, right = expr(node.right)
            ops = {
                ast.Mult: operator.mul,
                ast.Add: operator.add,
                ast.Sub: operator.sub,
                ast.Div: operator.truediv,
            }
            operation = ops.get(type(node.op))
            if operation and lt in ("scalar", "tensor") and rt in ("scalar", "tensor"):
                return (
                    "tensor" if "tensor" in (lt, rt) else "scalar",
                    lambda v: operation(left(v), right(v)),
                )
        if isinstance(node, ast.Tuple):
            items = [expr(item) for item in node.elts]
            kinds = [kind for kind, _ in items]
            if kinds in (["scalar"], ["tensor", "event"]):
                return (
                    "shape" if kinds == ["scalar"] else "async",
                    lambda v: tuple(read(v) for _, read in items),
                )
        if isinstance(node, ast.Attribute):
            dotted = ast.unparse(node)
            if probe == "L1_A" and dotted == "op.weight":
                return "tensor", lambda v: v["op"].weight
            if probe == "L1_A" and dotted == "op.variance_epsilon":
                return "scalar", lambda v: v["op"].variance_epsilon
            if imported and dotted in ("torch.float32", "torch.float16", "torch.bfloat16"):
                return "dtype", lambda v: getattr(v["torch"], node.attr)
            if node.attr in ("shape", "dtype"):
                kind, read = expr(node.value)
                if kind == "tensor":
                    return node.attr, lambda v: getattr(read(v), node.attr)
        if isinstance(node, ast.Subscript) and ast.unparse(node.slice) == "-1":
            kind, read = expr(node.value)
            if kind == "shape":
                return "scalar", lambda v: read(v)[-1]
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            args = [expr(arg) for arg in node.args]
            kinds = tuple(kind for kind, _ in args)

            def arguments(v):
                return [read(v) for _, read in args]

            if name == "op" and kinds == ("tensor",) and not node.keywords:
                return "tensor", lambda v: v["op"](*arguments(v))
            if imported and name.startswith(prefix) and not node.keywords:
                if name == prefix + "Stream" and not args:
                    stream_used = True
                    return "stream", lambda v: v[_NEW_STREAM]()
                if name == prefix + "current_stream" and not args:
                    return "stream", lambda v: v["api"].current_stream()
            if imported and name.startswith("torch.") and not node.keywords:
                functions = {
                    "torch.rsqrt": ("rsqrt", ("tensor",)),
                    "torch.sigmoid": ("sigmoid", ("tensor",)),
                    "torch.nn.functional.silu": ("nn.functional.silu", ("tensor",)),
                    "torch.nn.functional.rms_norm": (
                        "nn.functional.rms_norm",
                        ("tensor", "shape", "tensor", "scalar"),
                    ),
                }
                spec = functions.get(name)
                if spec and kinds == spec[1]:
                    target = operator.attrgetter(spec[0])
                    return "tensor", lambda v: target(v["torch"])(*arguments(v))
            if isinstance(node.func, ast.Attribute):
                kind, parent = expr(node.func.value)
                method = node.func.attr
                if kind == "stream" and method == "wait_stream" and kinds == ("stream",):
                    if not node.keywords:
                        return "effect", lambda v: parent(v).wait_stream(*arguments(v))
                if kind == "stream" and method == "record_event" and not args and not node.keywords:
                    return "event", lambda v: parent(v).record_event()
                if kind == "tensor":
                    signatures = {
                        "float": (),
                        "square": (),
                        "clone": (),
                        "contiguous": (),
                        "to": ("dtype",),
                        "pow": ("scalar",),
                    }
                    if method in signatures and kinds == signatures[method] and not node.keywords:
                        return "tensor", lambda v: getattr(parent(v), method)(*arguments(v))
                    if method == "mean" and kinds == ("scalar",) and len(node.keywords) == 1:
                        kw = node.keywords[0]
                        if (
                            kw.arg == "keepdim"
                            and isinstance(kw.value, ast.Constant)
                            and type(kw.value.value) is bool
                        ):
                            return "tensor", lambda v: parent(v).mean(
                                *arguments(v), keepdim=kw.value.value
                            )
        raise CoverageGap("unsupported_or_unbound_tensor_expression")

    def actions(nodes):
        compiled = []
        for statement in nodes:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                target = statement.targets[0].id
                if target.startswith("_") or target in ("op", "api", "torch"):
                    raise CoverageGap("reserved_entry_name")
                kind, read = expr(statement.value)
                if kind == "effect":
                    raise CoverageGap("invalid_entry_assignment")
                types[target] = kind
                compiled.append(lambda v, key=target, read=read: v.__setitem__(key, read(v)))
            elif isinstance(statement, ast.Expr):
                kind, effect = expr(statement.value)
                if kind != "effect":
                    raise CoverageGap("unsupported_entry_statement")
                compiled.append(effect)
            elif isinstance(statement, ast.With) and imported and len(statement.items) == 1:
                item = statement.items[0]
                ctx = item.context_expr
                if (
                    item.optional_vars
                    or not isinstance(ctx, ast.Call)
                    or ctx.keywords
                    or ast.unparse(ctx.func) != prefix + "stream"
                    or len(ctx.args) != 1
                ):
                    raise CoverageGap("unsupported_stream_context")
                kind, stream = expr(ctx.args[0])
                if kind != "stream":
                    raise CoverageGap("invalid_stream_operand")
                inner = actions(statement.body)

                def on_stream(v, stream=stream, inner=inner):
                    with v["api"].stream(stream(v)):
                        if v[_ON_STREAM_ENTER] is not None:
                            v[_ON_STREAM_ENTER]()
                        for action in inner:
                            action(v)

                compiled.append(on_stream)
            else:
                raise CoverageGap("unsupported_entry_statement")
        return tuple(compiled)

    compiled = actions(statements[:-1])
    kind, result = expr(statements[-1].value)
    if kind not in ("tensor", "async"):
        raise CoverageGap("invalid_entry_return")
    return Entry(
        "async_event" if kind == "async" else "stream" if stream_used else "tensor",
        compiled,
        result,
    )
