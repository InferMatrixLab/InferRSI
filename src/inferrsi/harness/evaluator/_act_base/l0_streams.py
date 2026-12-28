# ruff: noqa: E501, F402
"""Local stream dependency checks. Unknown control flow is verified by the device harness."""
from __future__ import annotations

import ast
import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

CALLER = "<current>"
INF = 1 << 62
POOL = {"get_stream_from_pool", "getStreamFromPool", "getNPUStreamFromPool"}
WAIT = {"wait_stream", "wait_event", "wait", "block", "synchronize", "record", "record_event"}
DEVICES = {"cuda", "npu", "xpu", "hip", "mlu", "musa"}
CONTROL = (ast.If, ast.IfExp, ast.BoolOp, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match, ast.Lambda)
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass
class Region:
    stream: str
    first: int
    last: int
    line: int
    deadline: int = INF
    caller: str = ""
    path: tuple = ()
    device: str = ""
    device_arg: str = ""


@dataclass
class FunctionAudit:
    signature: str
    issues: list[tuple[int, str, str]]
    lifecycle: bool = False
    async_work: bool = True


@dataclass
class Flow:
    operations: list = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)
    exits: list[int] = field(default_factory=list)
    active: bool = False
    lifecycle: bool = False
    unresolved: list = field(default_factory=list)

    def op(self, pos, kind, stream, other, path=()):
        self.operations.append((pos, kind, stream, other, path))

    def finish(self, source: str) -> FunctionAudit | None:
        if not (self.active or self.lifecycle or self.regions):
            return None
        records = {}
        edges = []
        for pos, kind, stream, other, path in sorted(self.operations):
            if kind == "record" and other:
                records[other] = (stream, pos, path)
            elif stream:
                if kind in {"event", "event_sync", "sync"}:
                    event = other if kind == "event" else stream
                    if event in records and records[event][0]:
                        producer, recorded, recorded_path = records[event]
                        dest = stream if kind == "event" else "*"
                        edges.append((producer, dest, recorded, pos, recorded_path, path))
                if kind == "wait" and other:
                    edges.append((other, stream, pos, pos, path, path))
                elif kind in {"sync", "device_sync"}:
                    edges.append((stream, "*", pos, pos, path, path))

        issues = list(self.unresolved)
        previous = {}
        region_numbers = Counter()
        for region in sorted(self.regions, key=lambda r: r.first):
            side = region.stream
            region_numbers[side] += 1
            # Operations in an enclosing block execute whenever this region does.
            local_edges = [(src, dst, recorded, wait) for src, dst, recorded, wait, rp, wp in edges
                           if region.path[:len(rp)] == rp and region.path[:len(wp)] == wp]
            forks = {src for src, dst, _, wait in local_edges
                     if dst == side and src != side and previous.get(side, -1) < wait < region.first}
            limit = min([region.deadline] + [p for p in self.exits if p >= region.first])
            sources = {side}
            if region.device:
                sources.update((f"device:{region.device}:{region.device_arg}",
                                f"device:{region.device}:{side}.device"))
            joins = {dst for src, dst, recorded, wait in local_edges
                     if src in sources and dst != side and region.last < recorded <= wait < limit}
            previous[side] = region.last
            caller = region.caller or (CALLER if CALLER in forks or CALLER in joins else "")
            if caller:
                forks &= {caller}
                joins &= {caller, "*"}
            if forks and (forks & joins or "*" in joins):
                if caller:
                    continue
                rule = "STREAM_DEPENDENCY_UNRESOLVED"
            elif forks and not joins:
                rule = "STREAM_MISSING_JOIN"
            elif joins and not forks:
                rule = "STREAM_MISSING_FORK"
            else:
                rule = "STREAM_UNPAIRED_SYNC"
            issues.append((region.line, rule, f"流 {side or '未知'} 第 {region_numbers[side]} 段工作的输入依赖或消费前汇合需验证"))
        return FunctionAudit(hashlib.sha256(source.encode()).hexdigest(), issues, self.lifecycle,
                             self.active or bool(self.regions))


def add_imports(aliases, node):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname:
                aliases[alias.asname] = alias.name
    elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
        for alias in node.names:
            aliases[alias.asname or alias.name] = node.module + "." + alias.name


def device_stream_constructor(name):
    parts = name.split(".")
    return parts[-1] == "Stream" and (len(parts) == 1 or parts[0] in {"torch", "torch_npu"}
                                       or bool(DEVICES.intersection(parts[:-1])))


def _pos(node, end=False):
    return ((node.end_lineno if end else node.lineno) << 32) + (node.end_col_offset if end else node.col_offset)


def _dotted(node):
    return ast.unparse(node) if isinstance(node, (ast.Name, ast.Attribute)) else ""


def _device_namespace(name):
    parts = name.split(".")
    return parts[-1] if parts[0] in {"torch", "torch_npu"} and parts[-1] in DEVICES | {"accelerator"} else ""


def _arg(node, keyword):
    return node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == keyword), None)


class PythonFlow(ast.NodeVisitor):
    def __init__(self, imports, init):
        self.flow = Flow()
        self.aliases = dict(imports)
        self.contexts = {}
        self.devices = {}
        self.current = CALLER
        self.init = init
        self.path = ()
        self.uses = defaultdict(list)
        self.outputs = []
        self.caller_identified = False

    def ref(self, node):
        if isinstance(node, ast.Call):
            namespace, _, leaf = self.ref(node.func).rpartition(".")
            device = _arg(node, "device")
            if (leaf == "current_stream" and (_device_namespace(namespace) or namespace == "torch")
                    and (device is None or isinstance(device, ast.Constant) and device.value is None)):
                self.caller_identified |= self.current == CALLER
                return self.current
        name = _dotted(node)
        head, dot, rest = name.partition(".")
        return self.aliases.get(name, self.aliases.get(head, head) + dot + rest)

    def generic_visit(self, node):
        if isinstance(node, SCOPES):
            return
        if not isinstance(node, CONTROL) and type(node).__name__ != "TryStar":
            return super().generic_visit(node)
        # Distinguish branch arms. Reuse aliases within an arm, then discard
        # bindings whose value could differ on the path after the statement.
        before = self.path
        aliases, contexts, devices = self.aliases.copy(), self.contexts.copy(), self.devices.copy()
        changed = set()
        for field, value in ast.iter_fields(node):
            children = value if isinstance(value, list) else [value]
            self.aliases, self.contexts = aliases.copy(), contexts.copy()
            self.devices = devices.copy()
            for index, child in enumerate(children):
                if not isinstance(child, ast.AST):
                    continue
                self.path = before + ((_pos(node), field),)
                if field in {"test", "iter", "subject"} or isinstance(node, ast.BoolOp) and index == 0:
                    self.path = before
                elif field in {"cases", "handlers", "values"}:
                    self.path += ((index, field),)
                self.visit(child)
            changed.update(name for name in self.aliases.keys() | self.contexts.keys()
                           if self.aliases.get(name) != aliases.get(name)
                           or self.contexts.get(name) != contexts.get(name)
                           or self.devices.get(name) != devices.get(name))
        self.path, self.aliases, self.contexts, self.devices = before, aliases, contexts, devices
        for name in changed:
            self.aliases[name] = ""
            self.contexts.pop(name, None)
            self.devices[name] = "<unknown>"

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            self.uses[node.id].append(_pos(node))

    def visit_Return(self, node):
        self.flow.exits.append(_pos(node, True))
        self.generic_visit(node)

    visit_Raise = visit_Return
    visit_Break = visit_Return
    visit_Continue = visit_Return

    def visit_Assign(self, node):
        self.visit(node.value)
        ctx = self.context(node.value)
        for t in node.targets:
            name = _dotted(t)
            if not name:
                continue
            ref = self.ref(node.value)
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
                if node.value.func.attr == "record_event":
                    self.flow.op(_pos(node.value), "record", self.ref(node.value.func.value), name, self.path)
            self.aliases[name] = ref or name
            self.contexts.pop(name, None)
            if ctx is not None:
                self.contexts[name] = ctx
            self.devices.pop(name, None)
            if isinstance(node.value, ast.Call) and device_stream_constructor(self.ref(node.value.func)):
                device = _arg(node.value, "device")
                if device is not None and not (isinstance(device, ast.Constant) and device.value is None):
                    self.devices[name] = ast.unparse(device) if isinstance(device, ast.Constant) else "<unknown>"

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit_Assign(ast.Assign(targets=[node.target], value=node.value))

    def visit_Import(self, node):
        add_imports(self.aliases, node)

    visit_ImportFrom = visit_Import

    def visit_Await(self, node):
        self.flow.active = True
        self.generic_visit(node)

    def context(self, expr):
        if not isinstance(expr, ast.Call):
            return self.contexts.get(_dotted(expr))
        full = self.ref(expr.func)
        namespace, _, leaf = full.rpartition(".")
        device = _device_namespace(namespace)
        if leaf == "StreamContext" or leaf == "stream" and (device or namespace == "torch"):
            return self.ref(_arg(expr, "stream")), device
        return None

    def visit_With(self, node):
        current = self.current
        context = None
        for item in node.items:
            expr = item.context_expr
            self.visit(expr)
            selected = self.context(expr)
            if selected is not None:
                context = selected
        if context is not None:
            side, device = context
            self.current = side
            work = []
            outputs = set()
            for stmt in node.body:
                val = getattr(stmt, "value", None)
                if isinstance(val, ast.Call) and self.ref(val.func).split(".")[-1] in WAIT | POOL:
                    continue
                if isinstance(stmt, ast.Pass):
                    continue
                work.append(stmt)
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    for target in targets:
                        if isinstance(target, ast.Subscript):
                            target = target.value
                        if isinstance(target, ast.Name):
                            outputs.add(target.id)
                if isinstance(val, ast.Call) and isinstance(val.func, ast.Attribute) and val.func.attr.endswith("_"):
                    if isinstance(val.func.value, ast.Name):
                        outputs.add(val.func.value.id)
            if work:
                r = Region(side, _pos(work[0]), _pos(work[-1], True), node.lineno,
                           caller=current if current != CALLER else "", path=self.path, device=device,
                           device_arg=self.devices.get(side, ""))
                self.flow.regions.append(r)
                self.outputs.append((r, outputs, _pos(node, True)))
        for stmt in node.body:
            self.visit(stmt)
        self.current = current

    visit_AsyncWith = visit_With

    def visit_Call(self, node):
        full = self.ref(node.func)
        leaf = full.split(".")[-1]
        recv = self.ref(node.func.value) if isinstance(node.func, ast.Attribute) else ""
        arg = self.ref(node.args[0]) if node.args else ""
        if not arg and node.keywords:
            arg = self.ref(node.keywords[0].value)
        target_stream = arg if node.args or node.keywords else self.current
        pos = _pos(node)

        def op(kind, stream, other=""):
            self.flow.op(pos, kind, stream, other, self.path)
        if leaf == "wait_stream":
            op("wait", recv, arg)
        elif leaf == "wait_event":
            op("event", recv, arg)
        elif leaf in ("wait", "block"):
            op("event", target_stream, recv)
        elif leaf == "record":
            op("record", target_stream, recv)
        elif leaf == "record_event" and arg:
            op("record", recv, arg)
        elif leaf == "synchronize":
            device = _device_namespace(full.rpartition(".")[0])
            if device:
                target = _arg(node, "device")
                spec = ""
                if isinstance(target, ast.Attribute) and target.attr == "device":
                    spec = self.ref(target.value) + ".device"
                elif target is not None and not (isinstance(target, ast.Constant) and target.value is None):
                    spec = ast.unparse(target) if isinstance(target, ast.Constant) else "<unresolved target>"
                op("device_sync", f"device:{device}:{spec}")
            else:
                op("sync", recv)
        if leaf in {"wait_stream", "wait_event", "record_event", "set_stream", "record_stream",
                    "wait", "block", "synchronize", "isend", "irecv", "batch_isend_irecv",
                    "stream", "StreamContext", "run_in_executor", "create_task", "submit"}:
            self.flow.active = True
        if leaf == "set_stream":
            self.flow.unresolved.append((node.lineno, "STREAM_DEPENDENCY_UNRESOLVED",
                                         "显式切流需按调用方消费契约验证"))
        if any(k.arg in {"async_op", "non_blocking"} and not
               (isinstance(k.value, ast.Constant) and k.value.value is False) for k in node.keywords):
            self.flow.active = True
        if device_stream_constructor(full) and not self.init:
            self.flow.lifecycle = True
        self.generic_visit(node)

    def result(self, node):
        for stmt in node.body:
            self.visit(stmt)
        for region, names, end in self.outputs:
            if not region.caller and self.caller_identified:
                region.caller = CALLER
            region.deadline = min((p for name in names for p in self.uses[name] if p > end), default=INF)
        return self.flow.finish(ast.dump(node, include_attributes=False)) if (
            self.flow.active or self.flow.regions or self.flow.lifecycle) else None


def python_audits(tree, imports):
    result = {}
    counts = Counter()
    def visit(node, prefix):
        if isinstance(node, (*SCOPES, ast.Module)):
            name = prefix + getattr(node, "name", "<module>")
            counts[name] += 1
            if not isinstance(node, ast.ClassDef):
                audit = PythonFlow(imports, isinstance(node, ast.Module) or
                                   getattr(node, "name", "") in {"__init__", "__new__"}).result(node)
                if audit:
                    result[name, counts[name]] = audit
            prefix = name + "."
        for child in ast.iter_child_nodes(node):
            visit(child, prefix)
    visit(tree, "")
    return result


GUARD = re.compile(r"\b(?:Optional)?(?:CUDA|NPU|HIP)StreamGuard\s+(?:\w+\s*)?[({]\s*([\w.>:-]+)")
ARGS_TO_CLOSE = re.compile(r"((?:[^();]|\([^();]*\))*)\)")
NATIVE_SYNC = re.compile(r"\b(cuda|cu|hip|aclrt)(EventRecord|RecordEvent|StreamWaitEvent|StreamSynchronize|SynchronizeStream|DeviceSynchronize|SynchronizeDevice|CtxSynchronize|EventSynchronize|SynchronizeEvent)\s*\(" + ARGS_TO_CLOSE.pattern)
METHOD = re.compile(r"([\w.>:-]+?)(?:\.|->)(wait_stream|wait_event|wait|block|record|synchronize)\s*\(" + ARGS_TO_CLOSE.pattern)
_METHOD_TOKEN = re.compile(r"(?<=[\w.>:-])(?:\.|->)(?:wait_stream|wait_event|wait|block|record|synchronize)\s*\(" + ARGS_TO_CLOSE.pattern)
SUBMIT = re.compile(r"\b(?:(?:cuda|cu|hip|aclrt)\w*Async|(?:cuda|cu|hip|aclrt)LaunchKernel\w*|(?:cuda|cu|hip)GraphLaunch|aclmdlExecuteAsync|aclnn(?!\w*GetWorkspaceSize\b)\w+|nccl(?:All\w+|Reduce\w*|Broadcast|Send|Recv)|Hccl(?:All\w+|Reduce\w*|Broadcast|Send|Recv))\s*\(|<<<")
SET_STREAM = re.compile(r"\b(?:setCurrent(?:CUDA|NPU|HIP)Stream|cublasSetStream(?:_v2)?)\s*\(")
CREATE_STREAM = re.compile(r"\b(?:(?:cuda|cu|hip)StreamCreate\w*|aclrtCreateStream\w*)\s*\(")
CALLER_STREAM_PARAM = re.compile(r"\b(?:cudaStream_t|CUstream|hipStream_t|aclrtStream)\s+(?:const\s+)?(\w+)\b")
RESOURCE = re.compile(r"\b(?:get(?:NPU)?StreamFromPool|getCurrent(?:CUDA|NPU|HIP)Stream)\s*\(")
CONTROL_CPP = re.compile(r"\b(if(?:\s+constexpr)?|else|for|while|switch|catch|try|do)\b\s*")
CURRENT_CPP = re.compile(r"(?:\w+::)*getCurrent(?:CUDA|NPU|HIP)Stream\s*\(\s*\)")
ASSIGN_CPP = re.compile(r"\b(\w+)\s*=(?!=)\s*")
CPP_TOKENS = re.compile(r"""R"[^\s()]*\(.*?\)[^\s()]*"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|::|->|\+\+|--|&&|\|\||<<=?|>>=?|[!<>=+*/&^|%-]=|\w+|[^\w\s]""", re.DOTALL)
EXIT_CPP = re.compile(r"\b(?:return|throw|break|continue|goto)\b")
_STMT_RE = re.compile(r"[^;{}]+;")
_COND_OP_RE = re.compile(r"\?|&&|\|\|")
_DEVICE_TAG_RE = re.compile(r"CUDA|NPU|HIP")


def _arguments(code, start, terminator=")"):
    """Locate the end and split only top-level arguments of a native call or launch."""
    args, depth, part = [], 0, start
    for pos in range(start, len(code)):
        c = code[pos]
        if not depth and code.startswith(terminator, pos):
            return args + [code[part:pos].strip()], pos + len(terminator)
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                break
        elif not depth and c == ",":
            args.append(code[part:pos].strip())
            part = pos + 1
        elif not depth and c == ";" and terminator != ")":
            break
    return [], -1


def _control_ranges(body, blocks):
    ends = None
    ranges = []
    for match in CONTROL_CPP.finditer(body):
        pos = match.end()
        if pos < len(body) and body[pos] == "(":
            _, pos = _arguments(body, pos + 1)
            if pos < 0:
                continue
            while pos < len(body) and body[pos].isspace():
                pos += 1
        if ends is None:
            ends = dict(blocks)
        end = ends.get(pos)
        if end is None:
            end = body.find(";", pos)
        if end >= pos:
            ranges.append((pos, end))
    return ranges


def _sync_statement(code):
    """A checking wrapper around a synchronization primitive is not a consumer."""
    call = NATIVE_SYNC.search(code) or METHOD.search(code)
    return bool(call and re.fullmatch(r"\s*(?:(?:[A-Z_]*CHECK[A-Z_]*|if)\s*\(\s*)*",
                                      code[:call.start()]))


def cpp_audits(clean, blocks, enclosing, line_at, signature_source):
    """Understand simple RAII regions. Conditional or opaque native submissions require a device check."""
    has_guard = "StreamGuard" in clean
    has_submit = (
        "Async" in clean or "Launch" in clean or "aclnn" in clean
        or "nccl" in clean or "Hccl" in clean or "<<<" in clean
    )
    has_set = "setCurrent" in clean or "cublasSetStream" in clean
    has_sync = "Event" in clean or "Synchronize" in clean
    has_method = ("." in clean or "->" in clean) and (
        "wait" in clean or "block" in clean or "record" in clean or "synchronize" in clean
    )
    has_create = "StreamCreate" in clean or "CreateStream" in clean
    if not (has_guard or has_submit or has_set or has_sync or has_method or has_create):
        return {}
    work_apis = tuple(
        rx for flag, rx in (
            (has_guard, GUARD), (has_submit, SUBMIT), (has_set, SET_STREAM),
            (has_sync, NATIVE_SYNC), (has_method, METHOD),
        ) if flag
    )
    token_apis = tuple(
        rx for flag, rx in (
            (has_guard, GUARD), (has_submit, SUBMIT), (has_set, SET_STREAM),
            (has_sync, NATIVE_SYNC), (has_method, _METHOD_TOKEN), (has_create, CREATE_STREAM),
        ) if flag
    )
    tokens = sorted({m.start() for rx in token_apis for m in rx.finditer(clean)})
    if not tokens:
        return {}
    funcs = {}
    unknown = False
    for pos in tokens:
        name, ctor, bounds, _ = enclosing(clean, blocks, pos)
        if bounds:
            funcs[bounds] = (name, ctor)
        else:
            unknown = True
    result = {}
    if unknown:
        result["<unknown>", 0] = FunctionAudit(hashlib.sha256(signature_source.encode()).hexdigest(), [])
    counts = Counter()
    subblocks_of = getattr(blocks, "subblocks_of", None)
    for (begin, end), (name, ctor) in sorted(funcs.items()):
        body = clean[begin + 1:end]
        # Strip layout without joining identifiers or removing operator boundaries.
        header_start = max(clean.rfind(c, 0, begin) for c in ";{}") + 1
        signature = " ".join(CPP_TOKENS.findall(signature_source[header_start:end]))
        flow = Flow(active=any(rx.search(body) for rx in work_apis),
                    lifecycle=has_create and not ctor and bool(CREATE_STREAM.search(body)))
        if not (flow.active or flow.lifecycle):
            continue
        subblocks = (
            subblocks_of(begin, end)
            if subblocks_of is not None
            else [(a - begin - 1, b - begin - 1) for a, b in blocks if begin < a < b < end]
        )
        def preceding(pos):
            return body[max(body.rfind(c, 0, pos) for c in ";{}") + 1:pos]
        controls = _control_ranges(body, subblocks)
        def conditional(pos):
            path = tuple(a for a, b in controls if a <= pos <= b)
            if _COND_OP_RE.search(preceding(pos)):
                path += (pos,)
            return path
        guards = list(GUARD.finditer(body)) if has_guard else []
        guarded = [(guard.start(), min((b for a, b in subblocks if a < guard.start() < b),
                                       default=len(body)), guard.group(1)) for guard in guards]
        current = defaultdict(list)
        if "getCurrent" in body or has_submit:
            for assignment in ASSIGN_CPP.finditer(body):
                rhs = CURRENT_CPP.match(body, assignment.end())
                current[assignment[1]].append((assignment.start(), bool(rhs),
                                               conditional(assignment.start()) if rhs else ()))

        def stream_ref(expr, pos):
            stream = expr.strip().removesuffix(".stream()")
            bind = next((item for item in reversed(current.get(stream, ())) if item[0] < pos), None)
            if CURRENT_CPP.fullmatch(stream):
                bound = pos
            elif bind and bind[1] and conditional(pos)[:len(bind[2])] == bind[2]:
                bound = bind[0]
            else:
                return stream
            return next((side for a, b, side in reversed(guarded) if a < bound < b), CALLER)

        if has_sync:
            for m in NATIVE_SYNC.finditer(body):
                backend, api, args = m.groups()
                args = [a.strip() for a in args.split(",")]
                pos = m.start()
                if api in {"RecordEvent", "EventRecord"} and len(args) >= 2:
                    flow.op(pos, "record", stream_ref(args[1], pos), args[0], conditional(pos))
                elif api == "StreamWaitEvent" and len(args) >= 2:
                    flow.op(pos, "event", stream_ref(args[0], pos), args[1], conditional(pos))
                elif api in {"StreamSynchronize", "SynchronizeStream"}:
                    flow.op(pos, "sync", stream_ref(args[0], pos), "", conditional(pos))
                elif api in {"DeviceSynchronize", "CtxSynchronize", "SynchronizeDevice"}:
                    device = {"cu": "cuda", "aclrt": "npu"}.get(backend, backend)
                    flow.op(pos, "device_sync", f"device:{device}:", "", conditional(pos))
                elif api in {"EventSynchronize", "SynchronizeEvent"}:
                    flow.op(pos, "event_sync", args[0], "", conditional(pos))
        if has_method:
            for m in METHOD.finditer(body):
                recv, op, arg = m.groups()
                arg = arg.strip()
                kind, stream, other = {
                    "record": ("record", arg, recv), "block": ("event", arg, recv),
                    "wait": ("event", arg, recv), "wait_event": ("event", recv, arg),
                    "wait_stream": ("wait", recv, arg), "synchronize": ("sync", recv, ""),
                }[op]
                flow.op(m.start(), kind, stream_ref(stream, m.start()),
                        stream_ref(other, m.start()) if kind == "wait" else other, conditional(m.start()))
        flow.exits = [m.start() for m in EXIT_CPP.finditer(body)]
        for guard, (_, scope_end, side) in zip(guards, guarded):
            guard_end = body.find(";", guard.end(), scope_end)
            if guard_end < 0:
                continue
            work = []
            for stmt in _STMT_RE.finditer(body, guard_end + 1, scope_end):
                code = stmt.group().strip()
                if _sync_statement(code) or RESOURCE.search(code) or GUARD.search(code):
                    continue
                if code != ";":
                    work.append((stmt.start(), stmt.end() - 1))
            if work:
                deadline = INF
                for stmt in _STMT_RE.finditer(body, scope_end + 1):
                    code = stmt.group().strip()
                    if "(" in code and not _sync_statement(code):
                        deadline = stmt.start()
                        break
                device = _DEVICE_TAG_RE.search(guard.group())[0].lower()
                flow.regions.append(Region(side, work[0][0], work[-1][1],
                                           line_at(begin + 1 + guard.start()), deadline,
                                           path=conditional(guard.start()), device=device))
        if has_submit:
            header_text = clean[header_start:begin]
            caller_stream_params = set(CALLER_STREAM_PARAM.findall(header_text))
            single_caller_stream = (
                next(iter(caller_stream_params))
                if (len(caller_stream_params) == 1 and not guards and not current
                    and not flow.lifecycle and not (has_set and SET_STREAM.search(body)) and not RESOURCE.search(body))
                else None
            )
            for submit in SUBMIT.finditer(body):
                if submit.group() == "<<<":
                    args, _ = _arguments(body, submit.end(), ">>>")
                    side = args[3].strip() if len(args) == 4 else ""
                    device = "cuda"
                else:
                    args, _ = _arguments(body, submit.end())
                    api = submit.group().rstrip("( ").strip()
                    # Driver launch APIs take the stream before kernel parameters.
                    idx = 8 if api == "cuLaunchKernel" else -1
                    side = args[idx] if args and idx < len(args) else ""
                    device = ("npu" if api.startswith(("acl", "Hccl")) else "hip"
                              if api.startswith("hip") else "cuda")
                side = stream_ref(side, submit.start())
                if single_caller_stream and side == single_caller_stream:
                    continue
                if not re.fullmatch(r"[a-zA-Z_]\w*(?:(?:\.|->)\w+)*", side):
                    continue
                if not any(a < submit.start() < b and stream == side for a, b, stream in guarded):
                    flow.regions.append(Region(side, submit.start(), submit.end(),
                                               line_at(begin + 1 + submit.start()),
                                               path=conditional(submit.start()), device=device))
        counts[name] += 1
        result[name, counts[name]] = flow.finish(signature)
    return result
