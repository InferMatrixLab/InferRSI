"""Observe call sites in one selected function under PyTorch FakeTensorMode."""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path
from time import monotonic


def prepare(_):
    sys.path.insert(0, "/deps")
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    return (torch, FakeTensorMode()), monotonic()


class _Instrument(ast.NodeTransformer):
    def visit_Subscript(self, node):
        self.generic_visit(node)
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if (isinstance(node.ctx, ast.Load) and indices
                and all(isinstance(i, ast.Constant) and type(i.value) is int for i in indices)):
            call = ast.Call(ast.Name("_index", ast.Load()), [node.value, node.slice], [])
            return ast.copy_location(call, node)
        return node

    def visit_Attribute(self, node):
        # CUDA visibility in the CPU namespace cannot establish a production branch.
        if getattr(node.value, "attr", None) == "cuda" and node.attr in (
            "is_available",
            "is_initialized",
            "device_count",
            "current_device",
        ):
            raise ValueError("CUDA runtime state is unavailable")
        return self.generic_visit(node)

    def visit_Call(self, node):
        from _graph_worker import hazard, site

        sync = hazard(node)
        layout = isinstance(node.func, ast.Attribute) and node.func.attr == "contiguous"
        self.generic_visit(node)
        if sync or layout:
            # Preserve receiver and argument evaluation order, including nested calls.
            node.args[:0] = [ast.Constant(site(node)), ast.Constant(sync), node.func]
            node.func = ast.Name("_observe", ast.Load())
        return node


class _Sync(BaseException):
    """Stop before an operation that would materialize a fake value on the host."""


def run(state, job, reply):
    from _graph_worker import _functions

    torch, mode = state
    source = Path("/work/model.py").read_text(encoding="utf-8")
    entry = job["entrypoint"]
    fn = _functions(source, entry)[entry]
    fn.decorator_list = []
    tree = ast.fix_missing_locations(_Instrument().visit(ast.Module([fn], [])))
    observations = {}
    stopped = False

    def observe(key, sync, method, *args, **kwargs):
        nonlocal stopped
        # A bare except or finally can still run after the first intercepted operation.
        if stopped:
            raise _Sync
        if sync:
            observations[key] = True
            stopped = True
            raise _Sync
        if torch.version.cuda is None and isinstance(method.__self__, torch.Tensor):
            result = torch.ops.aten.contiguous.default(method.__self__, *args, **kwargs)
        else:
            result = method(*args, **kwargs)
        # A site visited repeatedly is free only if every execution preserves identity.
        observations[key] = observations.get(key, True) and result is method.__self__
        return result

    def tensor(spec):
        if not isinstance(spec, dict):
            return spec
        options = dict(device="cuda", dtype=getattr(torch, spec.get("dtype", job["dtype"])))
        if "stride" in spec:
            return torch.empty_strided(spec["shape"], spec["stride"], **options)
        return torch.empty(spec["shape"], **options)

    def index(value, key):
        if torch.version.cuda is not None or not isinstance(value, torch.Tensor):
            return value[key]
        for position in key if isinstance(key, tuple) else (key,):
            value = value.select(0, position)
        return value

    env = dict(torch=torch, F=torch.nn.functional, functional=torch.nn.functional,
               _observe=observe, _index=index)
    with mode:
        exec(compile(tree, "/work/model.py", "exec"), env)
        target = env[fn.name]
        if inspect.isgeneratorfunction(target) or isinstance(fn, ast.AsyncFunctionDef):
            raise ValueError("Expected a synchronous tensor function")
        args = [tensor(spec) for spec in job["inputs"]]
        params = fn.args.posonlyargs + fn.args.args
        if params and params[0].arg in ("self", "cls"):
            args.insert(0, object())
        try:
            target(*args)
        except _Sync:
            pass
    observations["__complete__"] = not stopped
    reply(observations)
