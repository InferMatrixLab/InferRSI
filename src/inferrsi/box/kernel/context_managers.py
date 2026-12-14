"""Binding and lifetime proofs for standard synchronous generator context managers."""

import ast
import contextlib
import gc
import inspect
import sys
from collections import Counter
from dis import get_instructions
from itertools import chain
from types import CodeType, FunctionType, GeneratorType, MethodType
from weakref import ref

from ..protocol import BoxError
from . import syntax

_STDLIB_FILES = {vars(contextlib).get("__file__"), "<frozen contextlib>"}
DECORATOR = vars(contextlib).get("contextmanager")
_DECORATOR_CODE = DECORATOR.__code__ if type(DECORATOR) is FunctionType else None
_HELPER_CODE = next(
    (
        code for code in _DECORATOR_CODE.co_consts
        if type(code) is CodeType and code.co_name == "helper"
        and code.co_freevars == ("func",) and code.co_names == ("_GeneratorContextManager",)
    ),
    None,
) if (
    _DECORATOR_CODE is not None and DECORATOR.__globals__ is vars(contextlib)
    and _DECORATOR_CODE.co_name == "contextmanager"
    and _DECORATOR_CODE.co_filename in _STDLIB_FILES
) else None
_MANAGER = vars(contextlib).get("_GeneratorContextManager")
_METHODS = {
    name: (method, method.__code__)
    for name in ("__init__", "__enter__", "__exit__", "_recreate_cm", "__call__")
    if type(method := inspect.getattr_static(_MANAGER, name, None)) is FunctionType
    and method.__globals__ is vars(contextlib)
    and method.__code__.co_filename in _STDLIB_FILES
    and method.__code__.co_name == name
}
_SUSPENDABLE = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR


def generator_code(code):
    return code.co_flags & _SUSPENDABLE == inspect.CO_GENERATOR


def wrapped_generator(value):
    if type(value) in (staticmethod, classmethod, MethodType):
        value = value.__func__
    if (
        type(value) is not FunctionType
        or value.__code__ is not _HELPER_CODE
        or value.__globals__ is not vars(contextlib)
        or sys.modules.get("contextlib") is not contextlib
        or vars(contextlib).get("contextmanager") is not DECORATOR
        or DECORATOR.__code__ is not _DECORATOR_CODE
        or vars(contextlib).get("_GeneratorContextManager") is not _MANAGER
        or len(_METHODS) != 5
        or any(
            inspect.getattr_static(_MANAGER, name, None) is not method
            or method.__code__ is not code
            for name, (method, code) in _METHODS.items()
        )
    ):
        return None
    try:
        function = value.__closure__[0].cell_contents
    except ValueError:
        return None
    if (
        type(function) is FunctionType
        and vars(value).get("__wrapped__") is function
        and generator_code(function.__code__)
    ):
        return function
    return None


def verify_code(parent, candidate):
    def shape(code):
        flags = code.co_flags & ~getattr(inspect, "CO_NOFREE", 0)
        arguments = (
            code.co_argcount + code.co_kwonlyargcount
            + bool(flags & inspect.CO_VARARGS) + bool(flags & inspect.CO_VARKEYWORDS)
        )
        return (
            flags, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_varnames[:arguments], code.co_freevars,
        )

    if not generator_code(candidate) or shape(parent) != shape(candidate):
        syntax.reject("context manager requires a compatible synchronous generator")

    def suspensions(code):
        return tuple(
            instruction.opname for instruction in get_instructions(code)
            if instruction.opname in {"YIELD_VALUE", "YIELD_FROM"}
        )

    candidate_suspensions = suspensions(candidate)
    if not candidate_suspensions or candidate_suspensions != suspensions(parent):
        syntax.reject("context manager changes compiled suspension points")


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_SUITES = frozenset({"body", "orelse", "finalbody", "handlers", "cases"})
_CONTROL = frozenset({
    "If", "For", "AsyncFor", "While", "With", "AsyncWith", "Try", "TryStar",
    "ExceptHandler", "Match", "match_case",
})


def suspension_sites(function):
    def describe(value):
        if isinstance(value, list):
            return tuple(map(describe, value))
        return syntax.shape(value) if isinstance(value, ast.AST) else value

    def anchor(node):
        kind = type(node).__name__
        if kind not in _CONTROL:
            return None
        header = tuple(
            (name, tuple(map(anchor, value))) if name == "handlers"
            else (name, bool(value) if name in _SUITES else describe(value))
            for name, value in ast.iter_fields(node)
        )
        return kind, header

    def visit(node, path):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            yield (*path, type(node))
        for field, value in ast.iter_fields(node):
            if field == "body" and isinstance(node, _SCOPES):
                continue
            edge = type(node), field
            if isinstance(node, ast.IfExp) and field in ("body", "orelse"):
                edge += (describe(node.test),)
            if isinstance(value, ast.AST):
                yield from visit(value, (*path, edge))
            elif isinstance(value, list):
                if (
                    isinstance(node, ast.BoolOp) and field == "values"
                    or isinstance(node, ast.Compare) and field == "comparators"
                ):
                    yield from visit_short_circuit(node, value, (*path, edge))
                else:
                    yield from visit_list(value, (*path, edge))

    def visit_short_circuit(node, operands, path):
        for index, operand in enumerate(operands):
            sites = tuple(visit(operand, ()))
            if not sites:
                continue
            if not index:
                gate = ()
            elif isinstance(node, ast.BoolOp):
                gate = type(node.op), describe(operands[:index])
            else:
                gate = describe(node.left), describe(node.ops[:index]), describe(operands[:index])
            for site in sites:
                yield (*path, index, gate, *site)

    def visit_list(nodes, path):
        occurrences = Counter()
        for index, node in enumerate(nodes):
            if not isinstance(node, ast.AST):
                continue
            if (key := anchor(node)) is not None:
                position = key, occurrences[key]
                occurrences[key] += 1
            else:
                position = None if isinstance(node, ast.stmt) else index
            yield from visit(node, (*path, position))

    return tuple(visit_list(function.body, ()))


_frozen_generators = ()
_freeze_marker = None


def freeze_owned_heap():
    """Snapshot generators at an adapter-owned, single-threaded startup freeze."""
    global _frozen_generators, _freeze_marker
    _frozen_generators, _freeze_marker = (), None
    if (
        sys.implementation.name != "cpython" or gc.get_freeze_count()
        or len(sys._current_frames()) != 1 or sys.gettrace() or sys.getprofile()
    ):
        gc.freeze()
        return
    enabled = gc.isenabled()
    gc.disable()
    try:
        objects = gc.get_objects()
        generators = tuple(ref(obj) for obj in objects if type(obj) is GeneratorType)
        gc.freeze()
        _frozen_generators = generators
        # Any later, unrecorded freeze hides this tracked list from referrer scans.
        _freeze_marker = [object()]
    finally:
        if enabled:
            gc.enable()


def heap_covered():
    return sys.implementation.name == "cpython" and (
        not gc.get_freeze_count()
        or _freeze_marker is not None
        and any(obj is _freeze_marker for obj in gc.get_referrers(_freeze_marker[0]))
    )


def verify_generators(codes):
    codes = {id(code): code for code in codes}
    if not codes:
        return
    if sys.implementation.name != "cpython":
        raise BoxError("restart_required", "cannot verify context manager generators on this heap")
    # A freeze between checking the count and walking referrers hides this probe too.
    scan_marker = [object()]
    frozen = gc.get_freeze_count()
    owned_marker = _freeze_marker if frozen else None
    frozen_generators = _frozen_generators if frozen else ()
    if frozen and owned_marker is None:
        raise BoxError("restart_required", "cannot verify context manager generators on this heap")
    refs = gc.get_referrers(scan_marker[0], *codes.values(), *(owned_marker or ()))
    if not any(obj is scan_marker for obj in refs) or (
        owned_marker is not None and not any(obj is owned_marker for obj in refs)
    ):
        raise BoxError("restart_required", "cannot verify context manager generators on this heap")
    for frame in sys._current_frames().values():
        while frame is not None:
            if id(frame.f_code) in codes:
                raise BoxError("unsafe_point", "context manager generator has an active frame")
            frame = frame.f_back
    if any(
        type(obj) is GeneratorType and id(obj.gi_code) in codes and obj.gi_frame is not None
        for obj in chain(refs, (reference() for reference in frozen_generators))
    ):
        raise BoxError("unsafe_point", "context manager has an unentered or suspended generator")


def write_code(function, _name, code):
    current = function.__code__
    if current is not code:
        # Journal writes may follow candidate code that created another context.
        verify_generators((current,))
        function.__code__ = code
