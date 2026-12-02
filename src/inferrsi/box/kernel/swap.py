"""Plan source changes statically and update live bindings at a transaction safe point."""

from __future__ import annotations
import __future__

import ast
import builtins
import dis
import gc
import hashlib
import inspect
import linecache
import marshal
import sys
import tokenize
from collections import ChainMap, Counter
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from importlib.machinery import ModuleSpec
from itertools import chain, pairwise
from pathlib import Path
from types import CellType, CodeType, FunctionType, MethodType, ModuleType, new_class
from uuid import uuid4

from ..patch import PatchSpec, validate_source
from ..protocol import MAX_SOURCE_BYTES, BoxError, source_hash
from . import jit, syntax
from .journal import MISSING, same_objects
from .witness import HIT_HOOK, ensure_hook, record_hit

_UNSUPPORTED_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
_FORBIDDEN_METHOD_NAMES = frozenset({"__init__", "__new__", "__post_init__"})
_MISSING = MISSING
_LEGACY_GLOBALS = (MISSING, vars, globals, locals, exec, eval, setattr, delattr)
_FUTURE_ANNOTATIONS = __future__.annotations.compiler_flag


def _read_source(path: Path) -> str:
    try:
        with tokenize.open(path) as stream:
            return validate_source(stream.read(MAX_SOURCE_BYTES + 1))
    except (OSError, SyntaxError, UnicodeError, BoxError) as exc:
        raise BoxError("binding_mismatch", "cannot read managed source") from exc


def _parse(source: str, filename: str) -> ast.Module:
    try:
        return ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise BoxError("restart_required", "module cannot be parsed") from exc


def _compile(tree: ast.Module, filename: str) -> CodeType:
    try:
        return compile(tree, filename, "exec", dont_inherit=True, optimize=sys.flags.optimize)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise BoxError("restart_required", "module cannot be compiled") from exc


def _node(tree: ast.Module, name: str) -> list[ast.ClassDef | ast.FunctionDef]:
    parts = name.split(".")
    path = []
    parent = tree
    for i, part in enumerate(parts):
        kind = ast.FunctionDef if i == len(parts) - 1 else ast.ClassDef
        matches = [node for node in parent.body if isinstance(node, kind) and node.name == part]
        if len(matches) != 1:
            raise BoxError("restart_required", "target has no unique direct source definition")
        parent = matches[0]
        path.append(parent)
    return path


def _code(root: CodeType, path: list[ast.ClassDef | ast.FunctionDef]) -> CodeType:
    for node in path:
        first_line = min([node.lineno, *(item.lineno for item in node.decorator_list)])
        matches = [
            child
            for child in root.co_consts
            if isinstance(child, CodeType)
            and child.co_name == node.name
            and child.co_firstlineno == first_line
        ]
        if len(matches) != 1:
            raise BoxError("restart_required", "target has no unique compiled identity")
        root = matches[0]
    return root


def _nested_codes(code, *, capture=None):
    for child in code.co_consts:
        if isinstance(child, CodeType) and (capture is None or capture in child.co_freevars):
            yield child
            yield from _nested_codes(child, capture=capture)


def _instructions(code: CodeType):
    for unit in chain((code,), _nested_codes(code)):
        yield from dis.get_instructions(unit)


def _globals(code: CodeType) -> set[str]:
    return {
        instruction.argval
        for instruction in _instructions(code)
        if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}
    }


def _global_writes(code: CodeType) -> Counter:
    return Counter(
        (op.opname, op.argval)
        for op in _instructions(code)
        if op.opname in {"STORE_GLOBAL", "DELETE_GLOBAL"}
    )


def _class_mro(owner):
    return type.__dict__["__mro__"].__get__(owner)


def _staged_class_mro(definition):
    # C3 uses only the already resolved bases and their real MROs.
    bases = definition.bases or (object,)
    pending = [*map(_class_mro, bases), bases]
    mro = [definition]
    while pending:
        for head, *_ in pending:
            if not any(head is item for path in pending for item in path[1:]):
                break
        else:
            syntax.reject("new class bases have no consistent method resolution order")
        mro.append(head)
        pending = [path[1:] if path[0] is head else path for path in pending]
        pending = [path for path in pending if path]
    return tuple(mro)


def _call_shapes(tree):
    """Index full attribute spans, including reads that are not direct calls."""
    shapes = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if all(not isinstance(arg, ast.Starred) for arg in node.args) and all(
                keyword.arg is not None for keyword in node.keywords
            ):
                shapes[id(node.func)] = (len(node.args), tuple(kw.arg for kw in node.keywords))

    sites = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            start = node.lineno, node.col_offset
            end = node.end_lineno, node.end_col_offset
            site = start, end, shapes.get(id(node))
            for line in range(start[0], end[0] + 1):
                sites.setdefault((line, node.attr), []).append(site)
    return sites


def _direct_call(calls, member, line):
    positions = getattr(member, "positions", None)
    sites = calls.get((getattr(positions, "lineno", None) or line, member.argval), ())
    if positions and None not in positions:
        start = positions.lineno, positions.col_offset
        end = positions.end_lineno, positions.end_col_offset
        for first, last, call in sites:
            if first == start and last == end:
                return call
        sites = [site for site in sites if site[0] <= start and end <= site[1]]
    return sites[0][2] if len(sites) == 1 else None


def _declared_signature(args):
    parameter = inspect.Parameter
    positional = (*args.posonlyargs, *args.args)
    required = len(positional) - len(args.defaults)
    params = [
        parameter(
            arg.arg,
            parameter.POSITIONAL_ONLY
            if index < len(args.posonlyargs)
            else parameter.POSITIONAL_OR_KEYWORD,
            default=parameter.empty if index < required else None,
        )
        for index, arg in enumerate(positional)
    ]
    if args.vararg is not None:
        params.append(parameter(args.vararg.arg, parameter.VAR_POSITIONAL))
    params.extend(
        parameter(
            arg.arg, parameter.KEYWORD_ONLY, default=parameter.empty if default is None else None
        )
        for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
    )
    if args.kwarg is not None:
        params.append(parameter(args.kwarg.arg, parameter.VAR_KEYWORD))
    return inspect.Signature(params)


def _live_method_shape(value, signature=None):
    descriptor = type(value)
    if descriptor is staticmethod or descriptor is classmethod:
        value = value.__func__
    if type(value) is FunctionType and "__signature__" not in value.__dict__:
        signature = signature or inspect.signature(value, follow_wrapped=False)
    else:
        signature = None
    return callable(value), descriptor, signature


def _accepts_method_call(method, call, on_instance):
    callable_value, descriptor, signature = method
    if not callable_value or call is None or signature is None:
        return callable_value
    arity, keywords = call
    implicit = descriptor is classmethod or (descriptor is FunctionType and on_instance)
    try:
        signature.bind(*((None,) * (arity + implicit)), **dict.fromkeys(keywords))
    except TypeError:
        return False
    return True


def _loses_method(mro, name, removed, planned, call, on_instance):
    before = next(
        (cls for cls in mro if isinstance(cls, type) and name in syntax.raw_namespace(cls)),
        None,
    )
    if name not in removed.get(id(before), ()):
        return False

    for cls in mro:
        methods = planned.get(id(cls), {})
        if name in methods:
            return not _accepts_method_call(methods[name], call, on_instance)
        if isinstance(cls, ClassPlan):
            if any(action == "fields" and name in data[0] for action, data in cls.body):
                return True
            continue
        if name in removed.get(id(cls), ()):
            continue
        value = syntax.raw_namespace(cls).get(name, MISSING)
        if value is not MISSING:
            return not _accepts_method_call(_live_method_shape(value), call, on_instance)
    return True


def _loads_builtin_super(instruction, namespace):
    return (
        instruction.opname == "LOAD_GLOBAL"
        and namespace.get(instruction.argval, vars(builtins).get(instruction.argval)) is super
    )


def _super_anchor(instructions, index, receiver, namespace, lexical):
    if receiver is None:
        return None
    member = instructions[index + 1]
    if member.opname == "LOAD_SUPER_ATTR":
        if index < 2:
            return None
        builtin, anchor, local = instructions[index - 2 : index + 1]
        explicit = bool(member.arg & 2)
    else:
        call = instructions[index]
        if call.opname not in {"CALL", "CALL_FUNCTION"} or not index:
            return None
        end = index - int(instructions[index - 1].opname == "PRECALL")
        if call.arg == 0:
            return (
                lexical if end and _loads_builtin_super(instructions[end - 1], namespace) else None
            )
        if call.arg != 2 or end < 3:
            return None
        builtin, anchor, local = instructions[end - 3 : end]
        explicit = True
    if (
        not _loads_builtin_super(builtin, namespace)
        or local.opname not in {"LOAD_FAST", "LOAD_DEREF"}
        or local.argval != receiver
    ):
        return None
    if explicit and anchor.opname == "LOAD_GLOBAL":
        return namespace.get(anchor.argval)
    if anchor.opname == "LOAD_DEREF" and anchor.argval == "__class__":
        return lexical
    return None


def _mro_after(mro, anchor):
    return next((mro[index + 1 :] for index, cls in enumerate(mro) if cls is anchor), ())


def _reads_removed_method(
    code, owner, descriptor, namespace, removed, planned, class_mros, receiver_mros, calls
):
    """Check direct loads on a known class or a statically bound receiver."""
    units = {
        id(unit): tuple(dis.get_instructions(unit)) for unit in chain((code,), _nested_codes(code))
    }
    receiver = None
    receiver_units = set()
    if isinstance(owner, (type, ClassPlan)) and code.co_argcount:
        if any(descriptor is candidate for candidate in (FunctionType, classmethod, property)):
            param = code.co_varnames[0]
            captures = {id(code), *(id(child) for child in _nested_codes(code, capture=param))}
            if not any(
                op.argval == param
                and op.opname in {"STORE_FAST", "STORE_DEREF", "DELETE_FAST", "DELETE_DEREF"}
                for identity in captures
                for op in units[identity]
            ):
                receiver = param
                receiver_units = captures

    def reads(instructions, *, receiver, lexical):
        line = None
        for index, (base, member) in enumerate(pairwise(instructions)):
            line = member.starts_line or base.starts_line or line
            if member.opname not in {"LOAD_METHOD", "LOAD_ATTR", "LOAD_SUPER_ATTR"}:
                continue
            anchor = None
            fixed_class = False
            if member.opname == "LOAD_SUPER_ATTR" or base.opname in {"CALL", "CALL_FUNCTION"}:
                anchor = _super_anchor(instructions, index, receiver, namespace, lexical)
                if not isinstance(anchor, (type, ClassPlan)):
                    continue
                obj = owner
            elif base.opname == "LOAD_GLOBAL":
                obj, fixed_class = namespace.get(base.argval), True
            elif base.opname in {"LOAD_FAST", "LOAD_DEREF"} and base.argval == receiver:
                obj = owner
            else:
                continue
            if not isinstance(obj, (type, ClassPlan)):
                continue
            mros = receiver_mros.get(id(obj)) if not fixed_class else None
            if not mros:
                own_mro = class_mros.get(id(obj)) or _class_mro(obj)
                mros = (own_mro,)
            if anchor is not None:
                mros = (_mro_after(mro, anchor) for mro in mros)
            call = _direct_call(calls, member, line)
            on_instance = not fixed_class and descriptor is not classmethod
            if any(
                _loses_method(mro, member.argval, removed, planned, call, on_instance)
                for mro in mros
            ):
                return True
        return False

    lexical = owner if receiver is not None and "__class__" in code.co_freevars else None
    return any(
        reads(
            instructions,
            receiver=receiver if identity in receiver_units else None,
            lexical=lexical if identity == id(code) else None,
        )
        for identity, instructions in units.items()
    )


def _prospective_method_shape(module, plan, target, signature):
    if target in plan.additions:
        decorators = [item[0] for item in plan.additions[target][3]]
        descriptor = decorators[0] if decorators else FunctionType
        known = all(item is staticmethod or item is classmethod for item in decorators)
        callable_value = all(item is not property for item in decorators)
        return callable_value, descriptor, signature if known else None
    owner, name = _location(module.module, target)
    return _live_method_shape(syntax.raw_namespace(owner)[name], signature)


def validate_method_removals(entries):
    """Check prospective method resolution across the enrolled modules in a transaction."""
    removed = {}
    for module, plan, _ in entries:
        if plan is not None:
            for target in plan.removals:
                if "." in target:
                    owner, name = _location(module.module, target)
                    removed.setdefault(id(owner), set()).add(name)
    if not removed:
        return

    views, classes, planned = [], {}, {}
    for module, plan, source in entries:
        live = syntax.raw_namespace(module.module)
        exports = plan.exported if plan is not None else {}
        classes.update(
            (id(value), value)
            for value in chain(live.values(), exports.values())
            if isinstance(value, type)
        )
        tree = _parse(source, str(module.path))
        namespace = live
        targets = dict.fromkeys(module.bindings)
        if plan is not None:
            namespace = {
                name: value
                for name, value in live.items()
                if plan.writes.get(name) is not MISSING and name not in plan.removals
            }
            namespace.update(exports)
            namespace.update(plan.classes)
            classes.update((id(value), value) for value in plan.classes.values())
            targets.update(dict.fromkeys(plan.additions))
            for target in plan.removals:
                targets.pop(target)
            for target in chain(plan.additions, plan.codes):
                owner, name = _location(module.module, target, namespace=namespace)
                if isinstance(owner, (type, ClassPlan)):
                    signature = _declared_signature(_node(tree, target)[-1].args)
                    planned.setdefault(id(owner), {})[name] = _prospective_method_shape(
                        module, plan, target, signature
                    )
        locations = {
            target: _location(module.module, target, namespace=namespace) for target in targets
        }
        classes.update(
            (id(owner), owner) for owner, _ in locations.values() if isinstance(owner, type)
        )
        views.append((module, locations, namespace, tree))

    # Cooperative inheritance can insert a provider after the class that defined the caller.
    receiver_mros = {}
    class_mros = {
        identity: _staged_class_mro(cls) if isinstance(cls, ClassPlan) else _class_mro(cls)
        for identity, cls in classes.items()
    }
    for mro in class_mros.values():
        for owner in mro:
            receiver_mros.setdefault(id(owner), []).append(mro)

    for module, locations, namespace, tree in views:
        # Unchanged live functions can still have line positions from an earlier source layout.
        compiled = _compile(tree, str(module.path))
        calls = _call_shapes(tree)
        for target, (owner, name) in locations.items():
            descriptor = None
            if isinstance(owner, (type, ClassPlan)):
                shape = planned.get(id(owner), {}).get(name)
                descriptor = shape[1] if shape else type(syntax.raw_namespace(owner)[name])
            code = _code(compiled, _node(tree, target))
            if _reads_removed_method(
                code,
                owner,
                descriptor,
                namespace,
                removed,
                planned,
                class_mros,
                receiver_mros,
                calls,
            ):
                syntax.reject("a surviving binding depends on a removed class method")


def _global_value(function: FunctionType, name: str):
    return function.__globals__.get(name, function.__builtins__.get(name, _MISSING))


def _uses_hook_name(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == HIT_HOOK
        for statement in node.body
        for child in ast.walk(statement)
    )


def _docstring(body: list[ast.stmt]) -> str | None:
    if body and isinstance(body[0], ast.Expr):
        value = body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return None


def _body(body: list[ast.stmt]) -> tuple[str, ...]:
    return tuple(ast.dump(statement) for statement in body)


def _inject_witness_hook(node: ast.FunctionDef, witness_key: str) -> None:
    """Insert ``__inferrsi_box_hit__(witness_key)`` before the first non-docstring statement."""
    index = 1 if _docstring(node.body) is not None else 0
    statement = ast.Expr(
        value=ast.Call(
            func=ast.Name(id=HIT_HOOK, ctx=ast.Load()),
            args=[ast.Constant(value=witness_key)],
            keywords=[],
        )
    )
    anchor = node.body[index] if index < len(node.body) else (node.body[0] if node.body else node)
    ast.copy_location(statement, anchor)
    ast.fix_missing_locations(statement)
    node.body.insert(index, statement)


def _compile_live_codes(
    source: str,
    filename: str,
    module_name: str,
    target_names: Iterable[str],
) -> dict[str, CodeType]:
    names = tuple(target_names)
    tree = _parse(source, filename)
    paths: dict[str, list[ast.ClassDef | ast.FunctionDef]] = {}
    for name in names:
        path = _node(tree, name)
        _inject_witness_hook(path[-1], f"{module_name}:{name}")
        paths[name] = path
    compiled = _compile(tree, filename)
    return {name: _code(compiled, path) for name, path in paths.items()}


# Format 2 serializes values without the reference table introduced in format 3.
_MARSHAL_VALUE_FORMAT = 2


def _constant_value(value: object) -> tuple[str, object]:
    if isinstance(value, CodeType):
        return "code", _code_value(value)
    if isinstance(value, tuple):
        return "tuple", tuple(_constant_value(item) for item in value)
    if isinstance(value, frozenset):
        # Python 3.10 writes set members in hash-dependent iteration order.
        members = (marshal.dumps(_constant_value(item), _MARSHAL_VALUE_FORMAT) for item in value)
        return "frozenset", tuple(sorted(members))
    if isinstance(value, slice):
        bounds = (value.start, value.stop, value.step)
        return "slice", tuple(_constant_value(item) for item in bounds)
    return "scalar", value


def _code_value(code: CodeType) -> tuple:
    # Compare code from separate source roots within the same Python version.
    return (
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_nlocals,
        code.co_stacksize,
        code.co_flags,
        code.co_code,
        tuple(_constant_value(item) for item in code.co_consts),
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        code.co_name,
        getattr(code, "co_qualname", None),
        code.co_firstlineno,
        code.co_linetable,
        getattr(code, "co_exceptiontable", b""),
    )


def _code_hash(code: CodeType) -> str:
    return hashlib.sha256(marshal.dumps(_code_value(code), _MARSHAL_VALUE_FORMAT)).hexdigest()


def _resolve(owner: ModuleType | type | None, name: str):
    value = owner
    parts = name.split(".")
    for index, part in enumerate(parts):
        if not isinstance(value, (ModuleType, type)):
            return None
        value = syntax.raw_namespace(value).get(part)
        if index == len(parts) - 1:
            if isinstance(value, (staticmethod, classmethod)):
                value = value.__func__
            elif isinstance(value, property):
                value = value.fget
    return value


def _function(value):
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    elif isinstance(value, property):
        value = value.fget
    if isinstance(value, MethodType):
        return value.__func__
    if isinstance(value, FunctionType):
        return value
    kernel, _ = jit.unwrap(value)
    if kernel is not None:
        return kernel.fn
    return vars(value).get("__wrapped__", value) if hasattr(value, "__dict__") else value


def _module_origin(module: ModuleType, source_root: Path) -> Path:
    try:
        spec = module.__spec__
        path = Path(module.__file__).resolve(strict=True)
        if (
            spec is None
            or Path(spec.origin).resolve(strict=True) != path
            or path.suffix != ".py"
            or not path.is_relative_to(source_root)
            or module is not sys.modules.get(spec.name)
        ):
            raise ValueError
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        raise BoxError("binding_mismatch", "module was not loaded from the managed source root")
    return path


def discover_targets(
    source_root: Path,
    module: ModuleType,
    *,
    allow_target: Callable[[str], bool] | None = None,
) -> dict[str, tuple[Callable[[], object], ...]]:
    """Discover all direct patchable synchronous functions and methods in a loaded module."""
    resolved_root = source_root.resolve(strict=True)
    path = _module_origin(module, resolved_root)
    if HIT_HOOK in vars(module):
        raise BoxError("binding_mismatch", "module shadows reserved witness hook")
    source = _read_source(path)
    filename = str(path)
    tree = _parse(source, filename)
    compiled = _compile(tree, filename)
    candidates: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            candidates.append(node.name)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    candidates.append(f"{node.name}.{child.name}")
    discovered: dict[str, tuple[Callable[[], object], ...]] = {}
    seen_codes: set[CodeType] = set()
    for name in candidates:
        if name.rsplit(".", 1)[-1] in _FORBIDDEN_METHOD_NAMES:
            continue
        if allow_target is not None and not allow_target(name):
            continue
        function = _function(_resolve(module, name))
        if (
            not isinstance(function, FunctionType)
            or function.__globals__ is not vars(module)
            or function.__code__.co_flags & _UNSUPPORTED_FLAGS
        ):
            continue
        code = function.__code__
        try:
            if Path(code.co_filename).resolve() != path:
                continue
            ast_path = _node(tree, name)
            expected_code = _code(compiled, ast_path)
        except (OSError, RuntimeError, BoxError):
            continue
        if expected_code != code:
            continue
        if _uses_hook_name(ast_path[-1]) or HIT_HOOK in _globals(code):
            continue
        if code in seen_codes:
            continue
        seen_codes.add(code)
        discovered[name] = ()
    return discovered


@dataclass(frozen=True)
class CompiledCode:
    """Pair of uninstrumented canonical bytecode and AST-instrumented live bytecode."""

    canonical: CodeType
    live: CodeType
    native: jit.JitEdit | None = None
    metadata: object = None
    nested: tuple = ()


@dataclass
class SourcePlan:
    codes: dict[str, CompiledCode] = field(default_factory=dict)
    writes: dict = field(default_factory=dict)
    additions: dict = field(default_factory=dict)
    classes: dict = field(default_factory=dict)
    class_docs: dict = field(default_factory=dict)
    definition_order: list = field(default_factory=list)
    removals: tuple = ()
    imports: dict = field(default_factory=dict)
    annotations: dict = field(default_factory=dict)
    exported: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ClassPlan:
    bases: tuple
    body: tuple
    decorators: tuple


def _decorated(value, decorators):
    for decorator, args, kwargs, factory in reversed(decorators):
        value = decorator(*args, **kwargs)(value) if factory else decorator(value)
    return value


def _location(module, name, *, namespace=None):
    parent, _, leaf = name.rpartition(".")
    if not parent:
        return module, leaf
    if namespace is None:
        return _resolve(module, parent), leaf
    root, _, nested = parent.partition(".")
    owner = namespace.get(root)
    return (_resolve(owner, nested) if nested else owner), leaf


def _bind_metadata(node, namespace, future):
    args = node.args
    defaults = tuple(syntax.expression(item, namespace, reference=True) for item in args.defaults)
    kwdefaults = {
        arg.arg: syntax.expression(item, namespace, reference=True)
        for arg, item in zip(args.kwonlyargs, args.kw_defaults, strict=True)
        if item is not None
    }
    annotated = {
        arg.arg: arg.annotation
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
        if arg is not None and arg.annotation is not None
    }
    if node.returns is not None:
        annotated["return"] = node.returns
    annotations = {
        name: syntax.annotation(item, namespace, future=future) for name, item in annotated.items()
    }

    def resolve(live):
        return (
            tuple(value(live) for value in defaults) or None,
            {name: value(live) for name, value in kwdefaults.items()} or None,
            _docstring(node.body),
            {name: value(live) for name, value in annotations.items()},
        )

    return resolve


def _set_function(function, metadata):
    function.__defaults__, function.__kwdefaults__, function.__doc__, function.__annotations__ = (
        metadata
    )


def _check_body(node, after, before=None):
    if node.name in _FORBIDDEN_METHOD_NAMES:
        syntax.reject("constructors require restart")
    if _uses_hook_name(node) or HIT_HOOK in _globals(after):
        syntax.reject("candidate references reserved witness hook")
    previous_writes = _global_writes(before) if before is not None else Counter()
    if after.co_flags & _UNSUPPORTED_FLAGS or _global_writes(after) - previous_writes:
        syntax.reject("generator, async or new global writes require restart")
    after_imports = {op.argval for op in _instructions(after) if op.opname == "IMPORT_NAME"}
    before_imports = (
        {op.argval for op in _instructions(before) if op.opname == "IMPORT_NAME"}
        if before is not None
        else set()
    )
    if after_imports - before_imports:
        syntax.reject("new imports must be declarative and accounted for at commit")
    if before is not None and (
        after.co_freevars != before.co_freevars or after.co_cellvars != before.co_cellvars
    ):
        syntax.reject("candidate changes the target closure layout")


def _children(code):
    counts = {}
    children = {}
    for item in code.co_consts:
        if isinstance(item, CodeType):
            number = counts.get(item.co_name, 0)
            children[item.co_name, number] = item
            counts[item.co_name] = number + 1
    return children


def _nested_signatures(root):
    signatures = {}
    for node in ast.walk(root):
        if node is root:
            continue
        if isinstance(node, ast.Lambda):
            key = ("<lambda>", node.lineno)
            signature = (syntax.shape(node.args),)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = (node.name, min([node.lineno, *(d.lineno for d in node.decorator_list)]))
            signature = (
                syntax.shape(node.args),
                syntax.shape(node.returns),
                _body(node.decorator_list),
            )
        else:
            continue
        signatures.setdefault(key, set()).add(signature)
    return signatures


def _live_nested(old, new, namespace, old_signatures, new_signatures):
    children = _children(new) if new is not None else {}
    for path, previous in _children(old).items():
        candidate = children.get(path)
        for function in gc.get_referrers(previous):
            if not isinstance(function, FunctionType) or function.__globals__ is not namespace:
                continue
            if function.__code__ is not previous:
                continue
            if (
                candidate is None
                or any(
                    getattr(candidate, field) != getattr(previous, field)
                    for field in (
                        "co_argcount",
                        "co_posonlyargcount",
                        "co_kwonlyargcount",
                        "co_freevars",
                        "co_cellvars",
                    )
                )
                or (candidate.co_flags ^ previous.co_flags)
                & (_UNSUPPORTED_FLAGS | inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
                or old_signatures.get((previous.co_name, previous.co_firstlineno))
                != new_signatures.get((candidate.co_name, candidate.co_firstlineno))
                or len(old_signatures.get((previous.co_name, previous.co_firstlineno), ())) > 1
            ):
                syntax.reject("a live nested function has an incompatible signature or closure")
            yield function, candidate
        yield from _live_nested(previous, candidate, namespace, old_signatures, new_signatures)


def _namespace_retains(owner, identities, defining_slot=None):
    for name, value in tuple(syntax.raw_namespace(owner).items()):
        if defining_slot is not None and owner is defining_slot[0] and name == defining_slot[1]:
            continue
        if id(value) in identities:
            return True
        if (
            type(value) in (MethodType, staticmethod, classmethod)
            and id(value.__func__) in identities
        ):
            return True
        if type(value) is property and id(value.fget) in identities:
            return True
    return False


def _has_alias(value, owner, name):
    identities = {id(value)}
    defining_slot = (owner, name)
    return (
        any(
            _namespace_retains(module, identities, defining_slot)
            for module in tuple(sys.modules.values())
            if isinstance(module, ModuleType)
        )
        or isinstance(owner, type)
        and _namespace_retains(owner, identities, defining_slot)
    )


def _qualified_function(module, name, code, owner, metadata, *, class_cell=None):
    closure = None
    if code.co_freevars:
        closure = (class_cell if class_cell is not None else CellType(owner),)
    function = FunctionType(code, vars(module), name.rsplit(".", 1)[-1], closure=closure)
    function.__qualname__ = name
    _set_function(function, metadata)
    return function


@dataclass
class _Binding:
    function: FunctionType
    canonical_code: CodeType
    live_code: CodeType
    aliases: tuple[tuple[Callable[[], object], object], ...]
    globals: dict[str, object]
    binding_id: str
    witness_key: str
    value: object
    kernel: object | None = None
    kernel_text: str | None = None
    jit_scope: jit.JitScope | None = None
    origin: str = "base"

    @property
    def code(self) -> CodeType:
        return self.live_code

    def jit_witness_keys(self):
        if self.kernel is None:
            return ()
        if self.jit_scope is None:
            scope = jit.discover_callers(self.value)
            jit.arm(scope, self.witness_key)
            self.jit_scope = scope
        return jit.witness_keys(self.jit_scope, self.witness_key)

    def live_matches(self, value, instrumented):
        if self.kernel is not None:
            kernel, _ = jit.unwrap(value)
            return (
                value is self.value
                and kernel is self.kernel
                and kernel.fn is self.function
                and self.function.__code__ is self.live_code
                and kernel._src == self.kernel_text
            )
        expected = self.live_code if instrumented else self.canonical_code
        return value is self.value and self.function.__code__ is expected

    def describe(self) -> dict:
        return {
            "binding_id": self.binding_id,
            "code_hash": _code_hash(self.canonical_code),
            "verified_aliases": len(self.aliases),
            **({"kind": "triton_jit"} if self.kernel is not None else {}),
        }


class ManagedModule:
    """A fixed source module and explicit direct bindings and retained aliases."""

    def __init__(
        self,
        source_root: Path,
        module: ModuleType,
        targets: Mapping[str, tuple[Callable[[], object], ...]],
        *,
        instrument: bool = True,
        allow_target=None,
    ):
        self.module = module
        self.allow_target = allow_target or (lambda _: True)
        self.ephemeral = False
        self._declarations = {}
        self._imports = {}
        self._removed = set()
        self.source_root = source_root.resolve(strict=True)
        self.path = self._origin()
        if HIT_HOOK in vars(module):
            raise BoxError("binding_mismatch", "module shadows reserved witness hook")
        self.source = self.base_source = _read_source(self.path)
        pending: list[
            tuple[
                str,
                FunctionType,
                CodeType,
                tuple[tuple[Callable[[], object], object], ...],
                dict[str, object],
                object,
                object | None,
            ]
        ] = []
        seen_codes: list[CodeType] = []
        canonical_trees: dict[str, tuple[ast.Module, CodeType]] = {}
        for name, aliases in targets.items():
            value = _resolve(module, name)
            kernel, _ = jit.unwrap(value)
            function = _function(value)
            if (
                name.rsplit(".", 1)[-1] in _FORBIDDEN_METHOD_NAMES
                or not isinstance(function, FunctionType)
                or function.__globals__ is not vars(module)
                or function.__code__.co_flags & _UNSUPPORTED_FLAGS
            ):
                raise BoxError("restart_required", "target is not a registered synchronous binding")
            code = function.__code__
            if Path(code.co_filename).resolve() != self.path:
                raise BoxError("binding_mismatch", "target code was loaded outside the source file")
            cached = canonical_trees.get(code.co_filename)
            if cached is None:
                tree = _parse(self.source, code.co_filename)
                cached = (tree, _compile(tree, code.co_filename))
                canonical_trees[code.co_filename] = cached
            tree, compiled = cached
            ast_path = _node(tree, name)
            if _code(compiled, ast_path) != code:
                raise BoxError("binding_mismatch", "loaded code differs from source definition")
            if _uses_hook_name(ast_path[-1]) or HIT_HOOK in _globals(code):
                raise BoxError("restart_required", "target references reserved witness hook")
            if kernel is not None:
                live_tree = _parse(kernel._src, code.co_filename)
                expression = _node(live_tree, function.__name__)[-1]
                if _body(expression.body) != _body(ast_path[-1].body):
                    raise BoxError("binding_mismatch", "native JIT body differs from source")
            retained = tuple((alias, alias()) for alias in aliases)
            if any(_function(value) is not function for _, value in retained):
                raise BoxError("binding_mismatch", "retained alias points at different code")
            if any(code is prior for prior in seen_codes):
                raise BoxError(
                    "restart_required", "registered binding shares code with another target"
                )
            seen_codes.append(code)
            dependencies = {key: _global_value(function, key) for key in _globals(code)}
            pending.append((name, function, code, retained, dependencies, value, kernel))

        # Compile live code in memory; only attach to function.__code__ when activated.
        by_filename: dict[str, list[str]] = {}
        for name, _, code, _, _, _, kernel in pending:
            if kernel is None:
                by_filename.setdefault(code.co_filename, []).append(name)
        live_codes: dict[str, CodeType] = {}
        for filename, group_names in by_filename.items():
            live_codes.update(
                _compile_live_codes(self.source, filename, self.module.__name__, group_names)
            )
        self.bindings: dict[str, _Binding] = {}
        for name, function, canonical_code, retained, dependencies, value, kernel in pending:
            live_code = live_codes.get(name, canonical_code)
            self.bindings[name] = _Binding(
                function=function,
                canonical_code=canonical_code,
                live_code=live_code,
                aliases=retained,
                globals=dependencies,
                binding_id=uuid4().hex,
                witness_key=f"{self.module.__name__}:{name}",
                value=value,
                kernel=kernel,
                kernel_text=kernel._src if kernel is not None else None,
            )
        self._instrumented = False
        if instrument:
            self.activate()

    @classmethod
    def inspect(
        cls,
        source_root: Path,
        module: ModuleType,
        targets: Mapping[str, tuple[Callable[[], object], ...]],
        *,
        allow_target=None,
    ) -> ManagedModule:
        """Validate a module and its targets read-only without instrumenting live code."""
        return cls(source_root, module, targets, instrument=False, allow_target=allow_target)

    @classmethod
    def staged(cls, name, path, *, package=False, allow_target=None):
        managed = cls.__new__(cls)
        managed.module = module = ModuleType(name)
        managed.allow_target = allow_target or (lambda _: True)
        managed.ephemeral = True
        managed.path = path.resolve()
        managed.source_root = managed.path.parent
        managed.source = managed.base_source = ""
        managed._declarations = {}
        managed._imports = {}
        managed._removed = set()
        managed.bindings = {}
        managed._instrumented = False
        managed._source_cache = None
        module.__file__ = str(managed.path)
        module.__spec__ = managed._virtual_spec = ModuleSpec(
            name,
            loader=None,
            origin=module.__file__,
            is_package=package,
        )
        module.__package__ = name if package else name.rpartition(".")[0]
        if package:
            module.__path__ = module.__spec__.submodule_search_locations
        return managed

    @property
    def instrumented(self) -> bool:
        return self._instrumented

    def activate(self) -> None:
        """Install AST-instrumented live code onto all managed target functions."""
        if self._instrumented:
            return
        ensure_hook()
        updated: list[_Binding] = []
        try:
            for binding in self.bindings.values():
                if binding.kernel is None:
                    binding.function.__code__ = binding.live_code
                    updated.append(binding)
        except BaseException:
            for binding in reversed(updated):
                try:
                    binding.function.__code__ = binding.canonical_code
                except BaseException:
                    pass
            raise
        self._instrumented = True

    def deactivate(self) -> None:
        """Restore uninstrumented canonical code onto all targets of an unregistered module."""
        for binding in reversed(list(self.bindings.values())):
            if binding.kernel is None:
                binding.function.__code__ = binding.canonical_code
            elif binding.jit_scope is not None:
                jit.disarm(binding.jit_scope, binding.witness_key)
                binding.jit_scope = None
        self._instrumented = False

    def _origin(self) -> Path:
        return _module_origin(self.module, self.source_root)

    def verify(self, *, quiescent: bool = False) -> None:
        if self.ephemeral:
            parent, _, leaf = self.module.__name__.rpartition(".")
            if (
                sys.modules.get(self.module.__name__) is not self.module
                or parent not in sys.modules
                or syntax.raw_namespace(sys.modules[parent]).get(leaf) is not self.module
                or syntax.raw_namespace(self.module).get("__file__") != str(self.path)
                or syntax.raw_namespace(self.module).get("__spec__") is not self._virtual_spec
                or self._virtual_spec.origin != str(self.path)
                or linecache.cache.get(str(self.path)) is not self._source_cache
            ):
                raise BoxError("binding_mismatch", "created module identity changed")
        elif self._origin() != self.path or _read_source(self.path) != self.base_source:
            raise BoxError("binding_mismatch", "managed source origin changed")
        if any(
            vars(self.module).get(name, MISSING) is not value
            for name, value in self._declarations.items()
        ):
            raise BoxError("binding_mismatch", "a managed declaration changed")
        if HIT_HOOK in vars(self.module):
            raise BoxError("binding_mismatch", "witness hook binding changed")
        if self._instrumented and getattr(builtins, HIT_HOOK, None) is not record_hit:
            raise BoxError("binding_mismatch", "witness hook binding changed")
        for name, binding in self.bindings.items():
            if (
                not binding.live_matches(_resolve(self.module, name), self._instrumented)
                or any(getter() is not value for getter, value in binding.aliases)
                or any(
                    _global_value(binding.function, key) is not value
                    for key, value in binding.globals.items()
                )
            ):
                raise BoxError("binding_mismatch", "live target, alias, or dependency changed")
        if quiescent:
            codes = set()
            pending = [
                code
                for binding in self.bindings.values()
                for code in (binding.live_code, binding.canonical_code)
            ]
            while pending:
                code = pending.pop()
                codes.add(id(code))
                pending.extend(_children(code).values())
            for frame in sys._current_frames().values():
                while frame is not None:
                    if id(frame.f_code) in codes:
                        raise BoxError("unsafe_point", "old target code has an active frame")
                    frame = frame.f_back

    def fingerprint(self):
        def normalize(value, path=frozenset()):
            kind = type(value)
            if kind in (list, tuple, set, frozenset, dict, slice):
                if id(value) in path:
                    return "cycle", kind.__name__
                nested = path | {id(value)}

                def item(content):
                    return normalize(content, nested)

                if kind in (list, tuple):
                    return kind.__name__, tuple(map(item, value))
                if kind in (set, frozenset):
                    return kind.__name__, tuple(
                        sorted(
                            marshal.dumps(item(member), _MARSHAL_VALUE_FORMAT) for member in value
                        )
                    )
                if kind is dict:
                    return "dict", tuple(
                        sorted(
                            marshal.dumps((item(key), item(member)), _MARSHAL_VALUE_FORMAT)
                            for key, member in value.items()
                        )
                    )
                return "slice", tuple(map(item, (value.start, value.stop, value.step)))
            if kind in (int, float, bool, bytes, str, complex, type(None), type(Ellipsis)):
                return "value", value
            if isinstance(value, (type, FunctionType)):
                return "definition", value.__module__, value.__qualname__
            return "type", kind.__module__, kind.__qualname__

        content = (
            source_hash(self.source),
            tuple(
                (
                    name,
                    binding.origin,
                    _code_hash(binding.canonical_code),
                    binding.kernel_text,
                    normalize(binding.function.__defaults__),
                    normalize(binding.function.__kwdefaults__),
                )
                for name, binding in sorted(self.bindings.items())
            ),
            tuple(
                (name, normalize(value))
                for name, value in sorted(self._declarations.items())
                if name not in self._imports
            ),
            tuple(sorted(self._imports.items())),
            tuple(sorted(self._removed)),
            self.ephemeral,
        )
        return hashlib.sha256(marshal.dumps(content, _MARSHAL_VALUE_FORMAT)).hexdigest()

    def describe(self) -> dict:
        self.verify()
        return {
            "module": self.module.__name__,
            "source": self.source,
            "source_hash": source_hash(self.source),
            "structure_hash": self.fingerprint(),
            "bindings": {name: binding.describe() for name, binding in self.bindings.items()},
        }

    def prepare(self, patch: PatchSpec, *, staged=None, enrolled=()) -> SourcePlan:
        if patch.action == "edit":
            self.verify()
            if patch.base_hash != source_hash(self.source):
                raise BoxError("base_mismatch", "effective source differs from expected base")
        filename = str(self.path)
        name = self.module.__name__
        old, new = _parse(self.source, filename), _parse(patch.source, filename)
        if ast.dump(old) == ast.dump(new):
            raise BoxError("no_change", "candidate has no semantic change")
        compiled = _compile(new, filename)
        future = bool(compiled.co_flags & _FUTURE_ANNOTATIONS)
        changes = list(syntax.differences(old.body, new.body))
        names = {}
        classes = {}
        if not changes:
            raise BoxError("no_change", "candidate has no declarative change")
        plan = SourcePlan()
        namespace = dict(syntax.raw_namespace(self.module))
        modules = ChainMap(staged or {}, sys.modules)
        before_declarations, after_declarations = (
            syntax.declarations(tree.body) for tree in (old, new)
        )
        annotations = {
            node.target.id
            for node in new.body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        definitions = {
            node.name
            for node in new.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        removed_globals = before_declarations.keys() - after_declarations.keys()
        for removed in removed_globals:
            namespace.pop(removed, None)

        for key, before, after in changes:
            kind = key[0]
            if kind == "function":
                names[key[1]] = (before, after)
                if before is None:
                    plan.definition_order.append(key[1])
                    namespace[key[1]] = syntax.DEFERRED
                elif after is None:
                    removed_globals.add(key[1])
                    namespace.pop(key[1], None)
            elif kind == "class":
                if before is None:
                    syntax.check_name(after.name)
                    self._check_slot(self.module, after.name)
                    classes[after.name] = after
                    plan.definition_order.append(after.name)
                    namespace[after.name] = syntax.DEFERRED
                    names.update(
                        {
                            f"{after.name}.{node.name}": (None, node)
                            for node in after.body
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        }
                    )
                elif after is None:
                    syntax.reject("removing a class requires restart")
                else:
                    shell = deepcopy(before), deepcopy(after)
                    for node in shell:
                        node.body = []
                    if syntax.shape(shell[0]) != syntax.shape(shell[1]):
                        syntax.reject("existing class bases, metaclass and decorators are fixed")
                    for (member_kind, *parts), a, b in syntax.differences(
                        before.body,
                        after.body,
                        methods=True,
                    ):
                        if member_kind == "doc":
                            owner = _resolve(self.module, after.name)
                            if type(owner) is not type:
                                syntax.reject("class docstring requires a standard metaclass")
                            plan.class_docs[owner] = b.value.value if b is not None else None
                            continue
                        if member_kind != "function":
                            syntax.reject("existing class fields are fixed")
                        qualified = f"{after.name}.{parts[0]}"
                        names[qualified] = (a, b)
                        if a is None:
                            plan.definition_order.append(qualified)
            elif kind == "doc":
                value = after.value.value if after is not None else None
                plan.writes["__doc__"] = lambda _, value=value: value
            elif kind == "typing":
                # TYPE_CHECKING is checked with the rest of the staged namespace below.
                continue
            else:
                if kind == "future" and patch.action == "edit":
                    syntax.reject("existing future compiler settings require restart")
                old_names = syntax.names(before) if before is not None else ()
                new_names = syntax.names(after) if after is not None else ()
                if definitions.intersection(new_names):
                    syntax.reject("declaration would replace a source definition")
                for binding in new_names:
                    if binding in namespace and not before_declarations[binding]:
                        syntax.reject("declaration would replace a live binding without source")
                for binding in {*old_names, *new_names}:
                    if before_declarations[binding] > 1 or after_declarations[binding] > 1:
                        syntax.reject("changed declaration has more than one source binding")
                    syntax.check_name(binding)
                for binding in old_names:
                    if binding not in after_declarations:
                        plan.writes[binding] = MISSING
                if isinstance(before, ast.AnnAssign) and before.target.id not in annotations:
                    plan.annotations[before.target.id] = MISSING
                if after is None:
                    continue
                if kind == "constant":
                    if isinstance(after, ast.AnnAssign):
                        plan.annotations[after.target.id] = syntax.annotation(
                            after.annotation,
                            namespace,
                            future=future,
                        )
                    value = syntax.expression(after.value, namespace)
                    for binding in syntax.names(after):
                        syntax.check_name(binding)
                        plan.writes[binding] = value
                        namespace[binding] = value(namespace)
                else:
                    for dependency, item in syntax.imports(after, self.module.__package__):
                        if dependency not in modules:
                            syntax.reject("import needs an already loaded or staged module")
                        syntax.check_name(item.binding)
                        if item.member and f"{item.module}.{item.member}" in (staged or {}):
                            item = syntax.Import(item.binding, f"{item.module}.{item.member}")
                        namespace[item.binding] = item.read(modules)
                        plan.writes[item.binding] = item
                        plan.imports[item.binding] = (item.module, item.member)

        if (
            any(key[0] == "typing" for key, _, _ in changes)
            and namespace.get("TYPE_CHECKING") is not False
        ):
            syntax.reject("TYPE_CHECKING must be the inactive typing guard")
        if patch.targets and (
            set(patch.targets) != names.keys()
            or plan.class_docs
            or any(key[0] not in ("function", "class") for key, _, _ in changes)
            or any(before is None or after is None for before, after in names.values())
        ):
            syntax.reject("candidate changes outside the declared function targets")

        for class_name, node in classes.items():
            plan.classes[class_name] = self._class_plan(node, namespace, future)

        new_nodes = {}
        jitted = set()
        removals = []
        for target, (before, after) in names.items():
            owner, leaf = _location(self.module, target)
            top = target.partition(".")[0]
            if not self.allow_target(target):
                syntax.reject("target is outside the enrolled target policy")
            if after is None:
                if before.name in _FORBIDDEN_METHOD_NAMES or target not in self.bindings:
                    syntax.reject("removed definition is outside managed synchronous bindings")
                binding = self.bindings[target]
                if binding.kernel is not None:
                    syntax.reject("direct deletion of a native JIT binding requires restart")
                identities = {id(binding.value)}
                if (
                    binding.aliases
                    or _has_alias(binding.value, owner, leaf)
                    or any(
                        module.retains_definition(identities, defining_slot=(owner, leaf))
                        for module in chain((self,), enrolled)
                    )
                ):
                    syntax.reject("removed definition has an external alias")
                removals.append(target)
                continue
            if not isinstance(after, ast.FunctionDef):
                syntax.reject("async definitions require restart")
            canonical = _code(compiled, _node(new, target))
            if before is not None:
                binding = self.bindings.get(target)
                if binding is None:
                    syntax.reject("changed definition is outside managed bindings")
                _check_body(after, canonical, binding.canonical_code)
                if _body(before.decorator_list) != _body(after.decorator_list):
                    syntax.reject("existing decorators are fixed")
                changed_signature = syntax.shape(before.args) != syntax.shape(
                    after.args
                ) or syntax.shape(before.returns) != syntax.shape(after.returns)
                if patch.targets and (
                    changed_signature
                    or _docstring(before.body) != _docstring(after.body)
                    or syntax.legacy_body_changes(before, after)
                    or canonical.co_flags != binding.canonical_code.co_flags
                    or _global_writes(canonical)
                    or any(
                        binding.globals.get(key, MISSING) is forbidden
                        for key in _globals(canonical)
                        for forbidden in _LEGACY_GLOBALS
                    )
                ):
                    syntax.reject("explicit targets accept only compatible function-body changes")
                if binding.kernel is not None:
                    if changed_signature:
                        syntax.reject("existing JIT signature is fixed; add a renamed kernel")
                    jitted.add(target)
                defaults = (
                    _bind_metadata(
                        after,
                        ChainMap(syntax.raw_namespace(owner), namespace)
                        if isinstance(owner, type)
                        else namespace,
                        future,
                    )
                    if changed_signature
                    else None
                )
                new_nodes[target] = canonical, after, defaults, None
            else:
                _check_body(after, canonical)
                if any(free != "__class__" for free in canonical.co_freevars):
                    syntax.reject("new definition has an unsupported closure")
                if top not in classes:
                    syntax.check_name(leaf)
                    self._check_slot(owner, leaf)
                decorator_scope = (
                    ChainMap(syntax.raw_namespace(owner), namespace)
                    if isinstance(owner, type)
                    else namespace
                )
                if top in plan.classes:
                    _, defaults, decorators = next(
                        data
                        for action, data in plan.classes[top].body
                        if action == "method" and data[0] == leaf
                    )
                else:
                    decorators = syntax.decorators(after.decorator_list, decorator_scope)
                    defaults = _bind_metadata(after, decorator_scope, future)
                if any(syntax.native_decorator(item) for item in decorators):
                    jitted.add(target)
                new_nodes[target] = canonical, after, defaults, decorators

        if missing := removed_globals - namespace.keys():
            unchanged = (
                binding.canonical_code
                for target, binding in self.bindings.items()
                if target not in names
            )
            changed = (code for code, *_ in new_nodes.values())
            if any(_globals(code) & missing for code in chain(unchanged, changed)):
                syntax.reject("a surviving binding depends on a removed module global")

        live = _compile_live_codes(patch.source, filename, name, new_nodes.keys() - jitted)
        for target, (canonical, after, defaults, decorators) in new_nodes.items():
            if decorators is None:
                binding = self.bindings[target]
                if target in jitted:
                    code = CompiledCode(
                        canonical,
                        binding.live_code,
                        jit.prepare(binding.kernel, filename, patch.source, after),
                    )
                else:
                    replacement = live[target]
                    code = CompiledCode(
                        canonical,
                        replacement,
                        metadata=(defaults, _docstring(after.body)),
                        nested=tuple(
                            _live_nested(
                                binding.live_code,
                                replacement,
                                vars(self.module),
                                _nested_signatures(names[target][0]),
                                _nested_signatures(after),
                            )
                        ),
                    )
                plan.codes[target] = code
            else:
                plan.additions[target] = (
                    canonical,
                    live.get(target, canonical),
                    defaults,
                    decorators,
                )
        plan.removals = tuple(removals)
        plan.exported = {
            key: namespace[key]
            for key in (*plan.writes, *plan.additions, *plan.classes)
            if "." not in key and key in namespace
        }
        return plan

    def retains_definition(self, identities, *, defining_slot=None):
        """Check direct references in the enrolled module and its visible classes."""
        classes = (
            value for value in syntax.raw_namespace(self.module).values() if isinstance(value, type)
        )
        return any(
            _namespace_retains(owner, identities, defining_slot)
            for owner in chain((self.module,), classes)
        )

    def _check_slot(self, owner, leaf):
        if isinstance(owner, type):
            if type(owner) is not type or any(
                inspect.isdatadescriptor(syntax.raw_namespace(base).get(leaf))
                for base in owner.__mro__[1:]
            ):
                syntax.reject("existing class cannot safely accept this method")
        if leaf in syntax.raw_namespace(owner):
            syntax.reject("new definition would replace a live binding")

    def _class_plan(self, node, namespace, future):
        bases = []
        for base in node.bases:
            obj = syntax.expression(base, namespace, reference=True)(namespace)
            if (
                type(obj) is not type
                or inspect.getattr_static(obj, "__init_subclass__")
                is not vars(object)["__init_subclass__"]
            ):
                syntax.reject("class base has unmanaged construction")
            bases.append(obj)
        if node.keywords:
            syntax.reject("custom class keywords or metaclasses require restart")
        decorators = syntax.decorators(node.decorator_list, namespace, classes=True)
        scope = dict(namespace)
        body = []
        for index, statement in enumerate(node.body):
            if isinstance(statement, ast.FunctionDef):
                syntax.check_name(statement.name)
                body.append(
                    (
                        "method",
                        (
                            statement.name,
                            _bind_metadata(statement, scope, future),
                            syntax.decorators(statement.decorator_list, scope),
                        ),
                    )
                )
                scope[statement.name] = syntax.DEFERRED
            elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
                fields = syntax._constant_names(statement)
                if isinstance(statement, ast.AnnAssign):
                    if not isinstance(statement.target, ast.Name):
                        syntax.reject("new class contains a non-declarative annotation")
                    name = statement.target.id
                    syntax.check_name(name)
                    annotation = syntax.annotation(statement.annotation, scope, future=future)
                    body.append(("annotation", (name, annotation)))
                elif not fields:
                    syntax.reject("new class contains a non-declarative assignment")
                for name in fields:
                    syntax.check_name(name)
                if statement.value is not None:
                    value = syntax.expression(statement.value, scope)
                    scope.update(dict.fromkeys(fields, value(scope)))
                    body.append(("fields", (fields, value)))
            elif index == 0 and syntax.docstring(statement):
                body.append(("doc", statement.value.value))
            elif not isinstance(statement, ast.Pass):
                syntax.reject("new class contains unmanaged construction")
        return ClassPlan(tuple(bases), tuple(body), tuple(decorators))

    def _build_class(self, name, definition, methods):
        module = self.module
        class_cell = CellType()
        namespace = syntax.raw_namespace(module)

        def populate(body):
            body["__module__"] = module.__name__
            body["__qualname__"] = name
            body["__classcell__"] = class_cell
            live = ChainMap(body, namespace)
            for action, data in definition.body:
                if action == "method":
                    leaf, defaults, decorators = data
                    target = f"{name}.{leaf}"
                    _, code, _, _ = methods[target]
                    function = _qualified_function(
                        module,
                        target,
                        code,
                        None,
                        defaults(live),
                        class_cell=class_cell,
                    )
                    body[leaf] = _decorated(function, decorators)
                elif action == "fields":
                    names, value = data
                    body.update(dict.fromkeys(names, value(live)))
                elif action == "annotation":
                    key, value = data
                    body.setdefault("__annotations__", {})[key] = value(live)
                else:
                    body["__doc__"] = data

        return _decorated(
            new_class(name, definition.bases, exec_body=populate), definition.decorators
        )

    def apply(self, plan: SourcePlan, source, journal) -> None:
        namespace = vars(self.module)
        for name, writer in plan.writes.items():
            value = (
                MISSING
                if writer is MISSING
                else writer.read(sys.modules)
                if isinstance(writer, syntax.Import)
                else writer(namespace)
            )
            journal.mapping(namespace, name, value)
            if name != "__doc__":
                journal.mapping(self._declarations, name, value)
            journal.mapping(self._imports, name, plan.imports.get(name, MISSING))
        if plan.annotations:
            annotations = namespace.get("__annotations__")
            if annotations is None:
                annotations = {}
                journal.mapping(namespace, "__annotations__", annotations)
            for name, writer in plan.annotations.items():
                journal.mapping(
                    annotations, name, MISSING if writer is MISSING else writer(namespace)
                )
        for owner, doc in plan.class_docs.items():
            journal.class_attr(owner, "__doc__", doc)
        if plan.additions or self.ephemeral:
            filename = str(self.path)
            cache = (len(source), None, source.splitlines(keepends=True), filename)
            journal.mapping(linecache.cache, filename, cache)
            if self.ephemeral:
                journal.attr(self, "_source_cache", cache)
        for name in plan.definition_order:
            if name in plan.classes:
                value = self._build_class(name, plan.classes[name], plan.additions)
                journal.mapping(namespace, name, value)
            else:
                _, live, defaults, decorators = plan.additions[name]
                owner, leaf = _location(self.module, name)
                live_names = ChainMap(syntax.raw_namespace(owner), namespace)
                value = _qualified_function(self.module, name, live, owner, defaults(live_names))
                value = _decorated(value, decorators)
                if isinstance(owner, type):
                    journal.class_attr(owner, leaf, value)
                else:
                    journal.mapping(namespace, leaf, value)
        for name, (canonical, live, _, _) in plan.additions.items():
            value = _resolve(self.module, name)
            function = _function(value)
            kernel, _ = jit.unwrap(value)
            if kernel is None and function.__code__ is not live:
                journal.attr(function, "__code__", live)
            binding = _Binding(
                function,
                canonical,
                live,
                (),
                {},
                uuid4().hex,
                f"{self.module.__name__}:{name}",
                value,
                kernel,
                kernel._src if kernel is not None else None,
                origin="added",
            )
            if kernel is not None:
                scope = jit.discover_callers(value)
                journal.change(
                    lambda k=kernel, s=scope: jit.JitSnapshot.take(k, s, None),
                    lambda saved: saved.restore(),
                    lambda s=scope, b=binding: jit.enroll_new(s, b.kernel, b.witness_key),
                    same=jit.same_source,
                )
                binding.jit_scope = scope
            journal.mapping(self.bindings, name, binding)
        for name, compiled in plan.codes.items():
            binding = self.bindings[name]
            if compiled.native is not None:
                scope = jit.discover_callers(binding.value)
                journal.change(
                    lambda b=binding, s=scope: jit.JitSnapshot.take(b.kernel, s, b.jit_scope),
                    lambda saved: saved.restore(),
                    lambda edit=compiled.native, b=binding, s=scope: edit.apply(s, b.witness_key),
                    same=jit.same_source,
                )
                journal.attr(binding, "jit_scope", scope)
                journal.attr(binding, "kernel_text", binding.kernel._src)
            else:
                journal.attr(binding.function, "__code__", compiled.live)
                for function, code in compiled.nested:
                    journal.attr(function, "__code__", code)
                defaults, doc = compiled.metadata
                if defaults is None:
                    journal.attr(binding.function, "__doc__", doc)
                else:
                    owner, _ = _location(self.module, name)
                    metadata = defaults(ChainMap(syntax.raw_namespace(owner), namespace))
                    function = binding.function
                    journal.set(
                        lambda f=function: (
                            f.__defaults__,
                            f.__kwdefaults__,
                            f.__doc__,
                            f.__annotations__,
                        ),
                        lambda value, f=function: _set_function(f, value),
                        metadata,
                        same=same_objects,
                    )
            journal.attr(binding, "canonical_code", compiled.canonical)
            journal.attr(binding, "live_code", compiled.live)
        for name in plan.removals:
            owner, leaf = _location(self.module, name)
            if isinstance(owner, type):
                journal.class_attr(owner, leaf, MISSING)
            else:
                journal.mapping(namespace, leaf, MISSING)
            journal.mapping(self.bindings, name, MISSING)
        if plan.removals or plan.additions:
            journal.attr(
                self, "_removed", (self._removed | set(plan.removals)) - plan.additions.keys()
            )
        for binding in self.bindings.values():
            journal.attr(
                binding,
                "globals",
                {
                    key: _global_value(binding.function, key)
                    for key in _globals(binding.canonical_code)
                },
            )
