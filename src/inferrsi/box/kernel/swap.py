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
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, field
from functools import cache, lru_cache
from importlib.machinery import ModuleSpec
from importlib.util import resolve_name
from itertools import chain, pairwise
from pathlib import Path
from types import (
    AsyncGeneratorType,
    CodeType,
    CoroutineType,
    FunctionType,
    GeneratorType,
    MethodType,
    ModuleType,
)
from uuid import uuid4
from weakref import ref

from ..patch import MAX_DELTA_SOURCE_BYTES, PatchSpec, validate_delta_source, validate_source
from ..protocol import MAX_SOURCE_BYTES, BoxError, source_hash
from . import context_managers, frozen, jit, syntax
from .branches import ActiveBranch, ClassBranch, class_branch_changes, class_branches
from .buffer_repair import BufferRepair, verify_buffer_constructor
from .dataclass_repair import DataclassRepair
from .field_annotations import FieldAnnotations, annotation_binding_lines, check_immediate_bindings
from .journal import MISSING, Journal, Slot
from .repair import InstanceRepair, added_keyword_stub
from .repair_subclasses import enrolled_classes
from .thin_init import thin_constructor
from .witness import HIT_HOOK, ensure_hook, record_hit

_UNSUPPORTED_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
_NOFREE = getattr(inspect, "CO_NOFREE", 0)
_LEGACY_GLOBALS = (MISSING, vars, globals, locals, exec, eval, setattr, delattr)
_FUTURES = sum(getattr(__future__, name).compiler_flag for name in __future__.all_feature_names)
_SHELL_METACLASS = "__inferrsi_box_live_body__"


def _read_source(path: Path, allow_source_deltas=False) -> str:
    try:
        with tokenize.open(path) as stream:
            if allow_source_deltas is True:
                return validate_delta_source(stream.read(MAX_DELTA_SOURCE_BYTES + 1))
            return validate_source(stream.read(MAX_SOURCE_BYTES + 1))
    except (OSError, SyntaxError, UnicodeError, BoxError) as exc:
        raise BoxError("binding_mismatch", "cannot read managed source") from exc


def _parse(source: str, filename: str) -> ast.Module:
    try:
        return ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise BoxError("restart_required", "module cannot be parsed") from exc


def _compile(tree: ast.Module, filename: str, flags: int = 0) -> CodeType:
    try:
        return compile(
            tree, filename, "exec", flags=flags, dont_inherit=True, optimize=sys.flags.optimize
        )
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise BoxError("restart_required", "module cannot be compiled") from exc


def _node(
    tree: ast.Module, name: str, branch=None, class_branches=None,
) -> list[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef]:
    class_branch = class_branches.get(name) if class_branches else None
    parts = name.split(".")
    path = []
    parent = tree
    for i, part in enumerate(parts):
        kind = (ast.FunctionDef, ast.AsyncFunctionDef) if i == len(parts) - 1 else ast.ClassDef
        matches = [node for node in parent.body if isinstance(node, kind) and node.name == part]
        if branch is not None and len(parts) == 1:
            matches.extend(node for node in branch.definitions(tree) if node.name == part)
        if class_branch is not None and i == len(parts) - 1:
            guarded = class_branch.definition(parent, part)
            if guarded is not None:
                matches.append(guarded)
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
    pending = [
        *(_staged_class_mro(b) if isinstance(b, ClassPlan) else _class_mro(b) for b in bases),
        bases,
    ]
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


@cache
def _has_attribute_columns() -> bool:
    # This module's bytecode cache may have been written with different debug ranges.
    probe = compile("obj.attr", "<box>", "eval", dont_inherit=True)
    for instruction in dis.get_instructions(probe):
        if instruction.opname == "LOAD_ATTR":
            positions = getattr(instruction, "positions", None)
            return positions is not None and None not in positions
    return False


def _mark_attribute_lines(tree):
    """Give attribute loads distinct line numbers in the validation-only AST."""
    nodes = tuple(ast.walk(tree))
    line = 1 + max(
        getattr(node, "end_lineno", None) or getattr(node, "lineno", 0) for node in nodes
    )
    # Code lookup uses the original first decorator line for decorated definitions.
    decorators = {
        id(decorator)
        for node in nodes
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        for decorator in node.decorator_list
    }
    for node in nodes:
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and id(node) not in decorators
        ):
            node.lineno = node.end_lineno = line
            node.col_offset = node.end_col_offset = 0
            line += 1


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
            if name in cls.fields:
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


def _local_accesses(instruction):
    """Keep CPython 3.13's paired local operations in execution order for receiver checks."""
    name, value = instruction.opname, instruction.argval
    if name == "LOAD_FAST_LOAD_FAST":
        return ("LOAD_FAST", value[0]), ("LOAD_FAST", value[1])
    if name == "STORE_FAST_LOAD_FAST":
        return ("STORE_FAST", value[0]), ("LOAD_FAST", value[1])
    if name == "STORE_FAST_STORE_FAST":
        return ("STORE_FAST", value[0]), ("STORE_FAST", value[1])
    return ((name, value),)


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
                name == param and op in {"STORE_FAST", "STORE_DEREF", "DELETE_FAST", "DELETE_DEREF"}
                for identity in captures
                for instruction in units[identity]
                for op, name in _local_accesses(instruction)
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
            elif _local_accesses(base)[-1] in (("LOAD_FAST", receiver), ("LOAD_DEREF", receiver)):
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


def _static_reference(node, namespace):
    if isinstance(node, ast.Name):
        return namespace.get(node.id, vars(builtins).get(node.id, MISSING))
    if isinstance(node, ast.Attribute):
        owner = _static_reference(node.value, namespace)
        if isinstance(owner, (type, ModuleType)):
            return syntax.raw_namespace(owner).get(node.attr, MISSING)
    return MISSING


def _prospective_method_shape(module, plan, target, node, namespace):
    signature = _declared_signature(node.args)
    if target in plan.additions:
        decorators = [
            _static_reference(item.func if isinstance(item, ast.Call) else item, namespace)
            for item in node.decorator_list
        ]
        outer = decorators[0] if decorators else None
        descriptor = outer if outer is staticmethod or outer is classmethod else FunctionType
        known = all(
            any(item is supported for supported in (staticmethod, classmethod, cache, lru_cache))
            for item in decorators
        )
        return known, descriptor, signature if known else None
    owner, name = _location(module.module, target)
    return _live_method_shape(syntax.raw_namespace(owner)[name], signature)


def _binds_comprehension_target(target, receiver):
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_binds_comprehension_target(item, receiver) for item in target.elts)
    if isinstance(target, ast.Starred):
        return _binds_comprehension_target(target.value, receiver)
    return isinstance(target, ast.Name) and target.id == receiver


def _scoped_comprehension(node, receiver):
    if not any(_binds_comprehension_target(c.target, receiver) for c in node.generators):
        return node

    # A generator keeps the first iterable outside and the target inside, even
    # when the compiler would inline a comprehension. Keep the container kind
    # for consumers such as subscripts. These values are never executed.
    if isinstance(node, ast.DictComp):
        element = ast.copy_location(ast.Tuple(elts=[node.key, node.value], ctx=ast.Load()), node)
    else:
        element = node.elt
    scope = ast.copy_location(ast.GeneratorExp(elt=element, generators=node.generators), node)
    if isinstance(node, ast.DictComp):
        wrapper = ast.Dict(keys=[ast.copy_location(ast.Constant(value=None), node)], values=[scope])
    elif isinstance(node, ast.SetComp):
        wrapper = ast.Set(elts=[scope])
    else:
        wrapper = ast.List(elts=[scope], ctx=ast.Load())
    return ast.copy_location(wrapper, node)


def _isolate_receiver_comprehensions(method):
    """Preserve shadowing scopes in the validation tree without recursive AST traversal."""
    params = method.args.posonlyargs or method.args.args
    if not params:
        return
    receiver = params[0].arg
    kinds = (ast.ListComp, ast.SetComp, ast.DictComp)
    pending = list(method.body)
    while pending:
        parent = pending.pop()
        for name, value in ast.iter_fields(parent):
            if isinstance(value, kinds):
                setattr(parent, name, _scoped_comprehension(value, receiver))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    if isinstance(child, kinds):
                        value[index] = _scoped_comprehension(child, receiver)
        pending.extend(ast.iter_child_nodes(parent))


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
        tree = _parse(source, str(module.path))
        namespace = live
        targets = dict.fromkeys(module.bindings)
        if plan is not None:
            namespace = dict(live)
            for name in plan.deleted | set(plan.removals):
                namespace.pop(name, None)
            for name, (dependency, member) in plan.imports.items():
                imported = sys.modules.get(dependency)
                if imported is not None:
                    namespace[name] = (
                        syntax.raw_namespace(imported).get(member, MISSING) if member else imported
                    )
            for name, node in plan.classes.items():
                bases = tuple(_static_reference(base, namespace) for base in node.bases)
                if not all(isinstance(base, (type, ClassPlan)) for base in bases):
                    syntax.reject("cannot verify a new class MRO alongside method removal")
                namespace[name] = ClassPlan(bases, syntax.declarations(node.body))
            targets.update(dict.fromkeys(plan.additions))
            for target in plan.removals:
                targets.pop(target)
            for target in chain(plan.additions, plan.codes):
                owner, name = _location(module.module, target, namespace=namespace)
                if isinstance(owner, (type, ClassPlan)):
                    planned.setdefault(id(owner), {})[name] = _prospective_method_shape(
                        module, plan, target,
                        _node(tree, target, module.branch, module.class_branches)[-1], namespace,
                    )
        classes.update(
            (id(value), value)
            for value in namespace.values()
            if isinstance(value, (type, ClassPlan))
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
        bindings = []
        for target, (owner, name) in locations.items():
            path = _node(tree, target, module.branch, module.class_branches)
            descriptor = None
            if isinstance(owner, (type, ClassPlan)):
                shape = planned.get(id(owner), {}).get(name)
                descriptor = shape[1] if shape else type(syntax.raw_namespace(owner)[name])
                if sys.version_info >= (3, 12) and any(
                    descriptor is kind for kind in (FunctionType, classmethod, property)
                ):
                    _isolate_receiver_comprehensions(path[-1])
            bindings.append((path, owner, descriptor))

        # Unchanged live functions can still have line positions from an earlier source layout.
        if not _has_attribute_columns():
            # CPython 3.10 and interpreters with debug ranges disabled only report lines.
            _mark_attribute_lines(tree)
        compiled = _compile(tree, str(module.path))
        calls = _call_shapes(tree)
        for path, owner, descriptor in bindings:
            code = _code(compiled, path)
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
    return function.__globals__.get(name, function.__builtins__.get(name, MISSING))


def _global_bindings(function, code):
    return {key: _global_value(function, key) for key in _globals(code)}


def _uses_hook_name(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == HIT_HOOK
        for statement in node.body
        for child in ast.walk(statement)
    )


def _body(body: list[ast.stmt]) -> tuple[str, ...]:
    return tuple(ast.dump(statement) for statement in body)


def _inject_witness_hook(node: ast.FunctionDef, witness_key: str) -> None:
    """Insert ``__inferrsi_box_hit__(witness_key)`` before the first non-docstring statement."""
    index = 1 if syntax.docstring(node.body) is not None else 0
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


def _compile_witnesses(tree, filename, module, paths):
    for name, path in paths.items():
        _inject_witness_hook(path[-1], f"{module}:{name}")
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


def _unwrapped_member(value):
    if isinstance(value, (staticmethod, classmethod)):
        return value.__func__
    if isinstance(value, property):
        return value.fget
    return value


def _resolve(owner: ModuleType | type | None, name: str, *, unwrap=True):
    for part in name.split("."):
        if not isinstance(owner, (ModuleType, type)):
            return None
        owner = syntax.raw_namespace(owner).get(part)
    return _unwrapped_member(owner) if unwrap else owner


def _function(value):
    value = _unwrapped_member(value)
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


def _context_decorators_match(module, name, value, decorators):
    descriptor = type(value)
    if descriptor not in (FunctionType, staticmethod, classmethod):
        return False
    owner, _ = _location(module, name)
    namespace = ChainMap(syntax.raw_namespace(owner), vars(module))
    expected = (context_managers.DECORATOR,)
    if descriptor in (staticmethod, classmethod):
        expected = (descriptor, *expected)
    return len(decorators) == len(expected) and all(
        _static_reference(node, namespace) is target
        for node, target in zip(decorators, expected, strict=True)
    )


def _source_binding(
    module, name, path, parsed, *, constructor=False, branch=None, class_branches=None,
):
    value = _resolve(module, name, unwrap=False)
    generator = context_managers.wrapped_generator(value)
    if generator is None:
        value = _unwrapped_member(value)
    function = generator if generator is not None else _function(value)
    if (
        (not constructor and name.rsplit(".", 1)[-1] in syntax.CONSTRUCTOR_NAMES)
        or not isinstance(function, FunctionType)
        or function.__globals__ is not vars(module)
        or generator is None and function.__code__.co_flags & _UNSUPPORTED_FLAGS
    ):
        syntax.reject("target is not a registered synchronous binding")
    code = function.__code__
    if Path(code.co_filename).resolve() != path:
        raise BoxError("binding_mismatch", "target code was loaded outside the source file")
    tree, compiled = parsed(code.co_filename)
    ast_path = _node(tree, name, branch, class_branches)
    if class_branches and name in class_branches:
        class_branches[name].verify(module, name)
        if code.co_firstlineno != min(
            [ast_path[-1].lineno, *(d.lineno for d in ast_path[-1].decorator_list)]
        ):
            raise BoxError("binding_mismatch", "loaded method is from a different class branch")
    if branch is not None and ast_path[0] not in tree.body:
        branch.verify(module)
    if _code(compiled, ast_path) != code:
        raise BoxError("binding_mismatch", "loaded code differs from source definition")
    if generator is not None and not _context_decorators_match(
        module, name, value, ast_path[-1].decorator_list
    ):
        syntax.reject("context manager does not have a verified standard decorator binding")
    if _uses_hook_name(ast_path[-1]) or HIT_HOOK in _globals(code):
        syntax.reject("target references reserved witness hook")
    return value, function, ast_path


def has_annotated_target(module, allow):
    return any(
        allow(f"{name}.{leaf}")
        for name, cls in vars(module).items()
        if type(cls) is type and syntax.raw_namespace(cls).get("__module__") == module.__name__
        for annotations in (syntax.raw_namespace(cls).get("__annotations__"),)
        if type(annotations) is dict
        for leaf in annotations if isinstance(leaf, str)
    )


def discover_targets(
    source_root: Path,
    module: ModuleType,
    *,
    allow_target: Callable[[str], bool] | None = None,
    branch=None,
    read_class_guard=None,
    allow_source_deltas: bool = False,
) -> dict[str, tuple[Callable[[], object], ...]]:
    """Discover patchable synchronous functions, methods, and context manager bodies."""
    resolved_root = source_root.resolve(strict=True)
    path = _module_origin(module, resolved_root)
    if HIT_HOOK in vars(module):
        raise BoxError("binding_mismatch", "module shadows reserved witness hook")
    source = _read_source(path, allow_source_deltas)
    parsed = _source_parser(source)
    tree, _ = parsed(str(path))
    guarded = class_branches(tree, module, read_class_guard, branch)
    candidates = list(guarded)
    if branch:
        candidates.extend(node.name for node in branch.definitions(tree))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            candidates.append(node.name)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    candidates.append(f"{node.name}.{child.name}")
    discovered: dict[str, tuple[Callable[[], object], ...]] = {}
    seen_codes: set[CodeType] = set()
    context_heap_covered = None
    for name in candidates:
        if name.rsplit(".", 1)[-1] in syntax.CONSTRUCTOR_NAMES:
            continue
        if allow_target is not None and not allow_target(name):
            continue
        try:
            _, function, _ = _source_binding(
                module, name, path, parsed, branch=branch, class_branches=guarded,
            )
        except (OSError, RuntimeError, BoxError):
            continue
        code = function.__code__
        if context_managers.generator_code(code):
            if context_heap_covered is None:
                context_heap_covered = context_managers.heap_covered()
            if not context_heap_covered:
                continue
        if code in seen_codes:
            continue
        seen_codes.add(code)
        discovered[name] = ()
    return discovered


def _source_parser(source):
    @cache
    def parsed(filename):
        tree = _parse(source, filename)
        return tree, _compile(tree, filename)

    return parsed


@dataclass(frozen=True)
class CompiledCode:
    """Pair of uninstrumented canonical bytecode and AST-instrumented live bytecode."""

    canonical: CodeType
    live: CodeType
    native: jit.JitEdit | None = None
    stub: CodeType | None = None
    nested: tuple = ()
    construction_nested: tuple = ()
    constructed: CodeType | None = None


@dataclass
class SourcePlan:
    codes: dict[str, CompiledCode] = field(default_factory=dict)
    additions: dict[str, CompiledCode] = field(default_factory=dict)
    units: list = field(default_factory=list)
    classes: dict = field(default_factory=dict)
    deleted: set = field(default_factory=set)
    removed_annotations: set = field(default_factory=set)
    removals: tuple = ()
    imports: dict = field(default_factory=dict)
    retained_imports: dict[syntax.ImportBinding, tuple[ModuleType, object]] = field(
        default_factory=dict
    )
    requested_imports: tuple = ()
    exports: set = field(default_factory=set)
    repairs: dict = field(default_factory=dict)
    buffer_repairs: dict[str, tuple[BufferRepair, _Binding]] = field(default_factory=dict)
    created_code: CodeType | None = None
    reversals: list = field(default_factory=list)
    captures: dict = field(default_factory=dict)
    frozen: tuple[frozen.FrozenCapture, ...] = ()
    enumerated_helpers: bool = False
    guarded: dict = field(default_factory=dict)
    branch: ActiveBranch | None = None
    class_guards: dict[str, ClassBranch] = field(default_factory=dict)
    field_annotations: dict[str, FieldAnnotations] = field(default_factory=dict)

    @property
    def global_writes(self):
        writes = self.deleted | self.classes.keys() | self.imports.keys()
        for key, _ in self.units:
            if key[0] == "constant":
                writes.update(key[1])
            elif key[0] == "doc":
                writes.add("__doc__")
        writes.update(name for name in (*self.additions, *self.removals) if "." not in name)
        return writes

    @property
    def runtime_targets(self):
        return self.codes.keys() | self.additions.keys()

    @property
    def contextmanager_codes(self):
        return (
            code for edit in self.codes.values()
            if context_managers.generator_code(edit.canonical)
            for code in (edit.canonical, edit.live)
        )


@dataclass(frozen=True)
class ClassPlan:
    bases: tuple
    fields: Counter


class _LiveBody:
    """Read existing class locals when Python evaluates a method definition."""

    def __init__(self, owner):
        self.owner = owner

    def __prepare__(self, name, bases):
        return ChainMap({}, syntax.raw_namespace(self.owner))

    def __call__(self, name, bases, body):
        return body.maps[0]


def _definition_unit(node, flags, filename, *, shell=None, stub=False):
    if stub:
        node = copy(node)
        node.decorator_list = []
        node.body = [ast.copy_location(ast.Pass(), node)]
    if shell is not None:
        shell = copy(shell)
        shell.bases = []
        shell.decorator_list = []
        shell.keywords = [
            ast.keyword(arg="metaclass", value=ast.Name(_SHELL_METACLASS, ast.Load()))
        ]
        shell.body = [node]
        node = ast.fix_missing_locations(shell)
    return _compile(ast.Module(body=[node], type_ignores=[]), filename, flags)


def _member_functions(value, seen=None):
    if seen is None:
        seen = set()
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, (classmethod, staticmethod)):
        yield from _member_functions(value.__func__, seen)
    elif isinstance(value, property):
        for function in (value.fget, value.fset, value.fdel):
            yield from _member_functions(function, seen)
    elif isinstance(value, FunctionType):
        yield value
        for cell in value.__closure__ or ():
            try:
                inner = cell.cell_contents
            except ValueError:
                continue
            if isinstance(inner, FunctionType):
                yield from _member_functions(inner, seen)
    wrapped = getattr(value, "__wrapped__", None)
    if wrapped is not None:
        yield from _member_functions(wrapped, seen)


def _constructed_function(value, compiled, namespace):
    return next(
        (
            function
            for function in _member_functions(value)
            if function.__globals__ is namespace and function.__code__ == compiled
        ),
        None,
    )


def _location(module, name, *, namespace=None):
    parent, _, leaf = name.rpartition(".")
    if not parent:
        return module, leaf
    if namespace is None:
        return _resolve(module, parent), leaf
    root, _, nested = parent.partition(".")
    owner = namespace.get(root)
    return (_resolve(owner, nested) if nested else owner), leaf


def _import_bindings(nodes, package):
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                root = item.name.partition(".")[0]
                yield item.asname or root, (item.name if item.asname else root, None)
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            ((module, names),) = syntax.import_sources(node, package)
            yield from zip(syntax.names(node), ((module, name) for name in names), strict=True)


def _import_identity(binding, namespace, package):
    try:
        name = resolve_name(binding.source, package)
    except ImportError:
        return None
    source = sys.modules.get(name)
    if type(source) is not ModuleType:
        return None
    value = source
    if binding.member is not None:
        space = syntax.raw_namespace(source)
        if "__getattr__" in space:
            return None
        value = space.get(binding.member, MISSING)

    # Dotted imports also rely on the live parent package attributes.
    module = source
    while "." in name:
        name, _, leaf = name.rpartition(".")
        parent = sys.modules.get(name)
        if type(parent) is not ModuleType or syntax.raw_namespace(parent).get(leaf) is not module:
            return None
        module = parent
    if binding.binds_root:
        value = module
    if value is not MISSING and namespace.get(binding.local, MISSING) is value:
        return source, value
    return None


def inactive_typing(tree, namespace, package):
    for node in reversed(tree.body):
        if "TYPE_CHECKING" not in syntax.declarations((node,)):
            continue
        return (
            dict(_import_bindings((node,), package)).get("TYPE_CHECKING")
            == ("typing", "TYPE_CHECKING")
            or isinstance(getattr(node, "value", None), ast.Constant)
            and node.value.value is False
        )
    return namespace.get("TYPE_CHECKING") is False


def _check_body(node, after, before=None):
    if _uses_hook_name(node) or HIT_HOOK in _globals(after):
        syntax.reject("candidate references reserved witness hook")
    previous_writes = _global_writes(before) if before is not None else Counter()
    if _global_writes(after) - previous_writes:
        syntax.reject("new global writes require restart")
    if before is not None and after.co_freevars != before.co_freevars:
        syntax.reject("candidate changes the target function kind or closure layout")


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


def _nested_compatible(previous, candidate, old_signatures, new_signatures):
    if candidate is None or previous is None:
        return False
    old = old_signatures.get((previous.co_name, previous.co_firstlineno))
    return (
        all(
            getattr(previous, field) == getattr(candidate, field)
            for field in (
                "co_argcount",
                "co_posonlyargcount",
                "co_kwonlyargcount",
                "co_freevars",
                "co_cellvars",
            )
        )
        and (candidate.co_flags ^ previous.co_flags)
        & (_UNSUPPORTED_FLAGS | inspect.CO_VARARGS | inspect.CO_VARKEYWORDS)
        == 0
        and old == new_signatures.get((candidate.co_name, candidate.co_firstlineno))
        and len(old or ()) <= 1
    )


def _nested_pairs(old, new, old_signatures, new_signatures, *, prove_identity=False, unique=True):
    previous = _children(old) if old is not None else {}
    candidate = _children(new) if new is not None else {}
    for key in previous.keys() | candidate.keys():
        a, b = previous.get(key), candidate.get(key)
        # Ordinals cannot identify escaped same-name closures across an edit.
        distinct = unique and (
            not prove_identity or (key[0], 1) not in previous and (key[0], 1) not in candidate
        )
        yield a, b, distinct and _nested_compatible(a, b, old_signatures, new_signatures)
        yield from _nested_pairs(
            a, b, old_signatures, new_signatures, prove_identity=prove_identity, unique=distinct
        )


def _functions_with_code(code, namespace):
    return [
        value
        for value in gc.get_referrers(code)
        if isinstance(value, FunctionType)
        and value.__code__ is code
        and value.__globals__ is namespace
    ]


def _functions_by_code(codes):
    unique = []
    seen = set()
    for code in codes:
        key = id(code)
        if key not in seen:
            seen.add(key)
            unique.append(code)
    if not unique:
        return {}
    found: dict[int, list[FunctionType]] = {}
    for value in gc.get_referrers(*unique):
        if isinstance(value, FunctionType):
            key = id(value.__code__)
            if key in seen:
                found.setdefault(key, []).append(value)
    return found


def _live_nested(pairs, namespace, by_code=None):
    if by_code is None:
        by_code = _functions_by_code(previous for previous, _, _ in pairs if previous is not None)
    for previous, candidate, compatible in pairs:
        if previous is None:
            continue
        for function in by_code.get(id(previous), ()):
            if function.__code__ is not previous or function.__globals__ is not namespace:
                continue
            if not compatible:
                syntax.reject("a live nested function has an incompatible signature or closure")
            yield ref(function), candidate


@dataclass
class LocalCapture:
    previous: tuple
    candidate: tuple
    retained: dict
    namespace: dict
    armed_refcounts: dict[int, int] | None = None

    def verify(self, *, undo=False):
        verify_captures((self,), undo=undo)


def verify_captures(captures, *, undo=False, changes=None):
    if not captures:
        return
    failure = "in_doubt" if undo else "restart_required"
    if sys.implementation.name != "cpython" or gc.get_freeze_count():
        raise BoxError(failure, "cannot enumerate nested objects on this heap")
    if not undo:
        for capture in captures:
            if any(
                (function := reference()) is not None and function.__code__ is not expected
                for reference, expected in capture.retained.items()
            ):
                raise BoxError(failure, "a prepared nested function changed")
    live_refs = _plan_code_refcounts(changes) if undo and changes is not None else None
    owners_by_code: dict[int, list[LocalCapture]] = {}
    suspect: list[CodeType] = []
    for capture in captures:
        codes = capture.candidate if undo else capture.previous
        armed = capture.armed_refcounts if undo else None
        for i in range(len(codes)):
            cid = id(codes[i])
            if armed is not None and live_refs is not None:
                expected = armed.get(cid)
                if (
                    expected is not None
                    and live_refs.get(cid) == expected
                    and sys.getrefcount(codes[i]) - 1 == expected
                ):
                    continue
            owners = owners_by_code.get(cid)
            if owners is None:
                owners_by_code[cid] = [capture]
                suspect.append(codes[i])
            else:
                owners.append(capture)
    if not suspect:
        return
    for obj in gc.get_referrers(*suspect):
        kind = type(obj)
        if kind is FunctionType:
            targets = owners_by_code.get(id(obj.__code__))
            if targets is not None:
                for capture in targets:
                    if obj.__globals__ is not capture.namespace or (
                        not undo and ref(obj) not in capture.retained
                    ):
                        raise BoxError(failure, "cannot verify a live nested function")
        elif (
            kind is GeneratorType
            and id(obj.gi_code) in owners_by_code
            and obj.gi_frame is not None
            or kind is CoroutineType
            and id(obj.cr_code) in owners_by_code
            and obj.cr_frame is not None
            or kind is AsyncGeneratorType
            and id(obj.ag_code) in owners_by_code
            and obj.ag_frame is not None
        ):
            raise BoxError(failure, "a nested generator or coroutine has a suspended frame")


@dataclass
class ClosureReversal:
    code: CodeType
    before: CodeType | None
    namespace: dict
    migrated: frozenset
    armed_refcount: int | None = None

    def arm(self):
        self.armed_refcount = None

    def restore(self, journal, ownership):
        restore_closures((self,), journal, ownership)


def _plans_code_refcounts(plans):
    counts: Counter[int] = Counter()
    seen: set[int] = set()
    stack: list[CodeType] = []
    for plan in plans:
        if isinstance(plan.created_code, CodeType):
            stack.append(plan.created_code)
        for _, unit_code in plan.units:
            if isinstance(unit_code, CodeType):
                stack.append(unit_code)
        for compiled in (*plan.codes.values(), *plan.additions.values()):
            for root in (compiled.canonical, compiled.live, compiled.constructed, compiled.stub):
                if isinstance(root, CodeType):
                    stack.append(root)
            for _, code in compiled.nested:
                counts[id(code)] += 1
            for first, second in compiled.construction_nested:
                counts[id(first)] += 1
                counts[id(second)] += 1
        for capture in plan.captures.values():
            for code in capture.candidate:
                counts[id(code)] += 1
        for reversal in plan.reversals:
            counts[id(reversal.code)] += 1
            if reversal.before is not None:
                counts[id(reversal.before)] += 1
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        for item in node.co_consts:
            if isinstance(item, CodeType):
                counts[id(item)] += 1
                if id(item) not in seen:
                    stack.append(item)
    return counts


def _plan_code_refcounts(changes):
    return _plans_code_refcounts(change.plan for change in changes)


def _previous_and_migrated_code_ids(changes):
    previous_ids: set[int] = set()
    migrated_ids: set[int] = set()
    for change in changes:
        for binding in change.module.bindings.values():
            for root in (binding.canonical_code, binding.live_code, binding.function.__code__):
                previous_ids.add(id(root))
                previous_ids.update(map(id, _nested_codes(root)))
        plan = change.plan
        for capture in plan.captures.values():
            previous_ids.update(map(id, capture.previous))
        for reversal in plan.reversals:
            if reversal.before is not None:
                previous_ids.add(id(reversal.before))
            if reversal.migrated:
                migrated_ids.add(id(reversal.code))
        for compiled in (*plan.codes.values(), *plan.additions.values()):
            for _, code in compiled.nested:
                migrated_ids.add(id(code))
    return previous_ids, migrated_ids


def arm_closures(changes):
    can_arm = sys.implementation.name == "cpython" and not gc.get_freeze_count()
    if not can_arm:
        for change in changes:
            for capture in change.plan.captures.values():
                capture.armed_refcounts = None
            for closure in change.plan.reversals:
                closure.armed_refcount = None
        return
    previous_ids, migrated_ids = _previous_and_migrated_code_ids(changes)
    internal_refs = _plan_code_refcounts(changes)
    for change in changes:
        plan = change.plan
        for capture in plan.captures.values():
            armed: dict[int, int] = {}
            candidates = capture.candidate
            for i in range(len(candidates)):
                cid = id(candidates[i])
                if cid in previous_ids or cid in migrated_ids:
                    continue
                expected = internal_refs.get(cid)
                if expected is not None and sys.getrefcount(candidates[i]) - 1 == expected:
                    armed[cid] = expected
            capture.armed_refcounts = armed
        for closure in plan.reversals:
            cid = id(closure.code)
            if not closure.migrated and cid not in previous_ids and cid not in migrated_ids:
                expected = internal_refs.get(cid)
                if expected is not None and sys.getrefcount(closure.code) - 1 == expected:
                    closure.armed_refcount = expected
                    continue
            closure.armed_refcount = None


def restore_closures(closures, journal, ownership, *, changes=None):
    if not closures:
        return
    can_skip = sys.implementation.name == "cpython" and not gc.get_freeze_count()
    live_refs = _plan_code_refcounts(changes) if can_skip and changes is not None else None
    suspect = []
    for closure in closures:
        if (
            can_skip
            and live_refs is not None
            and closure.armed_refcount is not None
            and live_refs.get(id(closure.code)) == closure.armed_refcount
            and sys.getrefcount(closure.code) - 1 == closure.armed_refcount
        ):
            continue
        suspect.append(closure)
    if not suspect:
        return
    by_code = _functions_by_code(closure.code for closure in suspect)
    for closure in suspect:
        functions = by_code.get(id(closure.code))
        if not functions:
            continue
        for function in functions:
            if (
                function.__code__ is not closure.code
                or function.__globals__ is not closure.namespace
            ):
                continue
            if ref(function) in closure.migrated:
                continue
            if closure.before is not None:
                journal.attr(function, "__code__", closure.before)
            elif ownership().escaped(id(function), sys.getrefcount(function) - 3):
                raise BoxError("in_doubt", "an escaped nested function has no old code")


def _namespace_retains(owner, identities, defining_slot=None):
    for name, value in tuple(syntax.raw_namespace(owner).items()):
        if defining_slot is not None and owner is defining_slot[0] and name == defining_slot[1]:
            continue
        if id(value) in identities:
            return True
        if (
            syntax.exact_type(value, MethodType, staticmethod, classmethod)
            and id(value.__func__) in identities
        ):
            return True
        if type(value) is property and id(value.fget) in identities:
            return True
    return False


def _has_alias(identities, *, defining_slot=None):
    return any(
        _namespace_retains(module, identities, defining_slot)
        for module in tuple(sys.modules.values())
        if isinstance(module, ModuleType)
    )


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
    jit_user_hooks: tuple[tuple[object, tuple[object, ...]], ...] | None = None
    origin: str = "base"
    capture_checked: bool = False
    context_decorators: tuple[ast.expr, ...] = ()

    @classmethod
    def from_function(cls, name, function, canonical, value, kernel, *, aliases=(), origin="base"):
        return cls(
            function,
            canonical,
            function.__code__,
            aliases,
            _global_bindings(function, canonical),
            uuid4().hex,
            f"{function.__globals__['__name__']}:{name}",
            value,
            kernel,
            kernel._src if kernel is not None else None,
            origin=origin,
        )

    def jit_witness_keys(self):
        if self.kernel is None:
            return ()
        if self.jit_scope is None:
            scope = jit.discover_callers(self.value)
            jit.arm(scope, self.witness_key)
            self.jit_scope = scope
            self.jit_user_hooks = jit.user_hooks(scope)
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
                and (
                    self.jit_scope is None
                    or jit.hooks_match(
                        self.jit_scope,
                        self.witness_key,
                        armed=instrumented,
                        expected_user_hooks=self.jit_user_hooks,
                    )
                )
            )
        expected = self.live_code if instrumented else self.canonical_code
        return (
            value is self.value and self.function.__code__ is expected
            and (
                not self.context_decorators
                or context_managers.wrapped_generator(value) is self.function
            )
        )

    def alias_matches(self, value):
        if self.context_decorators:
            return (
                value is self.function or context_managers.wrapped_generator(value) is self.function
            )
        return _function(value) is self.function

    def journal_code(self, journal, code):
        if self.context_decorators:
            journal.set(Slot(self.function, "__code__", getattr, context_managers.write_code), code)
        else:
            journal.attr(self.function, "__code__", code)

    def source_identity(self):
        return self.function, self.canonical_code.co_firstlineno, _code_hash(self.canonical_code)

    def describe(self) -> dict:
        return {
            "binding_id": self.binding_id,
            "code_hash": _code_hash(self.canonical_code),
            "verified_aliases": len(self.aliases),
            **({"kind": "triton_jit"} if self.kernel is not None else
               {"kind": "contextmanager"} if self.context_decorators else {}),
        }


class ManagedModule:
    """A source module with enrolled bindings, aliases, and optional field reader caches.

    Each annotation cache accessor returns the stable dict whose class-keyed entry it owns.
    """

    def __init__(
        self,
        source_root: Path,
        module: ModuleType,
        targets: Mapping[str, tuple[Callable[[], object], ...]],
        *,
        instrument: bool = True,
        allow_target=None,
        branch=None,
        read_class_guard=None,
        annotation_caches=None,
        class_witnesses: Mapping[str, type] | None = None,
        allow_source_deltas: bool = False,
        allow_frozen_captures: bool = False,
    ):
        self._init_bindings(module, allow_target, class_witnesses)
        self.annotation_caches = annotation_caches or {}
        self.branch = branch
        self.ephemeral = False
        self.source_root = source_root.resolve(strict=True)
        self.path = _module_origin(module, self.source_root)
        if HIT_HOOK in vars(module):
            raise BoxError("binding_mismatch", "module shadows reserved witness hook")
        self.allow_source_deltas = allow_source_deltas is True
        self.allow_frozen_captures = allow_frozen_captures is True
        self.source = self.base_source = _read_source(self.path, allow_source_deltas)
        by_filename: dict[str, list[str]] = {}
        seen_codes: list[CodeType] = []
        parsed = _source_parser(self.source)
        tree, _ = parsed(str(self.path))
        guarded = class_branches(tree, module, read_class_guard, branch)
        self.class_branches = {name: guarded[name] for name in targets if name in guarded}
        self.class_guard_inputs = {
            item for name, witness in self.class_branches.items()
            for item in witness.inputs(module, name)
        }
        if self.class_guard_inputs:
            declarations = syntax.declarations(tree.body)
            for node in tree.body:
                for binding in syntax._ordinary_imports(node):
                    if (
                        binding.member is not None
                        and (module.__name__, binding.local) in self.class_guard_inputs
                        and declarations[binding.local] == 1
                        and (origin := _import_identity(binding, vars(module), module.__package__))
                        is not None
                    ):
                        self.class_guard_inputs.add((origin[0].__name__, binding.member))
        for name, aliases in targets.items():
            value, function, ast_path = _source_binding(
                module, name, self.path, parsed, branch=branch, class_branches=self.class_branches,
            )
            kernel, _ = jit.unwrap(value)
            code = function.__code__
            if kernel is not None:
                live_tree = _parse(kernel._src, code.co_filename)
                expression = _node(live_tree, function.__name__)[-1]
                if _body(expression.body) != _body(ast_path[-1].body):
                    raise BoxError("binding_mismatch", "native JIT body differs from source")
            retained = tuple((alias, alias()) for alias in aliases)
            if any(code is prior for prior in seen_codes):
                raise BoxError(
                    "restart_required", "registered binding shares code with another target"
                )
            seen_codes.append(code)
            binding = _Binding.from_function(
                name, function, code, value, kernel, aliases=retained
            )
            if context_managers.generator_code(code):
                binding.context_decorators = tuple(ast_path[-1].decorator_list)
            if any(not binding.alias_matches(alias_value) for _, alias_value in retained):
                raise BoxError("binding_mismatch", "retained alias points at different code")
            self.bindings[name] = binding
            if kernel is None and not binding.context_decorators:
                by_filename.setdefault(code.co_filename, []).append(name)

        # Compile in memory and attach to functions only on activation.
        for filename, names in by_filename.items():
            tree, _ = parsed(filename)
            paths = {name: _node(tree, name, branch, self.class_branches) for name in names}
            for name, code in _compile_witnesses(tree, filename, module.__name__, paths).items():
                self.bindings[name].live_code = code
        if instrument:
            self.activate()

    def _init_bindings(self, module, allow_target, class_witnesses=None):
        self.module = module
        self.repair_classes = enrolled_classes(module, class_witnesses or {})
        self.branch = None
        self.class_branches = {}
        self.class_guard_inputs = set()
        self.annotation_caches = {}
        self.allow_target = allow_target or (lambda _: True)
        self.bindings: dict[str, _Binding] = {}
        self._declarations = {}
        self._imports = {}
        self._removed = set()
        self._instrumented = False
        self._witness_targets: frozenset[str] | None = None
        self._enrolled_additions: list[str] | None = None

    @classmethod
    def inspect(
        cls,
        source_root: Path,
        module: ModuleType,
        targets: Mapping[str, tuple[Callable[[], object], ...]],
        *,
        allow_target=None,
        class_witnesses: Mapping[str, type] | None = None,
        allow_source_deltas: bool = False,
        allow_frozen_captures: bool = False,
    ) -> ManagedModule:
        """Validate a module and its targets read-only without instrumenting live code."""
        return cls(
            source_root,
            module,
            targets,
            instrument=False,
            allow_target=allow_target,
            class_witnesses=class_witnesses,
            allow_source_deltas=allow_source_deltas,
            allow_frozen_captures=allow_frozen_captures,
        )

    @classmethod
    def staged(cls, name, path, *, package=False, allow_target=None):
        managed = cls.__new__(cls)
        module = ModuleType(name)
        managed._init_bindings(module, allow_target)
        managed.ephemeral = True
        managed.allow_source_deltas = False
        managed.allow_frozen_captures = False
        managed.path = path.resolve()
        managed.source_root = managed.path.parent
        managed.source = managed.base_source = ""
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

    @property
    def registered_bindings(self):
        return {
            name: binding for name, binding in self.bindings.items()
            if (self._witness_targets is None or name in self._witness_targets)
            and (not binding.context_decorators or binding.live_code is not binding.canonical_code)
        }

    def activate(self) -> None:
        """Install AST-instrumented live code onto registered target functions."""
        if self._instrumented:
            return
        context_managers.verify_generators(
            binding.function.__code__ for binding in self.registered_bindings.values()
            if binding.context_decorators and binding.function.__code__ is not binding.live_code
        )
        ensure_hook()
        journal = Journal()
        try:
            for binding in self.registered_bindings.values():
                if binding.kernel is None:
                    binding.journal_code(journal, binding.live_code)
                elif binding.jit_scope is not None:
                    for kernel, hooks in jit.armed_hooks(binding.jit_scope, binding.witness_key):
                        journal.attr(kernel, "pre_run_hooks", hooks)
        except BaseException:
            journal.undo_to(0)
            raise
        self._instrumented = True

    def deactivate(self) -> None:
        """Restore uninstrumented canonical code onto registered targets."""
        context_managers.verify_generators(
            binding.function.__code__ for binding in self.registered_bindings.values()
            if binding.context_decorators
            and binding.function.__code__ is not binding.canonical_code
        )
        for binding in reversed(self.registered_bindings.values()):
            if binding.context_decorators:
                context_managers.write_code(binding.function, "__code__", binding.canonical_code)
            elif binding.kernel is None:
                binding.function.__code__ = binding.canonical_code
            elif binding.jit_scope is not None:
                jit.disarm(binding.jit_scope, binding.witness_key)
        self._instrumented = False

    def verify(self, *, quiescent: bool = False, quiescent_targets=None) -> None:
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
        elif (
            _module_origin(self.module, self.source_root) != self.path
            or _read_source(self.path, self.allow_source_deltas) != self.base_source
        ):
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
            instrumented = self._instrumented and (
                self._witness_targets is None or name in self._witness_targets
            )
            value = _resolve(self.module, name, unwrap=not binding.context_decorators)
            if (
                not binding.live_matches(value, instrumented)
                or any(getter() is not value for getter, value in binding.aliases)
                or binding.context_decorators and (
                    not _context_decorators_match(
                        self.module, name, value, binding.context_decorators
                    )
                    or any(not binding.alias_matches(value) for _, value in binding.aliases)
                )
                or any(
                    _global_value(binding.function, key) is not value
                    for key, value in binding.globals.items()
                )
            ):
                raise BoxError("binding_mismatch", "live target, alias, or dependency changed")
        if quiescent:
            targets = self.registered_bindings if quiescent_targets is None else (
                self.bindings.keys() & quiescent_targets
            )
            codes = set()
            for name in targets:
                binding = self.bindings[name]
                for code in (binding.live_code, binding.canonical_code):
                    codes.add(id(code))
                    codes.update(map(id, _nested_codes(code)))
            for frame in sys._current_frames().values():
                while frame is not None:
                    if id(frame.f_code) in codes:
                        raise BoxError("unsafe_point", "old target code has an active frame")
                    frame = frame.f_back
            context_managers.verify_generators(
                code for name in targets if self.bindings[name].context_decorators
                for code in (self.bindings[name].live_code, self.bindings[name].canonical_code)
            )

    def fingerprint(self):
        def normalize(value, path=frozenset()):
            kind = type(value)
            if syntax.exact_type(value, list, tuple, set, frozenset, dict, slice):
                if id(value) in path:
                    return "cycle", kind.__name__
                nested = path | {id(value)}

                def item(content):
                    return normalize(content, nested)

                if kind is dict:
                    members = ((item(key), item(member)) for key, member in value.items())
                elif kind is slice:
                    members = map(item, (value.start, value.stop, value.step))
                else:
                    members = map(item, value)
                if syntax.exact_type(value, set, frozenset, dict):
                    members = sorted(
                        marshal.dumps(member, _MARSHAL_VALUE_FORMAT) for member in members
                    )
                return kind.__name__, tuple(members)
            if syntax.exact_type(
                value, int, float, bool, bytes, str, complex, type(None), type(Ellipsis)
            ):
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

    def describe(self, *, delta=False) -> dict:
        self.verify()
        if delta and not self.allow_source_deltas:
            raise BoxError("restart_required", "source deltas are disabled")
        return {
            "module": self.module.__name__,
            **({} if delta else {"source": validate_source(self.source)}),
            "source_hash": source_hash(self.source),
            "structure_hash": self.fingerprint(),
            "bindings": {
                name: binding.describe() for name, binding in self.registered_bindings.items()
            },
        }

    def verify_retained_imports(self, imports):
        namespace = syntax.raw_namespace(self.module)
        package = self.module.__package__
        for binding, (source, value) in imports.items():
            identity = _import_identity(binding, namespace, package)
            if identity is None or identity[0] is not source or identity[1] is not value:
                raise BoxError("binding_mismatch", "prepared equivalent import binding changed")

    def prepare(
        self, patch: PatchSpec, *, enrolled=(), repair_root=None, pristine_field=None
    ) -> SourcePlan:
        creating = patch.action == "create"
        if not creating:
            self.verify()
            if patch.base_hash != source_hash(self.source):
                raise BoxError("base_mismatch", "effective source differs from expected base")
        filename = str(self.path)
        old, new = (_parse(source, filename) for source in (self.source, patch.source))
        compiled = _compile(new, filename)
        flags = compiled.co_flags & _FUTURES

        @cache
        def module_binding_lines():
            return annotation_binding_lines(compiled)

        def differences(before, after):
            if self.branch:
                return self.branch.differences(old, new, self.bindings, before.body, after.body)
            return list(syntax.differences(before.body, after.body)), ()

        package = self.module.__package__
        namespace = syntax.raw_namespace(self.module)
        retained = {}
        if creating:
            comparison_old, comparison_new = old, new
            changes, guarded = [], ()
        else:
            comparison_old, comparison_new, equivalent = syntax.equivalent_imports(old, new)
            changes, guarded = differences(comparison_old, comparison_new)
            for binding in equivalent:
                identity = _import_identity(binding, namespace, package)
                if identity is None:
                    # An unproved rewrite still goes through normal import admission.
                    comparison_old, comparison_new = old, new
                    changes, guarded = differences(old, new)
                    retained.clear()
                    break
                retained[binding] = identity
            if guarded:
                self.branch.verify(self.module)
        if not creating and not changes:
            raise BoxError("no_change", "candidate has no declarative change")
        typing = inactive_typing(new, namespace, package)
        plan = SourcePlan(
            branch=self.branch if guarded else None,
            created_code=compiled if creating else None,
            retained_imports=retained,
            requested_imports=tuple(
                source
                for node in syntax.additions(
                    comparison_old,
                    comparison_new,
                    old_typing=inactive_typing(old, namespace, package),
                    new_typing=typing,
                )
                for source in syntax.import_sources(node, package)
            ),
        )
        for target in guarded:
            plan.guarded[target] = self.bindings[target].source_identity()
        names = {}
        constructed_codes: dict[str, CodeType] = {}
        class_units: dict[str, CodeType] = {}
        dataclass_changes = {}
        before_declarations = syntax.declarations(old.body)
        after_declarations = syntax.declarations(new.body)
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

        plan.exports = definitions | after_declarations.keys()

        def function_unit(name, before, after, *, shell=None):
            names[name] = before, after, shell
            if after is not None:
                code = None if before else _definition_unit(after, flags, filename, shell=shell)
                plan.units.append((("definition", name), code))
                if code is not None:
                    if shell is None:
                        constructed_codes[name] = _code(code, [after])
                    else:
                        shell_node = copy(shell)
                        shell_node.decorator_list = []
                        constructed_codes[name] = _code(code, [shell_node, after])

        def new_class_members(node, prefix):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names[f"{prefix}.{member.name}"] = None, member, None
                elif isinstance(member, ast.ClassDef):
                    new_class_members(member, f"{prefix}.{member.name}")
                elif isinstance(member, ast.AnnAssign) and not isinstance(member.target, ast.Name):
                    syntax.reject("class annotation writes outside its namespace")

        def new_class(node):
            plan.classes[node.name] = node
            new_class_members(node, node.name)

        if creating:
            for node in new.body:
                if isinstance(node, ast.ClassDef):
                    new_class(node)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names[node.name] = None, node, None
            for name in plan.exports - {"__all__"}:
                syntax.check_name(name)
            plan.imports.update(_import_bindings(new.body, self.module.__package__))

        for key, before, after in changes:
            kind = key[0]
            if kind == "function":
                function_unit(key[1], before, after)
            elif kind == "class":
                if before is None:
                    syntax.check_name(after.name)
                    self._check_slot(self.module, after.name)
                    new_class(after)
                    class_code = _definition_unit(after, flags, filename)
                    class_units[after.name] = class_code
                    plan.units.append((key, class_code))
                else:
                    syntax.check_existing_class(before, after)
                    owner = _resolve(self.module, after.name)
                    if not isinstance(owner, type):
                        syntax.reject("existing class has no live class binding")
                    body = before.body
                    # An empty subclass often replaces its placeholder with the initializer.
                    if (
                        after.name in patch.repairs
                        and len(body) == 1
                        and isinstance(body[0], ast.Pass)
                        and len(after.body) == 1
                        and isinstance(after.body[0], ast.FunctionDef)
                        and after.body[0].name == "__init__"
                    ):
                        body = []
                    new_body, guarded_members = class_branch_changes(
                        before, after, self.class_branches, self.bindings,
                    )
                    added_fields, annotations, members = syntax.class_changes(
                        before, after, old_body=body, new_body=new_body,
                    )
                    members = list(members)
                    if annotations:
                        if patch.targets:
                            syntax.reject("class annotation edits require structural discovery")
                        if any(
                            not self.allow_target(f"{after.name}.{name}") for name in annotations
                        ):
                            syntax.reject("class annotation is outside the enrolled target policy")
                        deferred = bool(flags & __future__.annotations.compiler_flag)
                        if not deferred:
                            check_immediate_bindings(
                                after, annotations, module_binding_lines(),
                                _code(compiled, [after]),
                                syntax.raw_namespace(owner),
                            )
                        plan.field_annotations[after.name] = FieldAnnotations(
                            self.module, owner, before, annotations, deferred=deferred,
                            caches=self.annotation_caches.get(after.name, ()),
                        )
                    for (_, leaf), _, _ in guarded_members:
                        target = f"{after.name}.{leaf}"
                        witness = self.class_branches[target]
                        witness.verify(self.module, target)
                        plan.class_guards[target] = witness
                        plan.guarded[target] = self.bindings[target].source_identity()
                    members = chain(members, guarded_members)
                    if added_fields:
                        target = f"{after.name}.__init__"
                        enrolled_class = self.repair_classes.get(after.name)
                        if (
                            patch.targets or after.name in patch.repairs
                            or not self.allow_target(target)
                            or enrolled_class is None or enrolled_class[0]() is not owner
                        ):
                            syntax.reject("dataclass repair requires an enrolled class and target")
                        dataclass_changes[target] = owner, before, after, added_fields
                    for (member_kind, *parts), a, b in members:
                        if member_kind == "doc":
                            doc = b.value.value if b is not None else None
                            plan.units.append((("class_doc", after.name), doc))
                        else:
                            function_unit(f"{after.name}.{parts[0]}", a, b, shell=after)
            elif kind == "doc":
                plan.units.append((key, after.value.value if after is not None else None))
            elif kind == "typing":
                if not typing:
                    syntax.reject("TYPE_CHECKING must be the inactive typing guard")
            elif kind == "future":
                syntax.reject("existing future compiler settings require restart")
            else:
                old_names = syntax.names(before) if before is not None else ()
                new_names = syntax.names(after) if after is not None else ()
                if definitions.intersection(new_names):
                    syntax.reject("declaration would replace a source definition")
                for name in new_names:
                    if name in namespace and not before_declarations[name]:
                        syntax.reject("declaration would replace a live binding without source")
                for name in (*old_names, *new_names):
                    if before_declarations[name] > 1 or after_declarations[name] > 1:
                        syntax.reject("changed declaration has more than one source binding")
                    syntax.check_name(name)
                plan.deleted.update(name for name in old_names if name not in after_declarations)
                if isinstance(before, ast.AnnAssign) and before.target.id not in annotations:
                    plan.removed_annotations.add(before.target.id)
                if after is not None:
                    plan.units.append((key, _definition_unit(after, flags, filename)))
                    plan.imports.update(_import_bindings((after,), self.module.__package__))

        redeclared = plan.deleted | plan.imports.keys()
        redeclared.update(name for key, _ in plan.units if key[0] == "constant" for name in key[1])
        if redeclared and any(
            node.id in redeclared
            for binding in self.bindings.values()
            for decorator in binding.context_decorators
            for node in ast.walk(decorator) if isinstance(node, ast.Name)
        ):
            syntax.reject("context manager decorator binding would change")

        for target, (owner, before, after, fields) in dataclass_changes.items():
            repair = DataclassRepair(
                owner, self.module, before, after, fields, repair_root, plan.imports,
                deferred_annotations=bool(flags & __future__.annotations.compiler_flag),
            )
            repair.resolve()
            plan.repairs[target] = repair, None

        if patch.targets and (
            set(patch.targets) != names.keys()
            or any(key[0] == "class_doc" for key, _ in plan.units)
            or any(key[0] not in ("function", "class") for key, _, _ in changes)
            or any(before is None or after is None for before, after, _ in names.values())
        ):
            syntax.reject("candidate changes outside the declared function targets")

        python = {}
        removals = []
        for target, (before, after, shell) in names.items():
            top, _, member = target.partition(".")
            if not self.allow_target(target):
                syntax.reject("target is outside the enrolled target policy")
            binding = self.bindings.get(target)
            if member == "__init__" and top in patch.attach_buffers and top not in plan.classes:
                if binding is not None:
                    syntax.reject("buffer attachment requires an unmodified direct constructor")
                rules = verify_buffer_constructor(before, after, patch.attach_buffers[top])
                value, function, _ = _source_binding(
                    self.module, target, self.path, _source_parser(self.source), constructor=True,
                )
                owner = _resolve(self.module, top)
                if syntax.raw_namespace(owner).get(member) is not function:
                    syntax.reject("buffer attachment requires an enrolled direct method")
                binding = _Binding.from_function(target, function, function.__code__, value, None)
                repair = BufferRepair(owner, namespace, top, rules, repair_root)
                plan.buffer_repairs[target] = repair, binding
            elif (
                member == "__init__"
                and top in patch.repairs
                and top not in plan.classes
                and after is not None
            ):
                if (
                    binding is not None
                    or before is not None
                    and not isinstance(before, ast.FunctionDef)
                    or not isinstance(after, ast.FunctionDef)
                ):
                    syntax.reject(
                        "constructor repair requires an unmodified synchronous constructor"
                    )
                owner = _resolve(self.module, top)
                code = _code(compiled, _node(new, target))
                modules = (self, *enrolled)
                verify_parent = None
                thin_keywords = None
                baseline_init = before
                if before is None:
                    function, prefix, baseline_init, verify_parent, thin_keywords = (
                        thin_constructor(owner, after, modules, code, plan.exports)
                    )
                else:
                    value, function, _ = _source_binding(
                        self.module,
                        target,
                        self.path,
                        _source_parser(self.source),
                        constructor=True,
                    )
                    if syntax.raw_namespace(owner).get(member) is not function:
                        syntax.reject("constructor repair requires an enrolled direct method")
                    prefix = before
                    binding = _Binding.from_function(
                        target, function, function.__code__, value, None
                    )
                repair = InstanceRepair(
                    owner,
                    function,
                    prefix,
                    after,
                    patch.repairs[top],
                    repair_root,
                    code=code,
                    declared=plan.exports,
                    pristine_field=pristine_field,
                    baseline_init=baseline_init,
                    thin_keywords=thin_keywords,
                    verify_parent=verify_parent,
                    namespace=namespace,
                    modules=modules,
                )
                plan.repairs[target] = (repair, binding)
            elif top not in plan.classes:
                syntax.check_existing_method(member)
            if after is None:
                if binding is None:
                    syntax.reject("removed definition is outside managed synchronous bindings")
                if binding.context_decorators:
                    syntax.reject("context manager edits require an existing function body")
                owner, leaf = _location(self.module, target)
                extra = (binding.kernel, binding.function) if binding.kernel is not None else ()
                identities = {id(item) for item in (binding.value, *extra)}
                if (
                    binding.aliases
                    or _has_alias(identities, defining_slot=(owner, leaf))
                    or isinstance(owner, type)
                    and _namespace_retains(owner, identities, (owner, leaf))
                    or any(
                        module.retains_definition(identities, defining_slot=(owner, leaf))
                        for module in chain((self,), enrolled)
                    )
                ):
                    syntax.reject("removed definition has an external alias")
                removals.append(target)
                continue

            path = _node(new, target, self.branch, self.class_branches)
            canonical = _code(compiled, path)
            _check_body(after, canonical, binding.canonical_code if binding else None)
            if before is None:
                if not creating and top not in plan.classes:
                    owner, leaf = _location(self.module, target)
                    if target not in plan.repairs:
                        syntax.check_name(leaf)
                    self._check_slot(owner, leaf)
                if canonical.co_flags & _UNSUPPORTED_FLAGS:
                    continue
                python[target] = path, canonical, None, None
                continue
            if binding is None or (
                not binding.context_decorators and canonical.co_flags & _UNSUPPORTED_FLAGS
            ):
                syntax.reject("changed definition is outside managed synchronous bindings")
            if _body(before.decorator_list) != _body(after.decorator_list):
                syntax.reject("existing decorators are fixed")
            changed_signature = any(
                syntax.shape(getattr(before, key)) != syntax.shape(getattr(after, key))
                for key in ("args", "returns")
            )
            if binding.context_decorators:
                context_managers.verify_code(binding.canonical_code, canonical)
                if changed_signature or (
                    syntax.docstring(before.body) != syntax.docstring(after.body)
                ):
                    syntax.reject("context manager signature and wrapper metadata are fixed")
                if (
                    context_managers.suspension_sites(before)
                    != context_managers.suspension_sites(after)
                ):
                    syntax.reject("context manager changes a yield or its cleanup boundary")
            if patch.targets and (
                changed_signature
                or syntax.docstring(before.body) != syntax.docstring(after.body)
                or syntax.legacy_body_changes(before, after)
                or (canonical.co_flags ^ binding.canonical_code.co_flags) & ~_NOFREE
                or _global_writes(canonical)
                or any(
                    binding.globals.get(key, MISSING) is forbidden
                    for key in _globals(canonical)
                    for forbidden in _LEGACY_GLOBALS
                )
            ):
                syntax.reject("explicit targets accept only compatible function-body changes")
            if canonical.co_cellvars != binding.canonical_code.co_cellvars and (
                binding.kernel is not None or target in plan.repairs
            ):
                syntax.reject("local capture changes require an existing Python function or method")
            if binding.kernel is not None:
                if changed_signature:
                    syntax.reject("existing JIT signature is fixed; add a renamed kernel")
                plan.codes[target] = CompiledCode(
                    canonical,
                    binding.live_code,
                    jit.prepare(binding.kernel, filename, patch.source, after),
                )
                continue
            stub = None
            if changed_signature:
                stub_node = added_keyword_stub(before, after) if target in plan.repairs else after
                stub = _definition_unit(stub_node, flags, filename, shell=shell, stub=True)
            python[target] = path, canonical, stub, before

        if patch.repairs.keys() != {
            name.partition(".")[0]
            for name, (repair, _) in plan.repairs.items() if isinstance(repair, InstanceRepair)
        }:
            syntax.reject("repair needs a changed constructor of a live source class")
        if patch.attach_buffers.keys() != {
            name.partition(".")[0] for name in plan.buffer_repairs
        }:
            syntax.reject("buffer attachment needs a changed constructor of a live source class")
        plan.removals = tuple(removals)
        missing = plan.deleted | {target for target in removals if "." not in target}
        if missing:
            alive = {
                name: binding.canonical_code
                for name, binding in self.bindings.items()
                if name not in removals
            }
            alive.update((name, code.canonical) for name, code in plan.codes.items())
            alive.update((name, canonical) for name, (_, canonical, _, _) in python.items())
            if any(_globals(code) & missing for code in alive.values()):
                syntax.reject("a surviving binding depends on a removed module global")

        if python:
            for target, (repair, _) in plan.repairs.items():
                if target not in python:
                    continue
                owner = target.partition(".")[0]
                if any(
                    (unit := names.get(f"{owner}.{field}")) and (unit[0] is None or unit[1] is None)
                    for field in repair.layout_names
                ):
                    syntax.reject("candidate edits a member used by the constructor repair")
                repair.instrument()
            paths = {target: entry[0] for target, entry in python.items()}
            live = _compile_witnesses(new, filename, self.module.__name__, paths)
            staged = []
            local_edits = {}
            frozen_heap = self.allow_frozen_captures and gc.get_freeze_count()
            all_old_codes = []
            for target, (path, canonical, stub, before) in python.items():
                replacement = live[target]
                if self._witness_targets is not None and any(
                    isinstance(value, CodeType) for value in canonical.co_consts
                ):
                    # Scoring toggles must preserve the code identities of escaped closures.
                    nested_codes = (value for value in canonical.co_consts
                                    if isinstance(value, CodeType))
                    replacement = replacement.replace(co_consts=tuple(
                        next(nested_codes) if isinstance(value, CodeType) else value
                        for value in replacement.co_consts
                    ))
                previous = self.bindings.get(target)
                if target in plan.buffer_repairs:
                    previous = plan.buffer_repairs[target][1]
                if previous is not None and previous.context_decorators:
                    context_managers.verify_code(canonical, replacement)
                if target in plan.repairs:
                    repair, previous = plan.repairs[target]
                    if repair.numeric_literals:
                        if (
                            len(changes) != 1
                            or len(names) != 1
                            or len(plan.units) != 1
                            or before is not None
                            and syntax.shape(before.args) != syntax.shape(path[-1].args)
                        ):
                            syntax.reject("shared numeric literals require an isolated body edit")
                        parent = _compile(old, filename)
                        if before is None:
                            # The new method's header and instrumented body are compiled separately.
                            parent = (
                                parent,
                                _definition_unit(path[-1], flags, filename, stub=True),
                            )
                        repair.bind_numbers(parent, replacement)
                    repair.resolve()
                original = previous.function.__code__ if before is not None else None
                capture_edit = original is not None and (
                    previous.capture_checked or original.co_cellvars != replacement.co_cellvars
                )
                if (
                    self.allow_frozen_captures
                    and original is not None and target in self.bindings
                    and (capture_edit or any(
                        child.co_name.isidentifier()
                        for root in (original, replacement) for child in _nested_codes(root)
                    ))
                ):
                    local_edits[target] = before, path[-1]
                    if frozen_heap:
                        plan.codes[target] = CompiledCode(canonical, replacement, stub=stub)
                        continue
                old_signatures = _nested_signatures(before) if before is not None else {}
                new_signatures = _nested_signatures(path[-1])

                def pairs_from(parent):
                    return _nested_pairs(
                        parent,
                        replacement,
                        old_signatures,
                        new_signatures,
                        prove_identity=capture_edit,
                    )

                pairs = tuple(pairs_from(original))
                old_pairs = pairs
                if capture_edit:
                    # Closures may have escaped before the worker attached its witness.
                    live_ids = {id(a) for a, _, _ in pairs}
                    old_pairs += tuple(
                        pair
                        for pair in pairs_from(previous.canonical_code)
                        if pair[0] is not None and id(pair[0]) not in live_ids
                    )
                all_old_codes.extend(a for a, _, _ in old_pairs if a is not None)
                staged.append((
                    target, path, canonical, stub, before, replacement,
                    old_signatures, new_signatures, capture_edit, pairs, old_pairs,
                ))
            live_by_code = _functions_by_code(all_old_codes)
            for (
                target, path, canonical, stub, before, replacement,
                old_signatures, new_signatures, capture_edit, pairs, old_pairs,
            ) in staged:
                nested = tuple(_live_nested(old_pairs, namespace, by_code=live_by_code))
                if capture_edit:
                    plan.captures[target] = LocalCapture(
                        tuple(a for a, _, _ in old_pairs if a is not None),
                        tuple(_nested_codes(replacement)),
                        {r: fn.__code__ for r, _ in nested if (fn := r()) is not None},
                        namespace,
                    )
                migrated = frozenset(reference for reference, _ in nested)
                plan.reversals.extend(
                    ClosureReversal(b, a if compatible else None, namespace, migrated)
                    for a, b, compatible in pairs
                    if b is not None
                )
                construction_nested = ()
                constructed = None
                if before is None:
                    top = target.partition(".")[0]
                    if creating:
                        constructed = canonical
                    elif target in constructed_codes:
                        constructed = constructed_codes[target]
                    else:
                        constructed = _code(class_units[top], path)
                    if target in plan.repairs and (
                        constructed.co_freevars != replacement.co_freevars
                        or set(replacement.co_freevars) - {"__class__"}
                    ):
                        syntax.reject("thin constructor cannot bind its class closure")
                    construction_nested = tuple(
                        (a, b)
                        for a, b, _ in _nested_pairs(
                            constructed, replacement, old_signatures, new_signatures
                        )
                        if a is not None and b is not None
                    )
                    plan.reversals.extend(
                        ClosureReversal(a, None, namespace, frozenset())
                        for a, _ in construction_nested
                    )
                plans = plan.codes if before is not None else plan.additions
                plans[target] = CompiledCode(
                    canonical,
                    replacement,
                    stub=stub,
                    nested=nested,
                    construction_nested=construction_nested,
                    constructed=constructed,
                )
            if local_edits:
                plan.enumerated_helpers = not frozen_heap
                plan.frozen = frozen.prepare(self, plan, local_edits, new.body)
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
        if isinstance(owner, type) and any(
            inspect.isdatadescriptor(syntax.raw_namespace(base).get(leaf))
            for base in _class_mro(owner)[1:]
        ):
            syntax.reject("existing class cannot safely accept this method")
        if leaf in syntax.raw_namespace(owner):
            syntax.reject("new definition would replace a live binding")

    def _run_definition(self, name, code, run, *, journal=None):
        owner, leaf = _location(self.module, name)
        namespace = vars(self.module)
        method = isinstance(owner, type)
        scratch = {_SHELL_METACLASS: _LiveBody(owner)} if method else {}
        run(code, namespace, scratch)
        body = scratch[name.partition(".")[0]] if method else scratch
        if "__classcell__" in body:
            body["__classcell__"].cell_contents = owner
        value = body[leaf]
        if journal is not None:
            journal.member(owner, leaf, value)
        return value

    def _enroll(self, name, compiled, journal):
        value = _resolve(self.module, name)
        namespace = vars(self.module)
        kernel, _ = jit.unwrap(value)
        if kernel is None:
            expected = (
                compiled.constructed if compiled.constructed is not None else compiled.canonical
            )
            function = _constructed_function(value, expected, namespace)
            if function is None:
                raise BoxError("restart_required", "decorator did not retain its source function")
            journal.attr(function, "__code__", compiled.live)
            batch = getattr(self, "_enrolled_additions", None)
            if batch is not None:
                if compiled.construction_nested:
                    batch.append(name)
            else:
                for previous, replacement in compiled.construction_nested:
                    for nested in _functions_with_code(previous, namespace):
                        journal.attr(nested, "__code__", replacement)
        else:
            function = kernel.fn
        binding = _Binding.from_function(
            name, function, compiled.canonical, value, kernel, origin="added"
        )
        if kernel is not None:
            binding.jit_scope = jit.record_change(
                journal, binding, lambda scope: jit.enroll_new(scope, kernel, binding.witness_key)
            )
            binding.jit_user_hooks = jit.user_hooks(binding.jit_scope)
        journal.mapping(self.bindings, name, binding)

    def _apply_code(self, name, compiled, journal, run, *, added_keywords=False):
        binding = self.bindings[name]
        if compiled.native is not None:
            scope = jit.record_change(
                journal, binding, lambda scope: compiled.native.apply(scope, binding.witness_key)
            )
            journal.attr(binding, "jit_scope", scope)
            journal.attr(binding, "jit_user_hooks", jit.user_hooks(scope))
            journal.attr(binding, "kernel_text", binding.kernel._src)
        else:
            function = binding.function
            defaults = self._run_definition(name, compiled.stub, run) if compiled.stub else None
            if binding.context_decorators and (
                _resolve(self.module, name, unwrap=False) is not binding.value
                or context_managers.wrapped_generator(binding.value) is not function
                or not _context_decorators_match(
                    self.module, name, binding.value, binding.context_decorators
                )
            ):
                raise BoxError("binding_mismatch", "context manager binding changed before write")
            binding.journal_code(journal, compiled.live)
            for reference, code in compiled.nested:
                if (nested := reference()) is not None:
                    journal.attr(nested, "__code__", code)
            if defaults is not None and added_keywords:
                for attr in ("__kwdefaults__", "__annotations__"):
                    values = getattr(defaults, attr)
                    if values:
                        current = getattr(function, attr)
                        if current is None:
                            current = {}
                            journal.attr(function, attr, current)
                        for key, value in values.items():
                            journal.mapping(current, key, value)
            elif defaults is not None:
                for attr in ("__defaults__", "__kwdefaults__", "__annotations__"):
                    journal.attr(function, attr, getattr(defaults, attr))
            if not binding.context_decorators:
                code = compiled.canonical
                # Python 3.14 omits the leading None when the function has no docstring.
                has_doc = not hasattr(inspect, "CO_HAS_DOCSTRING") or (
                    code.co_flags & inspect.CO_HAS_DOCSTRING
                )
                journal.attr(function, "__doc__", code.co_consts[0] if has_doc else None)
        journal.attr(binding, "canonical_code", compiled.canonical)
        journal.attr(binding, "live_code", compiled.live)

    def apply(self, plan: SourcePlan, source, journal, run) -> None:
        namespace = vars(self.module)
        for target in plan.captures:
            journal.attr(self.bindings[target], "capture_checked", True)
        if not plan.enumerated_helpers:
            for proof in plan.frozen:
                journal.attr(proof.binding, "capture_checked", True)
        for target, (repair, binding) in plan.buffer_repairs.items():
            mark = journal.mark()
            repair.apply(journal)
            # The committed repair keeps weak ownership proof. Journal entries retain
            # strong references only until this transaction settles.
            journal.checkpoint_only(mark)
            journal.mapping(self.bindings, target, binding)
        for target, (repair, binding) in plan.repairs.items():
            fields_mark = journal.mark()
            for obj, name, value in repair.resolve(applying=True):
                repair.apply_field(journal, obj, name, value)
            journal.checkpoint_only(fields_mark)
            if isinstance(repair, DataclassRepair):
                repair.publish(journal)
                continue
            hook = repair.record
            journal.mapping(namespace, repair.hook_name, hook)
            journal.mapping(self._declarations, repair.hook_name, hook)
            if binding is not None:
                journal.mapping(self.bindings, target, binding)
        if plan.additions or self.ephemeral:
            filename = str(self.path)
            cache = (len(source), None, source.splitlines(keepends=True), filename)
            journal.mapping(linecache.cache, filename, cache)
            if self.ephemeral:
                journal.attr(self, "_source_cache", cache)

        def declaration(name, item):
            journal.mapping(self._declarations, name, item)
            journal.mapping(self._imports, name, plan.imports.get(name, MISSING))

        if plan.created_code is not None:
            before = namespace.copy()
            run(plan.created_code, namespace, namespace)
            for name in namespace.keys() - before.keys() - {"__builtins__", "__annotations__"}:
                declaration(name, namespace[name])

        for name in plan.deleted:
            journal.mapping(namespace, name, MISSING)
            declaration(name, MISSING)
        for name in plan.removed_annotations:
            journal.mapping(namespace["__annotations__"], name, MISSING)
        for key, code in plan.units:
            kind = key[0]
            if kind == "doc":
                journal.mapping(namespace, "__doc__", code)
            elif kind == "class_doc":
                journal.member(_resolve(self.module, key[1]), "__doc__", code)
            elif kind in ("definition", "class"):
                name = key[1]
                if code is None:
                    compiled = plan.codes[name]
                    if compiled.native is None:
                        self._apply_code(
                            name, compiled, journal, run, added_keywords=name in plan.repairs
                        )
                    continue
                self._run_definition(name, code, run, journal=journal)
            else:
                scratch = {}
                run(code, namespace, scratch)
                for name in key[1]:
                    journal.mapping(namespace, name, scratch[name])
                    declaration(name, scratch[name])
                annotations = scratch.get("__annotations__", {})
                for name in annotations:
                    if "__annotations__" not in namespace:
                        journal.mapping(namespace, "__annotations__", {})
                    journal.mapping(namespace["__annotations__"], name, annotations[name])
                del scratch, annotations
        enrolled_additions: list[str] = []
        self._enrolled_additions = enrolled_additions
        try:
            for name, compiled in plan.additions.items():
                self._enroll(name, compiled, journal)
        finally:
            self._enrolled_additions = None
        if enrolled_additions:
            can_skip = sys.implementation.name == "cpython" and not gc.get_freeze_count()
            live_refs = _plans_code_refcounts((plan,)) if can_skip else None
            armed_by_code = {
                id(rev.code): rev.armed_refcount
                for rev in plan.reversals
                if rev.armed_refcount is not None
            }
            suspect_slots: list[tuple[str, int]] = []
            for name in enrolled_additions:
                pairs = plan.additions[name].construction_nested
                for i in range(len(pairs)):
                    cid = id(pairs[i][0])
                    expected = armed_by_code.get(cid)
                    if (
                        can_skip
                        and live_refs is not None
                        and expected is not None
                        and live_refs.get(cid) == expected
                        and sys.getrefcount(pairs[i][0]) - 1 == expected
                    ):
                        continue
                    suspect_slots.append((name, i))
            if suspect_slots:
                by_code = _functions_by_code(
                    plan.additions[name].construction_nested[i][0]
                    for name, i in suspect_slots
                )
                for name, i in suspect_slots:
                    previous, replacement = plan.additions[name].construction_nested[i]
                    for nested in by_code.get(id(previous), ()):
                        if nested.__code__ is previous and nested.__globals__ is namespace:
                            journal.attr(nested, "__code__", replacement)
        for repair, _ in plan.repairs.values():
            if isinstance(repair, DataclassRepair):
                repair.verify_imports()
        # Discover native callers after all new definitions have been bound.
        for name, compiled in plan.codes.items():
            if compiled.native is not None:
                self._apply_code(name, compiled, journal, run)
        for name in plan.removals:
            owner, leaf = _location(self.module, name)
            binding = self.bindings[name]
            if binding.kernel is not None:
                jit.retire(journal, binding)
            journal.member(owner, leaf, MISSING)
            if not isinstance(owner, type):
                declaration(leaf, MISSING)
            journal.mapping(self.bindings, name, MISSING)
        if plan.removals or plan.additions:
            journal.attr(
                self, "_removed", (self._removed | set(plan.removals)) - plan.additions.keys()
            )
        for binding in self.bindings.values():
            dependencies = _global_bindings(binding.function, binding.canonical_code)
            journal.attr(binding, "globals", dependencies)
