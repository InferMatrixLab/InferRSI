"""Compile candidate bodies without executing their enclosing source."""

from __future__ import annotations

import ast
import builtins
import dis
import hashlib
import inspect
import marshal
import sys
import tokenize
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FunctionType, MethodType, ModuleType
from uuid import uuid4

from ..patch import PatchSpec, validate_source
from ..protocol import MAX_SOURCE_BYTES, BoxError, source_hash

_UNSUPPORTED_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
_MUTATION_NAMES = {
    "setattr",
    "delattr",
    "__dict__",
    "__setattr__",
    "__delattr__",
    "__getattribute__",
    "vars",
    "getattr",
    "exec",
    "eval",
    "globals",
    "locals",
    "__import__",
}
_MISSING = object()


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


def _instructions(code: CodeType):
    yield from dis.get_instructions(code)
    for child in code.co_consts:
        if isinstance(child, CodeType):
            yield from _instructions(child)


def _globals(code: CodeType) -> set[str]:
    return {
        instruction.argval
        for instruction in _instructions(code)
        if instruction.opname in {"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"}
    }


def _writes_globals(code: CodeType) -> bool:
    return any(
        instruction.opname in {"STORE_GLOBAL", "DELETE_GLOBAL"}
        for instruction in _instructions(code)
    )


def _global_value(function: FunctionType, name: str):
    return function.__globals__.get(name, function.__builtins__.get(name, _MISSING))


def _unsafe_nodes(node: ast.FunctionDef) -> Counter:
    return Counter(
        ast.dump(child)
        for statement in node.body
        for child in ast.walk(statement)
        if isinstance(child, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Attribute))
        or (
            isinstance(child, ast.Call)
            and (isinstance(child.func, ast.Name) and child.func.id in _MUTATION_NAMES)
        )
        or (isinstance(child, ast.Name) and child.id in _MUTATION_NAMES)
        or (isinstance(child, ast.Subscript) and isinstance(child.ctx, (ast.Store, ast.Del)))
    )


def _docstring(body: list[ast.stmt]) -> str | None:
    if body and isinstance(body[0], ast.Expr):
        value = body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
    return None


def _body(body: list[ast.stmt]) -> tuple[str, ...]:
    return tuple(ast.dump(statement) for statement in body)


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


def _resolve(module: ModuleType, name: str):
    value = module
    for part in name.split("."):
        if not isinstance(value, (ModuleType, type)):
            return None
        value = vars(value).get(part)
    return value


def _function(value):
    return value.__func__ if isinstance(value, MethodType) else value


@dataclass
class _Binding:
    function: FunctionType
    code: CodeType
    aliases: tuple[tuple[Callable[[], object], object], ...]
    globals: dict[str, object]
    binding_id: str

    def describe(self) -> dict:
        return {
            "binding_id": self.binding_id,
            "code_hash": _code_hash(self.function.__code__),
            "verified_aliases": len(self.aliases),
        }


def verify_source_definition(function: FunctionType, source: str, name: str) -> None:
    """Check a Python function body against a named definition in pinned source."""
    code = function.__code__
    tree = _parse(source, code.co_filename)
    if _code(_compile(tree, code.co_filename), _node(tree, name)) != code:
        raise BoxError("binding_mismatch", "loaded code differs from source definition")


class ManagedModule:
    """A fixed source module and explicit direct bindings and retained aliases."""

    def __init__(
        self,
        source_root: Path,
        module: ModuleType,
        targets: Mapping[str, tuple[Callable[[], object], ...]],
    ):
        self.module = module
        self.source_root = source_root.resolve(strict=True)
        self.path = self._origin()
        self.source = self.base_source = _read_source(self.path)
        if not targets:
            raise BoxError("restart_required", "managed module requires registered targets")
        self.bindings: dict[str, _Binding] = {}
        for name, aliases in targets.items():
            function = _resolve(module, name)
            if (
                name.rsplit(".", 1)[-1] in {"__init__", "__new__", "__post_init__"}
                or not isinstance(function, FunctionType)
                or function.__globals__ is not vars(module)
                or function.__code__.co_flags & _UNSUPPORTED_FLAGS
            ):
                raise BoxError("restart_required", "target is not a registered synchronous binding")
            code = function.__code__
            if Path(code.co_filename).resolve() != self.path:
                raise BoxError("binding_mismatch", "target code was loaded outside the source file")
            verify_source_definition(function, self.source, name)
            retained = tuple((alias, alias()) for alias in aliases)
            if any(_function(value) is not function for _, value in retained):
                raise BoxError("binding_mismatch", "retained alias points at different code")
            if any(code is binding.code for binding in self.bindings.values()):
                raise BoxError(
                    "restart_required", "registered binding shares code with another target"
                )
            dependencies = {key: _global_value(function, key) for key in _globals(code)}
            self.bindings[name] = _Binding(function, code, retained, dependencies, uuid4().hex)

    def _origin(self) -> Path:
        try:
            spec = self.module.__spec__
            path = Path(self.module.__file__).resolve(strict=True)
            if (
                spec is None
                or Path(spec.origin).resolve(strict=True) != path
                or path.suffix != ".py"
                or not path.is_relative_to(self.source_root)
                or self.module is not sys.modules.get(spec.name)
            ):
                raise ValueError
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
            raise BoxError("binding_mismatch", "module was not loaded from the managed source root")
        return path

    def verify(self, *, quiescent: bool = False) -> None:
        if self._origin() != self.path or _read_source(self.path) != self.base_source:
            raise BoxError("binding_mismatch", "managed source origin changed")
        for name, binding in self.bindings.items():
            if (
                _resolve(self.module, name) is not binding.function
                or binding.function.__code__ is not binding.code
                or any(getter() is not value for getter, value in binding.aliases)
                or any(
                    _global_value(binding.function, key) is not value
                    for key, value in binding.globals.items()
                )
            ):
                raise BoxError("binding_mismatch", "live target, alias, or dependency changed")
        if quiescent:
            codes = {id(binding.code) for binding in self.bindings.values()}
            for frame in sys._current_frames().values():
                while frame is not None:
                    if id(frame.f_code) in codes:
                        raise BoxError("unsafe_point", "old target code has an active frame")
                    frame = frame.f_back

    def describe(self) -> dict:
        self.verify()
        return {
            "module": self.module.__name__,
            "source": self.source,
            "source_hash": source_hash(self.source),
            "bindings": {name: binding.describe() for name, binding in self.bindings.items()},
        }

    def prepare(self, patch: PatchSpec) -> dict[str, CodeType]:
        self.verify()
        if patch.base_hash != source_hash(self.source):
            raise BoxError("base_mismatch", "effective source differs from expected base")
        if set(patch.targets) - self.bindings.keys():
            raise BoxError("restart_required", "patch declares an unregistered target")
        filename = str(self.path)
        old, new = _parse(self.source, filename), _parse(patch.source, filename)
        if ast.dump(old) == ast.dump(new):
            raise BoxError("no_change", "candidate has no semantic change")
        compiled = _compile(new, filename)
        replacements = {}
        for name in patch.targets:
            binding = self.bindings[name]
            old_node, new_path = _node(old, name)[-1], _node(new, name)
            new_node = new_path[-1]
            replacement = _code(compiled, new_path)
            dependencies = [binding.globals.get(key, _MISSING) for key in _globals(replacement)]
            if (
                _docstring(old_node.body) != _docstring(new_node.body)
                or _unsafe_nodes(new_node) - _unsafe_nodes(old_node)
                or replacement.co_freevars != binding.code.co_freevars
                or replacement.co_cellvars != binding.code.co_cellvars
                or replacement.co_flags != binding.code.co_flags
                or _writes_globals(replacement)
                or any(
                    dependency is forbidden
                    for dependency in dependencies
                    for forbidden in (
                        _MISSING,
                        builtins.globals,
                        builtins.locals,
                        builtins.vars,
                        builtins.exec,
                        builtins.eval,
                        builtins.setattr,
                        builtins.delattr,
                    )
                )
            ):
                raise BoxError("restart_required", "target changes unsupported function semantics")
            if _body(old_node.body) != _body(new_node.body):
                replacements[name] = replacement
            old_node.body = new_node.body = []
        if ast.dump(old) != ast.dump(new) or set(replacements) != set(patch.targets):
            raise BoxError("restart_required", "candidate changes outside the declared bodies")
        return replacements

    def apply(self, codes: Mapping[str, CodeType]) -> None:
        for name, code in codes.items():
            binding = self.bindings[name]
            binding.function.__code__ = code
            binding.code = code
