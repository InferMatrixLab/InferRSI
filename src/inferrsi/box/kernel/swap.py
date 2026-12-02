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
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, FunctionType, MethodType, ModuleType
from uuid import uuid4

from ..patch import PatchSpec, validate_source
from ..protocol import MAX_SOURCE_BYTES, BoxError, source_hash
from . import jit
from .witness import HIT_HOOK, ensure_hook, record_hit

_UNSUPPORTED_FLAGS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
_FORBIDDEN_METHOD_NAMES = frozenset({"__init__", "__new__", "__post_init__"})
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


def _uses_hook_name(node: ast.FunctionDef) -> bool:
    return any(
        isinstance(child, ast.Name) and child.id == HIT_HOOK
        for statement in node.body
        for child in ast.walk(statement)
    )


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


def _resolve(module: ModuleType, name: str):
    value = module
    parts = name.split(".")
    for index, part in enumerate(parts):
        if not isinstance(value, (ModuleType, type)):
            return None
        value = vars(value).get(part)
        if index == len(parts) - 1 and isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
    return value


def _function(value):
    if isinstance(value, MethodType):
        return value.__func__
    if isinstance(value, FunctionType):
        return value
    kernel, _ = jit.unwrap(value)
    return kernel.fn if kernel is not None else value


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
    native: jit.JitEdit | jit.JitSnapshot | None = None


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

    @property
    def code(self) -> CodeType:
        return self.live_code

    def snapshot(self, replacement=None) -> CompiledCode:
        native = None
        if self.kernel is not None:
            edit = replacement.native if replacement is not None else None
            scope = edit.scope if edit is not None else self.jit_scope
            if scope is None:
                scope = jit.discover_callers(self.value)
            elif isinstance(edit, jit.JitSnapshot):
                scope = jit.merge_scopes(scope, jit.discover_callers(self.value))
            native = jit.JitSnapshot.take(self.kernel, scope, self.jit_scope)
        return CompiledCode(self.canonical_code, self.live_code, native)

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
        return value is self.function and self.function.__code__ is expected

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
    ):
        self.module = module
        self.source_root = source_root.resolve(strict=True)
        self.path = self._origin()
        if HIT_HOOK in vars(module):
            raise BoxError("binding_mismatch", "module shadows reserved witness hook")
        self.source = self.base_source = _read_source(self.path)
        if not targets:
            raise BoxError("restart_required", "managed module requires registered targets")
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
    ) -> ManagedModule:
        """Validate a module and its targets read-only without instrumenting live code."""
        return cls(source_root, module, targets, instrument=False)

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
        if self._origin() != self.path or _read_source(self.path) != self.base_source:
            raise BoxError("binding_mismatch", "managed source origin changed")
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
            codes = {
                id(code)
                for binding in self.bindings.values()
                for code in (binding.live_code, binding.canonical_code)
            }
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

    def prepare(self, patch: PatchSpec) -> dict[str, CompiledCode]:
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
        canonical_replacements: dict[str, CodeType] = {}
        jit_nodes: dict[str, ast.FunctionDef] = {}
        for name in patch.targets:
            binding = self.bindings[name]
            old_node, new_path = _node(old, name)[-1], _node(new, name)
            new_node = new_path[-1]
            replacement = _code(compiled, new_path)
            if _uses_hook_name(new_node) or HIT_HOOK in _globals(replacement):
                raise BoxError("restart_required", "candidate references reserved witness hook")
            dependencies = [binding.globals.get(key, _MISSING) for key in _globals(replacement)]
            if (
                _docstring(old_node.body) != _docstring(new_node.body)
                or _unsafe_nodes(new_node) - _unsafe_nodes(old_node)
                or replacement.co_freevars != binding.canonical_code.co_freevars
                or replacement.co_cellvars != binding.canonical_code.co_cellvars
                or replacement.co_flags != binding.canonical_code.co_flags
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
                canonical_replacements[name] = replacement
                if binding.kernel is not None:
                    jit_nodes[name] = new_node
            old_node.body = new_node.body = []
        if ast.dump(old) != ast.dump(new) or set(canonical_replacements) != set(patch.targets):
            raise BoxError("restart_required", "candidate changes outside the declared bodies")
        live_replacements = _compile_live_codes(
            patch.source,
            filename,
            self.module.__name__,
            (name for name in canonical_replacements if name not in jit_nodes),
        )
        result = {}
        for name, canonical in canonical_replacements.items():
            binding = self.bindings[name]
            if name in jit_nodes:
                native = jit.prepare(binding.value, filename, patch.source, jit_nodes[name])
                result[name] = CompiledCode(canonical, binding.live_code, native)
            else:
                result[name] = CompiledCode(canonical, live_replacements[name])
        return result

    def apply(self, codes: Mapping[str, CompiledCode]) -> None:
        self.activate()
        for name, compiled in codes.items():
            binding = self.bindings[name]
            if isinstance(compiled.native, jit.JitEdit):
                compiled.native.apply(binding.witness_key)
                binding.jit_scope = compiled.native.scope
            elif isinstance(compiled.native, jit.JitSnapshot):
                compiled.native.restore()
                binding.jit_scope = compiled.native.active_scope
            else:
                binding.function.__code__ = compiled.live
            if binding.kernel is not None:
                binding.kernel_text = binding.kernel._src
            binding.canonical_code = compiled.canonical
            binding.live_code = compiled.live
