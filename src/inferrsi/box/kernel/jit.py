"""In-place rebuilds of native JIT callables, without a Triton dependency."""

from __future__ import annotations

import ast
import inspect
import linecache
import symtable
import sys
from collections import ChainMap, defaultdict, deque
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from textwrap import dedent
from types import FunctionType, ModuleType

from ..protocol import BoxError
from .journal import MISSING
from .witness import record_hit

_REQUIRED = (
    "_unsafe_update_src",
    "_src",
    "device_caches",
    "pre_run_hooks",
    "parse",
    "raw_src",
    "starting_line_number",
    "used_global_vals",
    "hash",
)
_CACHE_FIELDS = ("device_caches", "used_global_vals", "cache")


def unwrap(value):
    """Return the native JIT callable and its outer wrappers."""
    wrappers = []
    seen = set()
    while id(value) not in seen:
        seen.add(id(value))
        try:
            function = vars(value).get("fn")
        except TypeError:
            break
        if isinstance(function, FunctionType):
            if all(hasattr(value, name) for name in _REQUIRED):
                return value, tuple(wrappers)
            break
        if function is None:
            break
        wrappers.append(value)
        value = function
    return None, ()


def _can_wrap(cls):
    return not issubclass(cls, (type, ModuleType, FunctionType)) and (
        hasattr(cls, "_unsafe_update_src") or hasattr(cls, "run")
    )


def _scan(extras):
    kernels, tuners, seen, types = {}, {}, set(), {}
    modules = tuple(sys.modules.values())
    values = (
        value
        for module in modules
        if isinstance(module, ModuleType)
        for value in tuple(vars(module).values())
    )
    for collection in (extras, values):
        for value in collection:
            key, cls = id(value), type(value)
            if key in seen:
                continue
            seen.add(key)
            class_id = id(cls)
            if class_id not in types:
                # Keep the class alive for this census without hashing or comparing it.
                types[class_id] = (cls, _can_wrap(cls))
            if not types[class_id][1]:
                continue
            kernel, wrappers = unwrap(value)
            if kernel is not None:
                kernels[id(kernel)] = kernel
                for wrapper in wrappers:
                    if isinstance(getattr(wrapper, "cache", None), dict):
                        tuners[id(wrapper)] = (wrapper, id(kernel))
    return kernels, tuners


def _scoped_value(node, scope):
    if isinstance(node, ast.Name):
        return scope.get(node.id)
    if isinstance(node, ast.Attribute):
        parent = _scoped_value(node.value, scope)
        if isinstance(parent, (ModuleType, type)):
            return vars(parent).get(node.attr)
    if isinstance(node, ast.Subscript):
        return _scoped_value(node.value, scope)
    return None


def _dependencies(kernel):
    try:
        tree = kernel.parse()
        function = (
            tree
            if isinstance(tree, ast.FunctionDef)
            else next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        )
        (table,) = symtable.symtable(kernel._src, "<jit>", "exec").get_children()
    except (AttributeError, SyntaxError, StopIteration, ValueError) as exc:
        raise BoxError("restart_required", "cannot inspect a native JIT caller") from exc

    python = kernel.fn
    captured = {}
    for name, cell in zip(python.__code__.co_freevars, python.__closure__ or ()):
        try:
            captured[name] = cell.cell_contents
        except ValueError:
            pass
    locals_ = dict.fromkeys(table.get_locals())
    defaults = python.__defaults__ or ()
    positional = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
    if defaults:
        locals_.update(zip(positional[-len(defaults) :], defaults, strict=True))
    locals_.update(python.__kwdefaults__ or {})
    scope = ChainMap(locals_, captured, python.__globals__)
    for statement in function.body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Call):
                related, wrappers = unwrap(_scoped_value(node.func, scope))
                if related is not None:
                    yield related, wrappers
        if isinstance(statement, ast.Assign):
            value = _scoped_value(statement.value, scope)
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    locals_[target.id] = value


@dataclass(frozen=True)
class JitScope:
    kernels: tuple
    tuners: tuple


def discover_callers(value):
    root, _ = unwrap(value)
    if root is None:
        raise BoxError("restart_required", "target lacks the native JIT rebuild contract")
    kernels, tuners = _scan((value,))
    kernels[id(root)] = root
    callers = defaultdict(set)
    scan = deque(kernels)
    while scan:
        key = scan.popleft()
        for callee, wrappers in _dependencies(kernels[key]):
            target = id(callee)
            callers[target].add(key)
            if target not in kernels:
                kernels[target] = callee
                scan.append(target)
            for wrapper in wrappers:
                if isinstance(getattr(wrapper, "cache", None), dict):
                    tuners[id(wrapper)] = (wrapper, target)
    affected = {id(root)}
    work = deque(affected)
    while work:
        for caller in callers[work.popleft()] - affected:
            affected.add(caller)
            work.append(caller)
    return JitScope(
        tuple(kernel for key, kernel in kernels.items() if key in affected),
        tuple(tuner for tuner, key in tuners.values() if key in affected),
    )


def _site_key(key, kernel):
    return f"{key}#launch:{id(kernel)}"


@dataclass(frozen=True)
class _Launch:
    target: str
    site: str

    def __call__(self, *_, **__):
        record_hit(self.target)
        record_hit(self.site)


def armed_hooks(scope, key):
    updates = []
    for kernel in scope.kernels:
        hook = _Launch(key, _site_key(key, kernel))
        if hook not in kernel.pre_run_hooks:
            updates.append((kernel, [*kernel.pre_run_hooks, hook]))
    return tuple(updates)


def arm(scope, key):
    for kernel, hooks in armed_hooks(scope, key):
        kernel.pre_run_hooks = hooks


def disarm(scope, key):
    for kernel in scope.kernels:
        kernel.pre_run_hooks = [
            hook
            for hook in kernel.pre_run_hooks
            if not isinstance(hook, _Launch) or hook.target != key
        ]


def user_hooks(scope):
    return tuple(
        (kernel, _split_hooks(kernel.pre_run_hooks)[0])
        for kernel in scope.kernels
    )


def hooks_match(scope, key, *, armed: bool, expected_user_hooks=None) -> bool:
    if expected_user_hooks is not None:
        if len(expected_user_hooks) != len(scope.kernels):
            return False
        for kernel, (expected_kernel, expected_user) in zip(
            scope.kernels, expected_user_hooks, strict=True
        ):
            if kernel is not expected_kernel:
                return False
            actual_user = _split_hooks(kernel.pre_run_hooks)[0]
            if len(actual_user) != len(expected_user) or any(
                x is not y for x, y in zip(actual_user, expected_user, strict=True)
            ):
                return False
    for kernel in scope.kernels:
        hook = _Launch(key, _site_key(key, kernel))
        matching = [
            item
            for item in kernel.pre_run_hooks
            if isinstance(item, _Launch) and item.target == key
        ]
        if armed:
            if matching != [hook]:
                return False
        elif matching:
            return False
    return True


def witness_keys(scope, key):
    return tuple(_site_key(key, kernel) for kernel in scope.kernels)


def _cache_entries(kernel):
    return sum(
        len(entry[0]) if isinstance(entry, tuple) else len(entry)
        for entry in kernel.device_caches.values()
    )


def compilation_proof(scope, key, counts):
    sites = []
    for kernel in scope.kernels:
        hit = counts.get(_site_key(key, kernel), {})
        launches = hit.get("eager_calls", hit.get("calls", 0))
        compiled = _cache_entries(kernel)
        if launches and not compiled:
            raise BoxError("in_doubt", "native JIT launch has no compiled cache entry")
        sites.append(
            {
                "kernel": f"{kernel.fn.__module__}:{kernel.fn.__qualname__}",
                "launches": launches,
                "compiled_cache_entries": compiled,
            }
        )
    return {
        "triton_launches": sum(site["launches"] for site in sites),
        "compiled_cache_entries": sum(site["compiled_cache_entries"] for site in sites),
        "launch_sites": sites,
    }


_TEXT_FIELDS = ("raw_src", "starting_line_number", "def_file_line_number")


def _source_values(kernel):
    return kernel._src, {
        name: getattr(kernel, name) for name in _TEXT_FIELDS if hasattr(kernel, name)
    }


def _clear_caches(kernel):
    kernel.hash = None
    for name in _CACHE_FIELDS:
        cache = getattr(kernel, name, None)
        if isinstance(cache, dict):
            empty = copy(cache)
            empty.clear()
            setattr(kernel, name, empty)


def _set_source(kernel, text, attributes):
    kernel._unsafe_update_src(text)
    for name, value in attributes.items():
        setattr(kernel, name, value)
    if kernel._src != text:
        raise BoxError("in_doubt", "native JIT did not install the prepared source")


@contextmanager
def _source_cache(filename, source):
    previous = linecache.cache.get(filename, MISSING)
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    try:
        yield
    finally:
        if previous is MISSING:
            linecache.cache.pop(filename, None)
        else:
            linecache.cache[filename] = previous


@dataclass(frozen=True)
class JitEdit:
    kernel: object
    filename: str
    source: str
    text: str
    attributes: dict

    def apply(self, scope, key):
        for kernel in scope.kernels:
            _clear_caches(kernel)
        with _source_cache(self.filename, self.source):
            _set_source(self.kernel, self.text, self.attributes)
        for tuner in scope.tuners:
            tuner.cache = {}
        arm(scope, key)


def prepare(kernel, filename, source, node):
    lines = source.splitlines(keepends=True)
    first = min((decorator.lineno for decorator in node.decorator_list), default=node.lineno)
    attributes = {
        "raw_src": lines[first - 1 : node.end_lineno],
        "starting_line_number": first,
    }
    if inspect.getattr_static(kernel, "def_file_line_number", None) is not None:
        attributes["def_file_line_number"] = node.lineno
    text = dedent("".join(lines[node.lineno - 1 : node.end_lineno]))
    return JitEdit(kernel, filename, source, text, attributes)


@dataclass(frozen=True)
class JitSnapshot:
    kernel: object
    scope: JitScope
    text: tuple
    attributes: tuple
    hooks: tuple

    @classmethod
    def take(cls, kernel, scope):
        attributes = tuple(
            (item, {name: getattr(item, name) for name in names if hasattr(item, name)})
            for item, names in (
                *((item, (*_CACHE_FIELDS, "hash", "pre_run_hooks")) for item in scope.kernels),
                *((item, ("cache",)) for item in scope.tuners),
            )
        )
        return cls(
            kernel,
            scope,
            _source_values(kernel),
            attributes,
            tuple(tuple(item.pre_run_hooks) for item in scope.kernels),
        )

    def restore(self):
        current = discover_callers(self.kernel)
        retained = {id(item) for item, _ in self.attributes}
        for kernel in current.kernels:
            if kernel is self.kernel or id(kernel) not in retained:
                _clear_caches(kernel)
        for tuner in current.tuners:
            if id(tuner) not in retained:
                tuner.cache = {}
        _set_source(self.kernel, *self.text)
        for item, attributes in self.attributes:
            for name, value in attributes.items():
                setattr(item, name, value)
                if getattr(item, name) is not value:
                    raise BoxError("in_doubt", "JIT cache or hook identity did not restore")
        if not _same_hooks(self.hooks, (tuple(item.pre_run_hooks) for item in self.scope.kernels)):
            raise BoxError("in_doubt", "JIT hook members did not restore")


def _split_hooks(hooks):
    user = tuple(hook for hook in hooks if not isinstance(hook, _Launch))
    box = tuple(hook for hook in hooks if isinstance(hook, _Launch))
    return user, box


def _same_hooks(first, second):
    first, second = tuple(first), tuple(second)
    if len(first) != len(second):
        return False
    for a, b in zip(first, second, strict=True):
        if len(a) != len(b):
            return False
        user_a, box_a = _split_hooks(a)
        user_b, box_b = _split_hooks(b)
        if len(user_a) != len(user_b) or any(
            x is not y for x, y in zip(user_a, user_b, strict=True)
        ):
            return False
        if len(box_a) != len(set(box_a)) or set(box_a) != set(box_b):
            return False
    return True


def enroll_new(scope, kernel, key):
    # A later launch populates the owned cache, independently of the undo snapshot.
    _clear_caches(kernel)
    for tuner in scope.tuners:
        tuner.cache = {}
    arm(scope, key)


def same_source(first, second):
    """Match stable JIT source and hook ownership while allowing normal compilation caches."""
    return (
        first.kernel is second.kernel
        and first.text == second.text
        and _same_hooks(first.hooks, second.hooks)
        and len(first.attributes) == len(second.attributes)
        and all(
            a is b
            for (a, _), (b, _) in zip(first.attributes, second.attributes, strict=True)
        )
    )


def record_change(journal, binding, apply):
    scope = discover_callers(binding.value)
    journal.change(
        lambda: JitSnapshot.take(binding.kernel, scope),
        JitSnapshot.restore,
        lambda: apply(scope),
        same=same_source,
    )
    return scope


def _unique_by_id(*groups):
    return tuple({id(item): item for group in groups for item in group}.values())


def _same_items(first, second):
    return len(first) == len(second) and all(a is b for a, b in zip(first, second, strict=True))


def reconcile_scope(journal, binding, *, prior_scope=None):
    old_scope = binding.jit_scope
    if binding.kernel is None or old_scope is None:
        return None
    new_scope = discover_callers(binding.value)
    previous = JitScope(
        _unique_by_id(
            prior_scope.kernels if prior_scope is not None else (),
            old_scope.kernels,
        ),
        _unique_by_id(
            prior_scope.tuners if prior_scope is not None else (),
            old_scope.tuners,
        ),
    )
    if (
        _same_items(new_scope.kernels, old_scope.kernels)
        and _same_items(new_scope.tuners, old_scope.tuners)
        and _same_items(new_scope.kernels, previous.kernels)
        and _same_items(new_scope.tuners, previous.tuners)
    ):
        return old_scope
    combined = JitScope(
        _unique_by_id(previous.kernels, new_scope.kernels),
        _unique_by_id(previous.tuners, new_scope.tuners),
    )
    old_ids = {id(kernel) for kernel in old_scope.kernels}
    old_tuner_ids = {id(tuner) for tuner in old_scope.tuners}

    def apply():
        disarm(previous, binding.witness_key)
        for kernel in new_scope.kernels:
            if id(kernel) not in old_ids:
                _clear_caches(kernel)
        for tuner in new_scope.tuners:
            if id(tuner) not in old_tuner_ids:
                tuner.cache = {}
        arm(new_scope, binding.witness_key)

    journal.change(
        lambda: JitSnapshot.take(binding.kernel, combined),
        JitSnapshot.restore,
        apply,
        same=same_source,
    )
    return new_scope


def registry():
    runtime = sys.modules.get("triton.runtime.jit")
    return vars(runtime).get("_triton_jit_function_registry") if runtime is not None else None


def record_registrations(journal, registered, before, namespace, additions):
    if registered is None:
        return
    for target, compiled in additions.items():
        key = f"{namespace['__name__']}:{target}"
        value = registered.get(key, MISSING)
        old = before.get(key, MISSING)
        function = getattr(value, "fn", None)
        expected = compiled.constructed if compiled.constructed is not None else compiled.canonical
        if (
            value is not old
            and isinstance(function, FunctionType)
            and function.__globals__ is namespace
            and function.__code__ == expected
        ):
            journal.record_mapping(registered, key, old)


def record_imported_registrations(journal, registered, before, imported_spaces):
    """Record Triton registry entries registered by newly imported external modules."""
    if registered is None or not imported_spaces:
        return
    namespaces = {id(space) for space in imported_spaces}
    for key, value in registered.items():
        old = before.get(key, MISSING)
        if value is old:
            continue
        kernel, _ = unwrap(value)
        function = getattr(kernel, "fn", getattr(value, "fn", None))
        if isinstance(function, FunctionType) and id(function.__globals__) in namespaces:
            journal.record_mapping(registered, key, old)


def retire(journal, binding):
    def detach(scope):
        disarm(scope, binding.witness_key)
        _clear_caches(binding.kernel)
        for tuner in scope.tuners:
            tuner.cache = {}

    record_change(journal, binding, detach)
    registered = registry()
    if registered is not None and registered.get(binding.witness_key) is binding.kernel:
        journal.mapping(registered, binding.witness_key, MISSING)
