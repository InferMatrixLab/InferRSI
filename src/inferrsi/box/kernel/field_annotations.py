"""Stage existing class annotation slots without reconstructing their owners."""

import ast
import builtins
import dataclasses
import dis
from collections import ChainMap
from copy import copy
from functools import reduce
from operator import or_
from types import FunctionType, GenericAlias, UnionType
from typing import ClassVar

from ..protocol import BoxError
from . import syntax
from .dataclass_repair import (
    _annotation,
    _plain_annotation,
    _plain_default,
    _reference,
    verify_generated_idle,
)
from .journal import MISSING


def _resolved_type(value, names):
    if type(value) is str:
        try:
            return _resolved_type(_annotation(ast.parse(value, mode="eval").body, names), names)
        except (SyntaxError, RecursionError) as exc:
            raise BoxError("restart_required", "annotation has an invalid type reference") from exc
    if value is dataclasses.InitVar or not _plain_annotation(value):
        syntax.reject("annotation changes field classification or has no resolved type")
    if type(value) is GenericAlias:
        return GenericAlias(value.__origin__, tuple(_resolved_type(arg, names)
                                                    for arg in value.__args__))
    if type(value) is UnionType:
        return reduce(or_, (_resolved_type(arg, names) for arg in value.__args__))
    return value


def annotation_binding_lines(code):
    lines = {}
    line = code.co_firstlineno
    loaded = ()
    for step in dis.get_instructions(code):
        # Python 3.13 made starts_line a flag and moved the number to line_number.
        if hasattr(step, "line_number"):
            current = step.line_number if step.starts_line else None
        else:
            current = step.starts_line
        if current is not None:
            line = current
        if step.opname in ("LOAD_NAME", "LOAD_GLOBAL"):
            loaded = (step.argval,)
            continue
        if step.opname == "LOAD_ATTR" and loaded:
            loaded = (*loaded, step.argval)
            continue
        if step.opname in ("STORE_NAME", "STORE_GLOBAL", "DELETE_NAME", "DELETE_GLOBAL"):
            path = (step.argval,)
            lines[path] = max(line, lines.get(path, 0))
        if step.opname in ("STORE_ATTR", "DELETE_ATTR") and loaded:
            path = (*loaded, step.argval)
            lines[path] = max(line, lines.get(path, 0))
        loaded = ()
    return lines


def _name_path(node):
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute) and (parent := _name_path(node.value)):
        return (*parent, node.attr)
    return ()


def check_immediate_bindings(cls, edits, module_lines, class_code, namespace):
    class_lines = annotation_binding_lines(class_code)
    for _, candidate in edits.values():
        for node in ast.walk(candidate):
            path = _name_path(node)
            if path and (
                class_lines.get(path, 0) >= candidate.lineno
                or ((len(path) > 1 or path[0] not in namespace)
                    and module_lines.get(path, 0) >= cls.lineno)
            ):
                syntax.reject("annotation names may be rebound after class evaluation")


def _type_identity(value):
    if type(value) is type:
        return value.__module__, value.__qualname__
    if type(value) in (GenericAlias, UnionType):
        origin = _type_identity(value.__origin__) if type(value) is GenericAlias else None
        return origin, tuple(map(_type_identity, value.__args__))
    return value if value is None or type(value) is str else type(value).__name__


def _field_state(field):
    return (field.name, field.default, field.default_factory, field.init, field.kw_only,
            field.repr, field.hash, field.compare, field.metadata, field._field_type)


class FieldAnnotations:
    def __init__(self, module, owner, before, changes, *, deferred, caches):
        self.module, self.owner = module, owner
        self.name = before.name
        self.changes, self.deferred = changes, deferred
        space = syntax.raw_namespace(owner)
        self.annotations = space.get("__annotations__")
        if type(owner) is not type or type(self.annotations) is not dict:
            syntax.reject("class annotations require an ordinary class annotation mapping")
        self.fields = space.get("__dataclass_fields__")
        self.constructor = None
        if self.fields is not None:
            self._stage_dataclass(before, space)
        elif syntax.dataclass_decorator(before) is not None or (
            "__dataclass_fields__" in space
        ):
            syntax.reject("class has no verified standard dataclass fields")
        self.parent = {name: self.annotations.get(name, MISSING) for name in changes}
        if any(value is MISSING or not _plain_annotation(value) for value in self.parent.values()):
            syntax.reject("class annotations do not match the existing field declarations")
        self.old_types, self.new_types, previous, self.candidate = self._inputs()
        if any(previous[name] != original for name, original in self.parent.items()):
            syntax.reject("live class annotations do not match the source")
        self.caches = [(read, read()) for read in caches]
        if any(type(cache) is not dict for _, cache in self.caches):
            syntax.reject("annotation cache owner did not supply a writable mapping")
        if len({id(cache) for _, cache in self.caches}) != len(self.caches):
            syntax.reject("annotation cache ownership overlaps")

    def _stage_dataclass(self, before, space):
        names = ChainMap(space, vars(self.module), vars(builtins))
        decorator = syntax.dataclass_decorator(before)
        field_kinds = {dataclasses._FIELD: object, dataclasses._FIELD_CLASSVAR: ClassVar[object],
                       dataclasses._FIELD_INITVAR: dataclasses.InitVar[object]}
        markers = {
            node.target.id for node in before.body
            if isinstance(node, ast.AnnAssign) and node.simple
            and _reference(node.annotation, names) is dataclasses.KW_ONLY
        }
        if (
            decorator is None
            or _reference(decorator, ChainMap(vars(self.module), vars(builtins)))
            is not dataclasses.dataclass
            or self.owner.__bases__ != (object,)
            or type(self.fields) is not dict
            or tuple(self.fields) != tuple(name for name in self.annotations if name not in markers)
            or any(
                type(field) is not dataclasses.Field or not _plain_default(field.default)
                or all(field._field_type is not kind for kind in field_kinds)
                or field.type is not self.annotations[name]
                for name, field in self.fields.items()
            )
            or any(
                name not in self.fields or self.fields[name]._field_type is not dataclasses._FIELD
                for name in self.changes
            )
        ):
            syntax.reject("live dataclass fields do not match a standard plain dataclass")
        self.field_state = {name: (field, _field_state(field))
                            for name, field in self.fields.items()}
        initializer = space.get("__init__")
        if type(initializer) is not FunctionType:
            syntax.reject("dataclass generated constructor could not be verified")
        self.initializer = initializer
        self.init_state = (
            initializer.__code__, initializer.__defaults__, initializer.__kwdefaults__,
        )
        namespace = {"__module__": self.module.__name__}
        self.post_init = space.get("__post_init__", MISSING)
        if self.post_init is not MISSING:
            if type(self.post_init) is not FunctionType:
                syntax.reject("dataclass post-init binding could not be verified")
            namespace["__post_init__"] = self.post_init
        try:
            baseline = dataclasses.make_dataclass(
                self.name,
                [(name, field_kinds[f._field_type], copy(f)) for name, f in self.fields.items()],
                namespace=namespace,
            )
        except (TypeError, ValueError) as exc:
            raise BoxError("restart_required", "unverified dataclass field layout") from exc
        cold = baseline.__init__
        cold_defaults = cold.__defaults__ or ()
        live_defaults = initializer.__defaults__ or ()
        if (
            initializer.__code__ != cold.__code__
            or space.get("__match_args__") != baseline.__match_args__
            or len(live_defaults) != len(cold_defaults)
            or any(a is not b for a, b in zip(live_defaults, cold_defaults, strict=True))
            or any(a.cell_contents is not b.cell_contents for a, b in zip(
                initializer.__closure__ or (), cold.__closure__ or (), strict=True,
            ))
            or (initializer.__kwdefaults__ or {}).keys() != (cold.__kwdefaults__ or {}).keys()
            or any(value is not cold.__kwdefaults__[name]
                   for name, value in (initializer.__kwdefaults__ or {}).items())
        ):
            syntax.reject("live dataclass constructor does not match the field layout")
        self.constructor = initializer.__annotations__
        if any(self.fields[name].init and self.constructor.get(name) is not self.annotations[name]
               for name in self.changes):
            syntax.reject("dataclass constructor annotations do not match the live fields")

    def _inputs(self):
        module = vars(self.module)
        builtin_names = module.get("__builtins__", vars(builtins))
        if type(builtin_names) is not dict:
            if builtin_names is not builtins:
                syntax.reject("class annotations require ordinary builtin bindings")
            builtin_names = vars(builtins)
        space = syntax.raw_namespace(self.owner)
        names = ChainMap(space, module, builtin_names)
        # typing.get_type_hints(cls) defaults to module scope first for forward references.
        references = ChainMap(module, space, builtin_names)
        old_types, new_types, previous, candidate = {}, {}, {}, {}
        for name, (before, after) in self.changes.items():
            parsed = tuple(_annotation(node, references if self.deferred else names)
                           for node in (before, after))
            old_types[name], new_types[name] = (
                _resolved_type(value, references) for value in parsed
            )
            previous[name], candidate[name] = (
                tuple(ast.unparse(node) for node in (before, after)) if self.deferred else parsed
            )
        return old_types, new_types, previous, candidate

    def verify(self, *, undo=False, quiescent=True):
        space = syntax.raw_namespace(self.owner)
        valid = (
            vars(self.module).get(self.name) is self.owner
            and space.get("__annotations__") is self.annotations
            and all(read() is cache for read, cache in self.caches)
        )
        if self.fields is not None:
            valid = (
                valid and space.get("__dataclass_fields__") is self.fields
                and space.get("__init__") is self.initializer
                and self.initializer.__annotations__ is self.constructor
                and space.get("__post_init__", MISSING) is self.post_init
                and tuple(self.fields) == tuple(self.field_state)
                and all(self.fields[name] is field and all(
                    a is b for a, b in zip(_field_state(field), state, strict=True)
                ) for name, (field, state) in self.field_state.items())
                and all(a is b for a, b in zip(self.init_state, (
                    self.initializer.__code__, self.initializer.__defaults__,
                    self.initializer.__kwdefaults__,
                ), strict=True))
            )
            if not undo:
                valid = (
                    valid and all(self.fields[name].type is parent
                            and (not self.fields[name].init or self.constructor.get(name) is parent)
                            for name, parent in self.parent.items())
                )
        if not undo:
            valid = valid and all(self.annotations.get(name) is value
                                  for name, value in self.parent.items())
            valid = valid and self._inputs()[:2] == (self.old_types, self.new_types)
        if not valid:
            raise BoxError("binding_mismatch", "class annotation bindings changed after prepare")
        if self.fields is not None and quiescent:
            verify_generated_idle(self.owner, (self.init_state,))

    def snapshot(self):
        return (
            {name: self.annotations.get(name, MISSING) for name in self.changes},
            tuple(cache.get(self.owner, MISSING) for _, cache in self.caches),
        )

    def verify_published(self, values, cached=None):
        self.verify(undo=True, quiescent=False)
        for name, value in values.items():
            if self.annotations.get(name, MISSING) is not value or (
                self.fields is not None and (
                    self.fields[name].type is not value
                    or (self.fields[name].init and self.constructor.get(name, MISSING) is not value)
                )
            ):
                raise BoxError("binding_mismatch", "published class annotation changed")
        expected = (MISSING,) * len(self.caches) if cached is None else cached
        if any(cache.get(self.owner, MISSING) is not value
               for (_, cache), value in zip(self.caches, expected, strict=True)):
            raise BoxError("binding_mismatch", "annotation cache entry changed during settlement")

    def evidence(self):
        return {name: (_type_identity(self.old_types[name]), _type_identity(self.new_types[name]))
                for name in self.changes}

    def writes(self):
        return {
            f"{self.name}.{name}": [
                "class",
                *(["field"] if self.fields is not None else []),
                *(["constructor"] if self.fields is not None and self.fields[name].init else []),
                *(["cache"] if self.caches else []),
            ]
            for name in self.candidate
        }

    def invalidate(self, journal):
        for _, cache in self.caches:
            if self.owner in cache:
                journal.field_before(cache, self.owner, MISSING)



def publish_annotations(updates, journal):
    for update in updates:
        update.verify()
    for update in updates:
        for name, value in update.candidate.items():
            journal.mapping(update.annotations, name, value)
    dataclasses_only = [update for update in updates if update.fields is not None]
    for update in dataclasses_only:
        for name, value in update.candidate.items():
            journal.attr(update.fields[name], "type", value)
    for update in dataclasses_only:
        for name, value in update.candidate.items():
            if update.fields[name].init:
                journal.mapping(update.constructor, name, value)
    # Cache entries may be rebuilt between transactions. Undo invalidates the current entry.
    mark = journal.mark()
    for update in updates:
        update.invalidate(journal)
    journal.checkpoint_only(mark)
