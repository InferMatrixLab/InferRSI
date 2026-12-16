"""Attach non-persistent CPU buffers to already-loaded, enrolled modules."""

from __future__ import annotations

import ast
import gc
import sys
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from weakref import ref

from ..protocol import BoxError
from . import syntax
from .journal import instance_dict
from .repair import _frames, _instances, _mro

_REGISTRIES = ("_buffers", "_parameters", "_modules", "_non_persistent_buffers_set")
_METHODS = ("register_buffer", "__getattr__", "__getattribute__", "__setattr__", "__delattr__")


def verify_buffer_constructor(before, after, rules):
    """Require the cold constructor to append the same registrations that Box will perform."""
    if not (
        isinstance(before, ast.FunctionDef)
        and isinstance(after, ast.FunctionDef)
        and (receivers := before.args.posonlyargs + before.args.args)
        and not any(isinstance(node, ast.Return) for node in ast.walk(before))
    ):
        syntax.reject("buffer attachment needs an existing constructor with a clear tail")
    receiver = receivers[0].arg
    tail = {}
    for name, rule in rules.items():
        source = rule["source"]
        statement = ast.parse(
            f"{receiver}.register_buffer({name!r}, "
            f"{receiver}.{source}.clone(), persistent=False)"
        ).body[0]
        tail[syntax.shape(statement)] = name, rule
    prefix = len(before.body)
    proposed = [syntax.shape(node) for node in after.body[prefix:]]
    if (
        syntax.shape(before.args) != syntax.shape(after.args)
        or syntax.shape(before.returns) != syntax.shape(after.returns)
        or [syntax.shape(node) for node in after.body[:prefix]]
        != [syntax.shape(node) for node in before.body]
        or len(proposed) != len(tail)
        or set(proposed) != tail.keys()
    ):
        syntax.reject("constructor must append only the declared non-persistent buffers")
    return dict(tail[node] for node in proposed)


def _runtime():
    torch = sys.modules.get("torch")
    nn_module = sys.modules.get("torch.nn.modules.module")
    reductions = sys.modules.get("torch.multiprocessing.reductions")
    storage_weak_ref = getattr(reductions, "StorageWeakRef", None)
    dispatch = getattr(torch, "_C", None)
    if (
        torch is None
        or nn_module is None
        or not callable(getattr(storage_weak_ref, "expired", None))
        or not callable(getattr(dispatch, "_len_torch_dispatch_stack", None))
        or not callable(getattr(dispatch, "_len_torch_function_stack", None))
    ):
        syntax.reject("loaded PyTorch cannot verify CPU tensor and storage ownership")
    hooks = getattr(nn_module, "_global_buffer_registration_hooks", None)
    if (
        not syntax.exact_type(hooks, dict, OrderedDict)
        or hooks
    ):
        syntax.reject("buffer registration hooks require restart")
    if (
        dispatch._len_torch_dispatch_stack()
        or dispatch._len_torch_function_stack()
        or torch.is_inference_mode_enabled()
    ):
        syntax.reject("buffer attachment requires ordinary eager tensor dispatch")
    return torch, nn_module.Module, storage_weak_ref


@dataclass(frozen=True)
class _TensorState:
    version: int
    storage_id: int
    data_ptr: int
    nbytes: int
    metadata: tuple


def _tensor_state(tensor):
    storage = tensor.untyped_storage()
    return _TensorState(
        tensor._version,
        storage._cdata,
        storage.data_ptr(),
        storage.nbytes(),
        (
            tensor.device, tensor.dtype, tensor.layout, tuple(tensor.shape),
            tensor.stride(), tensor.storage_offset(), tensor.requires_grad,
        ),
    )


def _input_state(torch, value):
    if (
        type(value) is not torch.Tensor
        or vars(value)
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or value.is_quantized
        or not value.is_contiguous()
        or value.requires_grad
    ):
        syntax.reject("buffer derivation needs an ordinary contiguous CPU tensor")
    try:
        return _tensor_state(value)
    except RuntimeError:
        syntax.reject("buffer derivation cannot verify the input tensor version or storage")


def _content(tensor):
    return sha256(bytes(tensor.untyped_storage())).digest()


def _verify_constructors_idle(kinds):
    try:
        for stack in sys._current_frames().values():
            for frame in _frames(stack):
                code = frame.f_code
                if code.co_name == "__init__" and code.co_argcount:
                    obj = frame.f_locals.get(code.co_varnames[0])
                    if id(type(obj)) in kinds:
                        raise BoxError("unsafe_point", "module constructor has an active frame")
    finally:
        frame = stack = None


@dataclass(frozen=True)
class _Input:
    tensor: ref
    state: _TensorState


@dataclass(frozen=True)
class _Target:
    instance: ref
    buffers: dict
    non_persistent: set
    inputs: dict[str, _Input]


@dataclass(frozen=True)
class _InstalledBuffer:
    target: _Target
    name: str
    tensor: ref
    storage: object
    state: _TensorState
    content: bytes


class BufferRepair:
    """A fixed clone derivation and journaled registrations for one live source class."""

    def __init__(self, owner, namespace, name, rules, root):
        self.owner, self.namespace, self.name, self.root = owner, namespace, name, root
        self.sources = {name: rule["source"] for name, rule in rules.items()}
        self.targets = {}
        self.installed: list[_InstalledBuffer] = []
        torch, module, _ = _runtime()
        for obj in self._live(module).values():
            buffers, non_persistent = self._slots(obj, vacant=True)
            inputs = {}
            for source in set(self.sources.values()):
                value = buffers.get(source)
                snapshot = _input_state(torch, value)
                inputs[source] = _Input(ref(value), snapshot)
            self.targets[id(obj)] = _Target(ref(obj), buffers, non_persistent, inputs)
        if (
            len({id(target.buffers) for target in self.targets.values()}) != len(self.targets)
            or len({id(target.non_persistent) for target in self.targets.values()})
            != len(self.targets)
        ):
            syntax.reject("live modules share buffer registration storage")

    def _live(self, module):
        if (
            self.namespace.get(self.name) is not self.owner
            or type(self.owner) is not type
            or module not in _mro(self.owner)
            or sys.implementation.name != "cpython"
            or not getattr(sys, "_is_gil_enabled", lambda: True)()
        ):
            syntax.reject("cannot prove the complete live module inventory for buffer attachment")
        for name in _METHODS:
            if next(space[name] for space in map(syntax.raw_namespace, _mro(self.owner))
                    if name in space) is not getattr(module, name):
                syntax.reject("custom module registration or attribute behavior requires restart")
        kinds = {id(self.owner)}
        pending = type.__subclasses__(self.owner)
        while pending:
            kind = pending.pop()
            kinds.add(id(kind))
            pending.extend(type.__subclasses__(kind))
        objects = list(_instances(self.root, self.owner))
        owned = {id(obj): obj for obj in objects}
        heap = gc.get_objects()
        try:
            # A freeze predating these Python classes cannot contain their instances.
            if gc.get_freeze_count() and not kinds <= {id(obj) for obj in heap}:
                syntax.reject("a frozen heap can hide live buffer attachment instances")
            if not owned or any(type(obj) is not self.owner for obj in objects) or {
                id(obj) for obj in heap if id(type(obj)) in kinds
            } != owned.keys():
                syntax.reject("buffer attachment needs all live instances without live subclasses")
        finally:
            # Frame inspection must not retain a heap snapshot until the next GC.
            del heap
        _verify_constructors_idle(kinds)
        return owned

    def _slots(self, obj, *, vacant):
        state = instance_dict(obj)
        class_names = set().union(*map(syntax.raw_namespace, _mro(type(obj))))
        if state is None or (class_names & set(_REGISTRIES)) or any(
            name in state for name in _METHODS
        ):
            syntax.reject("buffer attachment needs ordinary initialized nn.Module storage")
        buffers, parameters, modules, non_persistent = (state.get(name) for name in _REGISTRIES)
        if not all(syntax.exact_type(registry, dict, OrderedDict) for registry in (
            buffers, parameters, modules
        )) or type(non_persistent) is not set:
            syntax.reject("buffer attachment needs ordinary initialized nn.Module registries")
        if any(type(key) is not str for registry in (
            state, buffers, parameters, modules, non_persistent
        ) for key in registry):
            syntax.reject("buffer attachment requires ordinary string registry keys")
        for source in self.sources.values():
            if any(source in registry for registry in (state, parameters, modules, class_names)):
                syntax.reject("buffer derivation input is shadowed")
        for name in self.sources:
            conflicts = (state, parameters, modules, class_names)
            if any(name in registry for registry in conflicts) or (
                vacant and (name in buffers or name in non_persistent)
            ):
                syntax.reject("buffer attachment conflicts with an existing slot")
        return buffers, non_persistent

    def _resolve(self, *, vacant):
        torch, module, storage_weak_ref = _runtime()
        instances = self._live(module)
        if instances.keys() != self.targets.keys() or any(
            self.targets[key].instance() is not obj for key, obj in instances.items()
        ):
            syntax.reject("live buffer attachment instances changed since prepare")
        for key, obj in instances.items():
            target = self.targets[key]
            buffers, non_persistent = self._slots(obj, vacant=vacant)
            if buffers is not target.buffers or non_persistent is not target.non_persistent:
                syntax.reject("buffer registries changed since prepare")
            if vacant:
                for source, before in target.inputs.items():
                    value = buffers.get(source)
                    if before.tensor() is not value or _input_state(torch, value) != before.state:
                        syntax.reject("buffer derivation input changed since prepare")
        return torch, storage_weak_ref

    def verify_install(self):
        self._resolve(vacant=True)

    def apply(self, journal):
        torch, storage_weak_ref = self._resolve(vacant=True)
        for target in self.targets.values():
            for name, source in self.sources.items():
                parent = target.buffers[source]
                value = torch.Tensor.clone(parent)
                state = _input_state(torch, value)
                input_storage = target.inputs[source].state.storage_id
                if value._base is not None or state.storage_id == input_storage:
                    syntax.reject("buffer derivation did not allocate independent storage")
                self.installed.append(_InstalledBuffer(
                    target, name, ref(value), storage_weak_ref(value.untyped_storage()),
                    state, _content(value),
                ))
                journal.attach_buffer(target.buffers, target.non_persistent, name, value)

    def verify_attached(self):
        try:
            self._resolve(vacant=False)
            for entry in self.installed:
                value = entry.target.buffers.get(entry.name)
                if (
                    value is None
                    or value is not entry.tensor()
                    or entry.name not in entry.target.non_persistent
                    or _tensor_state(value) != entry.state
                    or _content(value) != entry.content
                ):
                    raise ValueError("attached buffer changed outside the transaction")
        except (BoxError, RuntimeError, ValueError) as exc:
            raise BoxError("in_doubt", "could not verify attached buffer or registration") from exc

    def revert(self, journal):
        for entry in reversed(self.installed):
            journal.detach_buffer(entry.target.buffers, entry.target.non_persistent, entry.name)

    def verify_released(self):
        for entry in self.installed:
            if (
                entry.name in entry.target.buffers or entry.name in entry.target.non_persistent
                or entry.tensor() is not None or not entry.storage.expired()
            ):
                raise BoxError("in_doubt", "retired buffer or its storage still has an owner")

    @property
    def counts(self):
        return {"instances": len(self.targets), "buffer_writes": len(self.installed)}
