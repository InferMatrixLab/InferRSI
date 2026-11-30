"""Owned eager transaction for the fixed A5 partial rotary adaptor."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from os import getpid
from pathlib import Path
from threading import Lock, RLock, get_ident
from time import monotonic
from types import FunctionType
from uuid import uuid4

from ...kernel.swap import _code, _compile, _node, _parse
from ...protocol import BoxError, Identity, identifier
from .native_artifact import NATIVE_TARGET, NativeArtifact, NativeCatalog

_MODULE, _CLASS, _METHOD = NATIVE_TARGET.rsplit(".", 2)
_ORIGINAL = object()
_ENROLLMENT_LOCK = Lock()
_DTYPES = {
    "torch.float32": (0, 4),
    "torch.float16": (1, 2),
    "torch.bfloat16": (27, 2),
}


@dataclass(frozen=True)
class NativeScope:
    rank: int
    device: int
    context: int
    stream: int


@dataclass(frozen=True)
class RotaryCall:
    x: object
    work: object
    cos: object
    sin: object
    start: int
    end: int
    inverse: bool
    acl_dtype: int
    acl_rope_dtype: int

    @classmethod
    def adapt(cls, x, cos, sin, *, start, end, inverse, scope, nd_format):
        if (
            x.ndim not in {2, 3, 4}
            or cos.ndim != 4
            or sin.ndim != 4
            or type(start) is not int
            or type(end) is not int
            or type(inverse) is not bool
            or not 0 <= start < end <= x.shape[-1] <= 1024
            or x.shape[-1] % 2
            or (end - start) % 2
            or tuple(cos.shape) != tuple(sin.shape)
            or cos.shape[-1] != end - start
        ):
            raise BoxError("restart_required", "tensor rank or slice is outside the rotary ABI")
        dtype, rope_dtype = str(x.dtype), str(cos.dtype)
        if (
            dtype not in _DTYPES
            or rope_dtype not in (dtype, "torch.float32")
            or sin.dtype != cos.dtype
        ):
            raise BoxError("restart_required", "tensor dtype is outside the rotary ABI")
        for tensor in (x, cos, sin):
            if (
                tensor.device.type != "npu"
                or tensor.device.index != scope.device
                or not all(type(size) is int and size > 0 for size in tensor.shape)
                or not tensor.is_contiguous()
                or not nd_format(tensor)
                or not 0 < tensor.data_ptr() < 2**64
            ):
                raise BoxError(
                    "restart_required", "tensor is outside the enrolled ND device layout"
                )
        # Repeat the exact upstream view operations. The native output is still x.
        work = x.unsqueeze(-2) if x.ndim == 2 else x
        work = work.unsqueeze(1) if work.ndim == 3 else work
        expected_shape = (
            (x.shape[0], 1, 1, x.shape[1])
            if x.ndim == 2
            else (x.shape[0], 1, *x.shape[1:])
            if x.ndim == 3
            else tuple(x.shape)
        )
        if (
            tuple(work.shape) != expected_shape
            or work.data_ptr() != x.data_ptr()
            or work.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            or work.storage_offset() != x.storage_offset()
            or work.device != x.device
            or work.dtype != x.dtype
            or not work.is_contiguous()
            or not nd_format(work)
        ):
            raise BoxError("binding_mismatch", "adaptor did not retain the in-place destination")
        if any(value not in (1, bound) for value, bound in zip(cos.shape[:3], work.shape[:3])):
            raise BoxError(
                "restart_required", "rotary inputs have an incompatible broadcast layout"
            )
        # Writable/read-only overlap makes the direct and ACLNN variants order dependent.
        x_end = x.data_ptr() + x.numel() * _DTYPES[dtype][1]
        for table in (cos, sin):
            table_end = table.data_ptr() + table.numel() * _DTYPES[rope_dtype][1]
            if x.data_ptr() < table_end and table.data_ptr() < x_end:
                raise BoxError("restart_required", "rotary table aliases the writable destination")
        return cls(
            x, work, cos, sin, start, end, inverse, _DTYPES[dtype][0], _DTYPES[rope_dtype][0]
        )


class _A5Binding:
    def __init__(self, module, source_root, expected_source, dispatch):
        self.module = module
        self.path = (
            Path(source_root).resolve(strict=True).joinpath(*_MODULE.split(".")).with_suffix(".py")
        )
        self.source = expected_source
        self._verify_source()
        self.base = getattr(module, _CLASS, None)
        self.a5 = getattr(module, "A5DeviceAdaptor", None)
        self.static = vars(self.base).get(_METHOD) if isinstance(self.base, type) else None
        if (
            not isinstance(self.a5, type)
            or self.base not in self.a5.__bases__
            or not isinstance(self.static, staticmethod)
            or not isinstance(self.static.__func__, FunctionType)
            or self.static.__func__.__globals__ is not vars(module)
            or _METHOD in vars(self.a5)
        ):
            raise BoxError("binding_mismatch", "A5 did not inherit the original static adaptor")
        self.original = self.static.__func__
        code = self.original.__code__
        filename = code.co_filename
        source = self.path.read_text(encoding="utf-8")
        ast = _parse(source, filename)
        if (
            Path(filename).resolve(strict=True) != self.path
            or code != _code(_compile(ast, filename), _node(ast, f"{_CLASS}.{_METHOD}"))
            or self.original.__defaults__ is not None
            or self.original.__kwdefaults__ != {"inverse": False}
        ):
            raise BoxError(
                "binding_mismatch", "loaded rotary adaptor differs from the enrolled source"
            )
        self.code = code
        self.profile = self.module.get_current_hardware_profile
        self.adaptor = self.module.get_device_adaptor
        self.capability = self.module.HardwareCapability
        self.torch = getattr(self.module, "torch", None)

        def call(x, cos, sin, *, start, end, inverse=False):
            return dispatch(x, cos, sin, start=start, end=end, inverse=inverse)

        self.replacement = staticmethod(call)
        self.selected = _ORIGINAL
        self.verify()

    def _verify_source(self):
        try:
            if (
                self.module is not sys.modules.get(_MODULE)
                or Path(self.module.__file__).resolve(strict=True) != self.path
                or Path(self.module.__spec__.origin).resolve(strict=True) != self.path
                or sha256(self.path.read_bytes()).hexdigest() != self.source
            ):
                raise ValueError
        except (AttributeError, OSError, TypeError, UnicodeError, ValueError) as exc:
            raise BoxError(
                "binding_mismatch", "rotary adaptor source differs from enrollment"
            ) from exc

    def verify(self):
        self._verify_source()
        expected = self.static if self.selected is _ORIGINAL else self.replacement
        if (
            getattr(self.module, _CLASS) is not self.base
            or self.module.A5DeviceAdaptor is not self.a5
            or self.module.DeviceOperator is not self.a5
            or self.module.get_current_hardware_profile is not self.profile
            or self.module.get_device_adaptor is not self.adaptor
            or self.module.HardwareCapability is not self.capability
            or getattr(self.module, "torch", None) is not self.torch
            or self.adaptor() is not self.a5
            or vars(self.base).get(_METHOD) is not self.static
            or self.original.__code__ is not self.code
            or self.original.__kwdefaults__ != {"inverse": False}
            or vars(self.a5).get(_METHOD) is not (None if self.selected is _ORIGINAL else expected)
            or getattr(self.a5, _METHOD) is not expected.__func__
            or not self.profile().supports(self.capability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN)
        ):
            raise BoxError(
                "binding_mismatch", "effective A5 rotary caller or negate_sin path changed"
            )

    def select(self, selected):
        self.verify()
        if self.selected is _ORIGINAL and selected is not _ORIGINAL:
            setattr(self.a5, _METHOD, self.replacement)
        elif self.selected is not _ORIGINAL and selected is _ORIGINAL:
            delattr(self.a5, _METHOD)
        self.selected = selected
        self.verify()


@dataclass(frozen=True)
class _Entry:
    artifact: NativeArtifact
    handle: object
    id: str


class NativeRotary:
    """A private rank owner with one registration and one admission boundary.

    The runtime supplies scope, drain, format, load, and explicit handle cleanup.
    Only a dedicated eager worker that owns all its requests may enroll.
    """

    def __init__(
        self,
        module,
        source_root,
        expected_source,
        catalog: NativeCatalog,
        runtime,
        identity: Identity,
        *,
        graph_scope,
        probe,
    ):
        if graph_scope != "owned-eager":
            raise BoxError("restart_required", "native rotary has no enrolled ACLGraph ownership")
        if (
            not isinstance(identity, Identity)
            or identity.generation != 0
            or runtime.abi != catalog.abi
            or not callable(probe)
        ):
            raise BoxError("restart_required", "native owner does not match startup enrollment")
        # Defend against a second owner enrolling while the first still serves the original.
        self._lock = RLock()
        self._thread = get_ident()
        self._pid = getpid()
        self._catalog = catalog
        self._runtime = runtime
        self._startup = runtime.scope()
        if (
            not isinstance(self._startup, NativeScope)
            or any(type(value) is not int or value < 0 for value in asdict(self._startup).values())
            or not self._startup.context
            or not self._startup.stream
        ):
            raise BoxError("restart_required", "native owner did not enroll a concrete rank stream")
        self._identity = Identity.parse(asdict(identity))
        self._entry: _Entry | object = _ORIGINAL
        self._resources: list[_Entry] = []
        self._call = None
        self._dispatched = False
        self._probe = probe
        self._inside_probe = False
        self._receipt = None
        self._launches = 0
        self._seen_activations = {identity.activation_id}
        self._state = "ready"
        with _ENROLLMENT_LOCK:
            if getattr(module, "_inferrsi_native_rotary_owner", None) is not None:
                raise BoxError("conflict", "rotary adaptor already belongs to an owner")
            self._binding = _A5Binding(module, source_root, expected_source, self._dispatch)
            module._inferrsi_native_rotary_owner = self

    @property
    def identity(self):
        return self._identity

    @property
    def last_receipt(self):
        return None if self._receipt is None else dict(self._receipt)

    def _scope(self):
        if (
            getpid() != self._pid
            or get_ident() != self._thread
            or self._state in {"isolated", "closed"}
        ):
            raise BoxError("restart_required", "native caller is outside the enrolled owner")
        if getattr(self._binding.module, "_inferrsi_native_rotary_owner", None) is not self:
            self._isolate("native owner enrollment changed")
        try:
            scope = self._runtime.scope()
        except BoxError as exc:
            if exc.code == "in_doubt":
                self._isolate("owner could not observe its enrolled rank stream")
            raise
        if (scope.rank, scope.device, scope.context) != (
            self._startup.rank,
            self._startup.device,
            self._startup.context,
        ):
            self._isolate("native rank, device or context changed")
        if scope.stream != self._startup.stream:
            raise BoxError(
                "restart_required", "current stream is outside the enrolled native scope"
            )
        return scope

    def _verify_binding(self):
        try:
            self._binding.verify()
        except Exception:
            self._isolate("the enrolled native callable or its source changed")

    def _isolate(self, reason):
        self._state = "isolated"
        self._receipt = None
        raise BoxError("in_doubt", reason)

    def invoke(self, x, cos, sin, *, start, end, inverse=False):
        """Call the enrolled upstream adaptor with the original argument identities."""
        with self._lock:
            if self._call is not None or (self._state != "ready" and not self._inside_probe):
                raise BoxError("unsafe_point", "native rotary admission is closed")
            self._receipt = None
            scope = self._scope()
            self._verify_binding()
            call = RotaryCall.adapt(
                x,
                cos,
                sin,
                start=start,
                end=end,
                inverse=inverse,
                scope=scope,
                nd_format=self._runtime.nd_format,
            )
            self._call = call, scope, uuid4().hex
            self._dispatched = False
            try:
                if self._entry is _ORIGINAL:
                    self._runtime.drain(scope)
                result = self._binding.a5.apply_partial_rotary_inplace(
                    x,
                    cos,
                    sin,
                    start=start,
                    end=end,
                    inverse=inverse,
                )
                if result is not x or self._scope() != scope:
                    self._isolate("native call did not preserve its output alias or stream")
                self._verify_binding()
                if self._entry is _ORIGINAL:
                    self._runtime.drain(scope)
                    self._record(scope)
                return x
            except BaseException as exc:
                self._receipt = None
                if self._entry is _ORIGINAL:
                    try:
                        self._runtime.drain(scope)
                    except BaseException:
                        self._isolate("original rotary call did not prove stream settlement")
                    if isinstance(exc, BoxError) and exc.code == "in_doubt":
                        self._isolate("original rotary call has unknown native effects")
                raise
            finally:
                self._call = None

    def _dispatch(self, x, cos, sin, *, start, end, inverse):
        if getpid() != self._pid or get_ident() != self._thread or self._call is None:
            raise BoxError("restart_required", "native rotary caller is outside its owned request")
        call, scope, _ = self._call
        if (
            self._dispatched
            or x is not call.x
            or cos is not call.cos
            or sin is not call.sin
            or (start, end, inverse) != (call.start, call.end, call.inverse)
            or self._entry is _ORIGINAL
        ):
            self._isolate("native dispatch does not match the admitted rotary arguments")
        self._dispatched = True
        try:
            marker = self._entry.handle.invoke(call, scope)
            self._runtime.drain(scope)
            self._entry.handle.verify(scope)
            expected_marker = self._entry.artifact.device_marker
            if type(marker) is not type(expected_marker) or marker != expected_marker:
                raise BoxError("binding_mismatch", "native launch marker differs from enrollment")
        except BaseException as exc:
            # A failed submission may already have written x. Rollback never retries that input.
            try:
                self._runtime.drain(scope)
                self._entry.handle.verify(scope)
            except BaseException:
                self._isolate("native submission could not be drained and verified")
            if isinstance(exc, BoxError) and exc.code == "in_doubt":
                self._isolate("native dispatch resources have unknown ownership")
            if self._state == "ready":
                self._isolate("active native submission failed")
            raise
        self._record(scope, marker=marker)
        return x

    def _record(self, scope, *, marker=None):
        self._launches += 1
        active = self._entry
        self._receipt = {
            "target": NATIVE_TARGET,
            "request_id": self._call[2],
            "version": None if active is _ORIGINAL else active.artifact.version,
            "entry": None if active is _ORIGINAL else active.artifact.entry,
            "device_marker": marker,
            "manifest_sha256": None if active is _ORIGINAL else active.artifact.manifest_sha256,
            "binary_sha256": None if active is _ORIGINAL else active.artifact.binary_sha256,
            "route": "original" if active is _ORIGINAL else active.artifact.route,
            "binding_id": None if active is _ORIGINAL else active.id,
            **asdict(self._identity),
            "adaptor_source_sha256": self._binding.source,
            "rank": scope.rank,
            "device": scope.device,
            "completed_calls": self._launches,
        }

    def _check(self):
        before = self._launches
        self._inside_probe = True
        try:
            active = self._entry
            version = None if active is _ORIGINAL else active.artifact.version
            if (
                self._probe(version, self.invoke) is not True
                or self._launches <= before
                or self._receipt is None
                or self._receipt["version"] != version
                or self._receipt["activation_id"] != self._identity.activation_id
            ):
                raise BoxError(
                    "binding_mismatch", "native probe did not verify the selected callable"
                )
        finally:
            self._inside_probe = False

    def _release(self, entry, scope):
        if entry is not _ORIGINAL:
            if entry.handle.release(scope) is not True:
                self._isolate("native entry did not acknowledge release")
            self._resources.remove(entry)

    def _select(self, entry):
        try:
            self._binding.select(entry)
        except Exception:
            self._isolate("native selector did not verify its effective callable")
        self._entry = entry
        self._receipt = None

    def transition(self, expected, activation_id, version, deadline):
        """Drain, select, run the owner probe, then release the predecessor.

        An activation ID is never reused after a prepared attempt. A returned rollback
        proves the previous entry and owner probe after releasing the failed candidate.
        An ambiguous native load, drain, or release quarantines the rank.
        """
        with self._lock:
            if self._state != "ready" or self._call is not None:
                raise BoxError("unsafe_point", "native owner cannot stage a transition")
            if expected != self._identity:
                raise BoxError("stale_instance", "native activation precondition changed")
            if identifier(activation_id) in self._seen_activations:
                raise BoxError("conflict", "native activation ID was already used")
            if type(deadline) not in {int, float} or not monotonic() < deadline < float("inf"):
                raise BoxError("deadline_exceeded", "native transition deadline expired")
            artifact = None if version is None else self._catalog.artifact(version)
            old = self._entry
            if (old is _ORIGINAL and artifact is None) or (
                old is not _ORIGINAL and artifact is old.artifact
            ):
                raise BoxError("no_change", "native version is already selected")
            scope = self._scope()
            self._verify_binding()
            self._state = "transition"
            self._seen_activations.add(activation_id)
            candidate = _ORIGINAL
            try:
                self._runtime.drain(scope)
            except BaseException:
                self._isolate("could not drain the previous native activation")
            try:
                if artifact is not None:
                    try:
                        handle = self._runtime.acquire(artifact, scope)
                    except BoxError as exc:
                        if exc.code not in {"binding_mismatch", "restart_required", "conflict"}:
                            self._isolate("native acquisition did not certify safe failure")
                        raise
                    except BaseException:
                        self._isolate("native acquisition raised without a cleanup receipt")
                    candidate = _Entry(artifact, handle, uuid4().hex)
                    self._resources.append(candidate)
                    handle.verify(scope)
                if monotonic() >= deadline:
                    raise BoxError("deadline_exceeded", "native transition expired during staging")
                self._select(candidate)
                self._identity = replace(
                    self._identity,
                    generation=self._identity.generation + 1,
                    activation_id=activation_id,
                )
                self._check()
                if self._scope() != scope or monotonic() >= deadline:
                    raise BoxError(
                        "deadline_exceeded", "native transition expired during verification"
                    )
            except BaseException as exc:
                if (
                    self._state == "isolated"
                    or isinstance(exc, BoxError)
                    and exc.code == "in_doubt"
                ):
                    self._isolate("native transition did not prove its resource ownership")
                try:
                    self._runtime.drain(scope)
                    self._select(old)
                    self._release(candidate, scope)
                    self._identity = replace(
                        expected, generation=expected.generation + 1, activation_id=activation_id
                    )
                    self._check()
                    if self._scope() != scope or monotonic() >= deadline:
                        self._isolate("native rollback exceeded its scope or deadline")
                    self._state = "ready"
                except BaseException:
                    self._isolate(
                        "native rollback did not verify callable and resource restoration"
                    )
                if not isinstance(exc, Exception):
                    raise
                return {
                    "code": "rolled_back",
                    "proof": self.last_receipt,
                    "released_version": None
                    if candidate is _ORIGINAL
                    else candidate.artifact.version,
                }
            try:
                self._release(old, scope)
            except BaseException:
                self._isolate("predecessor native handle could not be released")
            if monotonic() >= deadline:
                self._isolate("native predecessor release completed after the deadline")
            self._state = "ready"
            return {
                "code": "ok",
                "proof": self.last_receipt,
                "released_version": None if old is _ORIGINAL else old.artifact.version,
            }

    def close(self):
        with self._lock:
            if self._state == "closed":
                return
            if self._state != "ready" or self._entry is not _ORIGINAL or self._resources:
                raise BoxError(
                    "in_doubt", "native owner requires verified restore or process cleanup"
                )
            self._scope()
            self._verify_binding()
            try:
                if self._runtime.close() is not True:
                    raise ValueError("native runtime did not acknowledge close")
            except BaseException:
                self._isolate("native owner shutdown could not prove resource cleanup")
            with _ENROLLMENT_LOCK:
                del self._binding.module._inferrsi_native_rotary_owner
            self._state = "closed"
