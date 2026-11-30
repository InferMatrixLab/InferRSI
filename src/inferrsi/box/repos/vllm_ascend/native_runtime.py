"""Explicit CANN entry bindings for the owned eager partial rotary profile."""

from __future__ import annotations

import _ctypes
import ctypes as C
import os
import platform
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from struct import Struct

from ...protocol import BoxError
from .native_artifact import _ELF_HEADER, NATIVE_OP, NativeCatalog
from .native_rotary import NativeScope

_PTR = C.c_void_p
_I32 = C.c_int32
_I64 = C.c_int64
_U64 = C.c_uint64
_SIZE = C.c_size_t
_OUT = C.POINTER(_PTR)
_ELF_SEGMENT = Struct("<IIQQQQQQ")
_BLOCK = 1024 * 1024
_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


def _status(result, reason, *, code="in_doubt"):
    if result != 0:
        raise BoxError(code, reason)


class _DlInfo(C.Structure):
    _fields_ = (
        ("path", C.c_char_p),
        ("base", _PTR),
        ("symbol", C.c_char_p),
        ("address", _PTR),
    )


class _Resident:
    """Take a reference to a preloaded library without executing a constructor."""

    def __init__(self, path, digest, binary=None):
        self.lib = None
        try:
            self.path = Path(path).resolve(strict=True)
            self.stat = self.path.stat()
            if self.stat.st_size <= 0 or binary is not None and self.stat.st_size != len(binary):
                raise ValueError
            with self.path.open("rb") as stream:
                if not _hashed_file(stream, self.stat, digest):
                    raise ValueError
            self.lib = C.CDLL(str(self.path), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL | os.RTLD_NOW)
            self.digest = digest
            self._verified_mapping = None
        except (OSError, TypeError, ValueError) as exc:
            self.close()
            raise BoxError("restart_required", "pinned native library is not resident") from exc

    def function(self, name, result, *arguments):
        try:
            function = getattr(self.lib, name)
            address = C.cast(function, _PTR).value
            info = _DlInfo()
            dladdr = C.CDLL(None).dladdr
            dladdr.argtypes, dladdr.restype = (_PTR, C.POINTER(_DlInfo)), C.c_int
            if (
                not dladdr(address, C.byref(info))
                or info.address != address
                or info.symbol != name.encode("ascii")
                or Path(os.fsdecode(info.path)).resolve(strict=True) != self.path
                or not self._matches_mapping(info.base, address)
            ):
                raise ValueError
            function.restype, function.argtypes = result, arguments
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise BoxError(
                "binding_mismatch", "native symbol resolved outside the enrolled ELF"
            ) from exc
        return function

    def _matches_mapping(self, base, address):
        if not base:
            return False
        ranges = _mapped_ranges(self.path)
        mapped = next((row for row in ranges if row.executable and row.contains(address)), None)
        if mapped is None or _file_identity(self.path.stat()) != _file_identity(self.stat):
            return False
        key = base, mapped
        if self._verified_mapping == key:
            return True
        actual_device = os.major(self.stat.st_dev), os.minor(self.stat.st_dev)
        matched = (mapped.device, mapped.inode) == (actual_device, self.stat.st_ino)
        if not matched:
            matched = self._matches_backing(mapped)
        if not matched and mapped.inode == self.stat.st_ino:
            # Overlayfs may expose the lower filesystem's dev in /proc/self/maps.
            # Verify that mount, inode, image content and every immutable load segment.
            matched = _is_overlay(self.path, actual_device) and _matches_immutable_segments(
                self.path, self.stat, base, address, ranges, mapped
            )
        if matched:
            self._verified_mapping = key
        return matched

    def _matches_backing(self, mapped):
        path = Path("/proc/self/map_files") / f"{mapped.start:x}-{mapped.end:x}"
        try:
            with path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                backing = (os.major(stat.st_dev), os.minor(stat.st_dev)), stat.st_ino
                return (
                    backing == (mapped.device, mapped.inode)
                    and stat.st_size == self.stat.st_size
                    and _hashed_file(stream, stat, self.digest)
                )
        except OSError:
            return False

    def verify_soname(self, soname):
        alias = None
        try:
            alias = C.CDLL(soname, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL | os.RTLD_NOW)
            if alias._handle != self.lib._handle:
                raise BoxError("conflict", "loaded ACLNN SONAME aliases a different library")
        except OSError as exc:
            raise BoxError("binding_mismatch", "ACLNN SONAME is absent from the loader") from exc
        finally:
            if alias is not None:
                _ctypes.dlclose(alias._handle)

    def close(self):
        if self.lib is not None:
            _ctypes.dlclose(self.lib._handle)
            self.lib = None


def _file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _hashed_file(stream, expected, digest):
    if _file_identity(os.fstat(stream.fileno())) != _file_identity(expected):
        return False
    calculated = sha256()
    for block in iter(lambda: stream.read(_BLOCK), b""):
        calculated.update(block)
    return calculated.hexdigest() == digest and (
        _file_identity(os.fstat(stream.fileno())) == _file_identity(expected)
    )


@dataclass(frozen=True)
class _MappedRange:
    start: int
    end: int
    offset: int
    device: tuple[int, int]
    inode: int
    permissions: str

    @property
    def executable(self):
        return self.permissions == "r-xp"

    def contains(self, address):
        return self.start <= address < self.end


def _mapped_ranges(path):
    ranges = []
    with Path("/proc/self/maps").open(encoding="utf-8") as stream:
        for line in stream:
            parts = line.rstrip("\n").split(maxsplit=5)
            if len(parts) != 6 or parts[5] != str(path):
                continue
            span, flags, offset, device, inode = parts[:5]
            start, end = (int(value, 16) for value in span.split("-"))
            dev = tuple(int(value, 16) for value in device.split(":"))
            ranges.append(_MappedRange(start, end, int(offset, 16), dev, int(inode), flags))
    return ranges


def _is_overlay(path, expected_device):
    mounts = []
    with Path("/proc/self/mountinfo").open(encoding="utf-8") as stream:
        for line in stream:
            before, after = line.split(" - ", 1)
            fields = before.split()
            mountpoint = _MOUNT_ESCAPE.sub(lambda entry: chr(int(entry[1], 8)), fields[4])
            mount = Path(mountpoint)
            if path.is_relative_to(mount):
                dev = tuple(int(value) for value in fields[2].split(":"))
                mounts.append((len(mount.parts), dev, after.split()[0]))
    if not mounts:
        return False
    depth = max(row[0] for row in mounts)
    return {(dev, kind) for size, dev, kind in mounts if size == depth} == {
        (expected_device, "overlay")
    }


def _immutable_segments(stream, file_size):
    header = stream.read(_ELF_HEADER.size)
    if len(header) != _ELF_HEADER.size:
        return []
    ident, kind, _, version, _, phoff, _, _, header_size, stride, count, *_ = _ELF_HEADER.unpack(
        header
    )
    if (
        ident[:7] != b"\x7fELF\x02\x01\x01"
        or kind != 3  # ET_DYN
        or version != 1
        or header_size != _ELF_HEADER.size
        or stride != _ELF_SEGMENT.size
        or not 0 < count <= 8192
        or phoff < header_size
        or phoff + stride * count > file_size
    ):
        return []
    stream.seek(phoff)
    payload = stream.read(stride * count)
    if len(payload) != stride * count:
        return []
    segments = []
    for kind, flags, offset, virtual, _, size, memory_size, _ in _ELF_SEGMENT.iter_unpack(payload):
        if kind != 1 or flags & 2 or not flags & 4 or not size:  # readable, nonwritable PT_LOAD
            continue
        if size > memory_size or offset + size > file_size:
            return []
        segments.append((flags, offset, virtual, size))
    return segments


def _matches_immutable_segments(path, expected, base, symbol, ranges, selected):
    with path.open("rb") as stream:
        if _file_identity(os.fstat(stream.fileno())) != _file_identity(expected):
            return False
        covered_symbol = False
        for flags, offset, virtual, size in _immutable_segments(stream, expected.st_size):
            executable = bool(flags & 1)
            stream.seek(offset)
            address = base + virtual
            limit = address + size
            while address < limit:
                mapping = next((row for row in ranges if row.contains(address)), None)
                permissions = "r-xp" if executable else "r--p"
                if (
                    mapping is None
                    or mapping.permissions != permissions
                    or (mapping.device, mapping.inode) != (selected.device, selected.inode)
                    or mapping.offset + address - mapping.start != stream.tell()
                ):
                    return False
                length = min(limit - address, mapping.end - address, _BLOCK)
                covered_symbol |= (
                    executable and mapping == selected and address <= symbol < address + length
                )
                if stream.read(length) != C.string_at(address, length):
                    return False
                address += length
        return covered_symbol and (
            _file_identity(os.fstat(stream.fileno())) == _file_identity(expected)
        )


@dataclass(frozen=True)
class ACLNNRegistration:
    """Resident operator library recorded by the owner's immutable launch profile."""

    path: str
    manifest_sha256: str
    op_type: str


class CannRotaryRuntime:
    """Uses an initialized TorchNPU worker's context and current stream.

    ACLNN selectors use only startup-resident, uniquely registered OpTypes. Only
    direct Ascend C device binary handles are installed or unloaded in a transition.
    """

    def __init__(
        self,
        catalog: NativeCatalog,
        *,
        runtime_path,
        soc_runtime_path=None,
        opapi=None,
        registrations=(),
        existing_op_types=(),
        image_sha256,
        rank,
        device,
    ):
        self.abi = catalog.abi
        if (
            platform.system() != "Linux"
            or platform.machine() not in {"aarch64", "arm64"}
            or self.abi.host_machine != 183  # EM_AARCH64
            or image_sha256 != self.abi.image_sha256
            or type(rank) is not int
            or type(device) is not int
            or min(rank, device) < 0
        ):
            raise BoxError("restart_required", "worker differs from the registered Linux image")
        import torch
        import torch_npu

        self.torch = torch
        self.torch_npu = torch_npu
        self.rank, self.device = rank, device
        self.resident = []
        self.aclnn = {}
        self.active_binaries = {}
        self.active_aclnn = set()
        self.uncertain_binaries = []
        self.approved = {item.manifest_sha256: item for item in catalog.entries()}
        try:
            rt = self._resident(runtime_path, self.abi.runtime_sha256)
            self.get_device = rt.function("aclrtGetDevice", _I32, C.POINTER(_I32))
            self.get_context = rt.function("aclrtGetCurrentContext", _I32, _OUT)
            self.sync = rt.function("aclrtSynchronizeStream", _I32, _PTR)
            soc_runtime = (
                rt
                if soc_runtime_path is None and self.abi.soc_runtime_sha256 == rt.digest
                else self._resident(soc_runtime_path, self.abi.soc_runtime_sha256)
            )
            self._verify_environment(rt, soc_runtime)
            entries = catalog.entries()
            if any(item.route == "ascendc" for item in entries):
                self.load_binary = rt.function(
                    "aclrtBinaryLoadFromData", _I32, _PTR, _SIZE, _PTR, _OUT
                )
                self.get_function = rt.function(
                    "aclrtBinaryGetFunction", _I32, _PTR, C.c_char_p, _OUT
                )
                self.unload_binary = rt.function("aclrtBinaryUnLoad", _I32, _PTR)
                self.launch = rt.function(
                    "aclrtLaunchKernelWithHostArgs",
                    _I32,
                    _PTR,
                    C.c_uint32,
                    _PTR,
                    _PTR,
                    _PTR,
                    _SIZE,
                    _PTR,
                    _SIZE,
                )
            aclnn = [item for item in entries if item.route == "aclnn"]
            self._enroll_aclnn(rt, opapi, registrations, existing_op_types, aclnn)
            self.startup_scope = self.scope()
        except BaseException:
            self.close()
            raise

    def _resident(self, path, digest, binary=None):
        library = _Resident(path, digest, binary)
        self.resident.append(library)
        return library

    def _verify_environment(self, rt, soc_runtime):
        version = rt.function("aclrtGetVersion", _I32, *([C.POINTER(_I32)] * 3))
        numbers = [_I32() for _ in range(3)]
        _status(
            version(*(C.byref(value) for value in numbers)),
            "could not read the loaded runtime version",
            code="restart_required",
        )
        actual = ".".join(str(value.value) for value in numbers)
        soc = soc_runtime.function("aclrtGetSocName", C.c_char_p)()
        if actual != self.abi.runtime_version or soc != self.abi.soc.encode("ascii"):
            raise BoxError("restart_required", "runtime CANN ABI or actual device SoC differs")

    def _enroll_aclnn(self, rt, opapi, registrations, existing, artifacts):
        registered = {item.manifest_sha256: item for item in registrations}
        if len(registered) != len(registrations) or registered.keys() != {
            item.manifest_sha256 for item in artifacts
        }:
            raise BoxError("restart_required", "ACLNN catalog needs exact resident registrations")
        if not artifacts:
            return
        if opapi is None or self.abi.aclnn_meta_sha256 is None:
            raise BoxError(
                "restart_required", "ACLNN descriptor API has no pinned resident library"
            )
        op_types = {NATIVE_OP, *existing}
        meta = self._resident(opapi, self.abi.aclnn_meta_sha256)
        self.descriptors = _ACLNNDescriptors(meta, rt)
        for item in artifacts:
            registration = registered[item.manifest_sha256]
            if registration.op_type != item.op_type or item.op_type in op_types:
                raise BoxError("conflict", "ACLNN OpType identification conflicts with startup")
            op_types.add(item.op_type)
            lib = self._resident(registration.path, item.binary_sha256, item.binary)
            lib.verify_soname(item.soname)
            prepare = lib.function(
                item.workspace,
                _I32,
                _PTR,
                _PTR,
                _PTR,
                _I64,
                _PTR,
                C.c_bool,
                C.POINTER(_U64),
                _OUT,
            )
            execute = lib.function(item.entry, _I32, _PTR, _U64, _PTR, _PTR)
            self.aclnn[item.manifest_sha256] = prepare, execute

    def scope(self):
        npu = self.torch.npu
        if npu.is_current_stream_capturing():
            raise BoxError("restart_required", "native rotary cannot enter graph capture")
        device = _I32()
        context = _PTR()
        _status(self.get_device(C.byref(device)), "could not read the current CANN device")
        _status(self.get_context(C.byref(context)), "could not read the current CANN context")
        stream = npu.current_stream().npu_stream
        if (
            npu.current_device() != self.device
            or device.value != self.device
            or not context.value
            or type(stream) is not int
            or stream <= 0
        ):
            raise BoxError(
                "restart_required", "current CANN device, context or stream is not enrolled"
            )
        return NativeScope(self.rank, self.device, context.value, stream)

    def nd_format(self, tensor):
        # ACL_FORMAT_ND. Physical storage format can differ from Torch contiguity.
        return self.torch_npu.get_npu_format(tensor) == 2

    def drain(self, scope):
        if self.scope() != scope:
            raise BoxError("in_doubt", "cannot drain a context or stream owned by another scope")
        # TorchNPU's stream synchronization drains its host task queue before ACL
        # synchronization. Synchronize the very same ACL stream for direct launches.
        self.torch.npu.current_stream().synchronize()
        _status(self.sync(scope.stream), "native stream synchronization failed")
        if self.scope() != scope:
            raise BoxError("in_doubt", "owner changed during native stream synchronization")

    def acquire(self, artifact, scope):
        if self.approved.get(artifact.manifest_sha256) is not artifact:
            raise BoxError("binding_mismatch", "native acquisition bypassed the pinned catalog")
        if self.scope() != scope or self.startup_scope != scope:
            raise BoxError("in_doubt", "cannot acquire a native entry outside its scope")
        if artifact.route == "aclnn":
            pair = self.aclnn.get(artifact.manifest_sha256)
            if pair is None:
                raise BoxError("restart_required", "ACLNN symbols are outside startup enrollment")
            if any(handle.pair is pair for handle in self.active_aclnn):
                raise BoxError("conflict", "ACLNN selector is already leased")
            handle = _ACLNNEntry(self, pair, scope)
            self.active_aclnn.add(handle)
            return handle
        return _DirectEntry(self, artifact, scope)

    def close(self):
        if self.active_binaries or self.uncertain_binaries or self.active_aclnn:
            raise BoxError("in_doubt", "owned native resources require verified release")
        while self.resident:
            self.resident.pop().close()
        self.aclnn.clear()
        return True


class _DirectEntry:
    def __init__(self, runtime, artifact, scope):
        self.runtime, self.scope = runtime, scope
        self.artifact = artifact
        self.data = C.create_string_buffer(artifact.binary)
        self.binary, self.function = _PTR(), _PTR()
        self.inflight = None
        runtime.uncertain_binaries.append(self)
        _status(
            runtime.load_binary(self.data, len(artifact.binary), None, C.byref(self.binary)),
            "ACLRT device binary load may have modified the context",
        )
        if not self.binary.value or self.binary.value in runtime.active_binaries:
            raise BoxError("in_doubt", "ACLRT returned an empty or shared device binary handle")
        runtime.uncertain_binaries.remove(self)
        runtime.active_binaries[self.binary.value] = self
        result = runtime.get_function(
            self.binary, artifact.entry.encode("ascii"), C.byref(self.function)
        )
        if result != 0 or not self.function.value:
            self.release(scope)
            raise BoxError("binding_mismatch", "ACLRT did not resolve the enrolled device entry")
        if any(
            other is not self and other.function.value == self.function.value
            for other in runtime.active_binaries.values()
        ):
            raise BoxError("in_doubt", "ACLRT returned a shared device function handle")

    def verify(self, scope):
        if (
            self.runtime.scope() != scope
            or self.scope != scope
            or not self.function.value
            or self.runtime.active_binaries.get(self.binary.value) is not self
        ):
            raise BoxError("in_doubt", "device binary ownership is not verifiable")

    def invoke(self, call, scope):
        self.verify(scope)
        torch = self.runtime.torch
        marker = torch.full((1,), -1, dtype=torch.int32, device=call.x.device)
        self.runtime.drain(scope)
        arguments = (_U64 * 16)(
            call.work.data_ptr(),
            call.cos.data_ptr(),
            call.sin.data_ptr(),
            marker.data_ptr(),
            *call.work.shape,
            *call.cos.shape[:3],
            call.start,
            call.end,
            int(call.inverse),
            call.acl_dtype,
            call.acl_rope_dtype,
        )
        # Keep the marker and launch arguments alive until accelerator work is drained.
        self.inflight = marker, arguments, call
        _status(
            self.runtime.launch(
                self.function, 1, scope.stream, None, arguments, C.sizeof(arguments), None, 0
            ),
            "ACLRT device entry launch failed",
        )
        self.runtime.drain(scope)
        value = marker.item()
        self.inflight = None
        if value != self.artifact.device_marker:
            raise BoxError("binding_mismatch", "native device marker did not match the active ELF")
        return value

    def release(self, scope):
        if self.runtime.scope() != scope or scope != self.scope:
            raise BoxError("in_doubt", "device binary cannot be released outside its owner scope")
        self.runtime.drain(scope)
        pointer = self.binary.value
        if self.runtime.active_binaries.get(pointer) is not self:
            raise BoxError("in_doubt", "device binary is absent from the owner's ledger")
        _status(self.runtime.unload_binary(self.binary), "ACLRT device binary unload failed")
        del self.runtime.active_binaries[pointer]
        self.binary, self.function, self.data, self.inflight = _PTR(), _PTR(), None, None
        return True


class _ACLNNDescriptors:
    def __init__(self, meta, rt):
        self.tensor = meta.function(
            "aclCreateTensor",
            _PTR,
            C.POINTER(_I64),
            _U64,
            _I32,
            C.POINTER(_I64),
            _I64,
            _I32,
            C.POINTER(_I64),
            _U64,
            _PTR,
        )
        self.destroy_tensor = meta.function("aclDestroyTensor", _I32, _PTR)
        self.array = meta.function("aclCreateIntArray", _PTR, C.POINTER(_I64), _U64)
        self.destroy_array = meta.function("aclDestroyIntArray", _I32, _PTR)
        self.allocate = rt.function("aclrtMalloc", _I32, _OUT, _SIZE, _I32)
        self.free = rt.function("aclrtFree", _I32, _PTR)

    def descriptor(self, tensor, dtype):
        dimensions = (_I64 * tensor.ndim)(*tensor.shape)
        stride = (_I64 * tensor.ndim)(*tensor.stride())
        storage = tensor.untyped_storage()
        storage_dims = (_I64 * 1)(storage.nbytes() // tensor.element_size())
        native = self.tensor(
            dimensions,
            tensor.ndim,
            dtype,
            stride,
            tensor.storage_offset(),
            0,  # ACL_FORMAT_NCHW is the upstream 4D base-format descriptor.
            storage_dims,
            1,
            storage.data_ptr(),
        )
        return native, (dimensions, stride, storage_dims, storage)

    def invoke(self, pair, call, scope, runtime, retained):
        prepare, execute = pair
        workspace, size, executor = _PTR(), _U64(), _PTR()
        handles = []
        retained.append((call, workspace, executor, handles))
        can_release = True
        failed = None
        try:
            for tensor, dtype in zip(
                (call.work, call.cos, call.sin),
                (call.acl_dtype, call.acl_rope_dtype, call.acl_rope_dtype),
            ):
                handle, references = self.descriptor(tensor, dtype)
                if not handle:
                    raise BoxError("binding_mismatch", "ACLNN could not construct the tensor view")
                handles.append((self.destroy_tensor, handle, references))
            dimensions = (_I64 * 2)(call.start, call.end)
            bounds = self.array(dimensions, 2)
            if not bounds:
                raise BoxError("binding_mismatch", "ACLNN could not construct the partial slice")
            handles.append((self.destroy_array, bounds, dimensions))
            can_release = False
            status = prepare(
                *(row[1] for row in handles[:3]),
                1,
                bounds,
                call.inverse,
                C.byref(size),
                C.byref(executor),
            )
            if status != 0 and not executor.value:
                can_release = True
                raise BoxError("binding_mismatch", "ACLNN rejected the rotary descriptor")
            if status != 0 or not executor.value:
                raise BoxError("in_doubt", "ACLNN executor ownership was not established")
            if size.value:
                _status(
                    self.allocate(C.byref(workspace), size, 0),
                    "ACLNN executor cannot be retired after workspace allocation failure",
                )
                if not workspace.value:
                    raise BoxError("in_doubt", "ACLNN workspace allocation returned a null pointer")
            # The normal two-phase API consumes its non-repeatable executor on success.
            status = execute(workspace, size, executor, scope.stream)
            runtime.drain(scope)
            _status(status, "ACLNN did not prove that its executor was consumed")
            can_release = True
        except BaseException as exc:
            failed = exc
        if can_release:
            statuses = [self.free(workspace)] if workspace.value else []
            statuses.extend(destroy(handle) for destroy, handle, _ in reversed(handles))
            if any(status != 0 for status in statuses):
                raise BoxError("in_doubt", "ACLNN workspace or descriptor cleanup failed")
            retained.pop()
        if failed is not None:
            raise failed


class _ACLNNEntry:
    def __init__(self, runtime, pair, scope):
        self.runtime, self.pair, self.scope = runtime, pair, scope
        self.retained = []

    def verify(self, scope):
        if (
            self.pair is None
            or self.scope != scope
            or self.runtime.scope() != scope
            or self.retained
            or self not in self.runtime.active_aclnn
        ):
            raise BoxError("in_doubt", "ACLNN selection did not prove owned resources")

    def invoke(self, call, scope):
        self.verify(scope)
        self.runtime.drain(scope)
        self.runtime.descriptors.invoke(self.pair, call, scope, self.runtime, self.retained)

    def release(self, scope):
        self.verify(scope)
        self.runtime.drain(scope)
        self.runtime.active_aclnn.remove(self)
        self.pair = None
        return True
