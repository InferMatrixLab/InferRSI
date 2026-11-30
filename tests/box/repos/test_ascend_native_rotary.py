"""CPU checks of the native rotary artifact, call adapter and ownership boundary."""

import ctypes as C
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from math import prod
from time import monotonic
from types import SimpleNamespace

import pytest

from inferrsi.box.protocol import BoxError, Identity, encode, source_hash
from inferrsi.box.repos.vllm_ascend.native_artifact import (
    ACLNN_ABI,
    ASCENDC_ABI,
    NATIVE_CONTRACT,
    NATIVE_TARGET,
    NativeABI,
    NativeCatalog,
)
from inferrsi.box.repos.vllm_ascend.native_rotary import NativeRotary, NativeScope, RotaryCall
from inferrsi.box.repos.vllm_ascend.native_runtime import (
    _ACLNNDescriptors,
    _ACLNNEntry,
    _DirectEntry,
    _mapped_ranges,
    _MappedRange,
    _matches_immutable_segments,
    _Resident,
)

_MODULE = NATIVE_TARGET.rsplit(".", 2)[0]
_ADAPTOR_SOURCE = """
from types import SimpleNamespace as N

calls = []
HardwareCapability = N(INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN=object())

def get_current_hardware_profile():
    return N(supports=lambda capability:
        capability is HardwareCapability.INPLACE_PARTIAL_ROTARY_MUL_NEGATE_SIN)

class BaseDeviceAdaptor:
    @staticmethod
    def apply_partial_rotary_inplace(x, cos, sin, *, start, end, inverse=False):
        work = x.unsqueeze(-2) if x.ndim == 2 else x
        work = work.unsqueeze(1) if work.ndim == 3 else work
        calls.append((work, cos, sin, start, end, inverse))
        x.data[0] = -5 if inverse else 5
        return x

class A5DeviceAdaptor(BaseDeviceAdaptor):
    pass

def get_device_adaptor():
    return A5DeviceAdaptor

DeviceOperator = get_device_adaptor()
"""

ABI = NativeABI(
    image_sha256="0" * 64,
    cann="9.3.0",
    runtime_sha256="1" * 64,
    soc_runtime_sha256="4" * 64,
    aclnn_meta_sha256="5" * 64,
    runtime_version="1.2.3",
    cann_headers_sha256="2" * 64,
    compiler="bisheng-test",
    compiler_sha256="3" * 64,
    soc="CPU-fixture",
    compile_target="CPU-fixture-1",
    device_abi="simulated-abi",
    host_machine=183,
    kernel_machine=251,
    kernel_elf_type=1,
    kernel_elf_flags=7,
)
STARTUP = Identity("test-instance", "test-lease", "worker-3", 0, "startup")
SCOPE = NativeScope(3, 6, 1000, 4321)


def digest(data):
    return sha256(data).hexdigest()


def elf(*names, workspace=None, soname=None, machine=None, flags=None, undefined=False):
    strings = bytearray(b"\0")

    def string(value):
        offset = len(strings)
        strings.extend(value.encode("ascii") + b"\0")
        return offset

    symbols = bytes(24)
    for index, name in enumerate((*names, *(() if workspace is None else (workspace,)))):
        symbols += struct.pack("<IBBHQQ", string(name), 0x12, 0, 0 if undefined else 1, index, 1)
    dynamic = b"" if soname is None else struct.pack("<qQqQ", 14, string(soname), 0, 0)
    host = soname is not None
    section_data = [
        (0, 0, b"", 0, 0),
        (1, 0x6, b"\x00" * 16, 0, 0),
        (3, 0, strings, 0, 0),
        (11 if host else 2, 0, symbols, 2, 24),
    ]
    if dynamic:
        section_data.append((6, 0, dynamic, 2, 16))
    content, sections = b"", b""
    offset = 64 + len(section_data) * 64
    for kind, attrs, data, link, size in section_data:
        sections += struct.pack(
            "<IIQQQQIIQQ", 0, kind, attrs, 0, offset, len(data), link, 0, 1, size
        )
        content += data
        offset += len(data)
    return (
        struct.pack(
            "<16sHHIQQQIHHHHHH",
            b"\x7fELF\x02\x01\x01",
            3 if host else 1,
            machine if machine is not None else (ABI.host_machine if host else ABI.kernel_machine),
            1,
            0,
            0,
            64,
            ABI.kernel_elf_flags if flags is None else flags,
            64,
            0,
            0,
            64,
            len(section_data),
            0,
        )
        + sections
        + content
    )


def bundle(version, *, route="ascendc", art=None, manifest=None, **changes):
    is_host = route == "aclnn"
    op = f"InplacePartialRotaryMulBox{version}" if is_host else None
    entry = f"aclnn{op}" if is_host else f"box_rotary_{version}"
    workspace = f"{entry}GetWorkspaceSize" if is_host else None
    soname = f"libbox_{version}.so" if is_host else None
    marker = sum(version.encode("ascii") or b"\0") if not is_host else None
    source = f"raw source for {version}\n".encode()
    binary = art if art is not None else elf(entry, workspace=workspace, soname=soname, **changes)
    values = {
        "schema_version": 1,
        "version": version,
        "target": NATIVE_TARGET,
        "contract": NATIVE_CONTRACT,
        "route": route,
        "abi": asdict(ABI),
        "launch_abi": ACLNN_ABI if is_host else ASCENDC_ABI,
        "source_sha256": digest(source),
        "binary_sha256": digest(binary),
        "entry": entry,
        "workspace": workspace,
        "soname": soname,
        "op_type": op,
        "device_marker": marker,
        **(manifest or {}),
    }
    return encode(values), source, binary


def catalog(*rows):
    entries = dict(rows or [("A", bundle("A")), ("B", bundle("B", route="aclnn"))])
    return NativeCatalog(ABI, {key: digest(val[0]) for key, val in entries.items()}, entries)


def native_error(code, operation, *args, **kwargs):
    with pytest.raises(BoxError) as error:
        operation(*args, **kwargs)
    assert error.value.code == code


@pytest.fixture
def module(tmp_path, monkeypatch):
    path = tmp_path.joinpath(*_MODULE.split(".")).with_suffix(".py")
    path.parent.mkdir(parents=True)
    path.write_text(_ADAPTOR_SOURCE, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _MODULE, module)
    spec.loader.exec_module(module)
    return module, tmp_path


class Tensor:
    def __init__(
        self,
        shape,
        address,
        *,
        dtype="torch.bfloat16",
        device=6,
        contiguous=True,
        offset=3,
        nd=True,
        data=None,
        storage=None,
    ):
        self.shape, self.ndim = tuple(shape), len(shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type="npu", index=device)
        self.address, self.offset = address, offset
        self.data = [0] if data is None else data
        self.nd = nd
        self.contiguous = contiguous
        self.storage = storage or SimpleNamespace(
            data_ptr=lambda: address - offset * self.element_size(),
            nbytes=lambda: (self.numel() + offset) * self.element_size(),
        )

    def untyped_storage(self):
        return self.storage

    def storage_offset(self):
        return self.offset

    def is_contiguous(self):
        return self.contiguous

    def data_ptr(self):
        return self.address

    def numel(self):
        return prod(self.shape)

    def element_size(self):
        return 4 if self.dtype == "torch.float32" else 2

    def stride(self):
        return tuple(prod(self.shape[index + 1 :]) for index in range(self.ndim))

    def unsqueeze(self, dim):
        if dim < 0:
            dim += self.ndim + 1
        return Tensor(
            (*self.shape[:dim], 1, *self.shape[dim:]),
            self.address,
            dtype=self.dtype,
            device=self.device.index,
            data=self.data,
            offset=self.offset,
            storage=self.storage,
        )


def inputs(rank=2):
    shape = {2: (3, 8), 3: (3, 2, 8), 4: (3, 2, 4, 8)}[rank]
    return (
        Tensor(shape, 10000),
        Tensor((3, 1, 1, 4), 20000, dtype="torch.float32"),
        Tensor((3, 1, 1, 4), 30000, dtype="torch.float32"),
    )


def call(invoke, rank=2, *, inverse=False):
    x, cos, sin = inputs(rank)
    assert invoke(x, cos, sin, start=4, end=8, inverse=inverse) is x
    assert x.data[0] == (-5 if inverse else 5)
    return x, cos, sin


class Runtime:
    abi = ABI

    def __init__(self):
        self.current = SCOPE
        self.handles, self.log, self.calls = [], [], []
        self.fail_load = self.fail_release = self.fail_drain = self.fail_invoke = None
        self.missing_release = None

    def scope(self):
        return self.current

    def nd_format(self, tensor):
        return tensor.nd

    def drain(self, scope):
        assert scope == self.current
        if self.fail_drain:
            raise BoxError("in_doubt", "drain failed")
        self.log.append(("drain", scope.stream))

    def acquire(self, artifact, scope):
        assert scope == self.current
        if self.fail_load:
            raise self.fail_load
        handle = Handle(self, artifact, scope)
        self.handles.append(handle)
        self.log.append(("acquire", artifact.version))
        return handle

    def close(self):
        assert not self.handles
        self.log.append(("close", None))
        return True


class Handle:
    def __init__(self, runtime, artifact, scope):
        self.runtime, self.artifact, self.scope = runtime, artifact, scope

    def verify(self, scope):
        assert scope == self.scope
        assert self in self.runtime.handles

    def invoke(self, call, scope):
        self.verify(scope)
        if self.runtime.fail_invoke:
            raise self.runtime.fail_invoke
        self.runtime.calls.append((self.artifact.route, call, scope, len(self.runtime.handles)))
        call.work.data[0] = -5 if call.inverse else 5
        return self.artifact.device_marker

    def release(self, scope):
        self.verify(scope)
        if self.runtime.fail_release == self.artifact.version:
            raise BoxError("in_doubt", "release failed")
        if self.runtime.missing_release == self.artifact.version:
            return None
        self.runtime.handles.remove(self)
        self.runtime.log.append(("release", self.artifact.version))
        return True


@pytest.fixture
def owner(module):
    target, root = module
    runtime = Runtime()
    reject = set()

    def probe(version, invoke):
        call(invoke, rank=2)
        call(invoke, rank=3, inverse=True)
        return version not in reject

    owner = NativeRotary(
        target,
        root,
        source_hash(_ADAPTOR_SOURCE),
        catalog(),
        runtime,
        STARTUP,
        graph_scope="owned-eager",
        probe=probe,
    )
    return owner, runtime, reject


def change(owner, name, activation):
    return owner.transition(owner.identity, activation, name, monotonic() + 20)


def test_versions_select_the_actual_adaptor_and_restore_its_descriptor(module, owner):
    native, runtime, _ = owner
    target, _ = module
    method = target.BaseDeviceAdaptor.apply_partial_rotary_inplace
    assert target.DeviceOperator.apply_partial_rotary_inplace is method
    call(native.invoke)
    assert native.last_receipt["route"] == "original"
    assert len(target.calls) == 1
    assert change(native, "A", "install-A")["proof"]["device_marker"] == ord("A")
    assert target.DeviceOperator.apply_partial_rotary_inplace is not method
    for rank in (2, 3, 4):
        x, cos, sin = call(native.invoke, rank, inverse=True)
        route, profile, scope, resources = runtime.calls[-1]
        assert route == "ascendc"
        assert scope == SCOPE and resources == 1
        assert (profile.x, profile.cos, profile.sin) == (x, cos, sin)
        assert profile.work.storage is x.storage
        assert profile.work.data_ptr() == x.data_ptr()
        assert profile.work.dtype == x.dtype
        assert (
            profile.work.shape
            == {
                2: (3, 1, 1, 8),
                3: (3, 1, 2, 8),
                4: x.shape,
            }[rank]
        )
        assert profile.acl_dtype == 27 and profile.acl_rope_dtype == 0
        assert (profile.start, profile.end, profile.inverse) == (4, 8, True)
    first = native.last_receipt
    aa = change(native, "B", "install-B")["proof"]
    assert aa["route"] == "aclnn" and aa["entry"] == "aclnnInplacePartialRotaryMulBoxB"
    assert aa["device_marker"] is None
    assert runtime.calls[-1][3] == 2
    assert len(runtime.handles) == 1
    assert len(target.calls) == 1
    assert first["binding_id"] != aa["binding_id"]
    aa2 = change(native, "A", "install-A-again")["proof"]
    assert aa2["binding_id"] != first["binding_id"]
    assert aa2["manifest_sha256"] == first["manifest_sha256"]
    assert aa2["generation"] == 3 and aa2["rank"] == 3 and aa2["device"] == 6
    restored = change(native, None, "restore")["proof"]
    assert restored["route"] == "original"
    assert restored["generation"] == 4 and restored["activation_id"] == "restore"
    assert len(runtime.handles) == 0
    assert target.DeviceOperator.apply_partial_rotary_inplace is method
    assert "apply_partial_rotary_inplace" not in vars(target.A5DeviceAdaptor)
    assert target.calls[-1][-3:] == (4, 8, True)
    native.close()
    native.close()
    assert runtime.log.count(("close", None)) == 1
    assert not hasattr(target, "_inferrsi_native_rotary_owner")


def test_candidate_probe_failure_retires_only_candidate_and_reproves_old_entry(owner):
    native, runtime, reject = owner
    previous = change(native, "A", "install-A")["proof"]
    reject.add("B")
    result = change(native, "B", "rejected-B")
    proof = result["proof"]
    assert result["code"] == "rolled_back"
    assert proof["activation_id"] == "rejected-B"
    assert proof["binding_id"] == previous["binding_id"]
    assert proof["version"] == "A"
    assert [entry.artifact.version for entry in runtime.handles] == ["A"]
    assert ("release", "B") in runtime.log and ("release", "A") not in runtime.log
    native_error("conflict", change, native, "B", "rejected-B")
    native_error("stale_instance", native.transition, STARTUP, "stale", None, monotonic() + 20)


def test_failed_symbol_resolution_cleanly_reverts_without_admitting_candidate(owner):
    native, runtime, _ = owner
    runtime.fail_load = BoxError("binding_mismatch", "checked unlock succeeded")
    result = change(native, "A", "first")
    assert result["code"] == "rolled_back"
    assert result["proof"]["route"] == "original"
    assert not runtime.handles and not runtime.calls


@pytest.mark.parametrize("fault", ("load", "release", "drain", "runtime_error"))
def test_unverified_resource_outcomes_isolate_and_reject_continuation(owner, fault):
    native, runtime, rejects = owner
    match fault:
        case "load":
            runtime.fail_load = BoxError("in_doubt", "possible partial load")
        case "release":
            runtime.fail_release = "A"
            rejects.add("A")
        case "drain":
            runtime.fail_drain = True
        case "runtime_error":
            runtime.fail_load = RuntimeError("loader did not return a cleanup status")
    native_error("in_doubt", change, native, "A", f"failed-{fault}")
    native_error("unsafe_point", native.invoke, *inputs(), start=4, end=8)
    native_error("unsafe_point", change, native, "B", "rejected")
    native_error("in_doubt", native.close)
    assert native.last_receipt is None
    if fault == "release":
        assert len(runtime.handles) == 1


@pytest.mark.parametrize("fault", ("fail_release", "missing_release"))
def test_predecessor_release_failure_never_returns_candidate_success(owner, fault):
    native, runtime, _ = owner
    change(native, "A", "A-active")
    setattr(runtime, fault, "A")
    native_error("in_doubt", change, native, "B", "B-uncertain")
    assert native.last_receipt is None
    assert [handle.artifact.version for handle in runtime.handles] == ["A", "B"]


def test_outside_caller_wrong_stream_and_graph_scope_are_rejected(module, owner):
    native, runtime, _ = owner
    target, root = module
    for graph in ("HY4", "foreign", None):
        native_error(
            "restart_required",
            NativeRotary,
            target,
            root,
            source_hash(_ADAPTOR_SOURCE),
            catalog(),
            runtime,
            STARTUP,
            graph_scope=graph,
            probe=lambda *_: True,
        )
    change(native, "A", "A-active")
    native_error(
        "restart_required",
        target.DeviceOperator.apply_partial_rotary_inplace,
        *inputs(),
        start=4,
        end=8,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        outcome = pool.submit(native.invoke, *inputs(), start=4, end=8)
        native_error("restart_required", outcome.result)
    runtime.current = replace(SCOPE, stream=7654)
    count = len(runtime.calls)
    native_error("restart_required", native.invoke, *inputs(), start=4, end=8)
    assert len(runtime.calls) == count


@pytest.mark.parametrize(
    ("part", "value"),
    [
        (0, {"contiguous": False}),
        (0, {"shape": (3, 9)}),
        (0, {"address": 20000}),
        (0, {"nd": False}),
        (0, {"device": 4}),
        (1, {"shape": (3, 2, 1, 4)}),
        (2, {"dtype": "torch.float16"}),
    ],
)
def test_unsupported_inputs_do_not_enter_native_dispatch(owner, part, value):
    native, runtime, _ = owner
    change(native, "A", "installed")
    count = len(runtime.calls)
    call_tensors = list(inputs())
    old = call_tensors[part]
    call_tensors[part] = Tensor(
        **{
            "shape": old.shape,
            "address": old.address,
            "dtype": old.dtype,
            **value,
        }
    )
    native_error("restart_required", native.invoke, *call_tensors, start=4, end=8)
    assert len(runtime.calls) == count
    assert native.last_receipt is None


def test_unknown_scope_or_bindings_must_not_select_an_artifact(module, owner):
    native, runtime, _ = owner
    target, _ = module
    native_error("restart_required", change, native, "unknown", "unknown")
    assert runtime.log == []
    target.DeviceOperator = target.BaseDeviceAdaptor
    native_error("in_doubt", change, native, "A", "mismatched")
    assert runtime.log == []


def test_source_and_binary_must_match_pinned_manifest():
    manifest, source, binary = bundle("A")
    pin = {"A": digest(manifest)}
    for altered in [
        (manifest + b" ", source, binary),
        (manifest, source + b" ", binary),
        (manifest, source, binary + b" "),
    ]:
        native_error("binding_mismatch", NativeCatalog, ABI, pin, {"A": altered})


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"machine": 62}, "restart_required"),
        ({"flags": 12}, "restart_required"),
        ({"manifest": {"launch_abi": "wrong"}}, "restart_required"),
        ({"manifest": {"abi": asdict(replace(ABI, cann="9.1"))}}, "restart_required"),
        ({"manifest": {"abi": asdict(replace(ABI, compiler_sha256="a" * 64))}}, "restart_required"),
        ({"manifest": {"abi": asdict(replace(ABI, device_abi="other"))}}, "restart_required"),
        ({"manifest": {"entry": "box_rotary_inherited"}}, "binding_mismatch"),
        ({"manifest": {"target": "unknown"}}, "restart_required"),
        ({"undefined": True}, "binding_mismatch"),
        ({"art": b"not an ELF"}, "binding_mismatch"),
    ],
)
def test_environment_elf_and_symbol_validation(changes, code):
    native_error(code, catalog, ("A", bundle("A", **changes)))


def test_acl_dso_soname_exact_exports_and_version_collisions_are_enforced():
    row_a = bundle("A", route="aclnn")
    artifact = catalog(("A", row_a)).artifact("A")
    assert artifact.soname == "libbox_A.so"
    assert artifact.workspace == "aclnnInplacePartialRotaryMulBoxAGetWorkspaceSize"
    native_error(
        "binding_mismatch",
        catalog,
        ("A", bundle("A", route="aclnn", manifest={"soname": "fake.so"})),
    )
    native_error(
        "restart_required",
        catalog,
        ("A", bundle("A", route="aclnn", manifest={"workspace": "fallback"})),
    )
    for field, value in (
        ("soname", artifact.soname),
        ("op_type", artifact.op_type),
    ):
        attr = {
            "soname": "libbox_B.so",
            "entry": "aclnnInplacePartialRotaryMulBoxB",
            "workspace": "aclnnInplacePartialRotaryMulBoxBGetWorkspaceSize",
        }
        replacements = {field: value}
        if field == "op_type":
            attr.update(entry=artifact.entry, workspace=artifact.workspace)
            replacements.update(entry=artifact.entry, workspace=artifact.workspace)
        else:
            attr["soname"] = value
        binary = elf(attr["entry"], workspace=attr["workspace"], soname=attr["soname"])
        row_b = bundle("B", route="aclnn", art=binary, manifest=replacements)
        native_error("conflict", catalog, ("A", row_a), ("B", row_b))


def _write_pointer(pointer, value, pointer_type=C.c_void_p):
    C.cast(pointer, C.POINTER(pointer_type))[0] = value


class DirectAPI:
    def __init__(self):
        self.active_binaries = {}
        self.uncertain_binaries = []
        self.marker = -1
        self.fail_load = self.fail_entry = self.fail_unload = False
        self.logs = []
        self.torch = SimpleNamespace(int32="i32", full=self.make_marker)

    def make_marker(self, shape, initial, *, dtype, device):
        assert (shape, initial, dtype, device.index) == ((1,), -1, "i32", SCOPE.device)
        self.marker = initial
        return SimpleNamespace(item=lambda: self.marker, data_ptr=lambda: 40000)

    def scope(self):
        return SCOPE

    def drain(self, scope):
        assert scope == SCOPE
        self.logs.append(("drain", scope.stream))

    def load_binary(self, data, size, options, result):
        assert options is None
        self.logs.append(("bytes", C.string_at(data, size)))
        _write_pointer(result, 123)
        return self.fail_load

    def get_function(self, handle, name, result):
        assert handle.value == 123
        self.logs.append(("resolve", name))
        if not self.fail_entry:
            _write_pointer(result, 456)
        return self.fail_entry

    def unload_binary(self, pointer):
        assert pointer.value == 123
        self.logs.append(("unload", pointer.value))
        return self.fail_unload

    def launch(self, function, blocks, stream, config, arguments, size, placeholders, count):
        assert (function.value, blocks, stream) == (456, 1, SCOPE.stream)
        assert (config, placeholders, count, size) == (None, None, 0, 16 * 8)
        self.logs.append(("launch", tuple(arguments)))
        self.marker = ord("A")
        return 0


def _rotary_call():
    return RotaryCall.adapt(
        *inputs(3), start=4, end=8, inverse=True, scope=SCOPE, nd_format=lambda tensor: tensor.nd
    )


def test_direct_cann_binding_retains_checked_bytes_and_releases_real_handle_location():
    api = DirectAPI()
    artifact = catalog().artifact("A")
    entry = _DirectEntry(api, artifact, SCOPE)
    assert api.logs[:2] == [("bytes", artifact.binary), ("resolve", b"box_rotary_A")]
    assert entry.invoke(_rotary_call(), SCOPE) == ord("A")
    assert api.logs[-2] == (
        "launch",
        (10000, 20000, 30000, 40000, 3, 1, 2, 8, 3, 1, 1, 4, 8, 1, 27, 0),
    )
    assert entry.release(SCOPE) is True
    assert api.logs[-1] == ("unload", 123)
    assert not api.active_binaries and not api.uncertain_binaries
    native_error("in_doubt", entry.verify, SCOPE)


def test_direct_invalid_entry_unloads_only_its_new_handle():
    api = DirectAPI()
    artifact = catalog().artifact("A")
    api.fail_entry = True
    native_error("binding_mismatch", _DirectEntry, api, artifact, SCOPE)
    assert api.logs[-1] == ("unload", 123)
    assert not api.active_binaries and not api.uncertain_binaries
    api.fail_unload = True
    native_error("in_doubt", _DirectEntry, api, artifact, SCOPE)
    assert list(api.active_binaries) == [123]


@pytest.mark.parametrize("load_fault", ("duplicate", "nonzero"))
def test_direct_unknown_load_keeps_resources_quarantined(load_fault):
    api = DirectAPI()
    artifact = catalog().artifact("A")
    previous = None
    if load_fault == "duplicate":
        previous = _DirectEntry(api, artifact, SCOPE)
    else:
        api.fail_load = True
    native_error("in_doubt", _DirectEntry, api, artifact, SCOPE)
    assert api.uncertain_binaries and api.uncertain_binaries[0].data
    if previous is not None:
        assert api.active_binaries == {123: previous}
    assert not any(row[0] == "unload" for row in api.logs)


class ACLNNAPI:
    def __init__(self):
        self.log = []
        self.next = 10
        self.execute_failure = self.alloc_failure = self.destroy_failure = False
        self.active_aclnn = set()
        self.descriptors = _ACLNNDescriptors(self, self)

    def function(self, name, *_signature):
        return getattr(self, name)

    def scope(self):
        return SCOPE

    def drain(self, scope):
        assert scope == SCOPE
        self.log.append(("drain", scope.stream))

    def aclCreateTensor(self, dimensions, ndim, dtype, stride, offset, layout, shape, count, ptr):
        assert len(dimensions) == ndim == len(stride) == 4
        assert count == len(shape) == 1 and layout == 0
        self.next += 1
        self.log.append(("tensor", tuple(dimensions), dtype, offset, ptr, self.next))
        return self.next

    def aclCreateIntArray(self, dimensions, count):
        assert count == len(dimensions) == 2
        self.next += 1
        self.log.append(("slice", *dimensions, self.next))
        return self.next

    def aclDestroyTensor(self, pointer):
        self.log.append(("tensor-destroy", pointer))
        return self.destroy_failure

    def aclDestroyIntArray(self, pointer):
        self.log.append(("slice-destroy", pointer))
        return self.destroy_failure

    def aclrtMalloc(self, pointer, size, policy):
        assert size.value == 64 and policy == 0
        self.log.append(("workspace", size.value))
        _write_pointer(pointer, 100)
        return self.alloc_failure

    def aclrtFree(self, pointer):
        self.log.append(("free", pointer.value))
        return 0

    def prepare(self, x, cos, sin, mode, bounds, negate, size, executor):
        self.log.append(("prepare", x, cos, sin, mode, bounds, negate))
        _write_pointer(size, 64, C.c_uint64)
        _write_pointer(executor, 200)
        return 0

    def execute(self, workspace, size, executor, stream):
        self.log.append(("execute", workspace.value, size.value, executor.value, stream))
        return self.execute_failure

    def handle(self):
        entry = _ACLNNEntry(self, (self.prepare, self.execute), SCOPE)
        self.active_aclnn.add(entry)
        return entry


def test_aclnn_calls_exact_pair_on_owned_stream_with_matching_descriptors():
    api = ACLNNAPI()
    entry = api.handle()
    assert entry.invoke(_rotary_call(), SCOPE) is None
    tensors = [row for row in api.log if row[0] == "tensor"]
    assert [(row[1], row[2], row[3]) for row in tensors] == [
        ((3, 1, 2, 8), 27, 3),
        ((3, 1, 1, 4), 0, 3),
        ((3, 1, 1, 4), 0, 3),
    ]
    assert ("slice", 4, 8, 14) in api.log
    assert ("prepare", 11, 12, 13, 1, 14, True) in api.log
    assert ("execute", 100, 64, 200, 4321) in api.log
    assert api.log[-5:] == [
        ("free", 100),
        ("slice-destroy", 14),
        ("tensor-destroy", 13),
        ("tensor-destroy", 12),
        ("tensor-destroy", 11),
    ]
    assert entry.release(SCOPE) is True
    assert not api.active_aclnn and not entry.retained
    native_error("in_doubt", entry.verify, SCOPE)


@pytest.mark.parametrize("fault", ("execute_failure", "alloc_failure", "destroy_failure"))
def test_aclnn_incomplete_execution_or_release_retains_owner_ledger(fault):
    api = ACLNNAPI()
    setattr(api, fault, True)
    entry = api.handle()
    native_error("in_doubt", entry.invoke, _rotary_call(), SCOPE)
    assert entry.retained
    native_error("in_doubt", entry.release, SCOPE)
    assert entry in api.active_aclnn


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses the Linux ELF loader")
def test_real_resident_elf_symbol_provider_and_soname_conflict(tmp_path, monkeypatch):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("no native C compiler")
    soname = "libbox_fixture_rotary_collision.so"
    source = tmp_path / "fixture.c"
    libraries = []
    for version, value in (("first", 13), ("second", 17)):
        library = tmp_path / f"{version}.so"
        source.write_text(
            f"int box_fixture_version(void) {{ return {value}; }}\n", encoding="utf-8"
        )
        subprocess.run(
            [compiler, "-shared", "-fPIC", "-Wl,-soname," + soname, "-o", library, source],
            check=True,
            capture_output=True,
        )
        libraries.append(library)
    for library in libraries:
        native_error("restart_required", _Resident, library, digest(library.read_bytes()))
    owners = [C.CDLL(str(path)) for path in libraries]  # independent startup registration
    first = _Resident(libraries[0], digest(libraries[0].read_bytes()))
    second = _Resident(libraries[1], digest(libraries[1].read_bytes()))
    try:
        assert first.function("box_fixture_version", C.c_int)() == 13
        assert second.function("box_fixture_version", C.c_int)() == 17
        native_error("binding_mismatch", first.function, "printf", C.c_int)
        first.verify_soname(soname)
        native_error("conflict", second.verify_soname, soname)
        native_error("restart_required", _Resident, libraries[0], digest(b"wrong image"))
        rows = _mapped_ranges(first.path)
        device = (os.major(first.stat.st_dev), os.minor(first.stat.st_dev))
        if any(row.executable and row.device != device for row in rows):
            first._verified_mapping = None
            read_address = C.string_at

            def corrupt(address, size):
                chunk = read_address(address, size)
                return bytes([chunk[0] ^ 1]) + chunk[1:]

            with monkeypatch.context() as patch:
                patch.setattr(first, "_matches_backing", lambda _mapped: False)
                patch.setattr(C, "string_at", corrupt)
                native_error("binding_mismatch", first.function, "box_fixture_version", C.c_int)
            assert first.function("box_fixture_version", C.c_int)() == 13
    finally:
        first.close()
        second.close()
        assert [owner.box_fixture_version() for owner in owners] == [13, 17]


def test_overlay_fallback_proves_all_immutable_elf_segments(tmp_path, monkeypatch):
    base = 0x100000
    exec_offset = 0x1000
    file = tmp_path / "library.so"
    header = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01",
        3,
        183,
        1,
        0,
        64,
        0,
        0,
        64,
        56,
        2,
        0,
        0,
        0,
    )
    headers = struct.pack("<IIQQQQQQ", 1, 4, 0, 0, 0, 192, 192, 4096) + struct.pack(
        "<IIQQQQQQ", 1, 5, exec_offset, exec_offset, 0, 16, 16, 4096
    )
    binary = (header + headers).ljust(exec_offset, b"\0") + bytes(range(16))
    file.write_bytes(binary)
    ro = _MappedRange(base, base + exec_offset, 0, (253, 2), 123, "r--p")
    rx = _MappedRange(
        base + exec_offset, base + 2 * exec_offset, exec_offset, (253, 2), 123, "r-xp"
    )
    symbol = rx.start + 1

    def read(address, length):
        offset = address - base
        return binary[offset : offset + length]

    monkeypatch.setattr(C, "string_at", read)
    assert _matches_immutable_segments(file, file.stat(), base, symbol, [ro, rx], rx)
    assert not _matches_immutable_segments(file, file.stat(), base, rx.start + 16, [ro, rx], rx)
    assert not _matches_immutable_segments(file, file.stat(), base, symbol, [rx], rx)
    foreign = replace(ro, inode=124)
    assert not _matches_immutable_segments(file, file.stat(), base, symbol, [foreign, rx], rx)
    bad_offset = replace(rx, offset=0)
    assert not _matches_immutable_segments(
        file, file.stat(), base, symbol, [ro, bad_offset], bad_offset
    )

    def wrong_rx(address, length):
        return read(address, length) if address < rx.start else bytes(length)

    monkeypatch.setattr(C, "string_at", wrong_rx)
    assert not _matches_immutable_segments(file, file.stat(), base, symbol, [ro, rx], rx)
