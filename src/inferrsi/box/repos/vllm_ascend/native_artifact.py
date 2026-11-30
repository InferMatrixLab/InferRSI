"""Read and attest the artifacts enrolled by the partial rotary worker owner."""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

from ...protocol import BoxError, decode, fields

NATIVE_TARGET = "vllm_ascend.device.device_op.BaseDeviceAdaptor.apply_partial_rotary_inplace"
NATIVE_OP = "InplacePartialRotaryMul"
NATIVE_CONTRACT = "partial-rotary-interleave-inplace-v1"
ASCENDC_ABI = "box-partial-rotary-aclrt-u64x16-v1"
ACLNN_ABI = "aclnn-partial-rotary-negate-sin-v1"
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024

_SHA256 = re.compile("[0-9a-f]{64}")
_TOKEN = re.compile("[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_SYMBOL = re.compile("[A-Za-z_][A-Za-z0-9_]{0,127}")
_ELF_HEADER = Struct("<16sHHIQQQIHHHHHH")
_ELF_SECTION = Struct("<IIQQQQIIQQ")
_ELF_SYMBOL = Struct("<IBBHQQ")
_ELF_DYNAMIC = Struct("<qQ")


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _digest(data):
    return sha256(data).hexdigest()


def _invalid_elf():
    return BoxError("binding_mismatch", "artifact has malformed or unsupported ELF metadata")


class _Elf:
    """Just the ELF64 little-endian sections needed to verify export identity."""

    def __init__(self, data):
        if len(data) < _ELF_HEADER.size:
            raise _invalid_elf()
        (
            ident,
            self.kind,
            self.machine,
            version,
            _,
            _,
            offset,
            self.flags,
            size,
            _,
            _,
            stride,
            count,
            _,
        ) = _ELF_HEADER.unpack_from(data)
        if (
            ident[:7] != b"\x7fELF\x02\x01\x01"
            or version != 1
            or size != _ELF_HEADER.size
            or stride != _ELF_SECTION.size
            or not 1 < count <= 8192
            or offset < size
            or offset + count * stride > len(data)
        ):
            raise _invalid_elf()
        self.data = data
        self.sections = tuple(
            _ELF_SECTION.unpack_from(data, position)
            for position in range(offset, offset + count * stride, stride)
        )

    def _content(self, section):
        offset, size = section[4:6]
        if offset + size > len(self.data):
            raise _invalid_elf()
        return memoryview(self.data)[offset : offset + size]

    def _strings(self, section):
        index = section[6]
        if index >= len(self.sections) or self.sections[index][1] != 3:  # SHT_STRTAB
            raise _invalid_elf()
        return bytes(self._content(self.sections[index]))

    @staticmethod
    def _string(strings, offset):
        end = strings.find(b"\0", offset)
        if end < 0:
            raise _invalid_elf()
        return strings[offset:end]

    def _rows(self, section, format):
        data = self._content(section)
        if section[9] != format.size or len(data) % format.size:
            raise _invalid_elf()
        return format.iter_unpack(data)

    def exports(self, names, *, host):
        expected = {name.encode("ascii") for name in names}
        found = {}
        for section in self.sections:
            if section[1] not in ({11} if host else {2, 11}):  # SHT_DYNSYM / SHT_SYMTAB
                continue
            strings = self._strings(section)
            for offset, info, visibility, index, value, size in self._rows(section, _ELF_SYMBOL):
                if (
                    info != 0x12  # STB_GLOBAL | STT_FUNC, no weak/IFUNC definitions
                    or visibility & 3
                    or not 0 < index < len(self.sections)
                    or not self.sections[index][2] & 0x4  # SHF_EXECINSTR
                ):
                    continue
                name = self._string(strings, offset)
                if name in expected:
                    segment = self.sections[index]
                    relative = value if self.kind == 1 else value - segment[3]  # ET_REL
                    if segment[1] != 1 or not (0 <= relative < relative + size <= segment[5]):
                        raise _invalid_elf()
                    self._content(segment)
                    definition = index, value, size
                    if name in found and found[name] != definition:
                        raise _invalid_elf()
                    found[name] = definition
        if found.keys() != expected:
            raise BoxError("binding_mismatch", "artifact does not define the exact native entry")

    def soname(self):
        sonames = []
        for section in self.sections:
            if section[1] != 6:  # SHT_DYNAMIC
                continue
            for tag, value in self._rows(section, _ELF_DYNAMIC):
                if tag == 0:
                    break
                if tag == 14:  # DT_SONAME
                    sonames.append(self._string(self._strings(section), value))
        if len(sonames) != 1:
            raise BoxError("binding_mismatch", "ACLNN artifact needs one explicit ELF SONAME")
        return sonames[0]


@dataclass(frozen=True)
class NativeABI:
    image_sha256: str
    cann: str
    runtime_sha256: str
    soc_runtime_sha256: str
    aclnn_meta_sha256: str | None
    runtime_version: str
    cann_headers_sha256: str
    compiler: str
    compiler_sha256: str
    soc: str
    compile_target: str
    device_abi: str
    host_machine: int
    kernel_machine: int
    kernel_elf_type: int
    kernel_elf_flags: int

    def __post_init__(self):
        strings = (
            self.cann,
            self.runtime_version,
            self.compiler,
            self.soc,
            self.compile_target,
            self.device_abi,
        )
        hashes = (
            self.image_sha256,
            self.runtime_sha256,
            self.cann_headers_sha256,
            self.compiler_sha256,
            self.soc_runtime_sha256,
        )
        if not (
            all(_matches(_TOKEN, item) for item in strings)
            and all(_matches(_SHA256, item) for item in hashes)
            and (self.aclnn_meta_sha256 is None or _matches(_SHA256, self.aclnn_meta_sha256))
            and all(
                type(item) is int and 0 < item < 65536
                for item in (self.host_machine, self.kernel_machine)
            )
            and type(self.kernel_elf_type) is int
            and self.kernel_elf_type in {1, 2, 3}
            and type(self.kernel_elf_flags) is int
            and 0 <= self.kernel_elf_flags < 2**32
        ):
            raise BoxError("invalid_request", "malformed native build ABI")


@dataclass(frozen=True)
class NativeArtifact:
    version: str
    route: str
    source_sha256: str
    binary_sha256: str
    manifest_sha256: str
    abi: NativeABI
    entry: str
    workspace: str | None
    soname: str | None
    op_type: str | None
    device_marker: int | None
    binary: bytes

    @classmethod
    def verify(cls, manifest, source, binary, expected_manifest, abi):
        if not all(isinstance(item, bytes) for item in (manifest, source, binary)) or not _matches(
            _SHA256, expected_manifest
        ):
            raise BoxError("invalid_request", "native artifact requires bytes and an enrolled hash")
        if not source or not binary or max(len(source), len(binary)) > MAX_ARTIFACT_BYTES:
            raise BoxError("oversize", "empty or oversized native artifact")
        if _digest(manifest) != expected_manifest:
            raise BoxError("binding_mismatch", "native manifest differs from its enrollment")
        values = fields(
            decode(manifest),
            {
                "schema_version",
                "version",
                "target",
                "contract",
                "route",
                "launch_abi",
                "abi",
                "source_sha256",
                "binary_sha256",
                "entry",
                "workspace",
                "soname",
                "op_type",
                "device_marker",
            },
        )
        if (
            values["target"] != NATIVE_TARGET
            or values["contract"] != NATIVE_CONTRACT
            or NativeABI(**fields(values["abi"], set(NativeABI.__dataclass_fields__))) != abi
        ):
            raise BoxError("restart_required", "native artifact is outside the registered ABI")
        if not _matches(_TOKEN, values["version"]) or not _matches(_SYMBOL, values["entry"]):
            raise BoxError("invalid_request", "invalid native version or entry identity")
        source_sha, binary_sha = values["source_sha256"], values["binary_sha256"]
        if (source_sha, binary_sha) != (_digest(source), _digest(binary)):
            raise BoxError("binding_mismatch", "native source or artifact bytes differ")
        route, entry = values["route"], values["entry"]
        workspace, soname, op_type = (values[key] for key in ("workspace", "soname", "op_type"))
        marker = values["device_marker"]
        elf = _Elf(binary)
        if route == "ascendc":
            if (
                values["launch_abi"] != ASCENDC_ABI
                or not entry.startswith("box_rotary_")
                or (workspace, soname, op_type) != (None, None, None)
                or type(marker) is not int
                or not 0 < marker < 2**31
                or (elf.machine, elf.kind, elf.flags)
                != (abi.kernel_machine, abi.kernel_elf_type, abi.kernel_elf_flags)
            ):
                raise BoxError("restart_required", "unregistered Ascend C device ABI")
            elf.exports((entry,), host=False)
        elif route == "aclnn":
            if (
                values["launch_abi"] != ACLNN_ABI
                or abi.aclnn_meta_sha256 is None
                or marker is not None
                or not _matches(_SYMBOL, op_type)
                or not (op_type == NATIVE_OP or op_type.startswith(f"{NATIVE_OP}Box"))
                or entry != f"aclnn{op_type}"
                or workspace != f"{entry}GetWorkspaceSize"
                or not _matches(_TOKEN, soname)
                or not soname.endswith(".so")
                or (elf.machine, elf.kind) != (abi.host_machine, 3)  # ET_DYN
            ):
                raise BoxError("restart_required", "unregistered ACLNN host ABI")
            if elf.soname() != soname.encode("ascii"):
                raise BoxError("binding_mismatch", "ACLNN SONAME differs from the manifest")
            elf.exports((entry, workspace), host=True)
        else:
            raise BoxError("restart_required", "unregistered native loading route")
        return cls(
            values["version"],
            route,
            source_sha,
            binary_sha,
            expected_manifest,
            abi,
            entry,
            workspace,
            soname,
            op_type,
            marker,
            binary,
        )


class NativeCatalog:
    """An owner-pinned catalog. Commands select versions, never paths or symbols."""

    def __init__(self, abi: NativeABI, enrolled: dict[str, str], bundles):
        self.abi = abi
        self._entries: dict[str, NativeArtifact] = {}
        reserved = set()
        if not enrolled or bundles.keys() != enrolled.keys():
            raise BoxError("invalid_request", "native bundles must match the version enrollment")
        for version, digest in enrolled.items():
            bundle = bundles[version]
            if not isinstance(bundle, tuple) or len(bundle) != 3:
                raise BoxError("invalid_request", "native bundle requires manifest, source and ELF")
            artifact = NativeArtifact.verify(*bundle, digest, abi)
            identities = {("bytes", artifact.binary_sha256), ("entry", artifact.entry)}
            if artifact.device_marker is not None:
                identities.add(("device_marker", artifact.device_marker))
            if artifact.route == "aclnn":
                identities |= {
                    ("entry", artifact.workspace),
                    ("soname", artifact.soname),
                    ("op_type", artifact.op_type),
                }
            if artifact.version != version or identities & reserved:
                raise BoxError(
                    "conflict", "native version, binary, symbol, SONAME or OpType collides"
                )
            self._entries[version] = artifact
            reserved.update(identities)

    def entries(self):
        return tuple(self._entries.values())

    def artifact(self, version):
        if not _matches(_TOKEN, version) or version not in self._entries:
            raise BoxError("restart_required", "native version was not enrolled at startup")
        return self._entries[version]
