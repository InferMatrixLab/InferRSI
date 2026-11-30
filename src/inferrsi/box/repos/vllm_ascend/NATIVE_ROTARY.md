# Owned Ascend native rotary profile

The native profile enrolls the inherited
`vllm_ascend.device.device_op.BaseDeviceAdaptor.apply_partial_rotary_inplace`
binding as resolved through the installed image's `A5DeviceAdaptor`. The stock
A5 path calls `_C_ascend.inplace_partial_rotary_mul` with `interleave`,
`partial_slice=[start, end]` and the `negate_sin` flag. The native owner checks
the source, loaded function and effective adaptor before a transition or call.
It uses the same zero-copy rank normalization for the selected entry and
returns the original tensor object. Registered input uses contiguous ND
storage on the same device, a 2–4 dimensional destination, and matching
4-dimensional sine and cosine tables. It supports the installed A5
floating-point and in-place slice contract within that layout.

`NativeRotary` belongs to a dedicated eager rank process and thread. Its
admitted invocation must use the enrolled NPU context and stream. At install
or restore it closes admission and drains the stream, acquires the candidate,
selects the exact binding, and runs the owner's probe against fresh input.
The predecessor remains available until the probe succeeds. When a clean
failure can be reversed, Box removes the candidate, restores the previous
binding, and runs the probe again. Restoring the original removes the A5
override and verifies the inherited staticmethod. Every settled transition
uses a fresh activation. An unverified native effect or incomplete release
closes admission and requires cleanup of the owned process domain.

`NativeCatalog` takes a startup pin for each admitted manifest and the exact
manifest, source and ELF bytes. Commands identify an enrolled version only.
The catalog checks the manifest schema, original target, rotary and launch
ABI, image, build tool identity and SHA-256, CANN version and headers,
observed and compiled SoC, host and device ELF identity, and executable
symbols. Per-version hashes, device markers, symbols, ACLNN SONAMEs and
OpTypes must be unique. Keep real image, device and build values in the
frozen device acceptance profile.

The **Ascend C** route loads a standalone device ELF through
`aclrtBinaryLoadFromData`, resolves the exact entry from its own binary handle,
and launches it on the enrolled stream using `aclrtLaunchKernelWithHostArgs`.
The launch ABI is 16 little-endian 64-bit words. The first four are destination,
cosine, sine and marker addresses. The next four are normalized destination
dimensions. The next three are the table dimensions before its slice width.
The last five are slice bounds, inverse flag, and the two ACL data types.
The candidate writes its unique marker to the device buffer. Box drains the
same stream and reads the marker before accepting the call. Release verifies
`aclrtBinaryUnLoad` and clears the owned handle. Generated shared host stubs
contain registration constructors and do not use this path.
[CANN direct kernel loading and host launch arguments](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/others/acldevg/runtime_doc_dev_0019.html)

The **ACLNN** route selects a pair of workspace and execute symbols from an
explicit, startup-resident operator DSO. It verifies the pinned ELF, checks
that both pointers resolve to the enrolled library, and refuses a SONAME
that resolves elsewhere. On Linux it verifies the executable mapping against
the pinned file's device and inode or hashes the exact backing file if
`map_files` permits access. When overlayfs exposes a different device number
for the same inode and denies direct backing access, it checks the overlay
mount and matches the mapped immutable ELF load segments byte for byte,
including the executable code containing the selected entry. The stock
OpType is reserved. A candidate needs a
uniquely registered OpType in the frozen startup inventory and creates the
same in-place tensor descriptors and attributes. It drains execution before
releasing its workspace and descriptors. A successful two-phase call consumes
the non-repeatable CANN executor. When executor ownership is unknown Box
retains the resources and requires process-domain cleanup. Releasing an
activation drops its selection and verifies its resources. The DSO and any
CANN registration created by the trusted cold startup retain that startup's
lifetime. No live transition registers an OpType, loads a host constructor,
writes a library-path setting or uses the stock adapter's static ACLNN
resolver cache.
[CANN executor lifecycle](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/API/aolapi/operatorlist_00021.html)

The current graph registration owns the HY4 MoE forward, while this adaptor
is a separate operator entry. The native profile rejects all graph scopes
before acquisition. The grouped release, recapture and rank replay path
requires independent proof that a registered graph owns this operator and
its versioned resources.

## Qualification

The CPU test suites are `tests/box/repos/test_ascend_native_rotary.py` and
`tests/box`. Native CANN and TorchNPU calls in the CPU suite use controlled
interfaces. The Linux-only ELF test also builds and resolves two local C
shared libraries to check the loader boundary.

On a confirmed device lease, prepare separately frozen artifacts with the
ABI and source inputs above. The optional
`tests/box/repos/native_ascendc_fixture` CMake project provides two scalar
reference kernels with distinct entry names and markers. Supply
`BOX_CANN_ROOT`, `BOX_ASCENDC_CMAKE_DIR` and the actual `BOX_COMPILE_TARGET`,
and use the standalone device binaries and generated source. Inspect the ELF
headers and symbols before enrolling them. These files are reference
implementations for correctness and activation evidence. Both standalone
variants built in a compile-only SDK preflight. Device loading and execution
eligibility remain pending.

Run `tests/box/repos/run_ascend_native_rotary.py` in the frozen image with the
profile SHA-256, lease, output directory, timeout, and two or more enrolled
version IDs. The profile contains the `NativeABI` and the exact original
adaptor source hash, the owner rank and NPU ordinal, image digest, resident
runtime paths, the startup ACLNN registration inventory, and each enrolled
manifest, source, and binary path and manifest SHA-256. Keep the local profile
and process logs private when they contain machine paths. The witness performs
serial independent cold parent and candidate starts, checks forward and inverse
results and in-place identity, repeats one hot activation, and confirms
original restoration and empty process domains. For an ACLNN claim retain an
independent device trace for the versioned kernel. For any combination not
run on its exact device and image, qualification remains `INCONCLUSIVE`.
