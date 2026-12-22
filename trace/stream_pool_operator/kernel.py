"""A single OpenCL operator with private, attempt-local load and memory witnesses."""

import hashlib
import json
import os
import re
import time


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


class IncorrectResult(ValueError):
    """A completed probe contradicted the reference values or the allowed write set."""


def source(workspace):
    """Keep the build self-contained while leaving the implementation to the candidate."""
    path = workspace / "relu.cl"
    if (workspace.is_symlink() or list(workspace.iterdir()) != [path]
            or path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Unexpected candidate tree")
    actual = path.read_bytes()
    # Account for C line splicing and comments between the directive tokens.
    code = re.sub(rb"\\[ \t]*(?:\r\n?|\n)", b"", actual.replace(b"??/", b"\\"))
    code = re.sub(rb"""//[^\r\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""",
                  b" ", code, flags=re.S)
    if (b"\x00" in actual or re.search(rb"(?:#|%:|\?\?=)\s*(?:include\w*|import|embed)\b"
                                       rb"|\b__has_include\w*\b", code)):
        raise ValueError("Expected self-contained OpenCL source")
    return actual


def context(lease):
    """Match the leased physical device before constructing a single-device context."""
    if not isinstance(lease, str) or not lease or lease != os.environ.get("INFERRSI_COLD_DEVICE"):
        raise ValueError("Cold lease mismatch")
    # Both child processes must bypass the Python binding's persistent binary cache.
    os.environ["PYOPENCL_NO_CACHE"] = "1"
    import pyopencl as cl

    cpu = lease == "pocl-cpu"
    kind = cl.device_type.CPU if cpu else cl.device_type.GPU
    devices = []
    for platform in cl.get_platforms():
        if cpu and platform.name != "Portable Computing Language":
            continue
        for device in platform.get_devices(device_type=kind):
            if cpu:
                devices.append(device)
            elif "cl_nv_device_attribute_query" in device.extensions.split():
                identity = (f"pci-{device.pci_domain_id_nv:04x}-{device.pci_bus_id_nv:02x}"
                            f"-{device.pci_slot_id_nv:02x}")
                if lease == identity:
                    devices.append(device)
    if len(devices) != 1:
        raise ValueError("Expected exactly one matching OpenCL device")
    return cl.Context(devices=devices)


def compile_once(ctx, code):
    """Check the compiled entry point before binding any host buffers."""
    import pyopencl as cl

    program = cl.Program(ctx, code.decode("utf-8")).build(options=["-cl-kernel-arg-info"])
    if program.kernel_names != "relu":
        raise ValueError("Expected a single relu kernel")
    kernel = cl.Kernel(program, "relu")
    address = cl.kernel_arg_address_qualifier
    info = cl.kernel_arg_info
    const = cl.kernel_arg_type_qualifier.CONST
    expected = (("float*", address.GLOBAL, True), ("float*", address.GLOBAL, False),
                ("int", address.PRIVATE, False))
    if kernel.num_args != len(expected):
        raise ValueError("Invalid ReLU argument count")
    for i, (name, space, readonly) in enumerate(expected):
        if ("".join(kernel.get_arg_info(i, info.TYPE_NAME).split()) != name
                or kernel.get_arg_info(i, info.ADDRESS_QUALIFIER) != space
                or (space == address.GLOBAL and
                    bool(kernel.get_arg_info(i, info.TYPE_QUALIFIER) & const) != readonly)):
            raise ValueError("Invalid ReLU argument type")
    binary, = program.binaries
    if not binary:
        raise ValueError("Missing OpenCL binary")
    return binary


def load(ctx, blob, witness):
    """Query the executable of the bound kernel, independently of the input filename."""
    import pyopencl as cl

    program = cl.Program(ctx, ctx.devices, [blob]).build()
    kernel = cl.Kernel(program, "relu")
    loaded, = kernel.program.binaries
    if not loaded:
        raise ValueError("Driver did not expose the loaded program")
    witness["loaded"] = digest(loaded)
    if loaded != blob:
        raise ValueError("Loaded executable differs from submitted binary")
    return kernel


def verify(x, before, after, output, offset):
    """Observe both guards and both inputs before attributing any numerical failure."""
    import numpy as np

    if (offset <= 0 or x.ndim != 1 or not x.size or before.shape != (x.size + 2 * offset,)
            or output.shape != before.shape
            or x.shape != after.shape or any(a.dtype != np.float32 for a in
                                             (x, before, after, output))):
        raise ValueError("Incomplete buffer readback")
    if (not np.array_equal(x, after) or not np.array_equal(before[:offset], output[:offset])
            or not np.array_equal(before[-offset:], output[-offset:])):
        raise IncorrectResult("Write outside output range")
    if not np.array_equal(output[offset:-offset], np.maximum(x, 0)):
        raise IncorrectResult("Incorrect ReLU output")


def probe(kernel, count=257):
    """Time only the invocation and synchronization, then copy back every allocated element."""
    import numpy as np
    import pyopencl as cl

    offset = 32
    x = np.linspace(-8, 8, count, dtype=np.float32)
    before = np.full(count + 2 * offset, -37.0, dtype=np.float32)
    after, output = np.empty_like(x), np.empty_like(before)
    flags = cl.mem_flags
    ctx = kernel.context
    with cl.CommandQueue(ctx) as queue:
        src = cl.Buffer(ctx, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
        dst = cl.Buffer(ctx, flags.READ_WRITE | flags.COPY_HOST_PTR, hostbuf=before)
        start = time.perf_counter()
        kernel(queue, (count,), None, src, dst, np.int32(offset)).wait()
        elapsed = time.perf_counter() - start
        cl.enqueue_copy(queue, after, src).wait()
        cl.enqueue_copy(queue, output, dst).wait()
    verify(x, before, after, output, offset)
    return elapsed


def prepare(phase, workspace, attempt, request):
    """Leave a raw reason on every exit. Only the trusted adapter writes these records."""
    from inferrsi.harness.records.atomic_json import durable_write_json

    precheck = phase == "precheck"
    raw = attempt / (phase + "-operator.json")
    binary = attempt / "relu.bin"
    witness = {"verdict": "INCONCLUSIVE", "reason": "interrupted", "pid": os.getpid(),
               "attempt": request["attempt_id"], "revision": request["revision"],
               "run": request["run_id"], "service": request["service_id"]}
    durable_write_json(raw, witness)
    try:
        code = source(workspace)
        if code != source(attempt / "candidate"):
            raise ValueError("Workspace differs from the retained revision")
        witness["source"] = digest(code)
        lease = request["effective_config"]["lease"]
        ctx = context(lease)
        if precheck:
            blob = compile_once(ctx, code)
            with binary.open("xb") as file:
                file.write(blob)
            witness["build"] = digest(blob)
        else:
            previous = json.loads((attempt / "precheck-operator.json").read_bytes())
            if (previous["verdict"] != "PASS" or previous["pid"] == os.getpid()
                    or any(previous[key] != witness[key] for key in
                           ("attempt", "revision", "source", "run", "service"))):
                raise ValueError("Missing matching cold-start evidence")
            blob = binary.read_bytes()
            witness["build"] = previous["build"]
            if digest(blob) != witness["build"] or previous["loaded"] != witness["build"]:
                raise ValueError("Stale executable before service launch")
        operator = load(ctx, blob, witness)
        if witness["loaded"] != witness["build"]:
            raise ValueError("Device executable differs from candidate build")
        if precheck:
            probe(operator)
        witness.update(verdict="PASS", reason="verified")
        return operator
    except IncorrectResult as exc:
        witness.update(verdict="FAIL", reason=str(exc))
        raise
    except Exception as exc:
        witness["reason"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        raise
    finally:
        durable_write_json(raw, witness)
