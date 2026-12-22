"""Frozen one-kernel Ascend precheck, service load and numerical controls."""

import json
import math
import os
import struct
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from inferrsi.harness.evaluator._device_runtime import allocation
from inferrsi.harness.records.atomic_json import durable_write_json

if __package__:
    from . import cann
else:
    import cann


class IncorrectResult(ValueError):
    pass


def pack(values, precision):
    if precision == "bf16":
        def rounded(value):
            bits, = struct.unpack("<I", struct.pack("<f", value))
            return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return struct.pack(f"<{len(values)}H", *map(rounded, values))
    fmt = {"fp16": "e", "fp32": "f"}[precision]
    return struct.pack(f"<{len(values)}{fmt}", *values)


def unpack(data, precision):
    if precision == "bf16":
        return [struct.unpack("<f", struct.pack("<I", n << 16))[0]
                for n, in struct.iter_unpack("<H", data)]
    fmt = {"fp16": "e", "fp32": "f"}[precision]
    return struct.unpack(f"<{len(data) // struct.calcsize(fmt)}{fmt}", data)


def inputs(config, seed):
    width, rows, dtype = config["width"], config["rows"], config["precision"]
    count = rows * width
    x = pack([2 * math.sin(i * 0.7 + seed) for i in range(count)], dtype)
    if config["operator"] == "rmsnorm":
        aux = [1 + 0.5 * math.cos(i + seed) for i in range(width)]
    elif config["operator"] == "swiglu":
        aux = [math.cos(i * 0.3 + seed) for i in range(count)]
    else:
        angles = [(i // (width // 2) + seed) * 10000 ** (-2 * (i % (width // 2)) / width)
                  for i in range(count // 2)]
        aux = [f(angle) for f in (math.cos, math.sin) for angle in angles]
    return x, pack(aux, dtype)


def reference(config, x, aux):
    width = config["width"]
    if config["operator"] == "rmsnorm":
        for start in range(0, len(x), width):
            row = x[start:start + width]
            rms = math.sqrt(math.fsum(v * v for v in row) / width + config["epsilon"])
            yield from (v * w / rms for v, w in zip(row, aux, strict=True))
    elif config["operator"] == "swiglu":
        yield from (v * w / (1 + math.exp(-v)) for v, w in zip(x, aux, strict=True))
    elif config["operator"] == "rope":
        half = width // 2
        for i, v in enumerate(x):
            j = i // width * half + i % half
            rotated = -x[i + half] if i % width < half else x[i - half]
            yield v * aux[j] + rotated * aux[j + len(x) // 2]
    else:
        raise ValueError("Unknown operator")


def probe(operator, count=257):
    config, invoke = operator
    dtype = config["precision"]
    x, aux = inputs(config, count)
    guard = bytes(range(64))
    buffers = [guard + data + guard for data in (x, aux, b"\xff" * len(x))]
    elapsed, observed = invoke(buffers, len(guard))
    if (len(observed) != 3 or any(type(a) is not bytes or len(a) != len(b)
                                  for a, b in zip(observed, buffers, strict=True))):
        raise ValueError("Incomplete buffer readback")
    out = observed[-1]
    if observed[:2] != buffers[:2] or not out.startswith(guard) or not out.endswith(guard):
        raise IncorrectResult("Write outside output range")
    expected = reference(config, unpack(x, dtype), unpack(aux, dtype))
    actual = unpack(out[len(guard):-len(guard)], dtype)
    for y, ref in zip(actual, expected, strict=True):
        if not math.isfinite(y) or abs(y - ref) > config["atol"] + config["rtol"] * abs(ref):
            raise IncorrectResult("Incorrect operator output")
    return elapsed


def source(workspace):
    path = workspace / "hotspot.cpp"
    if (workspace.is_symlink() or list(workspace.iterdir()) != [path] or path.is_symlink()
            or not path.is_file() or path.stat().st_nlink != 1):
        raise ValueError("Unexpected candidate tree")
    return path.read_bytes()


def device_code(image, size):
    """Identify the entire loadable payload of a self-contained Ascend ELF64 object."""
    if size == len(image) and size:
        return image
    if (len(image) < 64 or image[:7] != b"\x7fELF\x02\x01\x01"
            or struct.unpack_from("<HH", image, 16) != (1, 0x1029)):
        raise ValueError("Incomplete device image")
    table, = struct.unpack_from("<Q", image, 40)
    stride, count = struct.unpack_from("<HH", image, 58)
    if table < 64 or stride != 64 or table + stride * count > len(image):
        raise ValueError("Invalid section table")
    code = None
    for index in range(count):
        kind, flags, _, offset, length = struct.unpack_from(
            "<IQQQQ", image, table + index * stride + 4,
        )
        if kind in (4, 9):
            raise ValueError("Relocated kernel")
        if flags & 2:
            # Only one allocated section is admissible. It must be read-only executable data.
            if (code is not None or kind != 1 or flags != 6 or not size or length != size
                    or offset < 64 or offset + length > table):
                raise ValueError("Ambiguous device payload")
            code = image[offset:offset + length]
    if code is None:
        raise ValueError("Missing device payload")
    return code


def prepare(phase, workspace, attempt, request, resources=None):
    precheck = phase == "precheck"
    config = request["effective_config"]
    raw = attempt / f"{phase}-operator.json"
    witness = {"verdict": "INCONCLUSIVE", "reason": "interrupted", "dispatch": "stop",
               "binding": request, "pid": os.getpid()}
    durable_write_json(raw, witness)
    try:
        allocation("npu")
        if (config["lease"] != os.environ.get("INFERRSI_COLD_DEVICE")
                or config["visible_device"] != os.environ["ASCEND_RT_VISIBLE_DEVICES"]):
            raise ValueError("Cold lease mismatch")
        code = source(attempt / "candidate")
        if not code or source(workspace) != code:
            raise ValueError("Workspace differs from retained candidate")
        binary = attempt / "hotspot.o"
        previous_image = attempt / "precheck-loaded.bin"
        built_source = attempt / "built-source.cpp"
        if precheck:
            if binary.exists() or binary.is_symlink():
                raise ValueError("Nonempty build slot")
            with built_source.open("xb") as output:
                output.write(code)
            builder = Path(__file__).resolve().with_name("build.py")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            subprocess.run([sys.executable, "-I", "-B", builder, built_source,
                            binary, attempt / "effective-config.json"], cwd=builder.parent,
                           check=True, env=env)
        else:
            previous = json.loads((attempt / "precheck-operator.json").read_bytes())
            if (previous["binding"] != request or previous["pid"] == os.getpid()
                    or previous["dispatch"] != "continue"
                    or previous["verdict"] not in ("PASS", "INCONCLUSIVE")):
                raise ValueError("No matching precheck")
        if binary.is_symlink() or not binary.is_file() or binary.stat().st_nlink != 1:
            raise ValueError("Missing candidate build")
        image = binary.read_bytes()
        if not image or source(workspace) != code or built_source.read_bytes() != code:
            raise ValueError("Unverified candidate build")
        build = attempt / "precheck-build.bin"
        if precheck:
            with build.open("xb") as output:
                output.write(image)
        elif image != build.read_bytes():
            raise ValueError("Build changed before service launch")
        with ExitStack() as stack:
            version, readback, invoke = stack.enter_context(cann.load(image, config))
            witness["acl_version"] = version
            if not precheck and version != previous["acl_version"]:
                raise ValueError("AscendCL version changed")
            loaded = readback()
            if type(loaded) is not bytes or not loaded or loaded != readback():
                raise ValueError("Incomplete or unstable device image")
            expected = device_code(image, len(loaded))
            if not precheck and expected != previous_image.read_bytes():
                raise ValueError("Inconsistent device payload")
            witness.update(build_bytes=len(image), loaded_bytes=len(loaded))
            with (attempt / f"{phase}-loaded.bin").open("xb") as output:
                output.write(loaded)
            if loaded != expected:
                if precheck:
                    raise ValueError("Device image cannot be related to this build")
                raise IncorrectResult("Cold service loaded different device code")
            operator = config, invoke
            if precheck:
                end = time.monotonic() + config["probe_seconds"]
                for seed in (257, 389):
                    probe(operator, count=seed)
                    late = time.monotonic() >= end
                    if late:
                        break
            else:
                resources.enter_context(stack.pop_all())
        if precheck and late:
            witness.update(reason="stage_timeout", dispatch="continue")
            return {"status": "completed", "screening": "INCONCLUSIVE",
                    "dispatch": "continue", "reason": "stage_timeout"}
        witness.update(verdict="PASS", reason="verified", dispatch="continue")
        return {"status": "completed", "passed": True} if precheck else operator
    except IncorrectResult as exc:
        witness.update(verdict="FAIL", reason=str(exc))
        raise
    except Exception as exc:
        witness["reason"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if precheck and not isinstance(exc, cann.CleanupError):
            return {"status": "inconclusive", "message": witness["reason"]}
        raise
    finally:
        durable_write_json(raw, witness)
