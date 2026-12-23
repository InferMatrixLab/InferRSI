"""Replay a frozen pointer ABI and compare complete, independently captured buffers."""

import math
import struct

from ..records import service_io

SEEDS = (257, 389, 513)
GUARD = bytes(range(64))
_FORMAT = {"fp16": "e", "bf16": "H", "fp32": "f", "int32": "i", "int64": "q"}


class IncorrectResult(ValueError):
    """A complete candidate readback contradicts a valid baseline observation."""


def pack(values, precision):
    if precision == "bf16":
        def rounded(value):
            bits, = struct.unpack("<I", struct.pack("<f", value))
            return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        return struct.pack(f"<{len(values)}H", *map(rounded, values))
    fmt = _FORMAT[precision]
    return struct.pack(f"<{len(values)}{fmt}", *values)


def unpack(data, precision):
    if precision == "bf16":
        return [struct.unpack("<f", struct.pack("<I", n << 16))[0]
                for n, in struct.iter_unpack("<H", data)]
    fmt = _FORMAT[precision]
    return struct.unpack(f"<{len(data) // struct.calcsize(fmt)}{fmt}", data)


def validate(arguments):
    """Reject ill-defined tasks before a campaign or device allocation starts."""
    if not isinstance(arguments, list) or not arguments:
        raise ValueError("Missing argument layout")
    seen = set()
    for arg in arguments:
        if not isinstance(arg, dict):
            raise ValueError("Invalid argument")
        name = arg.get("name")
        shape, dtype, mode = arg.get("shape"), arg.get("dtype"), arg.get("mode")
        if (not isinstance(name, str) or not name.isidentifier() or name in seen
                or not isinstance(shape, list) or not shape
                or not all(type(n) is int and n > 0 for n in shape)
                or not isinstance(dtype, str) or dtype not in _FORMAT
                or mode not in ("input", "output", "inout")
                or arg.keys() - {"name", "shape", "dtype", "mode", "values", "samples"}):
            raise ValueError("Invalid argument layout")
        seen.add(name)
        if "samples" in arg and ("values" in arg or not isinstance(arg["samples"], list)
                                 or len(arg["samples"]) != len(SEEDS)):
            raise ValueError("Expected one capture per probe")
        samples = arg.get("samples", [arg["values"]] if "values" in arg else [])
        if (mode == "output" and samples) or (
                mode != "output" and dtype.startswith("int") and not samples):
            raise ValueError("Index inputs require explicit values and outputs must be empty")
        for sample in samples:
            if (not isinstance(sample, list) or len(sample) != math.prod(shape)
                    or not all(map(service_io.finite_number, sample))):
                raise ValueError("Invalid captured input")
            try:
                data = unpack(pack(sample, dtype), dtype)
            except (OverflowError, struct.error) as exc:
                raise ValueError("Input outside declared dtype") from exc
            if not all(map(math.isfinite, data)):
                raise ValueError("Nonfinite captured input")
    if all(arg["mode"] == "input" for arg in arguments):
        raise ValueError("No writable buffer")


def validate_config(config):
    """Enforce the same numerical contract on the selected profile and the frozen request."""
    if not service_io.positive_number(config.get("probe_seconds")):
        raise ValueError("Invalid probe budget")
    for key in ("atol", "rtol"):
        if not service_io.finite_number(config.get(key)) or config[key] < 0:
            raise ValueError(f"Invalid operator tolerance: {key}")
    validate(config.get("arguments"))


def buffers(arguments, seed):
    """Materialize identical input bytes, including alignment and both red zones."""
    result = []
    for position, arg in enumerate(arguments):
        dtype, size = arg["dtype"], math.prod(arg["shape"])
        if arg["mode"] == "output":
            width = struct.calcsize(_FORMAT[dtype])
            empty = ((b"\x00" * (width - 1) + b"\x80") if dtype.startswith("int")
                     else b"\xff" * width)
            data = empty * size
        else:
            values = arg.get("values")
            if "samples" in arg:
                values = arg["samples"][SEEDS.index(seed)]
            if values is None:
                values = [math.sin(seed + 17 * position + i * 0.7) for i in range(size)]
            data = pack(values, dtype)
        result.append(GUARD + data + GUARD)
    return result


def readback(initial, raw):
    """Recover a complete ordered capture without trusting lengths from a producer."""
    if len(raw) != sum(map(len, initial)):
        raise ValueError("Incomplete buffer readback")
    offset = 0
    for buf in initial:
        yield raw[offset:offset + len(buf)]
        offset += len(buf)


def _tolerance(config, ref):
    tolerance = config["atol"] + config["rtol"] * abs(ref)
    if not math.isfinite(tolerance):
        raise ValueError("Nonfinite effective tolerance")
    return tolerance


def check(config, initial, observed, expected=None):
    """Only a validated reference can turn a candidate discrepancy into a rejection."""
    args = config["arguments"]
    if (len(observed) != len(initial) or any(type(a) is not bytes or len(a) != len(b)
                                            for a, b in zip(observed, initial, strict=True))):
        raise ValueError("Incomplete buffer readback")
    reference = expected is None
    error = ValueError if reference else IncorrectResult
    inner = slice(len(GUARD), -len(GUARD))
    for index, (arg, before, after) in enumerate(zip(args, initial, observed, strict=True)):
        if (not after.startswith(GUARD) or not after.endswith(GUARD)
                or (arg["mode"] == "input" and before != after)):
            raise error("Write outside output range")
        if arg["mode"] == "input":
            continue
        dtype = arg["dtype"]
        actual = unpack(after[inner], dtype)
        if reference:
            if not all(map(math.isfinite, actual)):
                raise ValueError("Nonfinite reference output")
            if not dtype.startswith("int"):
                _tolerance(config, max(map(abs, actual)))
            if dtype.startswith("int") and arg["mode"] == "output":
                if -(1 << (struct.calcsize(_FORMAT[dtype]) * 8 - 1)) in actual:
                    raise ValueError("Unwritten reference output")
        elif dtype.startswith("int"):
            if after != expected[index]:
                raise error("Incorrect operator output")
        else:
            target = unpack(expected[index][inner], dtype)
            for y, ref in zip(actual, target, strict=True):
                tolerance = _tolerance(config, ref)
                if not math.isfinite(y) or abs(y - ref) > tolerance:
                    raise error("Incorrect operator output")
