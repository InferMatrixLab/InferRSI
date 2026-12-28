"""Synthetic host implementation of the device boundary for the managed service tests."""

import struct
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class CleanupError(RuntimeError):
    pass


def software_versions():
    return "test", "test"


@contextmanager
def load(image, config):
    service = sys.argv[1] == "service"
    reads = 0

    def readback():
        nonlocal reads
        reads += 1
        if image == b"unstable" and reads > 1:
            return b"mismatch"
        if image == b"stale" and service:
            return b"older"
        if image == b"stale-a2" and service and Path(sys.argv[3]).name == "a2":
            return b"older-a2"
        if image == b"missing" and service:
            return b""
        return image

    calls = 0

    def invoke(buffers, offset):
        nonlocal calls
        calls += 1
        if service and image == b"missing-probe" and calls == 2:
            raise ValueError("No device readback")
        x, weights = [struct.unpack("<4f", v[offset:-offset]) for v in buffers[:2]]
        values = [v * w for v, w in zip(x, weights, strict=True)]
        faults = {1: b"warmup", 2: b"measure", 3: b"quality", 4: b"quality"}
        if image == b"value" or (service and image == faults.get(calls)):
            values[0] += 1.0
        out = bytearray(buffers[2])
        struct.pack_into("<4f", out, offset, *values)
        if image == b"guard" or (image == b"quality-guard" and service and calls == 3):
            out[-1] ^= 1
        if image == b"input":
            buffers = [buffers[0], bytes(len(buffers[1])), buffers[2]]
        if image == b"unwritten":
            out[-offset - 4:-offset] = buffers[2][-offset - 4:-offset]
        if image == b"partial":
            out.pop()
        if image in (b"late", b"late-unclean") and not service:
            time.sleep(config["probe_seconds"] * 2)
        return (2.0 if image == b"baseline" else 1.0), [*buffers[:2], bytes(out)]

    yield [9, 1, 0], readback, invoke
    if image == b"unclean-short" and not service and calls == 3:
        raise CleanupError("Short measurement cleanup unverified")
    if image == b"late-unclean" or (image == b"unclean-service" and service):
        raise CleanupError("Cleanup unverified")
