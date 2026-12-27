"""Load one self-contained Ascend C vector kernel under the scheduler's existing lease."""

import ctypes as c
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path


class CleanupError(RuntimeError):
    pass


def _version(path):
    try:
        fields = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    return next((line.partition("=")[2].strip() for line in fields
                 if line.lower().startswith("version=")), None)


def software_versions():
    """Bind the toolkit record to the mapped AscendCL library in this process."""
    c.CDLL("libascendcl.so")
    libraries = {Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                 if "/libascendcl.so" in line}
    if len(libraries) != 1:
        return None
    library = libraries.pop().resolve()
    driver = _version(Path("/usr/local/Ascend/driver/version.info"))
    for parent in library.parents:
        toolkit = (_version(parent / "ascend_toolkit_install.info")
                   or _version(parent / "version.info"))
        if toolkit:
            return driver, toolkit
    return None


def _release(api, *args):
    try:
        _call(api, *args)
    except Exception as exc:
        raise CleanupError(str(exc)) from exc


def _call(api, *args):
    code = api(*args)
    if code:
        raise ValueError(f"{api.__name__} returned {code}")


def _read(lib, address, size):
    buffer = c.create_string_buffer(size)
    _call(lib.aclrtMemcpy, buffer, c.c_size_t(size), address, c.c_size_t(size), 2)
    return buffer.raw


def _invoke(lib, function, stream, buffers, offset):
    with ExitStack() as allocations:
        addresses = []
        for data in buffers:
            address = c.c_void_p()
            size = c.c_size_t(len(data))
            _call(lib.aclrtMalloc, c.byref(address), size, 2)
            allocations.callback(_release, lib.aclrtFree, address)
            _call(lib.aclrtMemcpy, address, size, data, size, 1)
            addresses.append(address)
        pointers = [c.c_void_p(ptr.value + offset) for ptr in addresses]
        args = (c.c_void_p * len(pointers))(*(c.addressof(ptr) for ptr in pointers))
        start = time.perf_counter()
        _call(lib.aclrtLaunchKernelWithArgsArray, function, 1, stream, None, args)
        _call(lib.aclrtSynchronizeStream, stream)
        elapsed = time.perf_counter() - start
        observed = [_read(lib, ptr, len(data))
                    for ptr, data in zip(addresses, buffers, strict=True)]
        return elapsed, observed


@contextmanager
def load(image, config):
    """Bind device, ABI, readback and all subsequent launches to one handle and context."""
    lib = c.CDLL("libascendcl.so")
    for name in ("aclFinalize", "aclrtResetDevice", "aclrtDestroyStream", "aclrtBinaryUnLoad",
                 "aclrtFree"):
        getattr(lib, name)
    with ExitStack() as resources:
        _call(lib.aclInit, None)
        resources.callback(_release, lib.aclFinalize)
        count, physical = c.c_uint32(), c.c_int32()
        _call(lib.aclrtGetDeviceCount, c.byref(count))
        _call(lib.aclrtGetPhyDevIdByLogicDevId, 0, c.byref(physical))
        if count.value != 1 or str(physical.value) != config["lease"]:
            raise ValueError("Expected a single leased physical NPU")
        _call(lib.aclrtSetDevice, 0)
        resources.callback(_release, lib.aclrtResetDevice, 0)
        lib.aclrtGetSocName.restype = c.c_char_p
        if lib.aclrtGetSocName() != config["soc"].encode():
            raise ValueError("Unexpected Ascend SoC")
        version = [c.c_int32() for _ in range(3)]
        _call(lib.aclrtGetVersion, *(c.byref(i) for i in version))
        stream, binary, function = c.c_void_p(), c.c_void_p(), c.c_void_p()
        _call(lib.aclrtCreateStream, c.byref(stream))
        resources.callback(_release, lib.aclrtDestroyStream, stream)
        _call(lib.aclrtBinaryLoadFromData, image, c.c_size_t(len(image)), None, c.byref(binary))
        resources.callback(_release, lib.aclrtBinaryUnLoad, binary)
        _call(lib.aclrtBinaryGetFunction, binary, b"hotspot", c.byref(function))
        params = c.c_size_t()
        _call(lib.aclrtFunctionGetParamCount, function, c.byref(params))
        if params.value != len(config["arguments"]):
            raise ValueError("Incompatible kernel pointer count")
        for i in range(params.value):
            offset, size = c.c_size_t(), c.c_size_t()
            _call(lib.aclrtFunctionGetParamInfo, function, c.c_size_t(i),
                  c.byref(offset), c.byref(size))
            if (offset.value, size.value) != (8 * i, 8):
                raise ValueError("Incompatible kernel arguments")
        address, length = c.c_void_p(), c.c_size_t()
        _call(lib.aclrtBinaryGetDevAddress, binary, c.byref(address), c.byref(length))
        if not address.value or not 0 < length.value <= len(image):
            raise ValueError("Incomplete device image")

        def readback():
            return _read(lib, address, length.value)

        def invoke(buffers, offset):
            return _invoke(lib, function, stream, buffers, offset)

        yield [i.value for i in version], readback, invoke
