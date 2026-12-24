"""Identify the allocated device, loaded native libraries and process threads."""

import inspect
import os
import re
import shutil
import subprocess
from pathlib import Path

from ..records.artifact_primitives import sha256
from ._tensor_entry import CoverageGap


def allocation(backend):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if backend == "npu":
        ascend = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
        if not re.fullmatch(r"[0-9]+", ascend) or (visible and ascend != visible):
            raise CoverageGap("no_single_ascend_allocation")
    elif backend != "cuda" or not re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)", visible):
        raise CoverageGap("no_single_cuda_allocation")


def thread_count():
    try:
        return len(os.listdir("/proc/self/task"))
    except FileNotFoundError:
        import psutil

        return psutil.Process().num_threads()


def _mapped_paths():
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except FileNotFoundError:
        import psutil

        try:
            return {Path(region.path) for region in psutil.Process().memory_maps()}
        except (psutil.Error, NotImplementedError) as error:
            raise CoverageGap("native_library_maps_unavailable") from error
    return {Path(parts[5]) for line in lines if len(parts := line.split(maxsplit=5)) == 6}


def fingerprints(torch, qwen2, backend):
    names = (("libtorch_cuda", "libcudart", "torch_cuda.", "cudart64") if backend == "cuda"
             else ("libtorch_npu", "libascendcl"))
    libraries = {}
    readelf = shutil.which("readelf")
    for path in sorted(_mapped_paths()):
        if not path.name.lower().startswith(names):
            continue
        build_id = None
        if readelf and ".so" in path.suffixes:
            try:
                result = subprocess.run([readelf, "-n", str(path)], capture_output=True,
                                        text=True, timeout=5, check=True)
                build_id = re.search(r"Build ID: ([0-9a-f]+)", result.stdout)
            except (OSError, subprocess.SubprocessError):
                pass
        libraries[path.name] = build_id[1] if build_id else sha256(path)
    if not libraries:
        raise CoverageGap("missing_native_library_fingerprint")
    return {
        "qwen2": sha256(Path(inspect.getfile(qwen2))),
        "torch": str(torch.__version__),
        "torch_extension": sha256(Path(torch._C.__file__)),
        "native_build_ids": libraries,
    }
