"""Compile one frozen translation unit for syntax inside a resource-limited Linux namespace."""

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


def _command(work, entry):
    sandbox = shutil.which("bwrap")
    if not sandbox:
        raise OSError("C++ probe sandbox unavailable")
    command = [sandbox, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
               "--setenv", "PATH", "/usr/bin", "--setenv", "LC_ALL", "C"]
    for path in ("/usr/bin", "/usr/include", "/usr/lib", "/usr/lib64", "/lib", "/lib64"):
        if Path(path).is_dir():
            command.extend(["--ro-bind", path, path])
    return [*command, "--ro-bind", str(work), "/work", "--chdir", "/work", "--tmpfs", "/tmp",
            "--proc", "/proc", "--dev", "/dev", "--", "/usr/bin/prlimit", "--cpu=5",
            "--as=536870912", "--fsize=65536", "--core=0", "--", "/usr/bin/g++",
            "-std=c++17", "-fsyntax-only", "-fmax-errors=1", "-fdiagnostics-format=json",
            "-x", "c++", "/work/" + entry]


def check(work: Path, entry: str, deadline: float) -> tuple[int, bytes]:
    remaining = deadline - time.time()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("C++17 syntax check", 0)
    with tempfile.TemporaryFile() as errors:
        result = subprocess.run(_command(work, entry), cwd=work, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=errors, timeout=remaining,
                                env={"PATH": os.defpath, "LC_ALL": "C"})
        errors.seek(0)
        return result.returncode, errors.read(65536)
