"""Keep private measurement evidence outside the read domain of local candidate processes."""

import os
import stat
import struct
import sys
from pathlib import Path

# These Linux architectures share the generic Landlock syscall numbers.
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _REFER, _TRUNCATE = 1 << 4, 1 << 5, 1 << 13, 1 << 14


def command_prefix(environment):
    """Enter the read domain before site initialization can import candidate modules."""
    if not environment or "INFERRSI_S4_PRIVATE" not in environment:
        return ()
    if sys.platform != "linux" or os.uname().machine not in {"aarch64", "x86_64"}:
        raise OSError("Private S4 measurements require Linux Landlock on x86_64 or aarch64")
    return sys.executable, "-I", "-S", str(Path(__file__).resolve())


def _landlock():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(_CREATE_RULESET, 0, 0, 1)
    if abi < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"Landlock failed: {os.strerror(code)}")
    if abi < 2:
        raise OSError("Private S4 measurements require Landlock ABI 2")
    return libc, abi


def require_isolation(environment, private):
    """Fail before dispatch if the mandatory matrix launcher would be bypassed."""
    if (not environment or environment.get("INFERRSI_S4_PRIVATE") != str(private)
            or not private.is_dir() or private.resolve() != private
            or not command_prefix(environment)):
        raise ValueError("Unverified S4 private measurement isolation")
    _landlock()


def _restrict(private):
    """Grant reads on sibling subtrees, never on an ancestor of the excluded directory."""
    import ctypes
    import tempfile

    libc, abi = _landlock()

    def checked(result):
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, f"Landlock failed: {os.strerror(code)}")
        return result

    if not private.is_dir() or private.resolve() != private or private == private.parent:
        raise ValueError("Invalid private measurement directory")
    # An ancestor such as /tmp cannot grant reads of future children. Keep temporary
    # files below the existing launch directory in that case.
    if private.is_relative_to(tempfile.gettempdir()):
        scratch = Path(os.environ.get("INFERRSI_ATTEMPT_REQUEST", private)).parent / "runtime-tmp"
        scratch.mkdir(mode=0o700, exist_ok=True)
        os.environ["TMPDIR"] = str(scratch)
    files = _WRITE_FILE | _READ_FILE | (_TRUNCATE if abi >= 3 else 0)
    access = ctypes.c_uint64(files | _READ_DIR | _REMOVE_DIR | _REMOVE_FILE | _REFER)
    ruleset = checked(libc.syscall(_CREATE_RULESET, ctypes.byref(access), ctypes.sizeof(access), 0))
    try:
        for excluded in (private, *private.parents[:-1]):
            with os.scandir(excluded.parent) as entries:
                for entry in entries:
                    if entry.name == excluded.name:
                        continue
                    try:
                        fd = os.open(entry.path, os.O_PATH | os.O_NOFOLLOW)
                    except (FileNotFoundError, PermissionError):
                        continue
                    try:
                        mode = os.fstat(fd).st_mode
                        if stat.S_ISLNK(mode):
                            continue
                        allowed = access.value if stat.S_ISDIR(mode) else files
                        rule = struct.pack("=Qi", allowed, fd)
                        checked(libc.syscall(_ADD_RULE, ruleset, 1, rule, 0))
                    finally:
                        os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall(_RESTRICT_SELF, ruleset, 0))
    finally:
        os.close(ruleset)


if __name__ == "__main__":
    _restrict(Path(os.environ.pop("INFERRSI_S4_PRIVATE")))
    os.execvpe(sys.argv[1], sys.argv[1:], os.environ)
