"""Private, same-directory staging files for Apps HTML and intake output."""

import errno
import os
import secrets
import string
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path


def ensure_output_parent(output: Path) -> None:
    parent = output.parent
    # Win32 can reject CreateDirectory on an existing, usable deep directory.
    if os.name == "nt" and parent.is_dir() and not parent.is_symlink():
        return
    parent.mkdir(parents=True, exist_ok=True)


def _units(path: str | Path) -> int:
    return len(str(path).encode("utf-16-le", "surrogatepass")) // 2


def _extended(path: Path) -> Path:
    value = str(path)
    if value.startswith("\\\\?\\"):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def _windows_file(output: Path, parent: Path) -> tuple[int, Path, bool]:
    import _winapi
    import msvcrt

    # The extended path must still refer to the caller's directory.
    if not os.path.samefile(output.parent, parent):
        raise OSError(errno.EINVAL, "Staging parent differs from target directory", output)
    target = output.name.rstrip(" .").casefold()
    for _ in range(128):
        # An 8.3 name avoids taking the output's short alias.
        stem = "".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(8))
        path = parent / (stem + ".tmp")
        if path.name == target:
            continue
        try:
            # FILE_SHARE_READ | FILE_SHARE_DELETE (5) keeps new output readable.
            # FILE_SHARE_DELETE lets us rename the open source. Windows refuses
            # replacement of this live destination by another publisher.
            # CREATE_NEW (1), FILE_ATTRIBUTE_NORMAL (0x80).
            handle = _winapi.CreateFile(str(path), _winapi.GENERIC_WRITE, 5, 0, 1, 0x80, 0)
        except FileExistsError:
            continue
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            with suppress(OSError):
                path.unlink()
            _winapi.CloseHandle(handle)
            raise
        return fd, path, True
    raise OSError(errno.EBUSY, "No free staging file name", output)


def _reserve(output: Path, prefix: str) -> tuple[int, Path, bool]:
    if os.name == "nt":
        full = Path(os.path.abspath(output))
        ordinary = not str(full).startswith("\\\\?\\")
        leaf = prefix + "00000000.tmp"
        if "~" in output.name or _units(leaf) > 255 or (
            ordinary and _units(full.with_name(leaf)) >= 260
        ):
            return _windows_file(output, _extended(full).parent)
    fd, name = tempfile.mkstemp(dir=output.parent, prefix=prefix, suffix=".tmp")
    return fd, Path(name), False


@contextmanager
def staged(output: Path, prefix: str, mode: str, **kwargs):
    """Keep the Win32 handle through publication. Never clean up a name we moved away from."""
    fd, path, hold = _reserve(output, prefix)
    try:
        with os.fdopen(fd, mode, closefd=not hold, **kwargs) as stream:
            yield stream
        os.replace(path, output)
    except BaseException:
        with suppress(OSError):
            if not hold or os.path.samestat(os.fstat(fd), os.stat(path, follow_symlinks=False)):
                path.unlink()
        raise
    finally:
        if hold:
            os.close(fd)
