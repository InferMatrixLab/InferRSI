# Apps-owned file digests, file locks and JSON evidence writes. The function bodies equal
# those in the other cores' copies; tests/test_artifact_helper_copies.py keeps them equal.
# Apps imports no other inferrsi module here.

import errno
import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager, suppress
from pathlib import Path

# Windows refuses os.replace while another handle holds the destination open.
# A bounded retry covers the observed contention without hiding a real failure.
REPLACE_ATTEMPTS = 8
REPLACE_DELAY_SECONDS = 0.05


@contextmanager
def file_lock(path: Path):
    """Hold a nonblocking OS file lock, released even if the process crashes."""
    with path.open("a+b", buffering=0) as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except PermissionError as error:
                if error.errno != errno.EACCES:
                    raise
                # LK_NBLCK reports a lock violation as EACCES.
                raise BlockingIOError(errno.EAGAIN, "File lock is held", path) from error
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            # Windows can lock past EOF. Only the owner may initialize byte zero.
            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b"0")
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _windows_staging(path: Path, regular: Path):
    """Extend only a private staging path that would exceed the Win32 limit."""
    if os.name != "nt":
        return None
    absolute = os.path.abspath(regular)
    units = len(absolute.encode("utf-16-le", "surrogatepass")) // 2
    if absolute.startswith("\\\\?\\") or units < 260:
        return None

    import _winapi
    import msvcrt

    # Extended paths bypass Win32 normalization. Check the directory by identity.
    extended = (
        "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
    )
    parent = Path(extended).parent
    if not os.path.samefile(parent, path.parent):
        raise OSError(errno.EINVAL, "Staging directory differs from target directory", path)

    target = path.name.rstrip(" .").upper()
    for _ in range(128):
        # A random 8.3 leaf needs no short alias and cannot overflow a long component.
        stage = parent / (uuid.uuid4().hex[:8] + ".tmp")
        if len(stage.name.encode("utf-16-le")) // 2 > 255:
            raise OSError(errno.ENAMETOOLONG, "Staging name exceeds 255 UTF-16 units", stage)
        if stage.name.upper() == target:
            continue
        try:
            # FILE_SHARE_READ | FILE_SHARE_DELETE (5) keeps the published name
            # readable before close, including immediately after a hard link.
            # CREATE_NEW reserves the name. FILE_SHARE_DELETE lets us rename the
            # source while the open handle prevents replacing it as a destination.
            handle = _winapi.CreateFile(str(stage), _winapi.GENERIC_WRITE, 5, 0, 1, 0x80, 0)
        except FileExistsError:
            continue
        try:
            fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY | os.O_NOINHERIT)
        except BaseException:
            with suppress(OSError):
                stage.unlink()
            _winapi.CloseHandle(handle)
            raise
        return stage, fd
    raise OSError(errno.EBUSY, "No free JSON staging name", path.parent)


def _discard_staging(stage: Path, fd: int | None) -> None:
    # Never remove a replacement at a reused name, including after an exclusive link.
    if fd is None or os.path.samestat(os.fstat(fd), stage.lstat()):
        stage.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: object, *, indent: int | None = 2) -> None:
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    guard = None
    for attempt in range(REPLACE_ATTEMPTS):
        temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        if reserved := _windows_staging(path, temporary):
            temporary, guard = reserved
            break
        try:
            staged = temporary.open("x", encoding="utf-8")
            break
        except FileExistsError:
            if attempt + 1 == REPLACE_ATTEMPTS:
                raise
    try:
        if guard is not None:
            staged = os.fdopen(guard, "w", encoding="utf-8", closefd=False)
        with staged as stream:
            stream.write(payload)
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt + 1 == REPLACE_ATTEMPTS:
                    raise
                time.sleep(REPLACE_DELAY_SECONDS)
    except BaseException:
        with suppress(OSError):
            _discard_staging(temporary, guard)
        raise
    finally:
        if guard is not None:
            os.close(guard)
