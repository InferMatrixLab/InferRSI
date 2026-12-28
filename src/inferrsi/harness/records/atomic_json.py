# Harness-owned atomic JSON evidence writes. The bytes equal those written by
# inferrsi.apps.storage.artifacts.atomic_write_json; Harness does not import that module here.

import errno
import json
import os
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path

# Windows refuses os.replace while another handle holds the destination open.
# A bounded retry covers the observed contention without hiding a real failure.
REPLACE_ATTEMPTS = 8
REPLACE_DELAY_SECONDS = 0.05


def sync_directory(path: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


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


def durable_write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    """Flush a recovery record before publication and sync its directory."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # NamedTemporaryFile puts eight random characters between prefix and suffix.
    reserved = _windows_staging(path, path.with_name(f"{path.name}.XXXXXXXX.tmp"))
    if reserved:
        temporary, guard = reserved
    else:
        guard = None
        staged = tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f"{path.name}.",
            suffix=".tmp",
            delete=False,
        )
        temporary = Path(staged.name)
    try:
        if guard is not None:
            staged = os.fdopen(guard, "w", encoding="utf-8", closefd=False)
        with staged as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive:
            # Publish the complete file without replacing an earlier launch record.
            os.link(temporary, path)
        else:
            for attempt in range(REPLACE_ATTEMPTS):
                try:
                    temporary.replace(path)
                    temporary = None
                    break
                except PermissionError:
                    if attempt + 1 == REPLACE_ATTEMPTS:
                        raise
                    time.sleep(REPLACE_DELAY_SECONDS)
        sync_directory(path.parent)
    except BaseException:
        if temporary is not None:
            with suppress(OSError):
                _discard_staging(temporary, guard)
        raise
    else:
        if temporary is not None:
            # The exclusive link is visible. The staging name may already be
            # gone at the identity check, just as at unlink(missing_ok=True).
            with suppress(FileNotFoundError):
                _discard_staging(temporary, guard)
    finally:
        if guard is not None:
            os.close(guard)
