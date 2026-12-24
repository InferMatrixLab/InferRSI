"""Read one explicitly selected Omni summary. No session, worker or evaluation."""

from __future__ import annotations

import os
import stat
from contextlib import ExitStack
from pathlib import Path

from inferrsi.benchmark.omni_http.offline import MAX_BYTES, OmniReport, interpret_omni_report


def _windows_open(path: Path, directory: bool) -> int:
    # Keep each parent open without FILE_SHARE_DELETE until the final path check.
    # os.open alone follows junctions and file symlinks on Windows.
    import _winapi
    import msvcrt

    open_reparse_point = 0x00200000
    backup_semantics = 0x02000000
    share_read, share_write = 1, 2
    handle = _winapi.CreateFile(
        str(path), _winapi.GENERIC_READ, share_read | (share_write if directory else 0),
        0, _winapi.OPEN_EXISTING, open_reparse_point | (backup_semantics if directory else 0), 0,
    )
    try:
        if _winapi.GetFileType(handle) != _winapi.FILE_TYPE_DISK:
            raise ValueError("unsafe_report")
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _winapi.CloseHandle(handle)
        raise


def _check_path(path: Path) -> None:
    if not path.name or ".." in path.parts or path.anchor.startswith(("//", "\\\\")):
        raise ValueError("unsafe_report")
    if os.name == "nt":
        import ctypes

        # Reject drive-relative paths, streams, device names, network drives and aliases.
        if path.drive and not path.root:
            raise ValueError("unsafe_report")
        for part in path.parts[bool(path.anchor):]:
            reserved = os.path.isreserved(part) if hasattr(os.path, "isreserved") else (
                Path(part).is_reserved()
            )
            if reserved or ":" in part or part.endswith((" ", ".")):
                raise ValueError("unsafe_report")
        if ctypes.windll.kernel32.GetDriveTypeW(path.absolute().anchor) not in (2, 3, 6):
            raise ValueError("unsafe_report")


def _check_object(info: os.stat_result, directory: bool) -> None:
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("unsafe_report")
    if not info.st_ino or not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise ValueError("unsafe_report")
    if not directory:
        if info.st_nlink != 1:
            raise ValueError("unsafe_report")
        if info.st_size > MAX_BYTES:
            raise ValueError("invalid_report_size")


def _identity(info: os.stat_result) -> tuple:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _read_bytes(path: Path) -> bytes:
    _check_path(path)
    path = path.absolute()
    # Walk from the root, never through a resolved version of the user's path.
    with ExitStack() as handles:
        parent = None
        bindings = []
        for part in [*reversed(path.parents), path]:
            directory = part != path
            name = part if os.name == "nt" or parent is None else part.name
            before = os.stat(name, dir_fd=parent, follow_symlinks=False)
            _check_object(before, directory)
            if os.name == "nt":
                fd = _windows_open(part, directory)
            else:
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                fd = os.open(name, flags | (os.O_DIRECTORY if directory else 0), dir_fd=parent)
            handles.callback(os.close, fd)
            opened = os.fstat(fd)
            _check_object(opened, directory)
            if not os.path.samestat(before, opened):
                raise ValueError("report_changed")
            bindings.append((name, parent, before))
            if os.name != "nt":
                parent = fd

        # Windows can report different ctimes for stat and fstat on the same file.
        # Compare ctime within each view and size/mtime across the two views.
        if (before.st_size, before.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
            raise ValueError("report_changed")
        with open(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) != opened.st_size or _identity(opened) != _identity(os.fstat(fd)):
            raise ValueError("report_changed")
        for name, parent, original in bindings:
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)
            _check_object(current, stat.S_ISDIR(original.st_mode))
            if not os.path.samestat(original, current):
                raise ValueError("report_changed")
        if _identity(current) != _identity(before):
            raise ValueError("report_changed")
        return data


def read_omni_report(
    path: str | Path, *, client: dict | None = None, server: dict | None = None
) -> OmniReport:
    """Return offline facts and gaps, or a stable reason code without file contents."""
    try:
        data = _read_bytes(Path(path))
    except (OSError, ValueError, TypeError, AttributeError, ImportError, OverflowError):
        raise ValueError("unreadable_report") from None
    return interpret_omni_report(data, client=client, server=server)
