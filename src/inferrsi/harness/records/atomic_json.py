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


def _short_windows_staging(path: Path, temporary: Path):
    if os.name != "nt":
        return None
    absolute = os.path.abspath(temporary)
    units = len(absolute.encode("utf-16-le", "surrogatepass")) // 2
    if units < 260 or absolute.startswith("\\\\?\\"):
        return None
    budget = 259 - units + len(temporary.name.encode("utf-16-le", "surrogatepass")) // 2
    if budget < 1:
        return None
    # No extension or device names. Even a one-unit budget gets distinct attempts.
    token = uuid.uuid4()
    prefix = token.hex[:min(7, budget - 1)]
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    for offset in range(len(alphabet)):
        name = prefix + alphabet[(token.int + offset) % len(alphabet)]
        if name.upper() == path.name.rstrip(" .").upper():
            continue
        try:
            return path.with_name(name).open("x", encoding="utf-8")
        except FileExistsError:
            continue
    raise OSError(errno.EBUSY, "No free JSON staging name", path.parent)


def atomic_write_json(path: Path, value: object) -> None:
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    for attempt in range(REPLACE_ATTEMPTS):
        regular = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            staged = _short_windows_staging(path, regular) or regular.open("x", encoding="utf-8")
            break
        except FileExistsError:
            if attempt + 1 == REPLACE_ATTEMPTS:
                raise
    temporary = Path(staged.name)
    try:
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
            temporary.unlink()
        raise


def durable_write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    """Flush a recovery record before publication and sync its directory."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # NamedTemporaryFile puts eight random characters between prefix and suffix.
    staged = _short_windows_staging(path, path.with_name(f"{path.name}.XXXXXXXX.tmp"))
    if staged is None:
        staged = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f"{path.name}.", suffix=".tmp", delete=False,
        )
    temporary = Path(staged.name)
    try:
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
                temporary.unlink()
        raise
    if temporary is not None:
        temporary.unlink(missing_ok=True)
