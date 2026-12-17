# Benchmark-owned file digests and JSON evidence writes. The function bodies equal
# those in the other cores' copies; tests/test_artifact_helper_copies.py keeps them
# equal. Benchmark imports no other inferrsi module here.

import errno
import hashlib
import json
import os
import time
import uuid
from contextlib import suppress
from pathlib import Path

# Windows refuses os.replace while another handle holds the destination open.
# A bounded retry covers the observed contention without hiding a real failure.
REPLACE_ATTEMPTS = 8
REPLACE_DELAY_SECONDS = 0.05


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
