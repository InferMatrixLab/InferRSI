"""Private, same-directory staging files for Apps HTML and intake output."""

import errno
import os
import secrets
import string
from pathlib import Path

_ALPHABET = string.ascii_lowercase + string.digits + "_"


def ensure_output_parent(output: Path) -> None:
    parent = output.parent
    # Win32 can reject CreateDirectory on an existing, usable deep directory.
    if os.name == "nt" and parent.is_dir() and not parent.is_symlink():
        return
    parent.mkdir(parents=True, exist_ok=True)


def _short_name_length(output: Path, prefix: str) -> int | None:
    if os.name != "nt":
        return None
    # Include the separator once, including at a drive root. Leave room for NUL.
    parent = os.path.join(os.path.abspath(output.parent), "")
    if not parent.startswith("\\\\?\\"):
        budget = 259 - len(parent.encode("utf-16-le", "surrogatepass")) // 2
        ordinary = len(f"{prefix}00000000.tmp".encode("utf-16-le", "surrogatepass")) // 2
        if 0 < budget < ordinary:
            return min(8, budget)
    # An eight-character leaf cannot produce a long file's 8.3 alias.
    return 8 if "~" in output.name else None


def _tokens(length: int):
    if length == 1:
        start = secrets.randbelow(len(_ALPHABET))
        yield from _ALPHABET[start:] + _ALPHABET[:start]
    else:
        # Keep short tokens clear of DOS device names such as NUL and COM1.
        alphabet = "0123456789abcdef" if length <= 4 else _ALPHABET
        for _ in range(128):
            yield "".join(secrets.choice(alphabet) for _ in range(length))


def create_staging_file(output: Path, prefix: str) -> tuple[int, Path]:
    """Reserve a private sibling without ever opening the output as the stage."""
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    target = output.name.rstrip(" .").casefold()
    short = _short_name_length(output, prefix)
    for token in _tokens(short or 8):
        name = token if short else f"{prefix}{token}.tmp"
        if name.casefold() == target or (short and name[0] == target[:1]):
            continue
        candidate = output.with_name(name)
        try:
            return os.open(candidate, flags, 0o600), candidate
        except FileExistsError:
            continue
    raise FileExistsError(errno.EEXIST, "No free staging file name", output)
