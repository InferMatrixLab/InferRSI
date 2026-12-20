"""Literal matching over scoped Knowledge body fields, never over a directory."""

import subprocess

_MAX_INPUT_BYTES = 64 * 1024 * 1024


def matching_positions(query, documents, remaining_time):
    """Return the document index and first matching byte offset in corpus order."""
    if not query.strip() or any(char in query for char in "\r\n\0"):
        raise ValueError("ripgrep requires a nonempty single-line literal")
    data = bytearray()
    positions = []
    for i, document in enumerate(documents):
        # A decision requires its own authorization and projection, even for discovery.
        if document.requires_decision or not (body := document.fields.get("body")):
            continue
        if "\0" in body:
            raise ValueError("Cannot frame a knowledge body containing NUL for ripgrep")
        encoded = body.encode("utf-8")
        if len(data) + len(encoded) + 1 > _MAX_INPUT_BYTES:
            raise ValueError("Knowledge bodies exceed the ripgrep input budget")
        data.extend(encoded)
        data.append(0)
        positions.append((i, len(encoded)))

    # NUL frames preserve multiline bodies. rg reports 1-based record and byte column.
    # Limit each output record even for a common literal in a very large body.
    argv = ["rg", "--no-config", "--fixed-strings", "--ignore-case", "--null-data",
            "--line-number", "--column", "--no-filename", "--color=never", "--max-columns", "1",
            "--encoding", "none", "-e", query, "-"]
    timeout = min(10, remaining_time())
    if timeout <= 0:
        raise ValueError("No time left for ripgrep before final evaluation")
    try:
        process = subprocess.run(argv, input=data, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, timeout=timeout)
    except OSError as error:
        raise ValueError("Cannot run ripgrep. Install rg on PATH") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("ripgrep timed out") from error
    if process.returncode == 1 and not process.stdout:
        return []
    if process.returncode or not process.stdout.endswith(b"\0"):
        raise ValueError("ripgrep failed to search knowledge bodies")
    matches = []
    for record in process.stdout[:-1].split(b"\0"):
        number, sep, rest = record.partition(b":")
        column, colon, _ = rest.partition(b":")
        if not sep or not number.isdigit() or not 1 <= int(number) <= len(positions):
            raise ValueError("Invalid ripgrep record number")
        position, size = positions[int(number) - 1]
        if not colon or not column.isdigit() or not 1 <= int(column) <= size:
            raise ValueError("Invalid ripgrep match column")
        if matches and position <= matches[-1][0]:
            raise ValueError("Unexpected ripgrep record order")
        matches.append((position, int(column) - 1))
    return matches


def match_snippet(body, offset):
    """Show up to 240 characters of the matching line, including the match start."""
    raw = body.encode("utf-8")
    # Columns are byte offsets. Decode only a small window on either side.
    before = raw[max(0, offset - 4 * 80):offset].decode("utf-8", errors="ignore")
    after = raw[offset:offset + 4 * 240].decode("utf-8", errors="ignore")
    left = before.rsplit("\n", 1)[-1].rsplit("\r", 1)[-1][-80:]
    right = after.split("\n", 1)[0].split("\r", 1)[0]
    return (left + right)[:240]
