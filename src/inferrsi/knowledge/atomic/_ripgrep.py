"""Literal matching over scoped Knowledge body fields, never over a directory."""

import subprocess

_MAX_INPUT_BYTES = 64 * 1024 * 1024


def matching_positions(query, documents, remaining_time):
    """Return corpus positions in discovery order, once per matching document."""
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
        positions.append(i)

    # NUL frames preserve multiline bodies. Only the 1-based record number matters.
    # Limit each output record even for a common literal in a very large body.
    argv = ["rg", "--no-config", "--fixed-strings", "--ignore-case", "--null-data",
            "--line-number", "--no-filename", "--color=never", "--max-columns", "1",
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
        number, separator, _ = record.partition(b":")
        if not separator or not number.isdigit() or not 1 <= int(number) <= len(positions):
            raise ValueError("Invalid ripgrep record number")
        position = positions[int(number) - 1]
        if matches and position <= matches[-1]:
            raise ValueError("Unexpected ripgrep record order")
        matches.append(position)
    return matches
