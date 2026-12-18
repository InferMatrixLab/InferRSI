"""Attribute a failed candidate run to an edited Python line without forwarding raw logs."""

import hashlib
import re
from pathlib import Path

_ERROR = re.compile(r"\b(\w+Error):")
_CODE_ERRORS = {"NameError", "UnboundLocalError", "AttributeError", "TypeError"}
_MISMATCH = "RuntimeError: Expected all tensors to be on the same device"


def candidate_diagnostic(log, scope, changed, *, allow_device_mismatch=False):
    """Require the innermost frame to match the candidate. Return only bounded metadata."""
    if not log.is_file() or log.resolve() != log.absolute():
        return None
    location = re.compile(rf'File "(?:[^"]*/)?({re.escape(scope)}[\w./-]+\.py)", line (\d+)')
    frame = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for index, line in enumerate(stream):
            if allow_device_mismatch and _MISMATCH in line:
                return "tensor device mismatch"
            if "Traceback (most recent call last)" in line:
                frame = None
            if 'File "' in line:
                frame = location.search(line)
                frame_line = index
                continue
            if not frame or not (error := _ERROR.search(line)):
                continue
            path, row = frame.groups()
            frame = None
            if (error[1] not in _CODE_ERRORS or index - frame_line > 5
                    or ".." in Path(path).parts or len(path) > 256 or len(row) > 8):
                continue
            if changed(path, int(row)):
                return f"{error[1]} at {path}:{row}"
    return None


def _added_lines(patch):
    """Read new-file line numbers from the controller's cumulative Git diff."""
    name = row = None
    for line in patch.decode("utf-8").splitlines():
        if line.startswith("diff --git "):
            name = row = None
        elif row is None and line.startswith("+++ b/"):
            name = line[6:]
        elif match := re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line):
            row = int(match[1])
        elif name and row is not None and line.startswith(("+", " ")):
            if line.startswith("+"):
                yield name, row
            row += 1


def startup_failure(output, patch, scope, logs):
    """The worker may request a scoreless rejection only with evidence from this attempt."""
    added = set(_added_lines(patch))
    for name in logs:
        log = output / name
        diagnostic = candidate_diagnostic(log, scope, lambda path, row: (path, row) in added)
        if diagnostic:
            return {"diagnostic": diagnostic, "log": name,
                    "patch_sha256": hashlib.sha256(patch).hexdigest(),
                    "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    return None
