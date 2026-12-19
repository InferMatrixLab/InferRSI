"""Attribute a failed candidate run to an edited Python line without forwarding raw logs."""

import hashlib
import re
from pathlib import Path

_ERROR = re.compile(r"\b(\w+Error):")
_CODE_ERRORS = {"NameError", "UnboundLocalError", "AttributeError", "TypeError", "KeyError"}
_MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
_MISSING_SYMBOL = re.compile(r"ImportError: cannot import name '(\w+)' from '([\w.]+)'")
_MISMATCH = re.compile(r"RuntimeError: Expected all tensors to be on the same device\b")


def _failed_import(source, error):
    """Only attribute a missing dependency explicitly imported by this edit."""
    if missing := _MISSING_MODULE.match(error):
        module = re.escape(missing[1])
        return re.match(rf"\s*(?:from|import)\s+{module}(?=[.\s,]|$)", source)
    if missing := _MISSING_SYMBOL.match(error):
        module = re.escape(missing[2])
        return re.match(rf"\s*from\s+{module}\s+import\s+.*\b{missing[1]}\b", source)
    return False


def candidate_diagnostic(log, scope, added_line, *, allow_device_mismatch=False,
                         device_frames=None):
    """Match edited lines and collect device failures for cross-checking across launches."""
    if not log.is_file() or log.resolve() != log.absolute():
        return None
    location = re.compile(rf'File "(?:[^"]*/)?({re.escape(scope)}[\w./-]+\.py)", line (\d+)')
    frame = None
    with log.open(encoding="utf-8", errors="replace") as stream:
        for index, line in enumerate(stream):
            if allow_device_mismatch and _MISMATCH.search(line):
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
            if (index - frame_line > 5 or ".." in Path(path).parts
                    or len(path) > 256 or len(row) > 8):
                continue
            source = added_line(path, int(row))
            if _MISMATCH.match(line, error.start()):
                if source:
                    return f"RuntimeError at {path}:{row}"
                if device_frames is not None:
                    device_frames.add((path, row))
            if source and (error[1] in _CODE_ERRORS
                           or _failed_import(source, line[error.start():])):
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
                yield (name, row), line[1:]
            row += 1


def startup_failure(output, patch, scope, logs):
    """The worker may request a scoreless rejection only with evidence from this attempt."""
    added = dict(_added_lines(patch))
    changed = {path for path, _ in added}
    previous = {}
    for name in logs:
        log = output / name
        frames = set()
        diagnostic = candidate_diagnostic(log, scope, lambda path, row: added.get((path, row)),
                                          device_frames=frames)
        extra = {}
        if not diagnostic:
            # An edited producer can pass a misplaced tensor to an unchanged consumer.
            # Require the same frame in two distinct launches in a patched module.
            for frame in sorted(frames):
                path, row = frame
                if path not in changed:
                    continue
                first = previous.setdefault(frame, log)
                if first != log and not first.samefile(log):
                    diagnostic = f"RuntimeError at {path}:{row}"
                    digest = hashlib.sha256(first.read_bytes()).hexdigest()
                    extra["corroborating_log_sha256"] = digest
                    break
        if diagnostic:
            return {"diagnostic": diagnostic, "log": name,
                    "patch_sha256": hashlib.sha256(patch).hexdigest(),
                    "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(), **extra}
    return None
