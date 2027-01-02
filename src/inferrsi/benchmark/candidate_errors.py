"""Attribute candidate failures to a patch without forwarding raw tracebacks."""

import builtins
import hashlib
import re
from pathlib import Path

_ERROR = re.compile(r"\b(\w+Error):")
_FRAME = re.compile(r'File "([^"]+)", line (\d+)')
_PROCESS = re.compile(r"\(([A-Za-z_]\w* pid=\d+)\)")
_CODE_ERRORS = (ArithmeticError, AssertionError, AttributeError, LookupError, NameError,
                NotImplementedError, RecursionError, SyntaxError, TypeError, ValueError)
_MISSING_MODULE = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
_MISSING_SYMBOL = re.compile(r"ImportError: cannot import name '(\w+)' from '([\w.]+)'")
_MISMATCH = re.compile(r"RuntimeError: Expected all tensors to be on the same device\b")
# RuntimeError also covers driver and resource failures. Require evidence of an
# operator input contract, even if two startups fail in the same place.
_TENSOR_INPUT = re.compile(
    r"\b(?:shapes?|size of tensor|tensor sizes?|dimensions?|dims?|dtypes?|scalar type|"
    r"strides?|indices|"
    r"broadcast\w*|channels?|mat[12]|axis)\b", re.I,
)
_ENVIRONMENT = re.compile(
    r"out of memory|\bOOM\b|allocat\w* (?:failed|failure)|failed to allocate|driver|"
    r"device unavailable|cannot allocate memory|"
    r"timed? out|timeout|connection|permission denied|no space left|shared object|"
    r"\b(?:HCCL|NCCL|ACL_ERROR\w*)\b", re.I,
)


def _failed_import(source, error):
    """Only attribute a missing dependency explicitly imported by this edit."""
    if missing := _MISSING_MODULE.match(error):
        module = re.escape(missing[1])
        return re.match(rf"\s*(?:from|import)\s+{module}(?=[.\s,]|$)", source)
    if missing := _MISSING_SYMBOL.match(error):
        module = re.escape(missing[2])
        return re.match(rf"\s*from\s+{module}\s+import\s+.*\b{missing[1]}\b", source)
    return False


def _code_failure(kind, message):
    if _ENVIRONMENT.search(message):
        return False
    if kind == "RuntimeError":
        return bool(_MISMATCH.match(message) or _TENSOR_INPUT.search(message))
    error = getattr(builtins, kind, None)
    return isinstance(error, type) and issubclass(error, _CODE_ERRORS)


def candidate_diagnostic(log, scope, added_line, *, label_device_mismatch=False,
                         observations=None, log_offset=0):
    """Find an edited call site, or retain comparable failures for a second launch."""
    if not log.is_file() or log.resolve() != log.absolute():
        return None
    location = re.compile(rf'(?:.*/)?({re.escape(scope)}[\w./-]+\.py)')
    steps = {}
    sites = {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        stream.seek(log_offset)
        for line in stream:
            process = _PROCESS.search(line)
            key = process[1] if process else ""
            step = steps.get(key, 0) + 1
            steps[key] = step
            if "Traceback (most recent call last)" in line:
                if process is None:
                    sites.clear()
                else:
                    sites.pop(key, None)
            if 'File "' in line:
                frame = _FRAME.search(line)
                if not frame or len(frame[2]) > 8:
                    if process is None:
                        sites.clear()
                    else:
                        sites.pop(key, None)
                    continue
                path, row = frame.groups()
                if match := location.fullmatch(path):
                    site = (match[1], int(row))
                    sites[key] = (site, site, step)
                elif "/torch/nn/" in path:
                    if key in sites:
                        leaf = ("torch/nn/" + path.rsplit("/torch/nn/", 1)[1], int(row))
                        sites[key] = (sites[key][0], leaf, step)
                elif path.endswith("/torch/_ops.py"):
                    if key in sites:
                        sites[key] = (sites[key][0], ("torch/_ops.py", int(row)), step)
                else:
                    if process is None:
                        sites.clear()
                    else:
                        sites.pop(key, None)
                continue
            entry = sites.get(key)
            if not entry or not (error := _ERROR.search(line)):
                continue
            site, leaf, frame_step = sites.pop(key)
            path, row = site
            direct = leaf == site
            if (step - frame_step > 5 or ".." in Path(path).parts
                    or len(path) > 256 or not row):
                continue
            kind, message = error[1], line[error.start():].strip()
            source = added_line(path, row)
            if not (_code_failure(kind, message)
                    or (direct and source and _failed_import(source, message))):
                continue
            if source:
                if label_device_mismatch and _MISMATCH.match(message):
                    return "tensor device mismatch"
                return f"{kind} at {path}:{row}"
            if observations is not None:
                fingerprint = hashlib.sha256(message.encode()).digest()
                observations.add((path, row, kind, leaf, fingerprint))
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


def startup_failure(output, patch, scope, logs, *, log_offset=0, refine_diagnostic=None):
    """Attribute a service failure within the failing phase, hashing the entire log."""
    added = dict(_added_lines(patch))
    changed = {path for path, _ in added}
    previous = {}
    for name in logs:
        log = output / name
        frames = set()
        diagnostic = candidate_diagnostic(
            log, scope, lambda path, row: added.get((path, row)),
            observations=frames, log_offset=log_offset,
        )
        if (refine_diagnostic and added
                and log.is_file() and log.resolve() == log.absolute()):
            diagnostic = refine_diagnostic(log, added, diagnostic, _ENVIRONMENT.search)
        extra = {}
        if not diagnostic:
            # An edited producer can break an unchanged consumer. Match the
            # model caller, leaf and exception in two distinct launches.
            for frame in sorted(frames):
                path, row, kind, _, _ = frame
                if path not in changed:
                    continue
                first = previous.setdefault(frame, log)
                if first != log and not first.samefile(log):
                    diagnostic = f"{kind} at {path}:{row}"
                    digest = hashlib.sha256(first.read_bytes()).hexdigest()
                    extra["corroborating_log_sha256"] = digest
                    break
        if diagnostic:
            if log_offset:
                extra["log_offset"] = log_offset
            return {"diagnostic": diagnostic, "log": name,
                    "patch_sha256": hashlib.sha256(patch).hexdigest(),
                    "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(), **extra}
    return None
