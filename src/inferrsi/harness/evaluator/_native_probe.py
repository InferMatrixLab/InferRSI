"""Check a frozen standalone C++17 translation unit without loading candidate code."""

import json
import re
import subprocess
import tempfile
from pathlib import Path

from ..executor import cxx_syntax
from ._act_base.l0_gatekeeper import strip_cpp_comments_and_strings
from ._diagnostics import parse_compiler_diagnostics, validate_rel_candidate_path


def _standalone(source):
    # Only literal system includes can enter the preprocessor. Keep physical line locations.
    if b"\x00" in source or re.search(rb"\\[^\S\r\n]*[\r\n]|\?\?[=/]", source):
        return False
    try:
        clean = strip_cpp_comments_and_strings(source.decode("utf-8"))
    except ValueError:
        return False
    if "%:" in clean or re.search(r"\b_Pragma\b", clean):
        return False
    return all("#" not in line or re.fullmatch(r"\s*#\s*include\s*<[a-zA-Z]\w*(?:\.h)?>\s*", line)
               for line in clean.split("\n"))


def _unit_error(raw, entry):
    # GCC JSON keeps source-controlled messages separate from compiler location fields.
    try:
        for diag in json.loads(raw):
            if diag["kind"] != "error" or not diag["locations"]:
                continue
            caret = diag["locations"][0]["caret"]
            message = diag["message"]
            if (caret["file"] in (entry, "./" + entry, "/work/" + entry)
                    and isinstance(message, str) and len(message.splitlines()) == 1):
                return f"{entry}:{caret['line']}:{caret['column']}: error: {message}"
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        return None
    return None


def inspect_build(entry, sources, deadline):
    """Return a private terminal result, or None when both captured units build."""
    gap = {"status": "inconclusive", "coverage_gaps": ["standalone_cxx17_build_unavailable"]}
    if not validate_rel_candidate_path(entry) or Path(entry).suffix not in {".cpp", ".cc", ".cxx"}:
        return gap
    try:
        for side, files in enumerate(sources):
            source = files[entry]
            if not _standalone(source):
                return gap
            with tempfile.TemporaryDirectory() as temp:
                work = Path(temp)
                unit = work / entry
                unit.parent.mkdir(parents=True, exist_ok=True)
                unit.write_bytes(source)
                code, raw = cxx_syntax.check(work, entry, deadline)
                if code:
                    stderr = _unit_error(raw, entry) if side and code == 1 else None
                    if stderr and parse_compiler_diagnostics(stderr, work, {entry}):
                        return {"status": "failed", "compile_error": {"stderr": stderr}}
                    return gap
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except OSError:
        return gap
    return None
