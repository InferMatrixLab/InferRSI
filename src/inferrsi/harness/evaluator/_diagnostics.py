"""Format and strictly validate trusted candidate source syntax/compile diagnostics."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path, PurePosixPath

_SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*){0,3}$")
_SAFE_TYPE_RE = re.compile(
    r"^(?:const\s+)?[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*){0,3}"
    r"(?:\s*<[^<>\n\r/\\]{1,40}>)?(?:\s*[*&]+)?(?:\s+const)?$"
)

_DIAGNOSTIC_RE = re.compile(
    r"^(?P<path>[A-Za-z0-9_./-]+):(?P<line>[1-9]\d*)(?::(?P<col>[1-9]\d*))?"
    r"：(?P<kind>语法错误|编译错误)，(?P<detail>[^/\n\r\\]{2,120})。$"
)

_SYNTAX_DETAILS = (
    re.compile(r"^函数定义末尾缺少冒号$"),
    re.compile(r"^语句末尾缺少冒号$"),
    re.compile(r"^缩进错误$"),
    re.compile(r"^括号或字符串未闭合$"),
    re.compile(r"^语法结构无效$"),
)

_SAFE_IDENT = r"[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*){0,3}"
_SAFE_TYPE = (
    r"(?:const\s+)?[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*){0,3}"
    r"(?:\s*<[^<>\n\r/\\]{1,40}>)?(?:\s*[*&]+)?(?:\s+const)?"
)
_COMPILE_DETAILS = (
    re.compile(rf"^标识符 {_SAFE_IDENT} 未声明$"),
    re.compile(r"^缺少语法标记 [;)}\],:]$"),
    re.compile(rf"^符号 {_SAFE_IDENT} 重复定义$"),
    re.compile(rf"^成员 {_SAFE_IDENT} 不存在$"),
    re.compile(rf"^类型不匹配(?:，无法将 {_SAFE_TYPE} 转换为 {_SAFE_TYPE})?$"),
    re.compile(rf"^函数 {_SAFE_IDENT} 参数类型不匹配$"),
    re.compile(r"^源码存在语法或类型错误$"),
)

_GCC_ERROR_RE = re.compile(
    r"^(?P<file>.+?):(?P<line>[1-9]\d*)(?::(?P<col>[1-9]\d*))?:"
    r"\s*(?:fatal )?error:\s*(?P<msg>.+?)\s*$"
)
_NVCC_ERROR_RE = re.compile(
    r"^(?P<file>.+?)\((?P<line>[1-9]\d*)\):\s*(?:fatal )?error:\s*(?P<msg>.+?)\s*$"
)
_LQ = r"['\u2018\"\u201c]"
_RQ = r"['\u2019\"\u201d]"
_NON_QUOTE = r"[^'\u2018\u2019\"\u201c\u201d]+"
_TOOLCHAIN_NOISE = (
    "collect2:",
    "ld:",
    "no input files",
    "internal compiler error",
    "#error",
    "static assertion failed",
    "static_assert",
    "command not found",
    "no such file or directory",
)


def validate_rel_candidate_path(path: str, candidate_files: set[str] | None = None) -> bool:
    """Return True only for safe relative candidate snapshot paths."""
    if not isinstance(path, str) or not path or "\\" in path or "\0" in path or "//" in path:
        return False
    if not _SAFE_PATH_RE.fullmatch(path):
        return False
    posix = PurePosixPath(path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        return False
    if candidate_files is not None and posix.as_posix() not in candidate_files:
        return False
    return True


def validate_source_diagnostic(
    feedback: str, *, candidate_files: set[str] | None = None
) -> bool:
    """Strictly verify that feedback matches an authorized structured source diagnostic."""
    if not isinstance(feedback, str):
        return False
    match = _DIAGNOSTIC_RE.fullmatch(feedback)
    if not match:
        return False
    if not validate_rel_candidate_path(match.group("path"), candidate_files):
        return False
    detail = match.group("detail")
    patterns = _SYNTAX_DETAILS if match.group("kind") == "语法错误" else _COMPILE_DETAILS
    return any(pattern.fullmatch(detail) for pattern in patterns)


def is_allowed_feedback(
    feedback: str, *, fixed_set: set[str] | frozenset[str], candidate_files: set[str] | None = None
) -> bool:
    """Accept either an exact frozen summary sentence or a verified source diagnostic."""
    return feedback in fixed_set or validate_source_diagnostic(
        feedback, candidate_files=candidate_files
    )


def _format_diagnostic(
    rel_path: str, line: int, col: int | None, kind: str, detail: str,
    candidate_files: set[str] | None,
) -> str | None:
    if line is None or line < 1:
        return None
    loc = f"{rel_path}:{line}:{col}" if col is not None and col >= 1 else f"{rel_path}:{line}"
    formatted = f"{loc}：{kind}，{detail}。"
    if not validate_source_diagnostic(formatted, candidate_files=candidate_files):
        return None
    return formatted


def format_python_syntax_error(
    rel_path: str, source_bytes: bytes, candidate_files: set[str] | None = None
) -> str | None:
    """Parse candidate Python bytes with ast and return a structured syntax diagnostic."""
    if not validate_rel_candidate_path(rel_path, candidate_files) or b"\0" in source_bytes:
        return None
    try:
        encoding = tokenize.detect_encoding(io.BytesIO(source_bytes).readline)[0]
        source = source_bytes.decode(encoding)
    except (SyntaxError, UnicodeError, LookupError):
        return None
    try:
        ast.parse(source, filename=rel_path)
        return None
    except SyntaxError as exc:
        line = exc.lineno or 0
        if line < 1:
            return None
        col = exc.offset if isinstance(exc.offset, int) and exc.offset >= 1 else None
        msg = (exc.msg or "").lower()
        text = (exc.text or "").lstrip()
        if "expected ':'" in msg:
            if text.startswith(("def ", "async def ")):
                detail = "函数定义末尾缺少冒号"
            else:
                detail = "语句末尾缺少冒号"
        elif "indent" in msg:
            detail = "缩进错误"
        elif "never closed" in msg or "unterminated" in msg or "eof while" in msg:
            detail = "括号或字符串未闭合"
        else:
            detail = "语法结构无效"
        return _format_diagnostic(rel_path, line, col, "语法错误", detail, candidate_files)


def _resolve_candidate_file(
    raw_file: str, candidate_root: Path, candidate_files: set[str]
) -> str | None:
    cleaned = raw_file.strip().strip('"').strip("'")
    if not cleaned or "\0" in cleaned:
        return None
    norm = cleaned.replace("\\", "/").removeprefix("./")
    if norm in candidate_files and validate_rel_candidate_path(norm, candidate_files):
        return norm
    root_resolved = candidate_root.resolve()
    candidate_path = Path(cleaned)
    try:
        resolved = (
            candidate_path.resolve()
            if candidate_path.is_absolute()
            else (root_resolved / candidate_path).resolve()
        )
    except OSError:
        return None
    if not resolved.is_relative_to(root_resolved):
        return None
    rel = resolved.relative_to(root_resolved).as_posix()
    return rel if validate_rel_candidate_path(rel, candidate_files) else None


def _map_compile_error(msg: str) -> tuple[str, tuple[str, ...]] | None:
    lowered = msg.lower()
    if any(token in lowered for token in _TOOLCHAIN_NOISE):
        return None
    for pattern in (
        rf"{_LQ}({_SAFE_IDENT}){_RQ} was not declared",
        rf"use of undeclared identifier {_LQ}({_SAFE_IDENT}){_RQ}",
        rf"identifier {_LQ}({_SAFE_IDENT}){_RQ} is undefined",
    ):
        if m := re.search(pattern, msg):
            ident = m.group(1)
            if _SAFE_IDENT_RE.fullmatch(ident):
                return f"标识符 {ident} 未声明", (ident,)
    if m := re.search(rf"expected {_LQ}([;)}}\],:]){_RQ}", msg):
        return f"缺少语法标记 {m.group(1)}", ()
    if m := re.search(rf"redefinition of {_LQ}({_SAFE_IDENT}){_RQ}", msg):
        ident = m.group(1)
        if _SAFE_IDENT_RE.fullmatch(ident):
            return f"符号 {ident} 重复定义", (ident,)
    for pattern in (
        rf"has no member named {_LQ}({_SAFE_IDENT}){_RQ}",
        rf"no member named {_LQ}({_SAFE_IDENT}){_RQ}",
    ):
        if m := re.search(pattern, msg):
            ident = m.group(1)
            if _SAFE_IDENT_RE.fullmatch(ident):
                return f"成员 {ident} 不存在", (ident,)
    if m := re.search(rf"cannot convert {_LQ}({_NON_QUOTE}){_RQ} to {_LQ}({_NON_QUOTE}){_RQ}", msg):
        src, dst = m.group(1).strip(), m.group(2).strip()
        if _SAFE_TYPE_RE.fullmatch(src) and _SAFE_TYPE_RE.fullmatch(dst):
            return f"类型不匹配，无法将 {src} 转换为 {dst}", ()
        return "类型不匹配", ()
    if m := re.search(rf"no matching function for call to {_LQ}({_SAFE_IDENT}){_RQ}", msg):
        ident = m.group(1)
        if _SAFE_IDENT_RE.fullmatch(ident):
            return f"函数 {ident} 参数类型不匹配", (ident,)
    if any(token in lowered for token in (
        "expected ", "invalid operands", "incompatible types", "too few arguments",
        "too many arguments", "cannot convert", "syntax error", "parse error",
    )):
        return "源码存在语法或类型错误", ()
    return None


def _read_candidate_lines(candidate_root: Path, rel: str) -> tuple[str, list[str]] | None:
    root_resolved = candidate_root.resolve()
    if root_resolved.is_file():
        target = root_resolved
    else:
        try:
            target = (root_resolved / rel).resolve()
        except OSError:
            return None
        if not target.is_relative_to(root_resolved) or not target.is_file():
            return None
    try:
        raw = target.read_bytes()
    except OSError:
        return None
    if b"\0" in raw:
        return None
    text = raw.decode("utf-8", errors="replace")
    return text, text.splitlines()


def _verify_diagnostic_location(
    source_text: str,
    lines: list[str],
    line_no: int,
    col_no: int | None,
    cited_idents: tuple[str, ...],
) -> bool:
    if not lines or line_no < 1 or line_no > len(lines):
        return False
    line_str = lines[line_no - 1]
    if col_no is not None and (col_no < 1 or col_no > len(line_str) + 1):
        return False
    for ident in cited_idents:
        token = ident.split("::")[-1]
        if not re.search(rf"\b{re.escape(token)}\b", source_text):
            return False
    return True


def parse_compiler_diagnostics(
    stderr: str, candidate_root: Path, candidate_files: set[str]
) -> str | None:
    """Extract at most one structured diagnostic attributable to candidate source files."""
    if not isinstance(stderr, str) or not stderr.strip() or not candidate_files:
        return None
    cache: dict[str, tuple[str, list[str]] | None] = {}
    for raw_line in stderr.splitlines():
        line_text = raw_line.strip()
        if not line_text:
            continue
        match = _GCC_ERROR_RE.match(line_text) or _NVCC_ERROR_RE.match(line_text)
        if not match:
            continue
        rel = _resolve_candidate_file(match.group("file"), candidate_root, candidate_files)
        if rel is None:
            continue
        mapped = _map_compile_error(match.group("msg"))
        if mapped is None:
            continue
        detail, cited_idents = mapped
        line_no = int(match.group("line"))
        col_group = match.groupdict().get("col")
        col_no = int(col_group) if col_group else None
        if rel not in cache:
            cache[rel] = _read_candidate_lines(candidate_root, rel)
        loaded = cache[rel]
        if loaded is None:
            continue
        source_text, lines = loaded
        if not _verify_diagnostic_location(source_text, lines, line_no, col_no, cited_idents):
            continue
        formatted = _format_diagnostic(rel, line_no, col_no, "编译错误", detail, candidate_files)
        if formatted is not None:
            return formatted
    return None
