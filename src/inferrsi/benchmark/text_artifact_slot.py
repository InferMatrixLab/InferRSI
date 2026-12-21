"""Pure Benchmark rules for Q1 text-artifact rule slots, section boundaries, and byte identity.

No Harness, Knowledge, Apps, or tools imports and no filesystem or subprocess I/O.
Apps injects commit-pinned ``(posix_relpath, bytes)`` baseline records and pinned
``baseline_sha``; Harness owns private bare-repo materialization, freeze/resume
persistence, and runtime confinement.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

FORMAT_VERSION = 2
CONTROLLER_VERSION = 3
SECTION_BOUNDARY_SCHEMA_VERSION = 1

ALLOWED_SUFFIXES = frozenset({".md", ".txt"})
FORBIDDEN_BASENAMES_CASEFOLD = frozenset({"skill.md"})
FORBIDDEN_PATH_SEGMENTS_CASEFOLD = frozenset({
    ".git",
    "__pycache__",
    "validator",
    "validators",
    "evaluator",
    "evaluators",
})
_WINDOWS_RESERVED_STEMS = frozenset({
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_VERDICTS = frozenset({"PASS", "FAIL", "INCONCLUSIVE"})
_COMPLETED_PAIR_OUTCOMES: dict[tuple[str, str], str] = {
    ("FAIL", "PASS"): "fix",
    ("PASS", "FAIL"): "regression",
    ("PASS", "PASS"): "unchanged_correct",
    ("FAIL", "FAIL"): "unchanged_incorrect",
}

SLOT_CONFIG_KEYS = frozenset({
    "format_version",
    "controller_version",
    "skill",
    "skill_root",
    "baseline_sha",
    "allowlist_version",
    "allowed_paths",
    "section_boundary_schema_version",
    "section_boundaries",
    "max_diff_bytes_per_proposal",
})
_SECTION_SPEC_REQUIRED_KEYS = frozenset({"section_id", "begin_marker", "end_marker"})
_SECTION_SPEC_OPTIONAL_KEYS = frozenset({"byte_range", "line_range"})
_SECTION_SPEC_ALLOWED_KEYS = _SECTION_SPEC_REQUIRED_KEYS | _SECTION_SPEC_OPTIONAL_KEYS


class SpanConflictError(ValueError):
    """Raised when two candidate edits overlap on declared section spans."""

    def __init__(self, message: str, *, conflicts: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.conflicts = conflicts


@dataclass(frozen=True)
class ResolvedSectionSpan:
    """Resolved byte and 1-based line offsets for one declared editable section."""

    section_id: str
    begin_marker: str
    end_marker: str
    begin_byte_start: int
    begin_byte_end: int
    end_byte_start: int
    end_byte_end: int
    begin_line: int
    end_line: int

    @property
    def inner_byte_range(self) -> tuple[int, int]:
        return (self.begin_byte_end, self.end_byte_start)

    @property
    def line_range(self) -> tuple[int, int]:
        return (self.begin_line, self.end_line)


def canonical_json_bytes(value: object) -> bytes:
    """Serialize JSON canonically for deterministic SHA-256 identity digests."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: object) -> str:
    """Return SHA-256 hex digest over canonical JSON encoding."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _is_nonbool_int(value: object) -> bool:
    return type(value) is int


def _validate_identifier(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"{field} must be a valid identifier")
    return value


def _validate_hex40(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not _HEX40_RE.fullmatch(value):
        raise ValueError(f"{field} must be a 40-character lowercase hex SHA")
    return value


def _validate_hex64(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
        raise ValueError(f"{field} must be a 64-character lowercase hex SHA-256")
    return value


def validate_bundle_relpath(raw_path: object, *, reject_forbidden_dirs: bool = True) -> str:
    """Validate a canonical relative POSIX path without silently normalizing it."""
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError("Path must be a non-empty string")
    if "\0" in raw_path or "\\" in raw_path:
        raise ValueError(f"Path contains forbidden separator or NUL byte: {raw_path!r}")
    if raw_path.startswith("/") or raw_path.endswith("/"):
        raise ValueError(f"Path must be relative without leading/trailing slash: {raw_path!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise ValueError(f"Path contains control character: {raw_path!r}")
    if unicodedata.normalize("NFC", raw_path) != raw_path:
        raise ValueError(f"Path must be NFC-normalized Unicode: {raw_path!r}")

    posix = PurePosixPath(raw_path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"Path contains traversal or empty segment: {raw_path!r}")
    if posix.as_posix() != raw_path:
        raise ValueError(f"Path must already be normalized without redundant slashes: {raw_path!r}")

    for part in raw_path.split("/"):
        if part.endswith((".", " ")) or part.split(".")[0].upper() in _WINDOWS_RESERVED_STEMS:
            raise ValueError(f"Aliased filesystem path component rejected: {raw_path!r}")
        if reject_forbidden_dirs and part.casefold() in FORBIDDEN_PATH_SEGMENTS_CASEFOLD:
            raise ValueError(f"Forbidden path segment rejected: {raw_path!r}")

    if posix.suffix.casefold() == ".pyc":
        raise ValueError(f"Compiled bytecode file rejected: {raw_path!r}")
    return raw_path


def validate_d2a_allowed_path(raw_path: object) -> str:
    """Validate one D2(a) allowlisted planning/workflow text resource path."""
    path = validate_bundle_relpath(raw_path, reject_forbidden_dirs=True)
    posix = PurePosixPath(path)
    if posix.name.casefold() in FORBIDDEN_BASENAMES_CASEFOLD:
        raise ValueError(f"SKILL.md is forbidden under Q1 D2(a) allowlist: {path!r}")
    if posix.suffix.casefold() not in ALLOWED_SUFFIXES:
        raise ValueError(
            f"Only UTF-8 .md/.txt resources are allowed under Q1 D2(a): {path!r}"
        )
    return path


def _validate_casefold_uniqueness(paths: Sequence[str]) -> None:
    seen: dict[str, str] = {}
    for path in paths:
        parts = path.split("/")
        for end in range(1, len(parts) + 1):
            prefix = "/".join(parts[:end])
            key = prefix.casefold()
            if key in seen and seen[key] != prefix:
                raise ValueError(f"Case-folded path alias collision: {prefix!r} vs {seen[key]!r}")
            seen[key] = prefix


def validate_baseline_files(
    baseline_files: Mapping[str, bytes],
    *,
    baseline_modes: Mapping[str, str] | None = None,
) -> dict[str, bytes]:
    """Validate injected baseline ``(posix_relpath, bytes)`` records."""
    if not isinstance(baseline_files, Mapping) or not baseline_files:
        raise ValueError("baseline_files must be a non-empty mapping")
    validated: dict[str, bytes] = {}
    for raw_path, raw_bytes in baseline_files.items():
        path = validate_bundle_relpath(raw_path, reject_forbidden_dirs=True)
        if not isinstance(raw_bytes, bytes):
            raise ValueError(f"Baseline file payload must be bytes for {path!r}")
        validated[path] = raw_bytes
    _validate_casefold_uniqueness(tuple(validated.keys()))

    if baseline_modes is not None:
        if not isinstance(baseline_modes, Mapping):
            raise ValueError("baseline_modes must be a mapping when supplied")
        if set(baseline_modes.keys()) != set(validated.keys()):
            raise ValueError("baseline_modes keys must match baseline_files exactly")
        for path, mode in baseline_modes.items():
            if mode != "100644":
                raise ValueError(
                    f"Only regular non-executable 100644 blobs are allowed: {path!r} ({mode!r})"
                )
    return dict(sorted(validated.items()))


def _decode_utf8_no_nul(data: bytes, *, context: str) -> str:
    if b"\0" in data:
        raise ValueError(f"{context} must not contain NUL bytes")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{context} must be valid UTF-8 text") from exc


def _validate_range_pair(value: object, *, field: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not _is_nonbool_int(value[0])
        or not _is_nonbool_int(value[1])
    ):
        raise ValueError(f"{field} must be a 2-element list/tuple of integers")
    return (value[0], value[1])


def resolve_section_spans(
    baseline_bytes: bytes,
    section_specs: Sequence[Mapping[str, Any]],
    *,
    path: str,
) -> tuple[ResolvedSectionSpan, ...]:
    """Resolve and validate declared section markers and optional byte/line ranges."""
    _decode_utf8_no_nul(baseline_bytes, context=f"Baseline file {path!r}")
    if not isinstance(section_specs, Sequence) or isinstance(section_specs, (str, bytes)):
        raise ValueError(f"section_boundaries[{path!r}] must be a non-empty sequence")
    if not section_specs:
        raise ValueError(f"section_boundaries[{path!r}] must declare at least one section")

    resolved: list[ResolvedSectionSpan] = []
    seen_ids: set[str] = set()
    for spec in section_specs:
        if not isinstance(spec, Mapping):
            raise ValueError(f"Section spec for {path!r} must be a mapping")
        keys = set(spec.keys())
        missing = _SECTION_SPEC_REQUIRED_KEYS - keys
        unknown = keys - _SECTION_SPEC_ALLOWED_KEYS
        if missing or unknown:
            raise ValueError(
                f"Invalid section spec keys for {path!r}: missing={sorted(missing)}, "
                f"unknown={sorted(unknown)}"
            )

        section_id = _validate_identifier(spec["section_id"], field="section_id")
        if section_id in seen_ids:
            raise ValueError(f"Duplicate section_id {section_id!r} in {path!r}")
        seen_ids.add(section_id)

        begin_marker = spec["begin_marker"]
        end_marker = spec["end_marker"]
        if (
            not isinstance(begin_marker, str)
            or not begin_marker
            or "\0" in begin_marker
            or not isinstance(end_marker, str)
            or not end_marker
            or "\0" in end_marker
        ):
            raise ValueError(f"Section markers must be non-empty strings without NUL in {path!r}")
        if begin_marker == end_marker:
            raise ValueError(f"begin_marker and end_marker must differ for {section_id!r}")

        begin_bytes = begin_marker.encode("utf-8")
        end_bytes = end_marker.encode("utf-8")
        if baseline_bytes.count(begin_bytes) != 1:
            raise ValueError(
                f"begin_marker for {section_id!r} in {path!r} must appear exactly once"
            )
        if baseline_bytes.count(end_bytes) != 1:
            raise ValueError(
                f"end_marker for {section_id!r} in {path!r} must appear exactly once"
            )

        begin_start = baseline_bytes.index(begin_bytes)
        begin_end = begin_start + len(begin_bytes)
        end_start = baseline_bytes.index(end_bytes)
        end_end = end_start + len(end_bytes)
        if end_start < begin_end:
            raise ValueError(
                f"end_marker must appear strictly after begin_marker for {section_id!r} in {path!r}"
            )

        begin_line = baseline_bytes[:begin_start].count(b"\n") + 1
        end_line = baseline_bytes[:end_start].count(b"\n") + 1

        if "byte_range" in spec:
            declared_bytes = _validate_range_pair(spec["byte_range"], field="byte_range")
            if declared_bytes != (begin_end, end_start):
                raise ValueError(
                    f"Declared byte_range {list(declared_bytes)} disagrees with resolved marker "
                    f"span [{begin_end}, {end_start}] for {section_id!r} in {path!r}"
                )
        if "line_range" in spec:
            declared_lines = _validate_range_pair(spec["line_range"], field="line_range")
            if declared_lines != (begin_line, end_line):
                raise ValueError(
                    f"Declared line_range {list(declared_lines)} disagrees with resolved marker "
                    f"lines [{begin_line}, {end_line}] for {section_id!r} in {path!r}"
                )

        resolved.append(
            ResolvedSectionSpan(
                section_id=section_id,
                begin_marker=begin_marker,
                end_marker=end_marker,
                begin_byte_start=begin_start,
                begin_byte_end=begin_end,
                end_byte_start=end_start,
                end_byte_end=end_end,
                begin_line=begin_line,
                end_line=end_line,
            )
        )

    ordered = tuple(sorted(resolved, key=lambda span: span.begin_byte_start))
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.end_byte_end > curr.begin_byte_start:
            raise ValueError(
                f"Declared section spans overlap in {path!r}: "
                f"{prev.section_id!r} and {curr.section_id!r}"
            )
    return ordered


def normalize_section_boundaries(
    section_boundaries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Return a deterministic JSON-serializable normalization of section_boundaries."""
    normalized: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(section_boundaries.keys()):
        specs: list[dict[str, Any]] = []
        for spec in section_boundaries[path]:
            item: dict[str, Any] = {
                "section_id": spec["section_id"],
                "begin_marker": spec["begin_marker"],
                "end_marker": spec["end_marker"],
            }
            if "byte_range" in spec:
                item["byte_range"] = [int(spec["byte_range"][0]), int(spec["byte_range"][1])]
            if "line_range" in spec:
                item["line_range"] = [int(spec["line_range"][0]), int(spec["line_range"][1])]
            specs.append(item)
        normalized[path] = specs
    return normalized


def section_boundaries_sha256(
    section_boundaries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> str:
    """Compute canonical SHA-256 over normalized declared section boundaries."""
    return canonical_json_sha256(normalize_section_boundaries(section_boundaries))


def validate_slot_config(
    config: Mapping[str, Any],
    baseline_files: Mapping[str, bytes],
    *,
    baseline_modes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate closed Q1 D2(a) slot configuration against injected baseline bytes."""
    if not isinstance(config, Mapping):
        raise ValueError("slot_config must be a mapping")
    keys = set(config.keys())
    missing = SLOT_CONFIG_KEYS - keys
    unknown = keys - SLOT_CONFIG_KEYS
    if missing or unknown:
        raise ValueError(
            f"slot_config key mismatch: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )

    if not _is_nonbool_int(config["format_version"]) or config["format_version"] != FORMAT_VERSION:
        raise ValueError(f"format_version must equal {FORMAT_VERSION}")
    if (
        not _is_nonbool_int(config["controller_version"])
        or config["controller_version"] != CONTROLLER_VERSION
    ):
        raise ValueError(f"controller_version must equal {CONTROLLER_VERSION}")
    if (
        not _is_nonbool_int(config["section_boundary_schema_version"])
        or config["section_boundary_schema_version"] != SECTION_BOUNDARY_SCHEMA_VERSION
    ):
        raise ValueError(
            f"section_boundary_schema_version must equal {SECTION_BOUNDARY_SCHEMA_VERSION}"
        )

    skill = _validate_identifier(config["skill"], field="skill")
    skill_root = validate_bundle_relpath(config["skill_root"], reject_forbidden_dirs=True)
    baseline_sha = _validate_hex40(config["baseline_sha"], field="baseline_sha")
    allowlist_version = _validate_identifier(
        config["allowlist_version"], field="allowlist_version"
    )
    max_diff = config["max_diff_bytes_per_proposal"]
    if not _is_nonbool_int(max_diff) or max_diff <= 0:
        raise ValueError("max_diff_bytes_per_proposal must be a positive integer")

    validated_baseline = validate_baseline_files(baseline_files, baseline_modes=baseline_modes)

    raw_allowed = config["allowed_paths"]
    if (
        not isinstance(raw_allowed, Sequence)
        or isinstance(raw_allowed, (str, bytes))
        or not raw_allowed
    ):
        raise ValueError("allowed_paths must be a non-empty sequence of relative paths")
    allowed_paths: list[str] = []
    seen_allowed: set[str] = set()
    for entry in raw_allowed:
        path = validate_d2a_allowed_path(entry)
        if path in seen_allowed:
            raise ValueError(f"Duplicate allowed_paths entry: {path!r}")
        if path not in validated_baseline:
            raise ValueError(
                f"Allowlisted path does not exist in injected baseline (new files forbidden): "
                f"{path!r}"
            )
        _decode_utf8_no_nul(validated_baseline[path], context=f"Allowlisted file {path!r}")
        seen_allowed.add(path)
        allowed_paths.append(path)

    raw_boundaries = config["section_boundaries"]
    if not isinstance(raw_boundaries, Mapping):
        raise ValueError("section_boundaries must be a mapping")
    if set(raw_boundaries.keys()) != seen_allowed:
        raise ValueError("section_boundaries keys must match allowed_paths exactly")

    resolved_by_path: dict[str, tuple[ResolvedSectionSpan, ...]] = {}
    for path in allowed_paths:
        resolved_by_path[path] = resolve_section_spans(
            validated_baseline[path], raw_boundaries[path], path=path
        )

    normalized_boundaries = normalize_section_boundaries(raw_boundaries)
    normalized_config = {
        "format_version": FORMAT_VERSION,
        "controller_version": CONTROLLER_VERSION,
        "skill": skill,
        "skill_root": skill_root,
        "baseline_sha": baseline_sha,
        "allowlist_version": allowlist_version,
        "allowed_paths": sorted(allowed_paths),
        "section_boundary_schema_version": SECTION_BOUNDARY_SCHEMA_VERSION,
        "section_boundaries": normalized_boundaries,
        "max_diff_bytes_per_proposal": max_diff,
    }
    return {
        "slot_config": normalized_config,
        "baseline_files": validated_baseline,
        "resolved_spans": resolved_by_path,
        "section_boundaries_sha256": section_boundaries_sha256(normalized_boundaries),
    }


def section_diff_bytes(old_bytes: bytes, new_bytes: bytes) -> int:
    """Exact byte-level replacement diff size (removed + added bytes) with autojunk disabled."""
    if not isinstance(old_bytes, bytes) or not isinstance(new_bytes, bytes):
        raise ValueError("section_diff_bytes expects bytes inputs")
    matcher = difflib.SequenceMatcher(None, old_bytes, new_bytes, autojunk=False)
    total = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            total += (i2 - i1) + (j2 - j1)
    return total


def _to_utf8_bytes(value: bytes | str, *, context: str) -> bytes:
    if isinstance(value, str):
        if "\0" in value:
            raise ValueError(f"{context} must not contain NUL characters")
        return value.encode("utf-8")
    if isinstance(value, bytes):
        _decode_utf8_no_nul(value, context=context)
        return value
    raise ValueError(f"{context} must be str or bytes")


def apply_section_edits(
    baseline_files: Mapping[str, bytes],
    slot_config: Mapping[str, Any],
    section_edits: Mapping[str, Mapping[str, bytes | str]],
    *,
    baseline_modes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Apply bounded per-section edits for one proposal, rejecting no-ops and cap overflow.

    Enforces ``max_diff_bytes_per_proposal`` both per section and across the total
    byte diff (removed + added bytes) of a single proposal so a multi-section
    proposal cannot bypass the cap by splitting edits across sections.
    """
    validated = validate_slot_config(
        slot_config, baseline_files, baseline_modes=baseline_modes
    )
    norm_config = validated["slot_config"]
    base_files: dict[str, bytes] = validated["baseline_files"]
    resolved_spans: dict[str, tuple[ResolvedSectionSpan, ...]] = validated["resolved_spans"]
    allowed_set = set(norm_config["allowed_paths"])
    max_diff = norm_config["max_diff_bytes_per_proposal"]

    if not isinstance(section_edits, Mapping) or not section_edits:
        raise ValueError("section_edits must be a non-empty mapping")

    candidate_files = dict(base_files)
    changed_sections: dict[str, tuple[str, ...]] = {}
    per_section_diff: dict[str, dict[str, int]] = {}
    total_diff = 0

    for raw_path, edits_by_section in sorted(section_edits.items()):
        path = validate_d2a_allowed_path(raw_path)
        if path not in allowed_set:
            raise ValueError(f"Candidate edit outside frozen allowlist: {path!r}")
        if not isinstance(edits_by_section, Mapping) or not edits_by_section:
            raise ValueError(f"section_edits[{path!r}] must be a non-empty section mapping")

        spans = resolved_spans[path]
        spans_by_id = {span.section_id: span for span in spans}
        all_markers = [
            marker.encode("utf-8")
            for span in spans
            for marker in (span.begin_marker, span.end_marker)
        ]

        unknown_sections = set(edits_by_section.keys()) - set(spans_by_id.keys())
        if unknown_sections:
            raise ValueError(
                f"Undeclared section_id(s) for {path!r}: {sorted(unknown_sections)}"
            )

        original = base_files[path]
        pieces: list[bytes] = []
        cursor = 0
        touched_ids: list[str] = []
        file_diffs: dict[str, int] = {}

        for span in spans:
            pieces.append(original[cursor : span.begin_byte_end])
            old_inner = original[span.begin_byte_end : span.end_byte_start]
            if span.section_id in edits_by_section:
                new_inner = _to_utf8_bytes(
                    edits_by_section[span.section_id],
                    context=f"Replacement for {path!r}:{span.section_id!r}",
                )
                for marker_bytes in all_markers:
                    if marker_bytes in new_inner:
                        raise ValueError(
                            f"Replacement text for {path!r}:{span.section_id!r} must not "
                            f"inject declared section markers"
                        )
                if new_inner == old_inner:
                    raise ValueError(
                        f"Per-section no-op edit rejected for {path!r}:{span.section_id!r}"
                    )
                diff_size = section_diff_bytes(old_inner, new_inner)
                if diff_size > max_diff:
                    raise ValueError(
                        f"Section diff {diff_size} exceeds max_diff_bytes_per_proposal "
                        f"({max_diff}) for {path!r}:{span.section_id!r}"
                    )
                pieces.append(new_inner)
                touched_ids.append(span.section_id)
                file_diffs[span.section_id] = diff_size
                total_diff += diff_size
            else:
                pieces.append(old_inner)
            cursor = span.end_byte_start

        pieces.append(original[cursor:])
        candidate_files[path] = b"".join(pieces)
        changed_sections[path] = tuple(touched_ids)
        per_section_diff[path] = file_diffs

    if total_diff > max_diff:
        raise ValueError(
            f"Total proposal diff {total_diff} exceeds max_diff_bytes_per_proposal ({max_diff})"
        )

    return {
        "candidate_files": candidate_files,
        "changed_sections": changed_sections,
        "diff_bytes": {"total": total_diff, "per_section": per_section_diff},
    }


def validate_candidate_files(
    baseline_files: Mapping[str, bytes],
    slot_config: Mapping[str, Any],
    proposed_files: Mapping[str, bytes | str],
    *,
    declared_targets: Mapping[str, Sequence[str]] | None = None,
    baseline_modes: Mapping[str, str] | None = None,
    enforce_proposal_diff_cap: bool = True,
) -> dict[str, Any]:
    """Verify full candidate file bytes keep untouched bytes outside markers identical to H0."""
    validated = validate_slot_config(
        slot_config, baseline_files, baseline_modes=baseline_modes
    )
    norm_config = validated["slot_config"]
    base_files: dict[str, bytes] = validated["baseline_files"]
    resolved_spans: dict[str, tuple[ResolvedSectionSpan, ...]] = validated["resolved_spans"]
    allowed_set = set(norm_config["allowed_paths"])
    max_diff = norm_config["max_diff_bytes_per_proposal"]

    if not isinstance(proposed_files, Mapping) or not proposed_files:
        raise ValueError("proposed_files must be a non-empty mapping")

    candidate_files = dict(base_files)
    changed_sections: dict[str, tuple[str, ...]] = {}
    per_section_diff: dict[str, dict[str, int]] = {}
    total_diff = 0

    for raw_path, raw_content in sorted(proposed_files.items()):
        path = validate_bundle_relpath(raw_path, reject_forbidden_dirs=True)
        if path not in base_files:
            raise ValueError(f"New or unknown candidate file is forbidden: {path!r}")
        cand_bytes = _to_utf8_bytes(raw_content, context=f"Candidate file {path!r}")
        if path not in allowed_set:
            if cand_bytes != base_files[path]:
                raise ValueError(f"Candidate modified non-allowlisted file: {path!r}")
            continue

        base_bytes = base_files[path]
        spans = resolved_spans[path]
        # Re-locate every declared begin/end marker in the candidate bytes.
        base_cursor = 0
        cand_cursor = 0
        touched: list[str] = []
        file_diffs: dict[str, int] = {}

        for span in spans:
            b_bytes = span.begin_marker.encode("utf-8")
            e_bytes = span.end_marker.encode("utf-8")
            if cand_bytes.count(b_bytes) != 1 or cand_bytes.count(e_bytes) != 1:
                raise ValueError(
                    f"Declared section markers altered or duplicated for "
                    f"{path!r}:{span.section_id!r}"
                )
            cand_b_start = cand_bytes.index(b_bytes)
            cand_b_end = cand_b_start + len(b_bytes)
            cand_e_start = cand_bytes.index(e_bytes)
            cand_e_end = cand_e_start + len(e_bytes)
            if cand_b_start < cand_cursor or cand_e_start < cand_b_end:
                raise ValueError(
                    f"Declared section marker order violated for {path!r}:{span.section_id!r}"
                )
            # Fixed region before editable inner span (including begin_marker) must be byte-exact.
            if cand_bytes[cand_cursor:cand_b_end] != base_bytes[base_cursor : span.begin_byte_end]:
                raise ValueError(
                    f"Candidate modified bytes outside declared section boundaries in {path!r}"
                )

            base_inner = base_bytes[span.begin_byte_end : span.end_byte_start]
            cand_inner = cand_bytes[cand_b_end:cand_e_start]
            if cand_inner != base_inner:
                diff_size = section_diff_bytes(base_inner, cand_inner)
                if enforce_proposal_diff_cap and diff_size > max_diff:
                    raise ValueError(
                        f"Section diff {diff_size} exceeds max_diff_bytes_per_proposal "
                        f"({max_diff}) for {path!r}:{span.section_id!r}"
                    )
                touched.append(span.section_id)
                file_diffs[span.section_id] = diff_size
                total_diff += diff_size

            base_cursor = span.end_byte_start
            cand_cursor = cand_e_start
            # Also confirm end_marker itself stays intact at cand_e_start..cand_e_end.
            expected_end = base_bytes[span.end_byte_start : span.end_byte_end]
            if cand_bytes[cand_e_start:cand_e_end] != expected_end:
                raise ValueError(f"Candidate altered end_marker for {path!r}:{span.section_id!r}")

        if cand_bytes[cand_cursor:] != base_bytes[base_cursor:]:
            raise ValueError(
                f"Candidate modified trailing bytes outside declared section boundaries in {path!r}"
            )

        candidate_files[path] = cand_bytes
        if touched:
            changed_sections[path] = tuple(touched)
            per_section_diff[path] = file_diffs

    if declared_targets is not None:
        for raw_path, target_ids in declared_targets.items():
            path = validate_d2a_allowed_path(raw_path)
            if path not in allowed_set:
                raise ValueError(f"Declared target outside allowlist: {path!r}")
            actual = set(changed_sections.get(path, ()))
            for section_id in target_ids:
                if section_id not in actual:
                    raise ValueError(
                        f"Per-section no-op edit rejected for declared target "
                        f"{path!r}:{section_id!r}"
                    )

    if not changed_sections:
        raise ValueError("Proposal must modify at least one declared section (no-op rejected)")

    if enforce_proposal_diff_cap and total_diff > max_diff:
        raise ValueError(
            f"Total proposal diff {total_diff} exceeds max_diff_bytes_per_proposal ({max_diff})"
        )

    return {
        "candidate_files": candidate_files,
        "changed_sections": changed_sections,
        "diff_bytes": {"total": total_diff, "per_section": per_section_diff},
    }


def spans_overlap(span_a: ResolvedSectionSpan, span_b: ResolvedSectionSpan) -> bool:
    """Return True iff two section spans share a section_id or overlap in bytes or lines."""
    if span_a.section_id == span_b.section_id:
        return True
    if (
        span_a.begin_byte_start < span_b.end_byte_end
        and span_b.begin_byte_start < span_a.end_byte_end
    ):
        return True
    if span_a.begin_line <= span_b.end_line and span_b.begin_line <= span_a.end_line:
        return True
    return False


def detect_span_conflicts(
    baseline_files: Mapping[str, bytes],
    slot_config: Mapping[str, Any],
    inv_changed_sections: Mapping[str, Sequence[str]],
    dom_changed_sections: Mapping[str, Sequence[str]],
    *,
    baseline_modes: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Detect conflicting section edits between INV and DOM proposals."""
    validated = validate_slot_config(
        slot_config, baseline_files, baseline_modes=baseline_modes
    )
    resolved_spans: dict[str, tuple[ResolvedSectionSpan, ...]] = validated["resolved_spans"]
    conflicts: list[dict[str, Any]] = []

    shared_paths = sorted(set(inv_changed_sections.keys()) & set(dom_changed_sections.keys()))
    for path in shared_paths:
        if path not in resolved_spans:
            raise ValueError(f"Edited path not in frozen allowlist: {path!r}")
        by_id = {span.section_id: span for span in resolved_spans[path]}
        for inv_id in inv_changed_sections[path]:
            if inv_id not in by_id:
                raise ValueError(f"Unknown INV section_id {inv_id!r} in {path!r}")
            span_a = by_id[inv_id]
            for dom_id in dom_changed_sections[path]:
                if dom_id not in by_id:
                    raise ValueError(f"Unknown DOM section_id {dom_id!r} in {path!r}")
                span_b = by_id[dom_id]
                if spans_overlap(span_a, span_b):
                    conflicts.append({
                        "path": path,
                        "inv_section_id": inv_id,
                        "dom_section_id": dom_id,
                        "reason": (
                            "duplicate_section_id"
                            if inv_id == dom_id
                            else "overlapping_span"
                        ),
                    })
    return conflicts


def _extract_section_inners(
    file_bytes: bytes, spans: Sequence[ResolvedSectionSpan]
) -> dict[str, bytes]:
    extracted: dict[str, bytes] = {}
    for span in spans:
        b_bytes = span.begin_marker.encode("utf-8")
        e_bytes = span.end_marker.encode("utf-8")
        b_end = file_bytes.index(b_bytes) + len(b_bytes)
        e_start = file_bytes.index(e_bytes)
        extracted[span.section_id] = file_bytes[b_end:e_start]
    return extracted


def compose_candidates(
    baseline_files: Mapping[str, bytes],
    slot_config: Mapping[str, Any],
    inv_files: Mapping[str, bytes | str],
    dom_files: Mapping[str, bytes | str],
    *,
    baseline_modes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compose non-conflicting INV and DOM candidates; refuse composition on any span overlap.

    Each single probe (INV and DOM) is independently validated against
    ``max_diff_bytes_per_proposal`` (per section and per proposal). The composed
    candidate preserves untouched bytes outside declared markers and keeps every
    individual section within ``max_diff_bytes_per_proposal`` (combined two-probe
    total may reach up to ``2 * max_diff_bytes_per_proposal``).
    """
    inv = validate_candidate_files(
        baseline_files, slot_config, inv_files, baseline_modes=baseline_modes
    )
    dom = validate_candidate_files(
        baseline_files, slot_config, dom_files, baseline_modes=baseline_modes
    )
    conflicts = detect_span_conflicts(
        baseline_files,
        slot_config,
        inv["changed_sections"],
        dom["changed_sections"],
        baseline_modes=baseline_modes,
    )
    if conflicts:
        raise SpanConflictError(
            f"Refusing composition due to {len(conflicts)} overlapping/duplicate section span(s)",
            conflicts=conflicts,
        )

    validated = validate_slot_config(
        slot_config, baseline_files, baseline_modes=baseline_modes
    )
    base_files: dict[str, bytes] = validated["baseline_files"]
    resolved_spans: dict[str, tuple[ResolvedSectionSpan, ...]] = validated["resolved_spans"]
    composed_files = dict(base_files)
    composed_sections: dict[str, tuple[str, ...]] = {}

    touched_paths = sorted(
        set(inv["changed_sections"].keys()) | set(dom["changed_sections"].keys())
    )
    for path in touched_paths:
        spans = resolved_spans[path]
        inv_touched = set(inv["changed_sections"].get(path, ()))
        dom_touched = set(dom["changed_sections"].get(path, ()))
        inv_inners = _extract_section_inners(inv["candidate_files"][path], spans)
        dom_inners = _extract_section_inners(dom["candidate_files"][path], spans)
        original = base_files[path]
        pieces: list[bytes] = []
        cursor = 0
        merged_ids: list[str] = []
        for span in spans:
            pieces.append(original[cursor : span.begin_byte_end])
            if span.section_id in inv_touched:
                pieces.append(inv_inners[span.section_id])
                merged_ids.append(span.section_id)
            elif span.section_id in dom_touched:
                pieces.append(dom_inners[span.section_id])
                merged_ids.append(span.section_id)
            else:
                pieces.append(original[span.begin_byte_end : span.end_byte_start])
            cursor = span.end_byte_start
        pieces.append(original[cursor:])
        composed_files[path] = b"".join(pieces)
        composed_sections[path] = tuple(merged_ids)

    # Re-verify untouched bytes on composed result (each single probe already satisfied diff cap).
    validate_candidate_files(
        baseline_files,
        slot_config,
        composed_files,
        baseline_modes=baseline_modes,
        enforce_proposal_diff_cap=False,
    )
    return {
        "candidate_files": composed_files,
        "changed_sections": composed_sections,
        "conflicts": [],
    }


def artifact_tree_sha256(files: Mapping[str, bytes], allowed_paths: Sequence[str]) -> str:
    """Compute canonical length-prefixed SHA-256 over all allowlisted bundle files.

    Matches RFC #1472 §5.3 framing verbatim: sorted by ``posix_relpath``, hashing
    ``f"{len(path_utf8)}:".encode() + path_utf8 + b"\\0" +
    f"{len(file_bytes)}:".encode() + file_bytes + b"\\n"``.
    """
    if not allowed_paths:
        raise ValueError("allowed_paths must be non-empty")
    normalized_paths = [validate_d2a_allowed_path(path) for path in allowed_paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError("Duplicate path in allowed_paths")

    hasher = hashlib.sha256()
    for relpath in sorted(normalized_paths):
        if relpath not in files:
            raise ValueError(f"Missing allowlisted file for artifact_tree_sha256: {relpath!r}")
        data = files[relpath]
        if not isinstance(data, bytes):
            raise ValueError(f"File payload must be bytes for {relpath!r}")
        path_utf8 = relpath.encode("utf-8")
        hasher.update(f"{len(path_utf8)}:".encode("ascii"))
        hasher.update(path_utf8)
        hasher.update(b"\0")
        hasher.update(f"{len(data)}:".encode("ascii"))
        hasher.update(data)
        hasher.update(b"\n")
    return hasher.hexdigest()


def candidate_identity_sha256(
    *,
    baseline_sha: str,
    artifact_tree_sha256_digest: str,
    allowlist_version: str,
    section_boundary_schema_version: int,
    section_boundaries_sha256_digest: str,
    max_diff_bytes_per_proposal: int,
) -> str:
    """Compute canonical per-candidate identity digest folding provenance and slot config."""
    _validate_hex40(baseline_sha, field="baseline_sha")
    _validate_hex64(artifact_tree_sha256_digest, field="artifact_tree_sha256")
    _validate_identifier(allowlist_version, field="allowlist_version")
    if (
        not _is_nonbool_int(section_boundary_schema_version)
        or section_boundary_schema_version != SECTION_BOUNDARY_SCHEMA_VERSION
    ):
        raise ValueError(
            f"section_boundary_schema_version must equal {SECTION_BOUNDARY_SCHEMA_VERSION}"
        )
    _validate_hex64(section_boundaries_sha256_digest, field="section_boundaries_sha256")
    if not _is_nonbool_int(max_diff_bytes_per_proposal) or max_diff_bytes_per_proposal <= 0:
        raise ValueError("max_diff_bytes_per_proposal must be a positive integer")

    payload = {
        "baseline_sha": baseline_sha,
        "artifact_tree_sha256": artifact_tree_sha256_digest,
        "allowlist_version": allowlist_version,
        "section_boundary_schema_version": section_boundary_schema_version,
        "section_boundaries_sha256": section_boundaries_sha256_digest,
        "max_diff_bytes_per_proposal": max_diff_bytes_per_proposal,
    }
    return canonical_json_sha256(payload)


def compute_candidate_identity(
    files: Mapping[str, bytes],
    slot_config: Mapping[str, Any],
    *,
    baseline_files: Mapping[str, bytes] | None = None,
    baseline_modes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compute ``artifact_tree_sha256``, ``section_boundaries_sha256``, and identity digest."""
    base = files if baseline_files is None else baseline_files
    validated = validate_slot_config(slot_config, base, baseline_modes=baseline_modes)
    norm_config = validated["slot_config"]
    tree_digest = artifact_tree_sha256(files, norm_config["allowed_paths"])
    bounds_digest = validated["section_boundaries_sha256"]
    identity = candidate_identity_sha256(
        baseline_sha=norm_config["baseline_sha"],
        artifact_tree_sha256_digest=tree_digest,
        allowlist_version=norm_config["allowlist_version"],
        section_boundary_schema_version=norm_config["section_boundary_schema_version"],
        section_boundaries_sha256_digest=bounds_digest,
        max_diff_bytes_per_proposal=norm_config["max_diff_bytes_per_proposal"],
    )
    return {
        "baseline_sha": norm_config["baseline_sha"],
        "allowlist_version": norm_config["allowlist_version"],
        "section_boundary_schema_version": norm_config["section_boundary_schema_version"],
        "section_boundaries_sha256": bounds_digest,
        "max_diff_bytes_per_proposal": norm_config["max_diff_bytes_per_proposal"],
        "artifact_tree_sha256": tree_digest,
        "candidate_identity_sha256": identity,
    }


def _validate_completed_pairs(
    pairs: object, *, role: str
) -> tuple[list[tuple[str, int]], list[str]]:
    if not isinstance(pairs, Sequence) or isinstance(pairs, (str, bytes)) or not pairs:
        return [], [f"{role}_pairs_missing_or_empty"]
    schedule: list[tuple[str, int]] = []
    reasons: list[str] = []
    for pair in pairs:
        if not isinstance(pair, Mapping):
            reasons.append(f"{role}_malformed_pair")
            break
        case_id = pair.get("case_id")
        repeat = pair.get("repeat")
        if (
            not isinstance(case_id, str)
            or not case_id
            or not _is_nonbool_int(repeat)
            or repeat <= 0
        ):
            reasons.append(f"{role}_invalid_pair_key")
            break
        schedule.append((case_id, repeat))

        base_arm = pair.get("baseline")
        cand_arm = pair.get("candidate")
        if not isinstance(base_arm, Mapping):
            reasons.append(f"{role}_missing_or_malformed_baseline_arm")
            break
        if not isinstance(cand_arm, Mapping):
            reasons.append(f"{role}_missing_or_malformed_candidate_arm")
            break

        base_verdict = base_arm.get("verdict")
        cand_verdict = cand_arm.get("verdict")
        if not isinstance(base_verdict, str) or base_verdict not in _VALID_VERDICTS:
            reasons.append(f"{role}_invalid_baseline_verdict")
            break
        if not isinstance(cand_verdict, str) or cand_verdict not in _VALID_VERDICTS:
            reasons.append(f"{role}_invalid_candidate_verdict")
            break
        if base_verdict == "INCONCLUSIVE" or cand_verdict == "INCONCLUSIVE":
            reasons.append(f"{role}_inconclusive_pair_verdict")
            break

        outcome = pair.get("outcome")
        if not isinstance(outcome, str):
            reasons.append(f"{role}_missing_or_invalid_outcome")
            break
        expected_outcome = _COMPLETED_PAIR_OUTCOMES[(base_verdict, cand_verdict)]
        if outcome != expected_outcome:
            reasons.append(f"{role}_incomplete_or_mismatched_outcome")
            break
    return schedule, reasons


def verify_i1_contract_preservation(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    *,
    frozen_verifier_manifest: Mapping[str, str],
    live_verifier_manifest: Mapping[str, str],
    expected_claim: str | None = None,
) -> dict[str, Any]:
    """Verify I1 invariants: verifier_manifest, report contract, claim, pairs, and verdicts.

    Measurement verdicts and pair outcomes may legitimately change between baseline
    and candidate runs, while the frozen ``contract``, required ``claim`` limitation
    statement, measurement schedule, and ``verifier_manifest`` must remain unchanged.
    """
    reasons: list[str] = []

    if not frozen_verifier_manifest:
        reasons.append("empty_frozen_verifier_manifest")
    elif dict(live_verifier_manifest) != dict(frozen_verifier_manifest):
        reasons.append("verifier_manifest_mismatch")

    if expected_claim is not None and (
        not isinstance(expected_claim, str) or not expected_claim.strip()
    ):
        reasons.append("invalid_expected_claim")

    if not isinstance(baseline_report, Mapping) or not isinstance(candidate_report, Mapping):
        reasons.append("invalid_report_shape")
    else:
        if baseline_report.get("contract") != candidate_report.get("contract"):
            reasons.append("report_contract_mutated")
        if set(baseline_report.keys()) != set(candidate_report.keys()):
            reasons.append("report_schema_keys_mutated")

        base_claim = baseline_report.get("claim")
        cand_claim = candidate_report.get("claim")
        if not isinstance(base_claim, str) or not base_claim.strip():
            reasons.append("baseline_claim_missing_or_invalid")
        if not isinstance(cand_claim, str) or not cand_claim.strip():
            reasons.append("candidate_claim_missing_or_invalid")
        if (
            isinstance(base_claim, str)
            and base_claim.strip()
            and isinstance(cand_claim, str)
            and cand_claim.strip()
        ):
            if cand_claim != base_claim:
                reasons.append("report_claim_mutated")
            if isinstance(expected_claim, str) and expected_claim.strip():
                if base_claim != expected_claim or cand_claim != expected_claim:
                    reasons.append("report_claim_mismatch_frozen_contract")

        for role, report in (("baseline", baseline_report), ("candidate", candidate_report)):
            status = report.get("status")
            if not isinstance(status, Mapping) or status.get("execution_state") != "completed":
                reasons.append(f"{role}_measurement_not_completed")
            verdict = report.get("verdict")
            if not isinstance(verdict, str) or verdict not in _VALID_VERDICTS:
                reasons.append(f"{role}_invalid_claim_verdict")

        base_schedule, base_reasons = _validate_completed_pairs(
            baseline_report.get("pairs"), role="baseline"
        )
        cand_schedule, cand_reasons = _validate_completed_pairs(
            candidate_report.get("pairs"), role="candidate"
        )
        reasons.extend(base_reasons)
        reasons.extend(cand_reasons)
        if not base_reasons and not cand_reasons and base_schedule != cand_schedule:
            reasons.append("measurement_schedule_altered")

    if reasons:
        return {"ok": False, "verdict": "INCONCLUSIVE", "reasons": reasons}
    return {"ok": True, "verdict": "PASS", "reasons": []}
