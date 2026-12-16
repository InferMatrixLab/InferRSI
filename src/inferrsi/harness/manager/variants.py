"""Derive immutable source candidates and prepare a shared-base ablation panel.

The caller supplies snapshots. Nothing imports, executes or writes candidate
code. A clean textual merge still needs the task's checks before selection.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from hashlib import sha256


def _digest(source: bytes) -> str:
    if type(source) is not bytes or b"\0" in source:
        raise ValueError("Expected UTF-8 source bytes")
    source.decode("utf-8")
    return sha256(source).hexdigest()


@dataclass(frozen=True, slots=True)
class Variant:
    """One source file with byte identity and the inputs of a composite edit."""

    name: str
    base_sha256: str
    source: bytes = field(repr=False)
    parents: tuple[tuple[str, str], ...] = ()
    sha256: str = field(init=False)

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9_][A-Za-z0-9_.-]*", self.name
        ):
            raise ValueError("Expected a variant name without path separators")
        if not re.fullmatch(r"[0-9a-f]{64}", self.base_sha256):
            raise ValueError("Invalid base digest")
        object.__setattr__(self, "sha256", _digest(self.source))


def derive(
    name: str,
    base: bytes,
    source: bytes | None = None,
    *,
    expected_base_sha256: str | None = None,
    expected_sha256: str | None = None,
) -> Variant:
    """Start from the base or snapshot an edit. Pass retained digests to detect drift."""
    digest = _digest(base)
    if expected_base_sha256 is not None and digest != expected_base_sha256:
        raise ValueError("Base source changed since derivation")
    variant = Variant(name, digest, base if source is None else source)
    if expected_sha256 is not None and variant.sha256 != expected_sha256:
        raise ValueError("Candidate source changed since snapshot")
    return variant


def _edits(base, changed):
    # Preserve line positions when replacing repeated code. A longest-match
    # alignment can otherwise turn a substitution into an insertion and an
    # unrelated deletion, which would silently erase another candidate's work.
    if len(base) == len(changed):
        for i, (before, after) in enumerate(zip(base, changed)):
            if before != after:
                yield i, i + 1, (after,)
        return
    start = 0
    end, stop = len(base), len(changed)
    while start < min(end, stop) and base[start] == changed[start]:
        start += 1
    while min(end, stop) > start and base[end - 1] == changed[stop - 1]:
        end -= 1
        stop -= 1
    replacement = changed[start:stop]
    matcher = SequenceMatcher(None, base[start:end], replacement, autojunk=False)
    for tag, i, j, a, b in matcher.get_opcodes():
        if tag != "equal":
            yield start + i, start + j, tuple(replacement[a:b])


def combine(
    base: bytes, variants: Iterable[Variant], *, leave_one_out: bool = True
) -> dict[str, Variant]:
    """Three-way merge each edit against the same baseline, then omit each in turn.

    Returns "all" and optionally "minus-<name>" for every input. Identical
    hunks are applied once. Overlapping changes and competing insertions at
    the same position are conflicts. No partial panel is returned on error.
    """
    digest = _digest(base)
    parts = sorted(variants, key=lambda v: v.name)
    if not parts:
        raise ValueError("No candidate edits")
    if len({v.name.casefold() for v in parts}) != len(parts):
        raise ValueError("Duplicate variant names")
    if any(v.base_sha256 != digest for v in parts):
        raise ValueError("All variants must derive from the supplied base")
    if len({digest, *(v.sha256 for v in parts)}) != len(parts) + 1:
        raise ValueError("Duplicate or unmodified candidate source")

    # All offsets refer to the original file. Repeated lines can make the
    # location of a deletion or insertion ambiguous. Reject a merge whose
    # result depends on which end of the file we aligned first.
    lines = base.splitlines(keepends=True)
    forward, backward = {}, {}
    for part in parts:
        changed = part.source.splitlines(keepends=True)
        for edit in _edits(lines, changed):
            forward.setdefault(edit, set()).add(part.name)
        for i, j, text in _edits(lines[::-1], changed[::-1]):
            edit = (len(lines) - j, len(lines) - i, text[::-1])
            backward.setdefault(edit, set()).add(part.name)

    panel = _panel(lines, digest, parts, forward, leave_one_out)
    if backward != forward and _panel(lines, digest, parts, backward, leave_one_out) != panel:
        raise ValueError("Conflicting alignments of repeated source lines")
    return panel


def _panel(lines, digest, parts, owners, leave_one_out):
    edits = sorted(owners)
    for left, right in zip(edits, edits[1:]):
        if right[0] < left[1] or right[:2] == left[:2]:
            raise ValueError(f"Conflicting edits at base line {right[0] + 1}")

    def build(name, omitted=None):
        merged = []
        cursor = 0
        for edit in edits:
            if owners[edit] == {omitted}:
                continue
            start, stop, replacement = edit
            merged.extend(lines[cursor:start])
            merged.extend(replacement)
            cursor = stop
        merged.extend(lines[cursor:])
        # An edit to a final newline can otherwise join two independent lines.
        if any(not line.endswith((b"\r", b"\n")) for line in merged[:-1]):
            raise ValueError("Conflicting edits at end of file")
        parents = tuple((p.name, p.sha256) for p in parts if p.name != omitted)
        return Variant(name, digest, b"".join(merged), parents)

    panel = {"all": build("all")}
    if leave_one_out:
        for part in parts:
            key = f"minus-{part.name}"
            panel[key] = build(key, part.name)
    return panel
