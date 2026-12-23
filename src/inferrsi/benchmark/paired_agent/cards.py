"""Frozen card materials and independent pre-assignment source checks."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from hashlib import sha256


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def check_pin(pin: str):
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Expected a SHA-256 hex digest")


@dataclass(frozen=True)
class Sealed:
    data: bytes
    pin: str

    def check(self):
        if type(self.data) is not bytes or not self.data or digest(self.data) != self.pin:
            raise ValueError("Missing bytes or changed digest")


@dataclass(frozen=True)
class Source:
    identity: str
    revision: str
    content: Sealed
    # Empty means a verified root. None means unknown, never presumed independent.
    parents: tuple[Source, ...] | None


def lineage(roots: tuple[Source, ...]):
    """Include previous versions, derived data and frozen discussion snapshots."""
    seen = set()
    visiting = set()
    ids, pins = set(), set()

    def visit(node):
        key = id(node)
        if key in seen:
            return
        if key in visiting or type(node.parents) is not tuple:
            raise ValueError("Cyclic or incomplete lineage")
        if not node.identity.strip() or not node.revision.strip():
            raise ValueError("Unpinned source")
        node.content.check()
        visiting.add(key)
        ids.add(node.identity)
        pins.add(node.content.pin)
        for parent in node.parents:
            visit(parent)
        visiting.remove(key)
        seen.add(key)

    if not roots:
        raise ValueError("Missing source inventory")
    for source in roots:
        visit(source)
    return ids, pins


@dataclass(frozen=True)
class Span:
    """Common card source number and half-open byte interval."""

    source: int
    start: int
    stop: int

    def extract(self, raw):
        if (any(type(i) is not int for i in (self.source, self.start, self.stop))
                or not 0 <= self.source < len(raw)
                or not 0 <= self.start < self.stop <= len(raw[self.source].content.data)):
            raise ValueError("Invalid evidence location")
        return raw[self.source].content.data[self.start:self.stop]


@dataclass(frozen=True)
class Rule:
    """One proposition in a frozen, shared codebook. An ordinal is its neutral ID."""

    meaning: str
    kind: str
    evidence: tuple[Span, ...]  # equivalent alternatives
    value: float = 1
    tolerance: float = 0


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


@dataclass(frozen=True)
class Card:
    key: str
    task: Sealed
    raw: tuple[Source, ...]
    rules: tuple[Rule, ...]
    answerable: bool
    grader_sha256: str
    prepared_with: str
    blind_candidate: bool

    def check(self):
        self.task.check()
        check_pin(self.grader_sha256)
        if self.prepared_with != self.grader_sha256:
            raise ValueError("Rebuild material with the frozen grader")
        if not self.key.strip() or type(self.answerable) is not bool:
            raise ValueError("Missing card identity or answerability")
        lineage(self.raw)
        kinds = {r.kind for r in self.rules}
        expected = {"fact"} if self.answerable else {"gap", "supplement"}
        if kinds - {"forbidden"} != expected:
            raise ValueError("Specify facts or the exact gap and minimum supplement")
        if len({r.meaning for r in self.rules}) != len(self.rules):
            raise ValueError("Ambiguous proposition")
        for rule in self.rules:
            if (not rule.meaning.strip() or not rule.evidence or not finite(rule.value)
                    or not finite(rule.tolerance) or rule.tolerance < 0):
                raise ValueError("Incomplete scoring rule")
            for span in rule.evidence:
                span.extract(self.raw)

    def check_route(self, route: tuple[Span, ...]):
        if (len(route) != len(self.rules)
                or any(span not in rule.evidence for span, rule in zip(route, self.rules))):
            raise ValueError("No independent raw evidence route for every rule")
