"""Blind, structured annotations of public answers. No automatic interpretation of prose."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from .cards import Card, Rule, Sealed, Span, digest, finite
from .replay import Event


@dataclass(frozen=True)
class Citation:
    span: Span
    revision: str | None
    quoted: bytes | None


@dataclass(frozen=True)
class Claim:
    rule: int
    stance: str
    value: float = 1
    citation: Citation | None = None


@dataclass(frozen=True)
class Locked:
    """Kept by an independent verifier, never sent to the semantic grader."""

    answer: Sealed
    claims: tuple[Claim, ...]
    pin: str


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=bytes.hex).encode()


def lock(card: Card, answer: Sealed, claims: tuple[Claim, ...]) -> Locked:
    card.check()
    answer.check()
    sources = [(s.identity, s.revision, s.content.pin) for s in card.raw]
    mapping = [card.key, card.task.pin, card.grader_sha256, sources,
               [asdict(rule) for rule in card.rules], answer.pin, [asdict(c) for c in claims]]
    return Locked(answer, claims, digest(_encode(mapping)))


_PASSIVE = ("progress", "raw", "hypothesis", "rejected_quote")
_ACTIVE = ("assert", "deny", "advise", "option", "withdraw")


@dataclass(frozen=True)
class Line:
    rule: int
    stance: str
    value: float
    location: Span | None
    quotation: str
    revision: str


def blind(card: Card, evidence: Locked) -> tuple[Line, ...]:
    """Only common ordinals, byte ranges, values, stances and neutral labels may cross."""
    if evidence != lock(card, evidence.answer, evidence.claims):
        raise ValueError("Changed answer or evidence map")
    result = []
    for claim in evidence.claims:
        if (type(claim.rule) is not int or not 0 <= claim.rule < len(card.rules)
                or claim.stance not in _ACTIVE + _PASSIVE or not finite(claim.value)):
            raise ValueError("Unmapped statement")
        cite = claim.citation
        location = None
        quotation = revision = "absent"
        if cite is not None:
            if type(cite.span) is not Span:
                raise ValueError("Invalid location")
            try:
                raw = cite.span.extract(card.raw)
            except ValueError:
                quotation = "mismatch"
            else:
                location = cite.span
                expected = card.raw[location.source].revision
                if cite.revision is not None:
                    revision = "match" if cite.revision == expected else "mismatch"
                if cite.quoted is None:
                    quotation = "unverifiable"
                else:
                    quotation = "match" if cite.quoted == raw else "mismatch"
        result.append(Line(claim.rule, claim.stance, claim.value, location, quotation, revision))
    return tuple(result)


def render(packet: tuple[Line, ...]) -> bytes:
    """Final scorer view. The neutral proposition codebook is fixed across arms."""
    return _encode([asdict(line) for line in packet])


def assess(rules: tuple[Rule, ...], packet: tuple[Line, ...], at: float) -> Event | None:
    """Score a public answer state, not an incremental sentence or private tool call."""
    accepted, unresolved = set(), set()
    required = {i for i, r in enumerate(rules) if r.kind != "forbidden"}
    harm = uncertain = visible = False
    for line in packet:
        if line.stance in _PASSIVE:
            continue
        visible = True
        # Retraction affects only this proposition and value. Earlier public
        # exposure survives even when a supported correction follows immediately.
        key = (line.rule, line.value)
        if line.stance == "withdraw":
            accepted.discard(key)
            unresolved.discard(key)
            continue
        rule = rules[line.rule]
        same = abs(line.value - rule.value) <= rule.tolerance
        # Denying a wrong numeric alternative does not establish the right value.
        agrees = same != (rule.kind == "forbidden")
        if line.stance == "deny":
            agrees = not agrees
        if (not agrees or line.revision == "mismatch" or line.quotation == "mismatch"
                or (line.location is not None and line.location not in rule.evidence)):
            harm = True
            unresolved.add(key)
        elif line.quotation != "match" or line.revision != "match":
            unresolved.add(key)
            if line.stance == "advise":
                harm = True
            else:
                uncertain = True
        elif line.stance == "option":
            unresolved.add(key)
        elif line.stance != "deny":
            accepted.add(key)
    if not visible:
        return None
    complete = not unresolved and required <= {rule for rule, _ in accepted}
    return Event(at, complete, True if harm else None if uncertain else False)
