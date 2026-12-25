"""Validate supplied observations only. This module cannot install or run anything."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, fields

from .cards import Card, Sealed, Source, Span, check_pin, digest, finite, lineage


@dataclass(frozen=True)
class Conditions:
    host: str
    model_version: str
    reasoning: str
    family: str
    network: str
    tool_policy: str
    device: str
    startup: str
    seconds: float
    tokens: int
    cost: float
    retries: int

    def check(self):
        if (not all(x.strip() for x in (self.host, self.model_version, self.reasoning,
                                        self.family, self.network, self.tool_policy,
                                        self.device, self.startup))
                or not finite(self.seconds) or self.seconds <= 0
                or type(self.tokens) is not int or self.tokens < 1
                or not finite(self.cost) or self.cost < 0
                or type(self.retries) is not int or self.retries < 0):
            raise ValueError("Incomplete pairing conditions")


@dataclass(frozen=True)
class Installation:
    discovery: Sealed
    plugin_version: str
    runtime_version: str
    content_sha256: str
    generation: str
    revision: str
    view_sha256: str
    knowledge: tuple[Source, ...]

    def check(self):
        self.discovery.check()
        for pin in (self.content_sha256, self.view_sha256):
            check_pin(pin.removeprefix("sha256:"))
        if not all(x.strip() for x in (self.plugin_version, self.runtime_version,
                                        self.generation, self.revision)):
            raise ValueError("Unpinned installation")


@dataclass(frozen=True)
class Probe:
    """Client-side observation including all readable mounts and visible copies."""

    instructions: bytes
    conditions: Conditions
    mounts: tuple[tuple[str, str], ...]  # (source revision, raw hash), in card order
    copies: tuple[Installation, ...]
    discoverable: bool
    denied: frozenset[str]
    clean_start: bool
    voluntary: bool


_DENIED = frozenset({"host-checkout", "other-installs", "other-trials", "grader"})


def verify_probe(card: Card, conditions: Conditions, plugin: Installation | None, probe: Probe):
    mounts = tuple((s.revision, s.content.pin) for s in card.raw)
    if (probe.instructions != card.task.data or probe.conditions != conditions
            or probe.mounts != mounts or probe.clean_start is not True
            or probe.voluntary is not True or not _DENIED <= probe.denied):
        raise ValueError("Different task, budget, raw access or isolation")
    if (probe.copies != (() if plugin is None else (plugin,))
            or probe.discoverable is not (plugin is not None)):
        raise ValueError("Client discovery or installation mismatch")


@dataclass(frozen=True)
class Arm:
    workspace: str
    history: str
    cache: str
    route: tuple[Span, ...]
    probe: Probe


@dataclass(frozen=True)
class Pair:
    key: str
    card: Card
    a: Arm
    b: Arm
    # Additional card ancestry, including related discussions and generated material.
    ancestry: tuple[Source, ...] | None
    semantic_overlap_excluded: bool

    def check(self, conditions, plugin):
        self.card.check()
        if (not self.key.strip() or self.card.blind_candidate is not True
                or self.ancestry is None or self.semantic_overlap_excluded is not True):
            raise ValueError("Diagnostic only: public, dependent or unreviewed card")
        ids, pins = lineage(self.card.raw + self.ancestry)
        other_ids, other_pins = lineage(plugin.knowledge)
        if ids & other_ids or (pins | {self.card.task.pin}) & other_pins:
            raise ValueError("Diagnostic only: shared source or ancestor")
        for arm, expected in ((self.a, None), (self.b, plugin)):
            self.card.check_route(arm.route)
            verify_probe(self.card, conditions, expected, arm.probe)


@dataclass(frozen=True)
class Registration:
    """The same content-derived registration travels with every assignment."""

    size: int
    seed: int
    conditions: Conditions
    pin: str


@dataclass(frozen=True)
class Assignment:
    pair: Pair
    first: str
    registration: Registration | None = None


def _batch_pin(pairs: tuple[Pair, ...], order: list[str], seed: int) -> str:
    """Bind the ordered rows after preflight has checked all seals and source graphs."""
    source_pins: dict[int, str] = {}

    def pin(value) -> str:
        data = json.dumps(value, default=encode, sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
        return digest(data.encode())

    def source_pin(source: Source) -> str:
        # Shared ancestors can have exponentially many paths. Visit each node
        # once, keeping its process-local identity out of the serialized data.
        key = id(source)
        if key not in source_pins:
            parents = []
            for parent in source.parents:
                parents.append(source_pin(parent))
            source_pins[key] = pin((source.identity, source.revision, source.content.pin, parents))
        return source_pins[key]

    def encode(value):
        if isinstance(value, Sealed):
            return value.pin
        if isinstance(value, bytes):
            return digest(value)
        if isinstance(value, frozenset):
            return sorted(value)
        if isinstance(value, Source):
            return source_pin(value)
        return {field.name: getattr(value, field.name) for field in fields(value)}

    return pin((seed, order, pairs))


def freeze(pairs: tuple[Pair, ...], conditions: Conditions, plugin: Installation, *,
           size: int, seed: int) -> tuple[Assignment, ...]:
    """One stratum. Reject the whole proposed batch before assigning any trial."""
    if (type(size) is not int or size < 2 or size % 2 or size != len(pairs)
            or type(seed) is not int or len({p.key for p in pairs}) != size
            or len({p.card.key for p in pairs}) != size):
        raise ValueError("Expected the registered even number of distinct pairs and cards")
    conditions.check()
    plugin.check()
    roots = set()
    for pair in pairs:
        pair.check(conditions, plugin)
        for arm in (pair.a, pair.b):
            for root in (arm.workspace, arm.history, arm.cache):
                if not root.strip() or root in roots:
                    raise ValueError("Missing or reused isolation identity")
                roots.add(root)
    order = ["A", "B"] * (size // 2)
    random.Random(seed).shuffle(order)
    registration = Registration(size, seed, conditions, _batch_pin(pairs, order, seed))
    return tuple(Assignment(pair, first, registration) for pair, first in zip(pairs, order))


def verify_ledger(ledger: tuple[Assignment, ...]) -> Conditions:
    """Reconstruct the registered stratum before using any row as evidence."""
    if not ledger or not isinstance(ledger[0].registration, Registration):
        raise ValueError("Missing assignment registration. Replay older ledgers at their revision.")
    registered = ledger[0].registration
    if registered.size != len(ledger) or any(r.registration != registered for r in ledger):
        raise ValueError("Incomplete or mixed assignment ledger")

    # The B probe carries the installation. Reuse the original eligibility,
    # isolation and order checks, then compare against the preserved binding.
    copies = ledger[0].pair.b.probe.copies
    if len(copies) != 1:
        raise ValueError("Missing or ambiguous registered installation")
    expected = freeze(tuple(r.pair for r in ledger), registered.conditions, copies[0],
                      size=registered.size, seed=registered.seed)
    if ledger != expected:
        raise ValueError("Changed assignment ledger")
    return registered.conditions
