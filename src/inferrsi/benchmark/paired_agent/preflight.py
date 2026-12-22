"""Validate supplied observations only. This module cannot install or run anything."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cards import Card, Sealed, Source, Span, check_pin, finite, lineage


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
class Assignment:
    pair: Pair
    first: str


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
    return tuple(Assignment(pair, first) for pair, first in zip(pairs, order))
