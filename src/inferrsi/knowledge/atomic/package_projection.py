"""Bind frozen L3 originals and deliver legacy views from an installed generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from sys import maxsize

from .composition import AtomPin, AtomUse
from .generation import InstalledGeneration
from .knowledge_operations import safe_path
from .reader import AtomicReader, GroupDelivery, _actions, _refused, _selected, atom_material

_RECORD = "record.json"
_ROUTE_PREFIX = "data/skill_library/tasks/inference-task-router/references/routes/"
_ROUTE_TASKS = {
    "accuracy.json": "task-accuracy",
    "day0-model.json": "task-day-0",
    "debug.json": "task-debug",
    "derived-engine.json": "task-derived-engine",
    "independent-engine.json": "task-independent-engine",
    "performance.json": "task-performance",
    "version-align.json": "task-version-alignment",
}


def task_for_route(filename: str) -> str | None:
    """Resolve a router card name using the same mapping as installed resources."""
    return _ROUTE_TASKS.get(filename)


@dataclass(frozen=True)
class PackageOriginal:
    """One entry from the independently frozen legacy package resource list."""

    alias: str
    source_path: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        safe_path(self.alias)
        safe_path(self.source_path)
        if self.alias == "record.json":
            raise ValueError("record.json belongs to the individual package caller")
        if type(self.size) is not int or self.size < 0:
            raise ValueError(f"invalid original byte length for {self.alias}")
        if not isinstance(self.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"invalid original SHA-256 for {self.alias}")


def bind_shared_package_originals(
    generation: InstalledGeneration,
    originals: Iterable[PackageOriginal],
    pins: Mapping[str, AtomPin],
) -> tuple[AtomUse, ...]:
    """Verify all declared roots before returning uses in legacy resource order.

    The supplied sequence fixes the exact aliases, source paths, and bytes.
    Each alias must have a distinct sealed L3 pin. A caller composition must
    still provide its own identity, revision, and permission checks.
    """
    ordered = tuple(originals)
    aliases = {original.alias for original in ordered}
    if not aliases or len(aliases) != len(ordered):
        raise ValueError("shared package originals must have unique aliases")
    if aliases != pins.keys():
        raise ValueError("shared package pins must match the original aliases")
    if len(set(pins.values())) != len(ordered):
        raise ValueError("shared package aliases must use distinct atom pins")

    uses = []
    for original in ordered:
        pin = pins[original.alias]
        if not generation.source_range_verified(pin):
            raise ValueError(f"unverified shared package pin for {original.alias}")
        _, bundle = generation.read_resolved(pin.ref, revision=pin.revision)
        _, proof = atom_material(bundle, bundle.view())
        if (
            proof["layer"] != "L3"
            or proof["source_path"] != original.source_path
            or proof["source_byte_range"] != [0, original.size]
            or proof["bytes"] != original.size
            or proof["sha256"] != original.sha256
        ):
            raise ValueError(f"shared package pin does not match the original for {original.alias}")
        uses.append(AtomUse(pin, (original.alias,)))

    return tuple(uses)


@dataclass(frozen=True)
class FrozenPackageMaterial:
    """Byte count and digest taken from the old caller's receipt."""

    size: int
    sha256: str

    def verify(self, body: bytes) -> None:
        if (
            type(body) is not bytes
            or len(body) != self.size
            or hashlib.sha256(body).hexdigest() != self.sha256
        ):
            raise ValueError("legacy caller material does not match its frozen receipt")


@dataclass(frozen=True)
class FrozenPackageCaller:
    """Caller-owned material pinned independently by the frozen legacy inventory."""

    pin: AtomPin
    record_receipt: FrozenPackageMaterial
    l1_receipt: FrozenPackageMaterial
    document: PackageOriginal | None = None
    l1_compact_receipt: FrozenPackageMaterial | None = None


@dataclass(frozen=True)
class PackageCaller:
    """The original identity and caller-owned material of one legacy package."""

    pin: AtomPin
    record: bytes
    record_receipt: FrozenPackageMaterial
    l1: bytes
    l1_receipt: FrozenPackageMaterial
    document: str | None = None

    def __post_init__(self) -> None:
        if not self.pin.ref.startswith("package:") or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", self.pin.revision
        ):
            raise ValueError("expected a legacy package reference and revision")
        self.record_receipt.verify(self.record)
        self.l1_receipt.verify(self.l1)
        record = json.loads(self.record)
        if not isinstance(record, dict) or record.get("id") != self.pin.ref.removeprefix(
            "package:"
        ):
            raise ValueError("legacy package record belongs to another caller")
        card = json.loads(self.l1)
        if not isinstance(card, dict) or (card.get("ref"), card.get("revision")) != (
            self.pin.ref,
            self.pin.revision,
        ):
            raise ValueError("legacy L1 receipt belongs to another caller")


@dataclass(frozen=True)
class DerivedPackageCaller:
    """Delay deriving output until a read passes its permission checks."""

    proof: FrozenPackageCaller
    derive: Callable[[FrozenPackageCaller, str, bool], bytes]

    @property
    def pin(self) -> AtomPin:
        return self.proof.pin

    @property
    def record_receipt(self) -> FrozenPackageMaterial:
        return self.proof.record_receipt

    @property
    def l1_receipt(self) -> FrozenPackageMaterial:
        return self.proof.l1_receipt

    @property
    def document(self) -> str | None:
        return self.proof.document.alias if self.proof.document else None

    @cached_property
    def record(self) -> bytes:
        body = self.derive(self.proof, "L3", False)
        self.record_receipt.verify(body)
        return body

    @cached_property
    def l1(self) -> bytes:
        body = self.derive(self.proof, "L1", False)
        self.l1_receipt.verify(body)
        return body

    @cached_property
    def l1_compact(self) -> bytes:
        receipt = self.proof.l1_compact_receipt
        if receipt is None:
            raise ValueError("Missing frozen compact L1 receipt")
        body = self.derive(self.proof, "L1", True)
        receipt.verify(body)
        return body


_Caller = PackageCaller | DerivedPackageCaller


class PackageProjection:
    """Read frozen package material through explicitly authorized caller bindings.

    All callers share the verified ordered L3 vector. Caller records are supplied
    separately and follow that vector, in the order used by the old distribution.
    """

    def __init__(
        self,
        generation: InstalledGeneration,
        originals: Iterable[PackageOriginal],
        pins: Mapping[str, AtomPin],
        callers: Iterable[_Caller],
        *,
        frozen_callers: Iterable[FrozenPackageCaller],
        permits: Callable[[AtomPin, str, str | None, str], bool],
        permits_atom: Callable[[AtomPin, AtomPin, str], bool],
    ) -> None:
        self._generation = generation
        ordered = tuple(originals)
        self._ordered_aliases = tuple(original.alias for original in ordered)
        self._known_aliases = set(self._ordered_aliases)
        if not ordered or len(self._known_aliases) != len(ordered):
            raise ValueError("shared package originals must have unique aliases")
        if _RECORD in self._known_aliases or not self._known_aliases.issuperset(pins):
            raise ValueError("shared package pins must match known original aliases")
        available = tuple(original for original in ordered if original.alias in pins)
        uses = bind_shared_package_originals(generation, available, pins) if available else ()
        self._aliases = {use.path[0]: use for use in uses}
        originals_by_alias = {original.alias: original for original in ordered}
        self._route_tasks = {
            use: task
            for filename, task in _ROUTE_TASKS.items()
            if (use := self._aliases.get(_ROUTE_PREFIX + filename)) is not None
            and use.pin.ref == f"package:{task}-route-card"
            and originals_by_alias[_ROUTE_PREFIX + filename].source_path
            == f"src/inferrsi/knowledge/{_ROUTE_PREFIX}{filename}"
        }
        pinned_callers: dict[str, FrozenPackageCaller] = {}
        for proof in frozen_callers:
            if proof.pin.ref in pinned_callers:
                raise ValueError("duplicate frozen legacy package caller")
            pinned_callers[proof.pin.ref] = proof
        self._callers: dict[str, _Caller] = {}
        for caller in callers:
            if caller.pin.ref in self._callers:
                raise ValueError("duplicate legacy package caller")
            proof = pinned_callers.get(caller.pin.ref)
            if proof is None or proof.pin != caller.pin:
                raise ValueError("legacy package caller is not pinned by the frozen inventory")
            if (
                caller.record_receipt != proof.record_receipt
                or caller.l1_receipt != proof.l1_receipt
                or (isinstance(caller, DerivedPackageCaller)
                    and caller.proof.l1_compact_receipt != proof.l1_compact_receipt)
            ):
                raise ValueError("legacy caller material does not match the frozen inventory")
            if caller.document is not None and caller.document not in self._known_aliases:
                raise ValueError("legacy package document is not in the verified vector")
            document = originals_by_alias[caller.document] if caller.document is not None else None
            if document != proof.document:
                raise ValueError("legacy package document does not match the frozen inventory")
            self._callers[caller.pin.ref] = caller
        self._permits = permits
        self._permits_atom = permits_atom

    def read_selection(
        self,
        reference: str,
        *,
        revision: str,
        layer: str,
        max_bytes: int,
        context: Mapping[str, str],
        resource: str | None = None,
        operations: Iterable[str] = (),
        compact: bool = False,
    ) -> GroupDelivery:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        actions = _actions(max_bytes, operations)
        selection = {"ref": reference, "revision": revision, "layer": layer}
        if resource is not None:
            selection["resource"] = resource
        if compact:
            selection["view"] = "compact"
        caller = self._callers.get(reference)
        if caller is None or caller.pin.revision != revision:
            return _selected(_refused("unavailable_revision"), selection)
        if layer == "L1" and resource is None:
            delivery = self._read_l1(caller, max_bytes, actions, compact=compact)
        elif layer == "L3" and not compact:
            delivery = self._read_l3(caller, resource, max_bytes, context, actions)
        else:
            delivery = _refused("invalid_selection")
        return _selected(delivery, selection)

    def _allowed(
        self, caller: _Caller, layer: str, aliases: Iterable[str | None], actions: set[str]
    ) -> bool:
        return all(
            self._permits(caller.pin, layer, alias, action)
            for alias in aliases
            for action in actions
        )

    def _read_l1(
        self, caller: _Caller, max_bytes: int, actions: set[str], *, compact: bool,
    ) -> GroupDelivery:
        if not self._allowed(caller, "L1", (None,), actions):
            return _refused("permission_denied")
        material = caller.l1_receipt
        compact_caller = caller if compact and isinstance(caller, DerivedPackageCaller) else None
        if compact:
            if compact_caller is None or compact_caller.proof.l1_compact_receipt is None:
                return _refused("invalid_selection")
            material = compact_caller.proof.l1_compact_receipt
        if max_bytes < material.size:
            return _refused("over_budget", required_bytes=material.size)
        try:
            body = compact_caller.l1_compact if compact_caller is not None else caller.l1
        except (OSError, ValueError):
            return _refused("unavailable_revision")
        return _with_material(None, caller, "L1", None, body, material)

    def _read_l3(
        self,
        caller: _Caller,
        resource: str | None,
        max_bytes: int,
        context: Mapping[str, str],
        actions: set[str],
    ) -> GroupDelivery:
        if resource is None:
            aliases = (*self._ordered_aliases, _RECORD)
        elif resource == _RECORD or resource in self._known_aliases:
            aliases = (resource,)
        else:
            return _refused("invalid_selection")
        if not self._allowed(caller, "L3", aliases, actions):
            return _refused("permission_denied")
        if any(alias != _RECORD and alias not in self._aliases for alias in aliases):
            return _refused("unavailable_revision")
        uses = tuple(self._aliases[alias] for alias in aliases if alias != _RECORD)
        include_record = _RECORD in aliases

        delivery = self._read_originals(caller, uses, context, actions) if uses else None
        required = caller.record_receipt.size if include_record else 0
        if delivery is not None:
            if delivery.receipt["status"] != "delivered":
                return delivery
            required += delivery.receipt["body_bytes"]
        if max_bytes < required:
            return _refused("over_budget", required_bytes=required)
        if not include_record:
            assert delivery is not None
            return delivery
        try:
            body = caller.record
        except (OSError, ValueError):
            return _refused("unavailable_revision")
        return _with_material(delivery, caller, "L3", _RECORD, body, caller.record_receipt)

    def _read_originals(
        self,
        caller: _Caller,
        uses: tuple[AtomUse, ...],
        context: Mapping[str, str],
        actions: set[str],
    ) -> GroupDelivery:
        reader = AtomicReader(
            self._generation,
            permits=lambda atom, action: self._permits_atom(caller.pin, atom, action),
        )
        bodies = []
        rows = []
        # Adjacent groups preserve the frozen order. Caller, revision, and alias
        # permission have been checked before selecting a pinned route's scope.
        for task, group in groupby(uses, key=lambda use: self._route_tasks.get(use)):
            scoped_context = context if task is None else {**context, "task": task}
            delivery = reader.read_group(
                tuple(group), max_bytes=maxsize, context=scoped_context, operations=actions
            )
            if delivery.receipt["status"] != "delivered":
                return delivery
            bodies.extend(delivery.bodies)
            rows.extend(delivery.receipt["delivered"])
        return GroupDelivery(
            bodies=tuple(bodies),
            receipt={"status": "delivered", "delivered": rows, "body_bytes": sum(map(len, bodies))},
        )


def _with_material(
    group: GroupDelivery | None,
    caller: _Caller,
    layer: str,
    resource: str | None,
    body: bytes,
    material: FrozenPackageMaterial,
) -> GroupDelivery:
    row = {
        "ref": caller.pin.ref,
        "revision": caller.pin.revision,
        "layer": layer,
        "resource": resource,
        "paths": [resource] if resource is not None else [],
        "bytes": material.size,
        "sha256": material.sha256,
    }
    bodies = () if group is None else group.bodies
    delivered = [] if group is None else group.receipt["delivered"]
    size = material.size + (0 if group is None else group.receipt["body_bytes"])
    return GroupDelivery(
        bodies=(*bodies, body),
        receipt={"status": "delivered", "delivered": [*delivered, row], "body_bytes": size},
    )
