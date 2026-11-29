"""Project a frozen legacy package caller onto an installed generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from .atomic_composition import AtomPin
from .atomic_generation import InstalledGeneration
from .atomic_package_bindings import PackageOriginal, bind_shared_package_originals
from .atomic_reader import AtomicReader, GroupDelivery, _actions, _refused, _selected

_RECORD = "record.json"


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
        callers: Iterable[PackageCaller],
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
        pinned_callers: dict[str, FrozenPackageCaller] = {}
        for proof in frozen_callers:
            if proof.pin.ref in pinned_callers:
                raise ValueError("duplicate frozen legacy package caller")
            pinned_callers[proof.pin.ref] = proof
        self._callers: dict[str, PackageCaller] = {}
        for caller in callers:
            if caller.pin.ref in self._callers:
                raise ValueError("duplicate legacy package caller")
            proof = pinned_callers.get(caller.pin.ref)
            if proof is None or proof.pin != caller.pin:
                raise ValueError("legacy package caller is not pinned by the frozen inventory")
            if (
                caller.record_receipt != proof.record_receipt
                or caller.l1_receipt != proof.l1_receipt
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
    ) -> GroupDelivery:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer")
        actions = _actions(max_bytes, operations)
        selection = {"ref": reference, "revision": revision, "layer": layer}
        if resource is not None:
            selection["resource"] = resource
        caller = self._callers.get(reference)
        if caller is None or caller.pin.revision != revision:
            return _selected(_refused("unavailable_revision"), selection)
        if layer == "L1" and resource is None:
            delivery = self._read_l1(caller, max_bytes, actions)
        elif layer == "L3":
            delivery = self._read_l3(caller, resource, max_bytes, context, actions)
        else:
            delivery = _refused("invalid_selection")
        return _selected(delivery, selection)

    def _allowed(
        self, caller: PackageCaller, layer: str, aliases: Iterable[str | None], actions: set[str]
    ) -> bool:
        return all(
            self._permits(caller.pin, layer, alias, action)
            for alias in aliases
            for action in actions
        )

    def _read_l1(self, caller: PackageCaller, max_bytes: int, actions: set[str]) -> GroupDelivery:
        if not self._allowed(caller, "L1", (None,), actions):
            return _refused("permission_denied")
        if max_bytes < len(caller.l1):
            return _refused("over_budget", required_bytes=len(caller.l1))
        return _with_material(None, caller, "L1", None, caller.l1, caller.l1_receipt)

    def _read_l3(
        self,
        caller: PackageCaller,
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

        record_bytes = len(caller.record) if include_record else 0
        if uses:
            reader = AtomicReader(
                self._generation,
                permits=lambda atom, action: self._permits_atom(caller.pin, atom, action),
            )
            delivery = reader.read_group(
                uses,
                max_bytes=max(0, max_bytes - record_bytes),
                context=context,
                operations=actions,
            )
            if delivery.receipt["status"] == "over_budget":
                required = delivery.receipt["required_bytes"] + record_bytes
                return _refused("over_budget", required_bytes=required)
            if delivery.receipt["status"] != "delivered" or not include_record:
                return delivery
        else:
            delivery = None

        required = record_bytes
        if delivery is not None:
            required += delivery.receipt["body_bytes"]
        if max_bytes < required:
            return _refused("over_budget", required_bytes=required)
        return _with_material(delivery, caller, "L3", _RECORD, caller.record, caller.record_receipt)


def _with_material(
    group: GroupDelivery | None,
    caller: PackageCaller,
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
