"""Bind explicitly staged legacy caller inputs and permissions to the seal."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .atomic_composition import AtomPin
from .atomic_generation import InstalledGeneration, owned_path
from .atomic_legacy_derivation import COMPILED, LegacyDerivation
from .atomic_package_bindings import PackageOriginal
from .atomic_package_projection import (
    DerivedPackageCaller,
    FrozenPackageCaller,
    FrozenPackageMaterial,
    PackageProjection,
)

RECORD = "record.json"
INSTALLED_LIBRARY = "installed-library"


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate legacy package JSON field")
    return value


def _fields(value: object, *keys: str) -> dict:
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError("Invalid legacy package declaration fields")
    return value


def _sha256(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Legacy package requires a full SHA-256 digest")
    return value


def _receipt(value: object) -> FrozenPackageMaterial:
    fields = _fields(value, "size", "sha256")
    size = fields["size"]
    if type(size) is not int or size < 1:
        raise ValueError("Invalid legacy package caller material length")
    return FrozenPackageMaterial(size, _sha256(fields["sha256"]))


@dataclass(frozen=True)
class _Declaration:
    proof: FrozenPackageCaller
    allowed: frozenset[tuple[str, str | None]]


@dataclass(frozen=True)
class LegacyPackage:
    callers: tuple[_Declaration, ...]
    originals: tuple[PackageOriginal, ...]
    pins: dict[str, AtomPin]
    inputs: dict[str, bytes]

    @staticmethod
    def _index(body: bytes) -> dict:
        index = _fields(
            json.loads(body, object_pairs_hook=_unique_object),
            "format", "wheel_sha256", "inventory_sha256", "callers", "originals", "inputs",
        )
        if type(index["format"]) is not int or index["format"] != 2:
            raise ValueError("Unsupported legacy package index format")
        _sha256(index["wheel_sha256"])
        _sha256(index["inventory_sha256"])
        inputs = index["inputs"]
        if not isinstance(inputs, dict) or not inputs.keys() >= set(COMPILED):
            raise ValueError("Missing compiled legacy caller inputs")
        authored = inputs.keys() - set(COMPILED)
        if len(authored) != 18 or not all(
            re.fullmatch(r"records/[a-z0-9][a-z0-9._-]*\.json", name) for name in authored
        ):
            raise ValueError("Invalid sealed legacy authored record input set")
        return index

    @classmethod
    def input_files(cls, body: bytes) -> tuple[str, ...]:
        return tuple(cls._index(body)["inputs"])

    @classmethod
    def read_files(cls, directory: Path, *, index_sha256: str | None = None) -> dict[str, bytes]:
        index = owned_path(directory, "index.json").read_bytes()
        if index_sha256 is not None and sha256(index).hexdigest() != index_sha256:
            raise ValueError("Release grant differs from the legacy package index")
        files = {"index.json": index}
        for name in cls.input_files(index):
            files[name] = owned_path(directory, name).read_bytes()
        return files

    @classmethod
    def from_files(cls, files: Mapping[str, bytes]) -> LegacyPackage:
        if "index.json" not in files:
            raise ValueError("Missing legacy package index")
        index = cls._index(files["index.json"])
        if files.keys() != {"index.json", *index["inputs"]}:
            raise ValueError("Invalid legacy package sealed file set")
        inputs = {}
        for name, receipt in index["inputs"].items():
            inputs[name] = files[name]
            _receipt(receipt).verify(inputs[name])
        if not isinstance(index["originals"], list):
            raise ValueError("Legacy package originals must be ordered")
        originals = []
        pins = {}
        for raw in index["originals"]:
            row = _fields(raw, "alias", "source_path", "size", "sha256", "ref", "revision")
            if not isinstance(row["alias"], str) or not isinstance(row["source_path"], str):
                raise ValueError("Legacy package original paths must be text")
            original = PackageOriginal(row["alias"], row["source_path"], row["size"], row["sha256"])
            if original.alias in pins:
                raise ValueError("Duplicate legacy package original alias")
            originals.append(original)
            pins[original.alias] = AtomPin(row["ref"], row["revision"])
        folded_aliases = {alias.casefold() for alias in pins}
        if len(set(pins.values())) != len(pins) or len(folded_aliases) != len(pins):
            raise ValueError("Legacy package originals must have distinct atom pins and paths")
        by_alias = {original.alias: original for original in originals}
        callers = []
        refs = set()
        if not isinstance(index["callers"], list) or not index["callers"]:
            raise ValueError("Expected a nonempty legacy caller list")
        for raw in index["callers"]:
            fields = ("ref", "revision", "record", "l1", "document", "grant")
            has_compact = isinstance(raw, dict) and "l1_compact" in raw
            entry = _fields(raw, *fields, "l1_compact") if has_compact else _fields(raw, *fields)
            pin = AtomPin(entry["ref"], entry["revision"])
            if not pin.ref.startswith("package:") or pin.ref in refs:
                raise ValueError("Invalid or duplicate legacy package reference")
            refs.add(pin.ref)
            if not isinstance(entry["document"], str) or entry["document"] not in by_alias:
                raise ValueError("Legacy package document is outside the original vector")
            document = by_alias[entry["document"]]
            proof = FrozenPackageCaller(
                pin, _receipt(entry["record"]), _receipt(entry["l1"]), document,
                l1_compact_receipt=_receipt(entry["l1_compact"]) if has_compact else None,
            )
            allowed = _read_grants(entry["grant"], document.alias, {*pins, RECORD})
            callers.append(_Declaration(proof, allowed))
        return cls(tuple(callers), tuple(originals), pins, inputs)

    def bind(self, source: InstalledGeneration) -> dict[str, InstalledLegacyPackage]:
        allowed = {caller.proof.pin: caller.allowed for caller in self.callers}
        proofs = tuple(caller.proof for caller in self.callers)
        pins = frozenset(self.pins.values())
        derive = LegacyDerivation(source, self.pins, self.inputs)
        callers = tuple(DerivedPackageCaller(proof, derive) for proof in proofs)
        projection = PackageProjection(
            source, self.originals, self.pins, callers, frozen_callers=proofs,
            permits=lambda pin, layer, alias, operation: (
                operation == "read" and (layer, alias) in allowed.get(pin, ())
            ),
            permits_atom=lambda caller, pin, operation: (
                operation == "read" and caller in allowed and pin in pins
            ),
        )
        installed = {}
        for declaration in self.callers:
            pin, document = declaration.proof.pin, declaration.proof.document
            assert document is not None
            installed[pin.ref] = InstalledLegacyPackage(
                pin, document, declaration.allowed, projection, derive
            )
        return installed


def _read_grants(
    value: object, document: str, aliases: set[str],
) -> frozenset[tuple[str, str | None]]:
    if value is None:
        return frozenset()
    grant = _fields(value, "audience", "operation", "authority", "selections")
    if (grant["audience"] != INSTALLED_LIBRARY or grant["operation"] != "read"
            or not isinstance(grant["authority"], str) or not grant["authority"].strip()
            or not isinstance(grant["selections"], list)):
        raise ValueError("Invalid legacy package installed read grant")
    allowed = set()
    for raw in grant["selections"]:
        selection = _fields(raw, "layer", "alias")
        layer, alias = selection["layer"], selection["alias"]
        if not ((layer == "L1" and alias is None) or (layer == "L2" and alias == document)
                or (layer == "L3" and isinstance(alias, str) and alias in aliases)):
            raise ValueError("Invalid legacy package read grant selection")
        if (layer, alias) in allowed:
            raise ValueError("Duplicate legacy package read grant selection")
        allowed.add((layer, alias))
    return frozenset(allowed)


@dataclass(frozen=True)
class InstalledLegacyPackage:
    pin: AtomPin
    document: PackageOriginal
    allowed: frozenset[tuple[str, str | None]]
    projection: PackageProjection
    derivation: LegacyDerivation
