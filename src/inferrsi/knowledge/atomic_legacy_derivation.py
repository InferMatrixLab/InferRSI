"""Reconstruct historical caller output using only an installed release's sealed inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from . import catalog
from .atomic_composition import AtomPin
from .atomic_package_projection import FrozenPackageCaller
from .atomic_reader import atom_material
from .decision_cards import project_decision_card
from .knowledge_operations import KnowledgeReader, _hash, _json

if TYPE_CHECKING:
    from .atomic_generation import InstalledGeneration

LIBRARY = "data/skill_library"
COMPILED = ("_compiled/_provenance.json", "_compiled/inputs.json")


@dataclass(frozen=True)
class _Input:
    files: Mapping[str, bytes]
    path: str = ""

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def joinpath(self, *parts: str) -> _Input:
        return _Input(self.files, "/".join(filter(None, (self.path, *parts))))

    def is_file(self) -> bool:
        return self.path in self.files

    def read_bytes(self) -> bytes:
        if not self.is_file():
            raise FileNotFoundError(self.path)
        return self.files[self.path]


class _PinnedReader(KnowledgeReader):
    def __init__(self, originals: dict[str, bytes], private_inputs: Mapping[str, bytes]):
        super().__init__()
        library_digest = _hash(_json({path: _hash(body) for path, body in originals.items()}))
        self._library = originals, "sha256:" + library_digest
        files = {path.removeprefix(LIBRARY + "/"): body for path, body in originals.items()}
        self._package_root = _Input({**files, **private_inputs})

    def record(self, identity: str) -> dict | None:
        return catalog.lookup_record(identity, package_root=self._package_root)


class LegacyDerivation:
    def __init__(
        self, source: InstalledGeneration, pins: Mapping[str, AtomPin], inputs: Mapping[str, bytes],
    ):
        self.source = source
        self.pins = dict(pins)
        self.inputs = dict(inputs)

    @cached_property
    def reader(self) -> _PinnedReader:
        originals = {}
        for alias, pin in self.pins.items():
            _, bundle = self.source.read_resolved(pin.ref, revision=pin.revision)
            body, _ = atom_material(bundle, bundle.view())
            originals[alias] = body
        return _PinnedReader(originals, self.inputs)

    def material_metadata(self, pin: AtomPin, resource: str) -> dict:
        bundle = self.reader.read(pin.ref, revision=pin.revision)
        if resource not in bundle.content:
            return {}
        view = bundle.view()
        view.pop("resources")
        view.pop("required_resources", None)
        return view

    def __call__(self, proof: FrozenPackageCaller, layer: str, compact: bool = False) -> bytes:
        pin = proof.pin
        resolved = self.reader.read_resolved(pin.ref, revision=pin.revision)
        if layer == "L3":
            return resolved[1].content["record.json"]
        if layer != "L1":
            raise ValueError("Unsupported historical derivation layer")
        card = project_decision_card(
            resolved, reference=pin.ref, revision=pin.revision, compact=compact
        )
        body_resource = card.get("body_resource")
        if (not isinstance(body_resource, str) or body_resource not in resolved[1].content
                or type(card.get("card_bytes")) is not int or card["card_bytes"] < 1):
            raise ValueError("Historical derivation does not match its frozen navigation")
        base = ["read", pin.ref, "--revision", pin.revision, "--installed-library"]
        if compact:
            card["full_read_args"] = [*base, "--layer", "L1"]
        base.append("--omit-resources")
        card["next_read_args"] = [*base, "--resource", body_resource]
        if card["source_resource"] != body_resource:
            card["source_read_args"] = (
                [*base, "--resource", card["source_resource"]] if card["source_resource"] else base
            )
        return _json(card)
