"""Public find and read against an explicitly pinned installed generation."""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from argparse import Namespace
from pathlib import Path, PurePosixPath

from ...knowledge.atomic_composition import select_routes
from ...knowledge.atomic_generation import (
    RELEASE_INTAKE_PIN,
    SEAL,
    InstalledGeneration,
    digest,
    filesystem_root,
    owned_path,
)
from ...knowledge.atomic_reader import AtomicReader, GroupDelivery
from ...knowledge.catalog import _skill_search_source
from ...knowledge.decision_cards import DecisionSource
from ...knowledge.knowledge_find import Corpus, Document, _flatten, _skill_description, launcher
from ...knowledge.knowledge_operations import Bundle
from .atomic_findings import InstalledFindings
from .atomic_records import InstalledRecords

_SKILL_LIBRARY_SOURCE = "src/inferrsi/knowledge/data/skill_library/"
GENERATION_SELECTOR = "INFERRSI_KNOWLEDGE_GENERATION"


class AtomicKnowledgeCLI:
    def __init__(self, installed: InstalledGeneration) -> None:
        self.generation = installed.generation
        self.catalog = installed.compositions
        self.source = installed
        self._navigation_bytes: dict[str, int] = {}
        self._record_navigation_bytes: dict[str, int] = {}
        # The public CLI supplies no caller grants. Reader still checks every
        # composition, route and atom with an empty applicability context.
        self.reader = AtomicReader(installed, permits=lambda _pin, operation: operation == "read")
        self.records = InstalledRecords(installed, self.reader)
        self.findings = InstalledFindings(installed, self.reader)

    @classmethod
    def installed(cls, *, for_intake: bool = False) -> AtomicKnowledgeCLI | None:
        expected = os.environ.get(GENERATION_SELECTOR)
        package = Path(__file__).resolve().parents[2]
        if expected is None and for_intake:
            marker = owned_path(filesystem_root(package), RELEASE_INTAKE_PIN)
            try:
                data = marker.read_bytes()
            except FileNotFoundError:
                return None
            if not re.fullmatch(rb"sha256:[0-9a-f]{64}\n", data):
                raise ValueError("Invalid release Intake generation pin")
            expected = data[:-1].decode("ascii")
        if expected is None:
            return None
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", expected):
            raise ValueError(f"{GENERATION_SELECTOR} requires a full SHA-256 generation")
        return cls(InstalledGeneration(package / "_atomic", expected=expected))

    @classmethod
    def bundled(cls, seal_sha256: str) -> AtomicKnowledgeCLI:
        """Bind a hosted read to the seal bytes recorded in that plugin manifest."""
        root = filesystem_root(Path(__file__).resolve().parents[2] / "_atomic")
        try:
            seal = (root / SEAL).read_bytes()
            if digest(seal) != seal_sha256:
                raise ValueError("Knowledge seal checksum differs from the plugin manifest")
            expected = json.loads(seal)["generation"]
            return cls(InstalledGeneration(root, expected=expected))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Cannot open bundled Knowledge generation: {exc}") from exc

    def corpus(self, kinds: tuple[str, ...]) -> Corpus:
        documents = []
        for reference, entry in self.catalog.items():
            kind = {"case": "case", "skill": "skill", "knowledge": "record"}.get(entry["kind"])
            if kind not in kinds:
                continue
            revision = entry["revision"]
            delivery = self.reader.read_selection(
                reference, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
            )
            if delivery.receipt["status"] != "delivered":
                continue
            if kind == "record" and self.records.supports(reference):
                record = self.records.document(reference, revision)
                if record is not None:
                    document, material_bytes = record
                    documents.append(document)
                    self._record_navigation_bytes[reference] = material_bytes
                continue
            if kind == "case":
                document = self.findings.document(reference, revision)
                if document is not None:
                    documents.append(document)
                continue
            self._navigation_bytes[reference] = delivery.receipt["body_bytes"]
            _, bundle = self.source.read_resolved(reference, revision=revision)
            view = bundle.view()
            identity = view["id"]
            title = view.get("title", identity)
            summary = view.get("summary", "")
            body = "\n".join(item.decode("utf-8", errors="replace") for item in delivery.bodies)
            entrypoint = view.get("entrypoint")
            fields = {
                "title": f"{title} {identity.replace('.', ' ').replace('-', ' ')}",
                "summary": summary,
                "body": body,
            }
            if kind == "skill" and reference.startswith("checkout:") and entrypoint:
                fields = self._skill_ranking_fields(reference, revision, entrypoint) or fields
            documents.append(Document(
                identity=identity, qualified=reference, kind=kind, state=view["state"],
                path=entrypoint, title=title, summary=summary, fields=fields,
                applicability=view.get("applicability"),
                limitations=tuple(view.get("limitations", ())),
                source_location="installed", locally_verified=True,
            ))
        return Corpus(documents)

    def _skill_ranking_fields(
        self, ref: str, revision: str, entrypoint: str,
    ) -> dict[str, str] | None:
        guide_path = PurePosixPath(entrypoint)
        if guide_path.name != "SKILL.md":
            return None
        original = self._ranking_original(ref, revision, entrypoint)
        if original is None:
            return None
        try:
            body = original.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            body, metadata = _skill_search_source(body)
        except ValueError:
            return None
        if metadata is None:
            sidecar = self._ranking_original(
                ref, revision, guide_path.with_name("metadata.json").as_posix(),
            )
            if sidecar is not None:
                try:
                    metadata = json.loads(sidecar)
                except ValueError:
                    metadata = None
        metadata = metadata if isinstance(metadata, dict) else {}
        tags = metadata.get("tags")
        tags = tags if isinstance(tags, list) else []
        return {
            "title": ref.removeprefix("checkout:").replace("-", " "),
            "summary": _skill_description(body),
            "tags": " ".join(tag for tag in tags if isinstance(tag, str)),
            "findings": "",
            "applicability": _flatten(metadata.get("applicability", {})),
            "body": body,
        }

    def _ranking_original(self, ref: str, revision: str, path: str) -> bytes | None:
        # The sealed alias and Reader enforce the same authority as an explicit public read.
        delivery = self.reader.read_selection(
            ref, revision=revision, layer="L3", resource=path, max_bytes=sys.maxsize, context={},
        )
        if delivery.receipt["status"] != "delivered" or len(delivery.bodies) != 1:
            return None
        (body,) = delivery.bodies
        (source,) = delivery.receipt["delivered"]
        if (
            source["source_path"] == _SKILL_LIBRARY_SOURCE + path
            and source["source_byte_range"] == [0, len(body)]
            and source["source_range_verification"] == "verified_at_build"
        ):
            return body
        return None

    def find_view(
        self, document: Document, score: float, query_tokens: list[str], decision_cards: bool,
    ) -> dict:
        ref = document.qualified
        if ref in self._record_navigation_bytes:
            return self.records.find_view(
                document, score, query_tokens, decision_cards, self._record_navigation_bytes[ref],
            )
        revision = self.catalog[ref]["revision"]
        if document.kind == "case":
            return self.findings.find_view(
                document, score=score, query_tokens=query_tokens, revision=revision,
                decision_cards=decision_cards,
            )
        view = document.view(
            score=score, query_tokens=query_tokens, read_args=_read_args(ref, revision, "L0"),
        )
        view["knowledge_generation"] = self.generation
        view["next_read_content_bytes"] = self._navigation_bytes[ref]
        if decision_cards:
            decision = self.reader.read_selection(
                ref, revision=revision, layer="L1", max_bytes=sys.maxsize, context={},
            )
            if decision.receipt["status"] == "delivered":
                args = _read_args(ref, revision, "L1")
                entrypoint = self._skill_entrypoint(ref, revision)
                card_bytes = decision.receipt["body_bytes"]
                status = "available"
                if entrypoint:
                    projection = _skill_decision(ref, revision, entrypoint, decision).project()
                    card_bytes = projection["card_bytes"]
                    status = projection["status"]
                view["decision_card"] = {
                    "ref": ref, "revision": revision, "status": status,
                    "card_bytes": card_bytes,
                    "read_args": list(args), "open_argv": [*launcher(), *args],
                }
            else:
                view["decision_card"] = {
                    "status": "unavailable", "reason": decision.receipt["status"],
                }
        return view

    def _skill_entrypoint(self, ref: str, revision: str) -> str | None:
        entry = self.catalog[ref]
        if entry["kind"] != "skill" or entry["revision"] != revision:
            return None
        _, bundle = self.source.read_resolved(ref, revision=revision)
        composition = bundle.metadata["composition"]
        entrypoint = bundle.view()["entrypoint"]
        skill = composition.get("skill") or {}
        if skill.get("directory_entry"):
            return entrypoint
        if not ref.startswith("checkout:") or PurePosixPath(entrypoint).name != "SKILL.md":
            return None

        # A public checkout can project its original guide without exporting a host Skill.
        selection = select_routes(composition, layer="L1", context={}, case=None, finding=None)
        if selection.refusal or len(selection.required) != 1 or selection.optional:
            return None
        (use,) = selection.required
        if len(use.path) != 2 or not self.source.source_range_verified(use.pin):
            return None
        _, atom = self.source.read_resolved(use.pin.ref, revision=use.pin.revision)
        declared = atom.metadata["atom"]
        span = declared["source_span"]
        if (
            declared["layer"] == "L1"
            and span["path"] == _SKILL_LIBRARY_SOURCE + entrypoint
            and span["byte_range"][0] == 0
        ):
            return entrypoint
        return None

    def read(self, args: Namespace) -> dict:
        if args.skill_root is not None or args.store is not None:
            raise ValueError("A pinned installed generation is the only local read source")
        if not args.revision:
            raise ValueError("Pinned generation reads require --revision from find")
        if args.id not in self.catalog:
            raise ValueError("Read requires a public composition reference from find")
        if args.layer in (None, "L1") and self.records.supports(args.id):
            return self.records.read(args)
        if self.catalog[args.id]["kind"] == "case" and (
            args.layer == "L1" or (args.layer in (None, "L3") and args.resource is not None)
        ):
            return self.findings.read(args)
        budget = sys.maxsize if args.max_bytes is None else args.max_bytes
        if args.resource is not None:
            return self._read_resource(args, max_bytes=budget)
        layer = args.layer or "L0"
        entrypoint = (
            self._skill_entrypoint(args.id, self.catalog[args.id]["revision"])
            if layer == "L1"
            else None
        )
        if args.material or args.omit_resources:
            raise ValueError("Pinned generation reads accept --layer, --finding and --max-bytes")
        if args.compact and not entrypoint:
            raise ValueError("Pinned compact reads require a projectable Skill L1 source")
        delivery = self.reader.read_selection(
            args.id, revision=args.revision, layer=layer, finding=args.finding,
            max_bytes=sys.maxsize if entrypoint and budget >= 0 else budget, context={},
        )
        if entrypoint and delivery.receipt["status"] == "delivered":
            card = _skill_decision(args.id, args.revision, entrypoint, delivery)
            projected = card.project(max_bytes=args.max_bytes, compact=args.compact)
            if args.compact:
                projected["full_read_args"] = _read_args(args.id, args.revision, layer)
            elif projected["status"] != "over_budget":
                _, bundle = self.source.read_resolved(args.id, revision=args.revision)
                aliases = bundle.metadata["composition"].get("resource_aliases", {})
                if entrypoint in aliases:
                    projected["next_read_args"] = _resource_args(
                        args.id, args.revision, entrypoint,
                    )
            projected["knowledge_generation"] = self.generation
            projected["receipt"] = _projected_card_receipt(delivery, projected)
            return projected
        return {
            "knowledge_generation": self.generation,
            "ref": args.id,
            "revision": args.revision,
            "status": delivery.receipt["status"],
            "receipt": delivery.receipt,
            "bodies": [_encode_body(body) for body in delivery.bodies],
        }

    def _read_resource(self, args: Namespace, *, max_bytes: int) -> dict:
        # An explicit resource takes precedence over the legacy material view.
        unlayered_skill = (
            args.layer is None
            and args.id.startswith("checkout:")
            and self.catalog[args.id]["kind"] == "skill"
        )
        legacy_package = False
        if (
            args.layer is None and args.material and args.omit_resources
            and args.id.startswith("package:") and args.installed_library
            and self.catalog[args.id]["kind"] == "knowledge"
        ):
            _, bundle = self.source.read_resolved(
                args.id, revision=self.catalog[args.id]["revision"],
            )
            legacy_package = "legacy_package_revision" in bundle.metadata["composition"]
        if (
            args.layer not in (None, "L3")
            or args.finding is not None
            or (args.material and not (unlayered_skill or legacy_package))
            or args.compact
        ):
            raise ValueError("Pinned resources require --layer L3 or an unlayered read")
        delivery = self.reader.read_selection(
            args.id, revision=args.revision, layer="L3", resource=args.resource,
            max_bytes=max_bytes, context={}, legacy_package=legacy_package,
        )
        result = {
            "knowledge_generation": self.generation,
            "ref": args.id,
            "revision": args.revision,
            "status": delivery.receipt["status"],
            "receipt": delivery.receipt,
        }
        if delivery.bodies:
            (body,) = delivery.bodies
            encoded = _encode_body(body)
            if "text" in encoded:
                result["content"] = encoded["text"]
                if unlayered_skill and args.omit_resources:
                    _, bundle = self.source.read_resolved(args.id, revision=args.revision)
                    result.update(_skill_resource_metadata(bundle))
            else:
                result["content_base64"] = encoded["base64"]
            result["content_resource"] = args.resource
            result["receipt"] = _selected_resource_receipt(delivery.receipt)
        return result


def _selected_resource_receipt(receipt: dict) -> dict:
    """Keep the enclosing selection and pinned source facts in a single place."""
    (delivered,) = receipt["delivered"]
    provenance = dict(delivered)
    source = delivered["source"]
    for field, source_field in (("source_path", "path"), ("source_sha256", "sha256")):
        if field in provenance and provenance[field] == source.get(source_field):
            del provenance[field]
    selection = dict(receipt["selection"])
    for field in ("ref", "revision", "resource"):
        del selection[field]
    return {**receipt, "delivered": [provenance], "selection": selection}


def _skill_resource_metadata(bundle: Bundle) -> dict:
    metadata = bundle.metadata
    fields = (
        "id", "kind", "entrypoint", "title", "origin", "sources", "applicability", "state",
        "limitations", "attribution", "empirical_validation",
    )
    result = {field: metadata[field] for field in fields if field in metadata}
    sources = result.get("sources", [])
    if len(sources) > 1:
        first = sources[0]
        if (
            first.get("type") == "git"
            and first.get("repo") == "https://github.com/InferMatrixLab/InferRSI"
            and first.get("path") == _SKILL_LIBRARY_SOURCE + metadata["entrypoint"]
        ):
            # The exact delivery receipt carries the migration's fixed-source proof.
            result["sources"] = sources[1:]
    result["dependencies"] = dict(sorted(bundle.dependencies.items()))
    return result


def _projected_card_receipt(delivery: GroupDelivery, projected: dict) -> dict:
    selection = delivery.receipt["selection"]
    size = projected["card_bytes"]
    if projected["status"] == "over_budget":
        return {
            "selection": selection,
            "status": "over_budget",
            "body_bytes": 0,
            "delivered": [],
            "required_bytes": size,
        }

    (origin,) = delivery.receipt["delivered"]
    return {
        "selection": selection,
        "status": "delivered",
        "body_bytes": size,
        "delivered": [
            {"ref": selection["ref"], "revision": selection["revision"], "bytes": size},
        ],
        "projection_source": {
            key: origin[key]
            for key in (
                "ref", "revision", "source", "source_path", "source_byte_range",
                "source_sha256", "source_range_verification", "paths",
            )
        },
    }


def _skill_decision(
    ref: str, revision: str, entrypoint: str, delivery: GroupDelivery
) -> DecisionSource:
    if len(delivery.bodies) != 1:
        raise ValueError("A Skill decision card requires one authorized L1 source")
    resource = delivery.receipt["delivered"][0]["source_path"].removeprefix(_SKILL_LIBRARY_SOURCE)
    if resource == str(PurePosixPath(entrypoint).with_name("metadata.json")):
        record = json.loads(delivery.bodies[0])
    elif resource == entrypoint:
        _, record = _skill_search_source(delivery.bodies[0].decode("utf-8"))
    else:
        raise ValueError("The authorized L1 source does not match the skill entrypoint")
    if not isinstance(record, dict):
        raise ValueError("The authorized L1 source has no decision metadata")
    return DecisionSource(ref, revision, "skill", resource, entrypoint, record)


def _read_args(reference: str, revision: str, layer: str) -> tuple[str, ...]:
    return ("read", reference, "--revision", revision, "--layer", layer)


def _resource_args(reference: str, revision: str, resource: str) -> tuple[str, ...]:
    return ("read", reference, "--revision", revision, "--omit-resources", "--resource", resource)


def _encode_body(body: bytes) -> dict[str, str]:
    try:
        return {"text": body.decode("utf-8")}
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(body).decode("ascii")}
