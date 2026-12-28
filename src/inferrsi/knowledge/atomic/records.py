"""Scoped Record projections and installed inventory."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import datetime, timezone
from functools import cached_property

from .decision_cards import DecisionSource
from .decision_view import DecisionReader, DecisionView, RecordPin
from .generation import InstalledGeneration
from .knowledge_find import Document, launcher, load_documents
from .knowledge_operations import Bundle, _json, _sources
from .read_contract import DecisionQuery, PinnedRead
from .reader import AtomicReader, GroupDelivery
from .source_catalog import _scoped_records


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ScopedRecords:
    """Project the same item-level policy over an authority's own Record pins."""

    _pins: dict[str, RecordPin]

    def decision_reader(self) -> DecisionReader:
        raise NotImplementedError

    def scoped(self, ref: str) -> bool:
        return ref in self._pins

    def documents(
        self, query: DecisionQuery | None, *, repo: str | None = None, tier: str | None = None,
        scenario: str | None = None, backend: str | None = None,
    ) -> dict[str, Document]:
        if query is None or not self._pins:
            return {}
        docs = self.decision_reader().documents(
            target=query.target, purpose=query.purpose, as_of=_now(), clock=_now,
            repo=repo, tier=tier, scenario=scenario, backend=backend,
        )
        return {doc.qualified: doc for doc in docs}

    def decision_view(self, request: PinnedRead) -> DecisionView:
        ref, revision = request.ref, request.revision
        query = request.decision
        if (query is None or request.history or request.layer not in (None, "L0", "L1", "L2")
                or request.material or request.resource is not None or request.omit_resources
                or request.compact or request.finding is not None):
            raise ValueError("Record v2 requires a decision query or an explicit historical read")
        if not self.scoped(ref) or revision != self._pins[ref].revision:
            raise ValueError("Record decision revision unavailable. Repeat Find")
        if request.layer == "L2" and query.purpose != "action":
            raise ValueError("Record action unavailable")
        view = self.decision_reader().read(
            ref, target=query.target, purpose=query.purpose, as_of=_now,
            max_bytes=request.max_bytes, registered=request.registered,
        )
        if view is None:
            raise ValueError("Record decision unavailable")
        return view

    def refresh_contexts(self, query: DecisionQuery, contexts: list[dict]) -> None:
        self.decision_reader().refresh_contexts(query, _now, contexts)

    knowledge_source: str
    generation: str

    def _inventory_record(self, ref: str) -> dict | None:
        raise NotImplementedError

    def _inventory(self) -> Iterator[tuple[str, dict]]:
        for ref in self._pins:
            header = self._inventory_record(ref)
            if header is not None:
                yield ref, header

    def _header(self, ref: str, record: dict) -> dict:
        pin = self._pins[ref]
        fields = ("id", "repo", "tier", "backend", "status", "scenario")
        header = {k: record[k] for k in fields if k in record}
        header.update(title=record["id"], summary="", sources=[], revision=pin.revision,
                      knowledge_generation=self.generation, requires_decision=True)
        return header

    def _with_decision(self, header: dict, view: DecisionView) -> dict:
        del header["requires_decision"]
        header["knowledge_source"] = self.knowledge_source
        header.update(decision_view=json.loads(view.body), decision_receipt=view.receipt)
        return header

    def catalog_record(self, record_id: str, *, decision: DecisionQuery | None = None) -> dict:
        ref = f"package:{record_id}"
        header = self._inventory_record(ref)
        if header is not None:
            if self.scoped(ref):
                if decision is None:
                    return header
                view = self.decision_reader().read(
                    ref, target=decision.target, purpose=decision.purpose, as_of=_now,
                )
                if view is None:
                    raise ValueError("Record decision unavailable")
                return self._with_decision(header, view)
            return header
        raise ValueError(f"Unknown knowledge ID: {record_id}")

    def catalog_records(self, *, decision: DecisionQuery | None = None) -> Iterator[dict]:
        if decision is None or not self._pins:
            for _, record in self._inventory():
                yield record
            return
        inventory = dict(self._inventory())
        views = self.decision_reader().read_many(
            [ref for ref in inventory if self.scoped(ref)],
            target=decision.target, purpose=decision.purpose, clock=_now,
        )
        for ref, record in inventory.items():
            if not self.scoped(ref):
                yield record
            elif (view := views.get(ref)) is not None and view.receipt["delivered"]:
                yield self._with_decision(record, view)


class InstalledRecords(ScopedRecords):
    knowledge_source = "release"

    def __init__(
        self, source: InstalledGeneration, reader: AtomicReader, *, retain: bool = False,
    ) -> None:
        self.source = source
        self.generation = source.generation
        self.reader = reader
        self._operations = ("retain",) if retain else ()

    @cached_property
    def _pins(self) -> dict[str, RecordPin]:
        """Classify immutable composition inputs, never cache a grant or decision."""
        pins = {}
        for ref, entry in self.source.compositions.items():
            if not ref.startswith("package:") or entry["kind"] != "knowledge":
                continue
            revision = entry["revision"]
            _, bundle = self.source.read_resolved(ref, revision=revision)
            if (bundle.metadata.get("entrypoint") != "record.json"
                    or bundle.metadata.get("index_type") == "packaged-skill"):
                continue
            record = json.loads(bundle.content["record.json"])
            if record.get("schema_version") == 1:
                continue
            if record.get("schema_version") != 2 or not self.supports(ref):
                raise ValueError("Unsupported installed Record composition")
            original = bundle.metadata["sources"][0]["sha256"]
            pins[ref] = RecordPin.from_reviewed(ref, revision, original, record)
        return pins

    def _open_reviewed(self, generation: str, pin: RecordPin) -> bytes | None:
        if (not self.source.release_pinned or self.source.generation != generation
                or self._pins.get(pin.ref) != pin):
            return None
        ref, revision = pin.ref, pin.revision
        if self._selection(ref, revision, "L0").receipt["status"] != "delivered":
            return None
        card = self._assemble_l1(ref, revision)
        if card is None:
            return None
        _, bundle = self.source.read_resolved(ref, revision=revision)
        resource = "record.json" if bundle.metadata.get("skill_documents") else None
        original = self._selection(ref, revision, "L3", resource=resource)
        if original.receipt["status"] != "delivered":
            return None
        atom, = original.receipt["delivered"]
        if atom.get("source_range_verification") != "verified_at_build":
            return None
        raw, = original.bodies
        record = json.loads(raw)
        # Reassemble the complete L1 route before filtering. A partially
        # readable claim list must never be filled in from the L3 original.
        required = {"claims", "recommendations", "sources", "verification",
                    "limitations", "when"} & record.keys()
        if (_json(record) != _json(json.loads(bundle.content["record.json"]))
                or not required <= card.record.keys()
                or any(k not in record or _json(record[k]) != _json(v)
                       for k, v in card.record.items())):
            raise ValueError("Installed Record decision inputs disagree")
        return raw

    def decision_reader(self, *, by_value: bool = False) -> DecisionReader:
        """Share the installation's exact pins and grants with Knowledge operations."""
        def allow_actions(pin):
            return self._selection(pin.ref, pin.revision, "L2").receipt["status"] == "delivered"

        return DecisionReader(self.source.generation, tuple(self._pins.values()),
                              self._open_reviewed, allow_actions, by_value=by_value)

    def allows_history(self, request: PinnedRead) -> bool:
        return (request.history is True and request.layer == "L3" and request.decision is None
                and request.registered is None
                and request.revision == self._pins[request.ref].revision
                and self.decision_reader().allows_original(request.ref))

    def _catalog_header(self, ref: str) -> dict | None:
        """Inventory is not a historical request. Exclude all free-text fields."""
        pin = self._pins[ref]
        if (not self.source.release_pinned
                or self._selection(ref, pin.revision, "L0").receipt["status"] != "delivered"):
            return None
        _, bundle = self.source.read_resolved(ref, revision=pin.revision)
        record = json.loads(bundle.content["record.json"])
        return self._header(ref, record)

    def _inventory_record(self, ref: str) -> dict | None:
        if self.scoped(ref):
            return self._catalog_header(ref)
        if self.supports(ref):
            return self._material(ref, self.source.compositions[ref]["revision"])
        return None

    def _inventory(self) -> Iterator[tuple[str, dict]]:
        for ref in self.source.compositions:
            record = self._inventory_record(ref)
            if record is not None:
                yield ref, record

    def supports(self, ref: str) -> bool:
        entry = self.source.compositions.get(ref)
        if not ref.startswith("package:") or entry is None or entry["kind"] != "knowledge":
            return False
        _, bundle = self.source.read_resolved(ref, revision=entry["revision"])
        if (bundle.metadata.get("entrypoint") != "record.json" or bundle.dependencies
                or bundle.metadata.get("index_type") == "packaged-skill"):
            return False
        documents = bundle.metadata.get("skill_documents") or {}
        if not isinstance(documents, dict) or not all(
            isinstance(alias, str) for alias in documents.values()
        ):
            return False
        required = sorted({"record.json", *documents.values()})
        aliases = bundle.metadata["composition"].get("resource_aliases", {})
        return (bundle.metadata.get("required_resources") == required
                and sorted(bundle.content) == required
                and (not documents or set(aliases) == set(required)))

    def _selection(
        self, ref: str, revision: str, layer: str, *, resource: str | None = None,
    ) -> GroupDelivery:
        return self.reader.read_selection(
            ref,
            revision=revision,
            layer=layer,
            max_bytes=sys.maxsize,
            context={},
            operations=self._operations,
            resource=resource,
        )

    def _material(self, ref: str, revision: str) -> dict | None:
        if self.scoped(ref):
            return None
        if revision != self.source.compositions[ref]["revision"]:
            return None
        _, bundle = self.source.read_resolved(ref, revision=revision)
        resource = "record.json" if bundle.metadata.get("skill_documents") else None
        delivery = self._selection(ref, revision, "L3", resource=resource)
        if delivery.receipt["status"] != "delivered":
            return None
        if len(delivery.bodies) != 1:
            raise ValueError(f"Installed Record material does not match its selection: {ref}")
        record = json.loads(delivery.bodies[0])
        if not isinstance(record, dict) or record.get("id") != ref.removeprefix("package:"):
            raise ValueError(f"Invalid installed Record identity: {ref}")
        if _json(record) != _json(json.loads(bundle.content["record.json"])):
            raise ValueError(f"Installed Record material does not match its selection: {ref}")
        return record

    def document(
        self, ref: str, revision: str, *, repo: str | None = None,
        tier: str | None = None, scenario: str | None = None,
    ) -> tuple[Document, int] | None:
        record = self._material(ref, revision)
        if record is None:
            return None
        eligible, _ = _scoped_records(records=(record,), repo=repo, tier=tier, scenario=scenario)
        documents = load_documents(kinds=("record",), records=eligible)
        return (documents[0], len(_json(record))) if documents else None

    def decision_source(self, ref: str, revision: str) -> DecisionSource | None:
        if self.scoped(ref):
            return None
        return self._assemble_l1(ref, revision)

    def _assemble_l1(self, ref: str, revision: str) -> DecisionSource | None:
        delivery = self._selection(ref, revision, "L1")
        if delivery.receipt["status"] != "delivered":
            return None
        fields: dict = {}
        claims: dict[int, object] = {}
        for atom, body in zip(delivery.receipt["delivered"], delivery.bodies, strict=True):
            _, bundle = self.source.read_resolved(atom["ref"], revision=atom["revision"])
            pointers = bundle.metadata["atom"]["source_pointers"]
            if pointers == [""] and len(delivery.bodies) == 1:
                fields = json.loads(body)
            elif len(pointers) == 1 and pointers[0].startswith("/claims/"):
                index = int(pointers[0].removeprefix("/claims/"))
                if index in claims or "claims" in fields:
                    raise ValueError(f"Invalid installed Record claim pointers: {ref}")
                claims[index] = json.loads(body)
            else:
                fragment = json.loads(b"{" + body + b"}")
                actual = ["/" + key.replace("~", "~0").replace("/", "~1") for key in fragment]
                if (
                    actual != pointers
                    or fields.keys() & fragment.keys()
                    or (claims and "claims" in fragment)
                ):
                    raise ValueError(f"Invalid installed Record field pointers: {ref}")
                fields.update(fragment)
        if claims:
            if set(claims) != set(range(len(claims))):
                raise ValueError(f"Incomplete installed Record claim pointers: {ref}")
            fields["claims"] = [claims[index] for index in range(len(claims))]
        if not isinstance(fields, dict):
            raise ValueError(f"Invalid installed Record decision fields: {ref}")
        return DecisionSource(ref, revision, "record", "record.json", "record.json", fields)

    def find_view(
        self,
        document: Document,
        score: float,
        query_tokens: list[str],
        decision_cards: bool,
        material_bytes: int,
    ) -> dict:
        ref = document.qualified
        if self.scoped(ref):
            if not document.requires_decision:
                raise ValueError("Record v2 requires a scoped decision view")
            return document.view(score=score)
        revision = self.source.compositions[ref]["revision"]
        args = ("read", ref, "--revision", revision, "--material", "--omit-resources")
        view = document.view(score=score, query_tokens=query_tokens, read_args=args)
        view["knowledge_generation"] = self.source.generation
        view["next_read_content_bytes"] = material_bytes
        if decision_cards:
            source = self.decision_source(ref, revision)
            if source is None:
                view["decision_card"] = {"status": "unavailable", "reason": "read_denied"}
            else:
                projected = source.project(finding=None, max_bytes=None, compact=False)
                card_args = ("read", ref, "--revision", revision, "--layer", "L1")
                view["decision_card"] = {
                    "ref": ref,
                    "revision": revision,
                    "status": projected["status"],
                    "card_bytes": projected["card_bytes"],
                    "read_args": list(card_args),
                    "open_argv": [*launcher(), *card_args],
                }
        return view

    def read(self, request: PinnedRead) -> dict:
        ref, revision = request.ref, request.revision
        if self.scoped(ref):
            return self.decision_view(request).payload()
        if request.layer == "L1":
            return self._decision(request)
        if request.compact or request.finding is not None or request.max_bytes is not None:
            raise ValueError("--compact, --finding and --max-bytes require --layer L1")
        record = self._material(ref, revision)
        if record is None:
            raise ValueError(f"Revision unavailable in this snapshot: {ref} at {revision}")
        documents = record.get("skill_documents") or {}
        required = sorted({"record.json", *documents.values()})
        if request.resource is not None and request.resource not in required:
            raise ValueError(f"Resource not found in {ref}: {request.resource}")
        material = _json(record)
        content = {"record.json": material}
        if documents and not request.omit_resources:
            # Authorize the entire ordered group before projecting its inventory.
            delivery = self._selection(ref, revision, "L3")
            if delivery.receipt["status"] != "delivered":
                raise ValueError(f"Installed Record resources denied: {ref}")
            content.update(zip(required, delivery.bodies, strict=True))
            content["record.json"] = material
        elif request.resource in documents.values():
            delivery = self._selection(ref, revision, "L3", resource=request.resource)
            if delivery.receipt["status"] != "delivered":
                raise ValueError(f"Installed Record resource denied: {ref} {request.resource}")
            (content[request.resource],) = delivery.bodies
        metadata = {
            "id": record["id"],
            "kind": "knowledge",
            "entrypoint": "record.json",
            "origin": record.get("origin", ["external"]),
            "sources": _sources(record["sources"]),
            "applicability": record.get("applicability", {}),
            "state": record["status"],
            "limitations": record.get("limitations", [])
            + [
                "Imported guidance; reading does not validate or execute it.",
                "Historical revisions require the matching installed snapshot or a retained store.",
            ],
            "attribution": record["sources"],
            "verification": record["verification"],
            "tier": record.get("tier", "contribution"),
            "repo": record["repo"],
            "backend": record["backend"],
            "scenario": record["scenario"],
            "title": record["title"],
            "skill_documents": documents,
            "required_resources": sorted(content),
        }
        bundle = Bundle(metadata, content, {})
        view = bundle.view(material=request.material and request.resource is None)
        view["revision"] = revision
        if request.resource is not None:
            view["content"] = bundle.content[request.resource].decode("utf-8")
            view["content_resource"] = request.resource
        if request.omit_resources:
            view.pop("resources", None)
            view.pop("required_resources", None)
        view["ref"] = ref
        return view

    def _decision(self, request: PinnedRead) -> dict:
        ref, revision = request.ref, request.revision
        if request.material or request.resource is not None or request.omit_resources:
            raise ValueError(
                "--layer L1 cannot be combined with --material, --resource or --omit-resources"
            )
        if request.finding is not None:
            raise ValueError("--finding applies to case selections")
        if revision != self.source.compositions[ref]["revision"]:
            return {
                "ref": ref,
                "revision": revision,
                "status": "unavailable_revision",
                "detail": f"Revision unavailable in this snapshot: {ref} at {revision}",
            }
        source = self.decision_source(ref, revision)
        if source is None:
            raise ValueError(f"Installed Record decision denied: {ref}")
        result = source.project(finding=None, max_bytes=request.max_bytes, compact=request.compact)
        read_args = ["read", ref, "--revision", revision]
        if request.installed_library:
            read_args.append("--installed-library")
        if "full_read" in result:
            result["full_read_args"] = [*read_args, "--layer", "L1"]
        if "body_resource" in result:
            result["next_read_args"] = [*read_args, "--omit-resources", "--resource", "record.json"]
        return result
