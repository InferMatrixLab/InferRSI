"""Open a CatalogSelection against a sealed generation or an explicit source."""

from __future__ import annotations

import sys

from .catalog_selection import CatalogSelection, SelectionError
from .decision_cards import UnknownFinding
from .knowledge_find import Corpus, find
from .knowledge_store import KnowledgeStore
from .library import InstalledKnowledge
from .read_contract import DecisionQuery, PinnedRead
from .records import ScopedRecords

_KINDS = ("case", "skill", "record")
_SKILL_ROOT = "src/inferrsi/knowledge/data/skill_library/"


class _ScopedCatalog(CatalogSelection):
    """Only pinned decision cards may be expanded into Record contexts."""

    def __init__(self, records: ScopedRecords, decision: DecisionQuery | None):
        super().__init__()
        self.records = records
        self.decision = decision

    def _reader(self):
        return self

    def _source_version(self):
        # Grants and expiry are not properties of the pinned bytes.
        return self.records.generation, self.decision is None

    @staticmethod
    def _packaged_projection(doc, reader):
        # Public Find already supplies each entry's actual composition identity.
        return None

    def _decision_context(self, card, available):
        view = self.records.decision_view(PinnedRead(
            ref=card["ref"], revision=card["revision"], decision=self.decision,
            registered=card["decision_binding"], max_bytes=available,
        ))
        return view.context()

    def complete(self, snapshot_id, selections, **options):
        result = super().complete(snapshot_id, selections, **options)
        if self.decision is not None:
            self.records.refresh_contexts(self.decision, result["contexts"])
        return result


class _CheckoutCatalog(_ScopedCatalog):
    def _library_scope(self):
        return {"sources": ["checkout"], "library": "checkout",
                "knowledge_generation": self.records.generation}

    def documents(self):
        return list(self.records.documents(self.decision).values())

    def find_fallback(self, query, snapshot_id, **scope):
        prepared = self._checked(snapshot_id, scope)
        return find(query, Corpus(prepared.documents, sources=("checkout",)), limit=5)


class _InstalledCatalog(_ScopedCatalog):
    """Enumerate and read one verified generation with ordinary public grants."""

    def __init__(self, atomic: InstalledKnowledge, decision: DecisionQuery | None = None):
        super().__init__(atomic.records, decision)
        self.atomic = atomic

    def _library_scope(self):
        return {"sources": ["installed"], "library": "installed",
                "knowledge_generation": self.atomic.generation}

    def documents(self):
        return self.atomic.corpus(_KINDS, decision=self.decision).documents

    def read(self, ref):
        revision = self.atomic.catalog[ref]["revision"]
        return self.read_resolved(ref, revision=revision)[1]

    def read_resolved(self, ref, *, revision):
        if self.atomic.records.scoped(ref):
            raise SelectionError("decision_required", "Cannot expand a reviewed Record as L3")
        return self.atomic.source.read_resolved(ref, revision=revision)

    def record(self, identity):
        if self.atomic.records.supports(f"package:{identity}"):
            return self.atomic.records.catalog_record(identity)
        return {}

    def _group(self, ref, revision, bundle, *, resource=None, max_bytes=sys.maxsize,
               required_only=False):
        delivery = self.atomic.reader.read_selection(
            ref, revision=revision, layer="L3", context={}, resource=resource,
            max_bytes=max_bytes, required_only=required_only,
        )
        aliases = bundle.metadata["composition"].get("resource_aliases", {})
        materials = {}
        for atom, raw in zip(delivery.receipt["delivered"], delivery.bodies, strict=True):
            nodes = {path[-1] for path in atom["paths"]}
            candidates = [alias for alias, node in aliases.items() if node in nodes]
            authored = atom["source_path"].removeprefix(_SKILL_ROOT)
            if resource in candidates:
                path = resource
            elif atom["resource"] in candidates:
                path = atom["resource"]
            elif authored in candidates:
                path = authored
            else:
                path = next(iter(candidates), atom["resource"])
            if path in materials:
                raise SelectionError("ambiguous_resource", f"Duplicate resource in {ref}: {path}")
            materials[path] = (raw, atom)
        return delivery.receipt, materials

    @staticmethod
    def _record_body(bundle):
        # Linked Record documents remain subject to the expansion budget.
        if bundle.metadata.get("skill_documents"):
            return "record.json"
        return None

    def _resource_sizes(self, reader, ref, bundle):
        receipt, materials = self._group(ref, bundle.revision, bundle)
        if receipt["status"] != "delivered":
            raise SelectionError(receipt["status"], f"No authorized L3 context for {ref}")
        return {path: len(raw) for path, (raw, _) in materials.items()}

    def find_fallback(self, query, snapshot_id, **scope):
        prepared = self._checked(snapshot_id, scope)
        return find(query, Corpus(prepared.documents, sources=("installed",)), limit=5,
                    render=self.atomic.find_view)

    @staticmethod
    def _context_result(ref, revision, bundle, receipt, materials):
        if receipt["status"] != "delivered":
            status = receipt["status"]
            omission = {"ref": ref, "reason": status}
            if status == "over_budget":
                omission.update(reason="context_limit", required_bytes=receipt["required_bytes"])
            return None, omission
        metadata = bundle.metadata
        resources = []
        for path, (raw, atom) in materials.items():
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                return None, {"ref": ref, "reason": "required_resource_not_utf8", "path": path}
            role = "core" if path == metadata["entrypoint"] else "reference"
            resources.append({"path": path, "content": content, "role": role,
                              "sha256": atom["sha256"], "locator": "whole-resource"})
        return {"ref": ref, "revision": revision, "resources": resources,
                "content_bytes": sum(len(raw) for raw, _ in materials.values()),
                "sources": metadata["sources"], "attribution": metadata["attribution"],
                "limitations": metadata["limitations"],
                "omissions": receipt.get("omissions", [])}, None

    def _context(self, reader, ref, revision, available, bundle, *, required_only=False):
        receipt, materials = self._group(
            ref, revision, bundle, resource=self._record_body(bundle), max_bytes=available,
            required_only=required_only,
        )
        result, omission = self._context_result(ref, revision, bundle, receipt, materials)
        if omission and omission["reason"] == "context_limit":
            omission["available_bytes"] = available
        return result, omission

    def _reference_context(self, reader, ref, path, revision, available, *, delivered_paths=()):
        bundle = self.read_resolved(ref, revision=revision)[1]
        # Subtract only bodies the same pinned composition already supplied. The
        # Reader must authorize the whole resource closure before any delivery.
        receipt, materials = self._group(ref, revision, bundle, resource=path)
        pending = {
            alias: value for alias, value in materials.items() if alias not in delivered_paths
        }
        size = sum(len(raw) for raw, _ in pending.values())
        if size > available:
            return None, {"ref": ref, "reason": "context_limit",
                          "required_bytes": size, "available_bytes": available}
        return self._context_result(ref, revision, bundle, receipt, pending)

    def _decision_card(self, resolved, *, reference, revision, max_bytes, finding=None):
        view = self.atomic.read(PinnedRead(
            ref=reference, revision=revision, finding=finding, max_bytes=max_bytes,
            layer="L1", installed_library=True,
        ))
        status = view["status"]
        if finding is not None and status == "not_applicable":
            raise UnknownFinding(f"Unknown or ambiguous finding at {revision}: {finding}")
        if status not in {"partial", "complete", "over_budget"} or "card_bytes" not in view:
            mapped = (
                "projection_unavailable"
                if status in {"delivered", "partial", "complete", "over_budget"}
                else status
            )
            return {"ref": reference, "revision": revision, "status": mapped}
        return {key: view[key] for key in (
            "ref", "revision", "status", "card_bytes", "body_resource", "source_resource",
            "card", "max_bytes", "missing_fields",
        ) if key in view}


def open_catalog_selection(
    *, skill_root=None, store_root=None, bundled_seal=None, decision=None, checkout_for=None,
):
    """Choose the same sealed source as public Find unless an explicit source was supplied."""
    if skill_root is None and store_root is None:
        atomic = InstalledKnowledge.for_request(bundled_seal)
        if decision is not None and checkout_for is not None:
            checkout = checkout_for(atomic)
            if checkout is not None:
                return _CheckoutCatalog(checkout, decision)
        if atomic is not None:
            return _InstalledCatalog(atomic, decision=decision)

        if decision is not None:
            raise ValueError("Record decisions require an installed generation or source checkout")
    elif decision is not None:
        raise ValueError("Record decisions cannot be combined with --skill-root or --store")
    store = (KnowledgeStore(store_root, skill_root=skill_root, read_only=True)
             if store_root is not None else None)
    return CatalogSelection(skill_root=skill_root, store=store)
