"""Public Knowledge delivery against a pinned installed generation."""

from __future__ import annotations

import base64
import json
import os
import sys
from collections.abc import Iterable
from pathlib import PurePosixPath

from .composition import select_routes
from .decision_cards import DecisionSource
from .delivery import observation
from .findings import InstalledFindings
from .generation import GENERATION_SELECTOR, InstalledGeneration
from .knowledge_find import (
    Corpus,
    Document,
    FindSource,
    _flatten,
    _skill_header,
    launcher,
    pinned_find_source,
    require_find_kinds,
)
from .knowledge_operations import Bundle, IdentityError, KnowledgeReader, _json
from .legacy_package import RECORD, InstalledLegacyPackage
from .read_contract import DecisionQuery, PinnedRead
from .reader import AtomicReader, GroupDelivery, _refused, _selected
from .records import InstalledRecords
from .skills import InstalledSkills
from .source_catalog import _skill_search_source

_SKILL_LIBRARY_SOURCE = "src/inferrsi/knowledge/data/skill_library/"
_MATERIAL_GROUPS = ("systems", "playbooks", "workflows", "casebooks", "records")
_SYSTEM_GROUPS = ("platforms", "frameworks", "engines")


class InstalledKnowledge:
    def __init__(self, installed: InstalledGeneration, *, installed_library: bool = False) -> None:
        self.generation = installed.generation
        self.catalog = installed.compositions
        self.source = installed
        self._installed_library = installed_library
        self._navigation_bytes: dict[str, int] = {}
        self._record_navigation_bytes: dict[str, int] = {}
        # Public callers receive read grants only. Reader still checks every
        # composition, route and atom with an empty applicability context.
        self.reader = AtomicReader(installed, permits=lambda _pin, operation: operation == "read")
        self.records = InstalledRecords(installed, self.reader)
        self.skills = InstalledSkills(installed, self.reader)
        self.findings = InstalledFindings(installed, self.reader)

    @classmethod
    def installed(cls, *, release_default: bool = True) -> InstalledKnowledge | None:
        generation = InstalledGeneration.from_package(release_default=release_default)
        if generation is None:
            return None
        return cls(generation, installed_library=True)

    @classmethod
    def for_request(
        cls, bundled_seal: str | None, *, release_default: bool = True,
    ) -> InstalledKnowledge | None:
        if bundled_seal is None:
            return cls.installed(release_default=release_default)
        return cls(InstalledGeneration.from_bundled_package(bundled_seal), installed_library=True)

    def navigation(self) -> dict:
        """Project the authorized L0 directory of this installed generation."""
        task_names = {ref: name for name, ref in self.source.tasks.items()}
        tasks = []
        groups: dict[tuple[str, ...], list[dict]] = {}
        for ref, entry in sorted(self.catalog.items()):
            revision = entry["revision"]
            delivery = self.reader.read_selection(
                ref, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
            )
            if delivery.receipt["status"] != "delivered":
                continue
            item = {
                "ref": ref, "revision": revision, "kind": entry["kind"],
                "title": entry.get("title", ref.partition(":")[2]),
                "summary": entry.get("summary", ""),
            }
            if self.records.scoped(ref):
                # A directory request has no target or purpose. Do not suggest
                # a legacy material read or reuse the free-text L0 description.
                item.update(title=ref.partition(":")[2], summary="", requires_decision=True)
                groups.setdefault(("records",), []).append(item)
                continue
            if ref in task_names:
                name = task_names[ref]
                tasks.append({**item, "name": name, "skill_path": f"skills/{name}/SKILL.md",
                              "task_read_args": ["read", "--task", name]})
                continue
            _, bundle = self.source.read_resolved(ref, revision=revision)
            registration = entry.get("skill_registration", {}).get("path")
            group = _material_group(registration, bundle.metadata.get("sources", ()))
            item["read_args"] = list(_read_args(ref, revision, "L0"))
            groups.setdefault(group, []).append(item)
        return {
            "knowledge_generation": self.generation,
            "layer": "L0",
            "tasks": sorted(tasks, key=lambda task: task["name"]),
            "materials": [{"path": list(path), "items": items}
                          for path, items in sorted(groups.items())],
        }

    def collect_inventory(
        self, *, ids: list[str] | None, revisions: dict[str, str], kind: str | None,
        limit: int, max_bytes: int | None,
    ) -> dict:
        if limit < 1 or (max_bytes is not None and max_bytes < 1):
            raise ValueError("limit and max_bytes require positive integers")

        owners: dict[str, list[str]] = {}
        for ref in sorted(self.catalog):
            authority, _, identity = ref.partition(":")
            owners.setdefault(identity, []).append(authority)
        collisions = sorted(identity for identity, owned in owners.items() if len(owned) > 1)
        requested = ids if ids is not None else sorted(self.catalog)
        if len(set(requested)) != len(requested):
            raise ValueError("Duplicate requested identity")

        # The resolver uses only the supplied owners and never opens the legacy library.
        resolve = KnowledgeReader().resolve
        refs: dict[str, str] = {}
        omitted = []
        for name in requested:
            try:
                ref = resolve(name, owners)
            except IdentityError as exc:
                omitted.append({"id": name, "reason": exc.code, "detail": str(exc)})
                continue
            if ref in refs:
                omitted.append({"id": name, "reason": "duplicate_identity"})
                continue
            refs[ref] = name
        pinned: dict[str, str] = {}
        for name, revision in revisions.items():
            try:
                ref = resolve(name, owners)
            except IdentityError:
                ref = None
            if ref not in refs:
                raise ValueError(f"Revision requested for an unselected identity: {name}")
            if pinned.setdefault(ref, revision) != revision:
                raise ValueError(f"Conflicting revisions for the same identity: {name}")

        items = []
        exclusions = {"filters": 0, "reader": 0, "item_limit": 0, "material_bytes": 0}
        used = matched = 0
        for ref, name in refs.items():
            entry = self.catalog[ref]
            if kind is not None and entry["kind"] != kind:
                exclusions["filters"] += 1
                if ids is not None:
                    omitted.append({"id": name, "reason": "filters"})
                continue
            revision = pinned.get(ref, entry["revision"])
            delivery = self.reader.read_selection(
                ref, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
            )
            receipt = delivery.receipt
            if receipt["status"] != "delivered":
                exclusions["reader"] += 1
                if ids is not None:
                    omitted.append({"id": name, "reason": receipt["status"]})
                continue
            matched += 1
            if len(items) >= limit:
                exclusions["item_limit"] += 1
                omitted.append({"id": name, "reason": "output_limit"})
                continue
            _, bundle = self.source.read_resolved(ref, revision=revision)
            item = {
                field: bundle.metadata[field]
                for field in (
                    "id", "kind", "state", "title", "summary", "applicability", "limitations",
                )
                if field in bundle.metadata
            }
            if self.records.scoped(ref):
                item = {
                    "id": ref.partition(":")[2], "kind": "knowledge",
                    "requires_decision": True,
                }
            item.update(
                authority=ref.partition(":")[0], ref=ref, revision=revision,
                knowledge_generation=self.generation, receipt=receipt,
            )
            if not item.get("requires_decision"):
                item["read_args"] = list(_read_args(ref, revision, "L0"))
            size = len(_json(item))
            if max_bytes is not None and used + size > max_bytes:
                exclusions["material_bytes"] += 1
                omitted.append({"id": name, "reason": "output_limit"})
                continue
            used += size
            items.append(item)

        return {
            "knowledge_generation": self.generation,
            "items": items, "omissions": omitted, "no_match": not items,
            "collisions": collisions, "material_bytes": used,
            "limitations": [
                "Items follow explicit ID order or inventory identity order.",
                "max_bytes bounds item payloads, not omission/control metadata.",
                "Read references must be resolved with their returned exact revision.",
            ],
            "retrieval": observation(
                entrypoint="collect", request={
                    "query": "", "ids": ids, "revisions": revisions, "kind": kind,
                    "limit": limit, "max_bytes": max_bytes, "sources": ["installed"],
                    "knowledge_generation": self.generation,
                }, selection={
                    "method": None, "scope": "installed-generation", "ranking_applied": False,
                    "state": "explicit_ids" if ids is not None else "not_requested",
                    "tie_break": None,
                }, items=[{"ref": item["ref"], "revision": item["revision"], "rank": rank}
                          for rank, item in enumerate(items, 1)], counts={
                    "considered": len(requested), "matched": matched, "returned": len(items),
                    "excluded": exclusions,
                }, assembly="not_requested",
            ),
        }

    def corpus(
        self, kinds: tuple[str, ...], *, backend: str | None = None, repo: str | None = None,
        tier: str | None = None, scenario: str | None = None, decision: DecisionQuery | None = None,
    ) -> Corpus:
        documents = []
        scoped = self.records.documents(
            decision, repo=repo, tier=tier, scenario=scenario, backend=backend,
        ) if "record" in kinds else {}
        if decision is not None:
            if "record" not in kinds:
                raise ValueError("A Record decision requires record in --kinds")
            return Corpus(list(scoped.values()), sources=("installed",))
        catalog_scope = any(value is not None for value in (repo, tier, scenario))
        for reference, entry in self.catalog.items():
            if self.records.scoped(reference):
                continue
            registration = entry.get("skill_registration")
            kind = {"case": "case", "skill": "skill", "knowledge": "record"}.get(entry["kind"])
            if registration:
                kind = "skill"
                if (registration.get("discovery_role") == "task-entry"
                        or repo not in (None, "inferrsi") or tier not in (None, "contribution")
                        or backend and registration["backend"] not in (backend, "common")):
                    continue
            elif catalog_scope and not self.records.supports(reference):
                continue
            if kind not in kinds:
                continue
            revision = entry["revision"]
            delivery = self.reader.read_selection(
                reference, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
            )
            if delivery.receipt["status"] != "delivered":
                continue
            if kind == "record" and self.records.supports(reference):
                record = self.records.document(
                    reference, revision, repo=repo, tier=tier, scenario=scenario,
                )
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
            if registration:
                identity = registration["name"]
                entrypoint = registration["path"] + "/SKILL.md"
                fields = self._skill_ranking_fields(reference, revision, entrypoint)
                if fields is None:
                    continue
                if catalog_scope or not reference.startswith("checkout:"):
                    title, summary = identity, fields["summary"]
            elif kind == "skill" and reference.startswith("checkout:") and entrypoint:
                fields = self._skill_ranking_fields(reference, revision, entrypoint) or fields
            documents.append(Document(
                identity=identity, qualified=reference, kind=kind, state=view["state"],
                path=entrypoint, title=title, summary=summary, fields=fields,
                applicability=view.get("applicability"),
                limitations=tuple(view.get("limitations", ())),
                backend=registration["backend"] if registration else None,
                source_location="installed", locally_verified=True,
            ))
        if backend is not None:
            documents = [row for row in documents if row.backend in (None, "", "common", backend)]
        return Corpus(documents, sources=("installed",))

    def find_source(
        self, query, *, kinds, backend, repo, tier, scenario, revisions,
        limit, explain, ranking_policy, decision: DecisionQuery | None = None,
    ) -> FindSource:
        """Prepare the generation-scoped corpus and project its pinned revisions."""
        require_find_kinds(kinds)
        if any((repo, tier, scenario, revisions)):
            raise ValueError("Sealed session Find accepts --kinds, --backend and --limit")

        def render(document, score, query_tokens, _decision_cards):
            ref = document.qualified
            revision = self.catalog[ref]["revision"]
            read_args = (
                self.findings.session_read_args(document, revision, query_tokens)
                if document.kind == "case" else ["read", ref, "--revision", revision]
            )
            return {
                **document.view(score=score, query_tokens=query_tokens),
                "material_ref": ref, "revision": revision,
                "material_read_args": read_args,
            }

        return pinned_find_source(
            query, self.corpus(kinds, backend=backend, decision=decision), limit=limit,
            explain=explain, ranking_policy=ranking_policy, render=render,
        )

    def retaining_reader(self) -> AtomicReader:
        # Manager calls this only after checking the exact Find hit and current session.
        # The Reader still requires the authored grants for each selected atom and route.
        return AtomicReader(self.source, permits=lambda _pin, action: action in {"read", "retain"})

    def session_decisions(self, facts: dict, *, backend: str | None, service: bool = False):
        """Reauthorize every source and dependency for session retention."""
        if not isinstance(facts, dict) or facts.keys() != {"purpose", "target"}:
            raise ValueError("Invalid session decision request")
        query = DecisionQuery.from_request(facts["target"], facts["purpose"])
        if backend and query.target.get("backend") not in (None, backend):
            raise ValueError("Session backend conflicts with decision target")
        records = InstalledRecords(self.source, self.retaining_reader(), retain=True)
        return KnowledgeReader.for_decisions(records.decision_reader(by_value=service)), query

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
        if metadata.get("discovery_role") == "task-entry":
            return None
        tags = metadata.get("tags")
        tags = tags if isinstance(tags, list) else []
        return {
            "title": guide_path.parent.name.replace("-", " "),
            "summary": _skill_header(body)[0],
            "tags": " ".join(tag for tag in tags if isinstance(tag, str)),
            "findings": "",
            "applicability": _flatten(metadata.get("applicability", {})),
            "body": body,
        }

    def _ranking_original(self, ref: str, revision: str, path: str) -> bytes | None:
        return self.skills.original(ref, revision, path)

    def find_view(
        self, document: Document, score: float, query_tokens: list[str], decision_cards: bool,
    ) -> dict:
        if document.requires_decision:
            return document.view(score=score)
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

    def read(self, request: PinnedRead) -> dict:
        if not request.revision:
            raise ValueError("Pinned generation reads require --revision from find")
        if self.records.scoped(request.ref):
            if not request.history:
                return self.records.read(request)
            if not self.records.allows_history(request):
                raise ValueError("Historical Record requires its authorized exact L3 revision")
        elif request.decision is not None or request.registered is not None:
            raise ValueError("Record decision unavailable")
        legacy = self.source.legacy_packages.get(request.ref)
        current = self.catalog.get(request.ref)
        if legacy is not None and (current is None or request.revision != current["revision"]):
            return self._read_legacy_package(request, legacy)
        if current is None:
            raise ValueError("Read requires a public composition reference from find")
        if request.layer in (None, "L1") and self.records.supports(request.ref):
            return self.records.read(request)
        if current["kind"] == "case" and (
            request.layer == "L1"
            or (request.layer in (None, "L3") and request.resource is not None)
        ):
            return self.findings.read(request)
        budget = sys.maxsize if request.max_bytes is None else request.max_bytes
        if request.resource is not None:
            return self._read_resource(request, max_bytes=budget)
        layer = request.layer or "L0"
        entrypoint = (
            self._skill_entrypoint(request.ref, self.catalog[request.ref]["revision"])
            if layer == "L1"
            else None
        )
        if request.material or request.omit_resources:
            raise ValueError("Pinned generation reads accept --layer, --finding and --max-bytes")
        if request.compact and not entrypoint:
            raise ValueError("Pinned compact reads require a projectable Skill L1 source")
        delivery = self.reader.read_selection(
            request.ref, revision=request.revision, layer=layer, finding=request.finding,
            max_bytes=sys.maxsize if entrypoint and budget >= 0 else budget, context={},
        )
        if entrypoint and delivery.receipt["status"] == "delivered":
            card = _skill_decision(request.ref, request.revision, entrypoint, delivery)
            projected = card.project(max_bytes=request.max_bytes, compact=request.compact)
            if request.compact:
                projected["full_read_args"] = _read_args(request.ref, request.revision, layer)
            elif projected["status"] != "over_budget":
                _, bundle = self.source.read_resolved(request.ref, revision=request.revision)
                aliases = bundle.metadata["composition"].get("resource_aliases", {})
                if entrypoint in aliases:
                    projected["next_read_args"] = _resource_args(
                        request.ref, request.revision, entrypoint,
                    )
            projected["knowledge_generation"] = self.generation
            projected["receipt"] = _projected_card_receipt(delivery, projected)
            return projected
        return {
            "knowledge_generation": self.generation,
            "ref": request.ref,
            "revision": request.revision,
            "status": delivery.receipt["status"],
            "receipt": delivery.receipt,
            "bodies": [_encode_body(body) for body in delivery.bodies],
        }

    def _read_legacy_package(self, request: PinnedRead, package: InstalledLegacyPackage) -> dict:
        budget = sys.maxsize if request.max_bytes is None else request.max_bytes
        if budget < 0 or request.finding is not None:
            raise ValueError("Unsupported legacy package selection")
        layer, resource = request.layer, request.resource
        legacy_material = layer is None and request.material and request.omit_resources
        if legacy_material:
            resource = resource if resource is not None else RECORD
        if layer is None and resource is not None:
            layer = "L3"
        if (layer not in {"L1", "L2", "L3"} or (request.material and not legacy_material)
                or (layer in {"L1", "L2"} and (resource is not None or request.omit_resources))
                or (request.compact and layer != "L1")
                or (layer == "L3" and request.omit_resources and resource is None)):
            raise ValueError("Expected legacy package L1, L2, L3 or an explicit resource")

        selection = {"ref": request.ref, "revision": request.revision, "layer": layer}
        if resource is not None:
            selection["resource"] = resource
        if request.compact:
            selection["view"] = "compact"
        identity = {"knowledge_generation": self.generation, "ref": request.ref,
                    "revision": request.revision}
        if (not self._installed_library or not request.installed_library
                or request.revision != package.pin.revision
                or os.environ.get(GENERATION_SELECTOR, self.generation) != self.generation):
            return _legacy_refusal(identity, selection, "unavailable_revision")

        if layer == "L3":
            delivery = package.projection.read_selection(
                request.ref, revision=request.revision, layer=layer, resource=resource,
                max_bytes=budget, context={},
            )
            result = {**identity, "status": delivery.receipt["status"], "receipt": delivery.receipt}
            if resource is None:
                result["bodies"] = [_encode_body(body) for body in delivery.bodies]
            elif delivery.bodies:
                (body,) = delivery.bodies
                encoded = _encode_body(body)
                result["content_resource"] = resource
                result["content" if "text" in encoded else "content_base64"] = next(
                    iter(encoded.values())
                )
                if request.layer is None and request.omit_resources and "text" in encoded:
                    try:
                        metadata = package.derivation.material_metadata(package.pin, resource)
                    except (OSError, ValueError):
                        return _legacy_refusal(identity, selection, "unavailable_revision")
                    result = {**metadata, **result}
            return result

        document = package.document
        if layer == "L2":
            if (layer, document.alias) not in package.allowed:
                return _legacy_refusal(identity, selection, "permission_denied")
            access = package.projection.read_selection(
                request.ref, revision=request.revision, layer="L3", resource=document.alias,
                max_bytes=sys.maxsize, context={},
            )
            if not access.bodies:
                return _legacy_refusal(identity, selection, access.receipt["status"])

        card = package.projection.read_selection(
            request.ref, revision=request.revision, layer="L1", max_bytes=sys.maxsize, context={},
            compact=request.compact,
        )
        if not card.bodies:
            return _legacy_refusal(identity, selection, card.receipt["status"])
        fields = json.loads(card.bodies[0])
        size = fields["card_bytes"]
        if layer == "L2":
            fields = {"locator": {"resource": document.alias, "bytes": document.size,
                                  "sha256": document.sha256},
                      "next_read_args": ["read", request.ref, "--revision", request.revision,
                                         "--installed-library", "--omit-resources",
                                         "--resource", document.alias],
                      "status": "delivered"}
            encoded_fields = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
            size = len(encoded_fields.encode("utf-8"))
        if budget < size:
            refusal = _legacy_refusal(identity, selection, "over_budget", required_bytes=size)
            if layer == "L1":
                missing = fields.pop("card")["missing_fields"]
                return {**fields, **refusal, "max_bytes": budget, "missing_fields": missing}
            return refusal
        receipt = {"selection": selection, "status": "delivered", "body_bytes": size,
                   "delivered": [{"ref": request.ref, "revision": request.revision, "bytes": size}],
                   "frozen_l1_source": card.receipt["delivered"][0]}
        return {**fields, **identity, "receipt": receipt}

    def _read_resource(self, request: PinnedRead, *, max_bytes: int) -> dict:
        # An explicit resource takes precedence over the legacy material view.
        unlayered_skill = (
            request.layer is None
            and request.ref.startswith("checkout:")
            and self.catalog[request.ref]["kind"] == "skill"
        )
        legacy_package = False
        if (
            request.layer is None and request.material and request.omit_resources
            and request.ref.startswith("package:") and request.installed_library
            and self.catalog[request.ref]["kind"] == "knowledge"
        ):
            _, bundle = self.source.read_resolved(
                request.ref, revision=self.catalog[request.ref]["revision"],
            )
            legacy_package = "legacy_package_revision" in bundle.metadata["composition"]
        if (
            request.layer not in (None, "L3")
            or request.finding is not None
            or (request.material and not (unlayered_skill or legacy_package))
            or request.compact
        ):
            raise ValueError("Pinned resources require --layer L3 or an unlayered read")
        delivery = self.reader.read_selection(
            request.ref, revision=request.revision, layer="L3", resource=request.resource,
            max_bytes=max_bytes, context={}, legacy_package=legacy_package,
        )
        result = {
            "knowledge_generation": self.generation,
            "ref": request.ref,
            "revision": request.revision,
            "status": delivery.receipt["status"],
            "receipt": delivery.receipt,
        }
        if delivery.bodies:
            (body,) = delivery.bodies
            encoded = _encode_body(body)
            if "text" in encoded:
                result["content"] = encoded["text"]
                if unlayered_skill and request.omit_resources:
                    _, bundle = self.source.read_resolved(request.ref, revision=request.revision)
                    result.update(_skill_resource_metadata(bundle))
            else:
                result["content_base64"] = encoded["base64"]
            result["content_resource"] = request.resource
            result["receipt"] = _selected_resource_receipt(delivery.receipt)
        return result


def _material_group(registration: str | None, sources: Iterable[dict]) -> tuple[str, ...]:
    def group(path: str) -> tuple[str, ...]:
        root, _, remainder = path.partition("/")
        child = remainder.partition("/")[0]
        if root == "systems" and child in _SYSTEM_GROUPS:
            return root, child
        return (root,) if root in _MATERIAL_GROUPS else ()

    if registration and (registered := group(registration)):
        return registered
    authored = {
        group(path.removeprefix(_SKILL_LIBRARY_SOURCE))
        for source in sources
        if isinstance(path := source.get("path"), str) and path.startswith(_SKILL_LIBRARY_SOURCE)
    }
    authored.discard(())
    if len(authored) == 1:
        return authored.pop()
    return ("other",)


def _legacy_refusal(identity: dict, selection: dict, status: str,
                    *, required_bytes: int | None = None) -> dict:
    receipt = _selected(_refused(status, required_bytes=required_bytes), selection).receipt
    return {**identity, "status": status, "receipt": receipt}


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
