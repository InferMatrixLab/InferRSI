"""Snapshot-bound evidence selection; no model calls or external fetching here."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from time import perf_counter
from urllib.parse import unquote, urlsplit

from ._skill_selection import (
    context_view,
    declared_skill_references,
    indexed_skill,
    is_license_or_notice,
    record_context,
    skill_procedure,
)
from .conditions import CONDITION_FIELDS, compare_conditions, project_conditions
from .delivery import observation
from .json import stable_json as encoded
from .knowledge_find import (
    Corpus,
    Document,
    find,
    installed_skill_projection,
    installed_skill_root,
    load_documents,
)
from .knowledge_operations import Bundle, KnowledgeReader, RevisionConflict, _store_document

METHOD = "full-catalog-v1"


def digest(value):
    return "sha256:" + hashlib.sha256(encoded(value)).hexdigest()


class SelectionError(ValueError):
    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def _selected_decisions(requests, cards, delivered_bundles, available, project):
    """Use the bundles that supplied the selected bodies, after accounting for every body."""
    from .decision_cards import UnknownFinding

    results, omissions = [], []
    charged = 0
    for ref, selection in requests.items():
        revision = cards[ref]["revision"]
        selector = {"finding": selection["finding"]} if "finding" in selection else {}
        identity = {"ref": ref, "revision": revision, **selector}
        if ref not in delivered_bundles:
            results.append({**identity, "status": "base_unavailable"})
            omissions.append({**identity, "scope": "decision_card", "reason": "base_unavailable"})
            continue
        remaining = available - charged
        try:
            result = project(
                delivered_bundles[ref], reference=ref, revision=revision,
                max_bytes=remaining, **selector,
            )
        except UnknownFinding:
            omitted = {**identity, "reason": "unknown_or_ambiguous_finding"}
            results.append({**omitted, "status": "unavailable"})
            omissions.append({**omitted, "scope": "decision_card"})
            continue
        results.append({**result, **selector})
        if result["status"] == "over_budget":
            omissions.append({**identity, "scope": "decision_card", "reason": "over_budget",
                              "available_bytes": remaining, "required_bytes": result["card_bytes"]})
        elif result["status"] in {"partial", "complete"}:
            charged += result["card_bytes"]
        else:
            omissions.append({**identity, "scope": "decision_card", "reason": result["status"]})
    return results, omissions, charged


def _preview(value, size=400):
    text = value if isinstance(value, str) else encoded(value).decode()
    raw = text.encode()
    return raw[:size].decode("utf-8", errors="ignore"), len(raw) > size


def short_catalog(snapshot):
    """Project the entire pinned snapshot for selection; keep the full view addressable."""
    cards = []
    for full in snapshot["cards"]:
        card = {key: full[key] for key in ("ref", "kind", "conditions", "missing_conditions")}
        for key in ("summary", "limitations"):
            value = full[key]
            if not value or (key == "limitations" and value == "[]"):
                card[key] = None
                continue
            card[key], clipped = _preview(value, 200)
            if clipped or full["preview_truncated"][key]:
                card.setdefault("preview_truncated", []).append(key)
        if "unreadable" in full:
            card["unreadable"] = full["unreadable"]
        cards.append(card)
    return {**snapshot, "cards": cards, "card_bytes": len(encoded(cards)), "projection": "short"}


def validate_priority_questions(priority_questions):
    if not isinstance(priority_questions, (list, tuple)) or any(
        not isinstance(q, str) or not q.strip() for q in priority_questions
    ):
        raise ValueError("priority_questions must be a sequence of nonempty question strings")
    if len(set(priority_questions)) != len(priority_questions):
        raise ValueError("priority_questions must be unique")
    return list(priority_questions)


class _CatalogReader(KnowledgeReader):
    """Discovery cache confined to a content-checked catalog snapshot."""

    def __init__(self, **options):
        super().__init__(**options)
        self._case_paths = None
        self._checkout_ids = None

    def _cases(self, directories=None):
        if self._case_paths is None:
            self._case_paths = super()._cases(directories)
        return self._case_paths

    def _checkout_identities(self):
        if self._checkout_ids is None:
            self._checkout_ids = super()._checkout_identities()
        return self._checkout_ids

    def _skill(self, identity):
        from .skill_catalog import _effective, _reference_path

        bundle = super()._skill(identity)
        root = self.skill_root
        directory = (root / bundle.metadata["entrypoint"]).parent
        metadata = _effective(directory)
        content = dict(bundle.content)
        dependencies = dict(bundle.dependencies)
        for reference in declared_skill_references(metadata):
            path = _reference_path(root, directory, reference)
            key = path.relative_to(root).as_posix()
            if key not in content:
                data = path.read_bytes()
                content[key] = data
                dependencies[key] = "sha256:" + hashlib.sha256(data).hexdigest()
        ancestors = {parent for key in content for parent in PurePosixPath(key).parents}
        for parent in sorted(ancestors):
            for notice in sorted((root / parent).iterdir()):
                if is_license_or_notice(notice.name) and notice.is_file():
                    key = notice.relative_to(root).as_posix()
                    if key not in content:
                        content[key] = _reference_path(root, root, key).read_bytes()
        record = {**bundle.metadata, "required_resources": sorted(content)}
        if "backend" in metadata:
            record["backend"] = metadata["backend"]
        return Bundle(record, content, dependencies)


def _tree_version(root):
    """Hash current bytes and membership, without following directory symlinks.

    Stat/mtime shortcuts cannot detect same-size edits with restored timestamps.
    Links/redirects disable reuse: some record loaders can read their targets.
    Leave target access and validation to the existing readers, not this scan.
    """
    entries = []
    reusable = True

    def visit(directory, prefix="", ancestors=frozenset()):
        nonlocal reusable
        resolved = Path(directory).resolve()
        if resolved != Path(directory):
            reusable = False
        if not resolved.is_relative_to(root) or resolved in ancestors:
            reusable = False
            entries.append((prefix, "redirect", str(resolved)))
            return
        ancestors = ancestors | {resolved}
        with os.scandir(directory) as children:
            for child in sorted(children, key=lambda item: item.name):
                path = prefix + child.name
                if child.is_symlink():
                    reusable = False
                    entries.append((path, "symlink", os.readlink(child.path)))
                elif child.is_dir(follow_symlinks=False):
                    entries.append((path, "directory"))
                    visit(child.path, path + "/", ancestors)
                elif child.is_file(follow_symlinks=False):
                    entries.append((path, "file", hashlib.sha256(
                        Path(child.path).read_bytes()).hexdigest()))
                else:
                    entries.append((path, "other"))

    try:
        visit(root)
    except OSError:
        # The cache scans a superset of the files that the reader needs.
        # Let normal discovery/read report errors only for effective inputs.
        return None, False
    return digest(entries), reusable


@dataclass
class _PreparedCatalog:
    snapshot: dict
    documents: list[Document]
    bundles: dict[str, Bundle]
    readers: dict[str, KnowledgeReader]


class CatalogSelection:
    """A declared library plus package records and, optionally, a read-only store.

    Reuse a prepared view only while all source bytes and membership agree.
    Readers are discarded after completion or when any source changes.
    """

    def __init__(self, *, skill_root: Path | None = None, store=None):
        self.skill_root = Path(skill_root).resolve() if skill_root is not None else None
        self.store = store
        self._prepared = None

    @property
    def _include_package(self):
        # An explicit checkout remains usable in wheels without legacy records.
        return self.skill_root is None or (installed_skill_root() / "records").is_dir()

    def _reader(self):
        # Cases have checkout identities even in an installed library.
        return _CatalogReader(
            skill_root=self.skill_root or installed_skill_root(),
            include_package=self._include_package,
        )

    def _source_version(self):
        roots = {self.skill_root} if self.skill_root is not None else set()
        if self._include_package:
            roots.add(installed_skill_root())
        libraries = [(str(root), *_tree_version(root)) for root in sorted(roots)]
        if any(version is None for _, version, _ in libraries):
            return None, False
        stored = ([] if self.store is None else [
            (identity, self.store.read(identity).revision)
            for identity in sorted(self.store.identities())
        ])
        return (digest({"libraries": libraries, "declared_root": str(self.skill_root),
                        "store": stored, "store_reader": id(self.store)}),
                all(reusable for _, _, reusable in libraries))

    def documents(self):
        records = None if self._include_package else ()
        documents = load_documents(self.skill_root, records=records)
        if self.store is not None:
            for identity in self.store.identities():
                bundle = self.store.read(identity)
                doc = _store_document(f"store:{identity}", bundle)
                doc.stored_bundle = bundle
                source_args = ("--skill-root", str(self.skill_root)) if self.skill_root else ()
                doc.store_args = (*source_args, "--store", str(self.store.workspace))
                doc.applicability = bundle.metadata["applicability"]
                doc.limitations = tuple(bundle.metadata["limitations"])
                documents.append(doc)
        return documents

    @staticmethod
    def _namespace(doc):
        # Store entrypoints are bundle-local, never paths in a checkout library.
        return (
            ("store", doc.qualified)
            if doc.qualified.startswith("store:")
            else (doc.source_location, str(doc.root))
        )

    def _library_scope(self):
        return {
            "sources": ["declared-library", "package-records"]
            + (["store"] if self.store is not None else []),
            "library": "installed" if self.skill_root is None else "checkout",
        }

    @staticmethod
    def _packaged_projection(doc, reader):
        return installed_skill_projection(doc, reader.record)

    @staticmethod
    def _resource_sizes(reader, ref, bundle):
        return {path: len(content) for path, content in bundle.content.items()}

    @staticmethod
    def _decision_card(resolved, **selection):
        from .decision_cards import project_decision_card

        return project_decision_card(resolved, **selection)

    def _load(self, *, kinds=("case", "skill", "record"), backend=None):
        if not kinds or set(kinds) - {"case", "skill", "record"}:
            raise ValueError("kinds must be a nonempty subset of case,skill,record")
        scope = (tuple(sorted(kinds)), backend)
        version, reusable = self._source_version()
        if reusable and self._prepared is not None and self._prepared[:2] == (scope, version):
            return self._prepared[2]
        self._prepared = None
        result = self._build(kinds=kinds, backend=backend)
        checked_version, checked_reusable = self._source_version()
        if version is not None and checked_version is not None and checked_version != version:
            raise SelectionError("stale_snapshot", "Sources changed while building the catalog")
        if reusable and checked_reusable:
            self._prepared = (scope, version, result)
        return result

    def _build(self, *, kinds, backend):
        reader = self._reader()
        documents = self.documents()
        cards, bundles, readers, docs, resources = [], {}, {}, {}, {}
        excluded = Counter()
        for doc in sorted(documents, key=lambda d: d.qualified):
            if doc.kind not in kinds:
                excluded["kind"] += 1
                continue
            if backend is not None and doc.backend not in (backend, "common"):
                excluded["backend_or_missing_backend"] += 1
                continue
            if doc.requires_decision and (
                doc.decision is None or not doc.decision.receipt["delivered"]
            ):
                excluded["no_eligible_items"] += 1
                continue
            projection = self._packaged_projection(doc, reader)
            ref = f"package:{projection['id']}" if projection is not None else doc.qualified
            if ref in docs:
                raise SelectionError("ambiguous_identity", f"Duplicate catalog reference: {ref}")
            docs[ref] = doc
            summary, clipped = _preview(doc.summary)
            keywords, keywords_clipped = _preview(
                "" if doc.requires_decision else doc.fields.get("tags", "")
            )
            applicability, app_clipped = _preview(doc.applicability)
            limitations, lim_clipped = _preview(list(doc.limitations))
            card = {
                "ref": ref,
                "id": doc.identity,
                "kind": doc.kind,
                "title": doc.title,
                "summary": summary,
                "keywords": keywords,
                "applicability": applicability,
                "state": doc.state,
                "locally_verified": doc.locally_verified,
                "limitations": limitations,
                "preview_truncated": {
                    "summary": clipped,
                    "keywords": keywords_clipped,
                    "applicability": app_clipped,
                    "limitations": lim_clipped,
                },
                "source": {
                    "path": doc.path,
                    "location": doc.source_location,
                    "content_digest": digest(doc.fields),
                },
                "revision": None,
                "read_bytes": None,
                "references": [],
            }
            if doc.requires_decision:
                # Stable selection coordinates, never an L3 preview or a
                # cached decision. Re-evaluate against the clock on completion.
                binding = doc.decision.receipt["binding"]
                card.update(
                    decision_binding=binding, revision=binding["revision"],
                    conditions={}, condition_locators={}, missing_conditions=list(CONDITION_FIELDS),
                )
                cards.append(card)
                continue
            try:
                if ref.startswith("store:"):
                    bundle = doc.stored_bundle
                    selected_reader = KnowledgeReader(
                        skill_root=self.skill_root, store=self.store,
                        include_package=self._include_package,
                    )
                else:
                    selected_reader = reader
                    bundle = reader.read(ref)
                sizes = self._resource_sizes(selected_reader, ref, bundle)
                card.update(
                    revision=bundle.revision,
                    read_bytes=sum(sizes.values()),
                    entrypoint=bundle.metadata["entrypoint"],
                )
                bundles[ref], readers[ref] = bundle, selected_reader
                resources[ref] = sizes
            except (ValueError, OSError, KeyError) as exc:
                card["unreadable"] = {
                    "reason": getattr(exc, "code", type(exc).__name__),
                    "error_type": type(exc).__name__,
                }
            # Use the same normalized conditions for selection and post-read
            # judgment. Legacy checkout frontmatter is resolved by the reader.
            declared = (bundles[ref].metadata["applicability"] if ref in bundles
                        else doc.applicability)
            conditions, locators = project_conditions(
                declared, backend=doc.backend, backend_locator=doc.backend_locator,
            )
            card.update(conditions=conditions, condition_locators=locators,
                        missing_conditions=[k for k in CONDITION_FIELDS if not conditions.get(k)])
            cards.append(card)
        paths = {}
        for ref, doc in docs.items():
            if doc.path:
                paths.setdefault((self._namespace(doc), doc.path), []).append(ref)
        references = {}
        for card in cards:
            doc = docs[card["ref"]]
            if doc.requires_decision:
                references[card["ref"]] = []
                card["references_withheld"] = 0
                continue
            refs = []
            for match in re.finditer(
                r"\[[^\]]*\]\(([^\s)]+)(?:\s+[^)]*)?\)", doc.fields.get("body", "")
            ):
                target = match.group(1)
                edge = {"source_path": doc.path, "reference": target}
                try:
                    parsed = urlsplit(target)
                except ValueError:
                    edge.update(kind="unresolved", reason="invalid_url")
                    if edge not in refs:
                        refs.append(edge)
                    continue
                if parsed.query:
                    edge["kind"] = "unsupported_version_or_query"
                elif parsed.scheme or parsed.netloc:
                    edge["kind"] = "external_pointer"
                elif not parsed.path:
                    continue
                else:
                    path = posixpath.normpath(
                        posixpath.join(posixpath.dirname(doc.path or ""), unquote(parsed.path))
                    )
                    key = (self._namespace(doc), path)
                    if key in paths:
                        if len(paths[key]) == 1:
                            edge.update(kind="entry", ref=paths[key][0])
                        else:
                            edge.update(kind="ambiguous_reference", refs=paths[key])
                    else:
                        choices = [path, "data/skill_library/" + path, unquote(parsed.path)]
                        resource = next(
                            (p for p in choices if p in resources.get(card["ref"], ())), None
                        )
                        edge.update(kind="resource" if resource else "unresolved", path=resource)
                if edge not in refs:
                    refs.append(edge)
            if doc.kind == "record" and card["ref"].startswith("package:"):
                record = reader.record(doc.identity)
                for edition, path in record.get("skill_documents", {}).items():
                    refs.append(
                        {
                            "kind": "resource",
                            "path": path,
                            "reference": path,
                            "source_path": f"record.json#skill_documents.{edition}",
                        }
                    )
            if doc.source_url:
                refs.append(
                    {
                        "kind": "external_pointer",
                        "reference": doc.source_url,
                        "source_path": doc.path,
                    }
                )
            references[card["ref"]] = refs
            card["references"] = refs[:3]
            card["references_withheld"] = max(0, len(refs) - 3)
        scope = {
            **self._library_scope(),
            "kinds": sorted(kinds),
            "backend": backend,
            "excluded": dict(excluded),
            "considered": len(documents),
        }
        identity = digest({"scope": scope, "cards": cards, "references": references})
        counts = dict(Counter(c["kind"] for c in cards))
        return _PreparedCatalog(
            snapshot={
                "schema_version": 1,
                "method": METHOD,
                "snapshot_id": identity,
                "scope": scope,
                "counts": counts,
                "cards": cards,
                "references": references,
                "card_bytes": len(encoded(cards)),
                "condition_coverage": {
                    k: sum(k in c["conditions"] for c in cards) for k in CONDITION_FIELDS
                },
            },
            documents=list(docs.values()),
            bundles=bundles,
            readers=readers,
        )

    def snapshot(self, **scope):
        # Callers can edit prompt dictionaries without corrupting the retained view.
        return deepcopy(self._load(**scope).snapshot)

    def _checked(self, snapshot_id, scope):
        prepared = self._load(**scope)
        if prepared.snapshot["snapshot_id"] != snapshot_id:
            raise SelectionError("stale_snapshot", "Sources changed; refresh and reselect")
        return prepared

    def find_fallback(self, query, snapshot_id, **scope):
        """Rank the same scoped documents when the catalog prompt exceeds its budget."""
        prepared = self._checked(snapshot_id, scope)
        result = find(
            query, Corpus(prepared.documents, include_package=self._include_package), limit=5,
        )
        # Find opens pinned previews during ranking. Check membership and revisions at delivery.
        self._checked(snapshot_id, scope)
        return deepcopy(result)

    @staticmethod
    def _context(reader, ref, revision, available, bundle, *, required_only=False):
        if bundle.metadata["kind"] != "skill" and not ref.startswith("store:"):
            # Use Collect's projectors on the pinned bundle, including when no bytes remain.
            authority, _, identity = ref.partition(":")
            view = {**bundle.view(), "ref": ref, "authority": authority}
            record = reader.records()[identity] if authority == "package" else {}
            try:
                if record.get("index_type") == "packaged-skill":
                    index = indexed_skill(
                        record, view, bundle.content, snapshot=bundle._skill_snapshot,
                    )
                    if required_only:
                        core, required, optional = index
                        context, omission = context_view(
                            (core, required, []), view, bundle.content, None, available
                        )
                        if context:
                            context["omissions"].extend(
                                {"path": path, "reason": "optional_not_requested"}
                                for path in optional
                            )
                        return context, omission
                    return context_view(index, view, bundle.content, None, available)
                return record_context(record, view, bundle.content, available)
            except (ValueError, KeyError, TypeError) as exc:
                return None, {"ref": ref, "reason": "index_unavailable",
                              "error_type": type(exc).__name__}
        # Direct skills and store bundles need their complete declared closure.
        # Collect's generic record context intentionally only opens an entrypoint.
        resources = []
        for path, raw in sorted(bundle.content.items()):
            content, locator = skill_procedure(path, raw)
            try:
                text = content.decode("utf-8")
            except UnicodeDecodeError:
                return None, {"ref": ref, "reason": "required_resource_not_utf8", "path": path}
            resources.append(
                {
                    "path": path,
                    "content": text,
                    "role": "required",
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "locator": "whole-resource",
                    **locator,
                }
            )
        size = sum(len(r["content"].encode()) for r in resources)
        if size > available:
            return None, {"ref": ref, "reason": "context_limit",
                          "required_bytes": size, "available_bytes": available}
        return {
            "ref": ref,
            "revision": revision,
            "resources": resources,
            "content_bytes": size,
            "sources": bundle.metadata["sources"],
            "attribution": bundle.metadata["attribution"],
            "limitations": bundle.metadata["limitations"],
            "omissions": [],
        }, None

    @staticmethod
    def _reference_context(reader, ref, path, revision, available, *, delivered_paths=()):
        bundle = reader.read(ref, revision=revision)
        if path not in bundle.content:
            return None, {"ref": ref, "path": path, "reason": "required_resource_unavailable"}
        required = [path]
        if path.endswith("SKILL.md"):
            from .source_catalog import _skill_search_source

            parent = posixpath.dirname(path)
            prefix = f"{parent}/" if parent else ""
            # Same conservative owner closure as direct reader._skill. Markdown
            # cross-owner navigation is optional and must not become a dependency.
            required = [
                path,
                *(
                    p for p in sorted(bundle.content)
                    if p != path and (p.startswith(prefix) if parent else "/" not in p)
                ),
            ]
            _, metadata = _skill_search_source(bundle.content[path].decode("utf-8"))
            sidecar = prefix + "metadata.json"
            if metadata is None and sidecar in bundle.content:
                metadata = json.loads(bundle.content[sidecar])
            metadata = metadata or {}
            for relative in declared_skill_references(metadata):
                if "\\" in relative or posixpath.isabs(relative):
                    return None, {"ref": ref, "path": relative,
                                  "reason": "required_resource_unavailable"}
                target = posixpath.normpath(prefix + relative)
                if target == ".." or target.startswith("../") or target not in bundle.content:
                    return None, {"ref": ref, "path": relative,
                                  "reason": "required_resource_unavailable"}
                if target not in required:
                    required.append(target)
            for resource in list(required):
                directory = posixpath.dirname(resource)
                while True:
                    for source in bundle.content:
                        if (posixpath.dirname(source) == directory
                                and is_license_or_notice(posixpath.basename(source))
                                and source not in required):
                            required.append(source)
                    if not directory:
                        break
                    directory = posixpath.dirname(directory)
        view = {**bundle.view(), "ref": ref}
        # All paths belong to this same ref/revision. Validate the full closure
        # above, then charge and deliver only bytes not already in its context.
        required = [resource for resource in required if resource not in delivered_paths]
        return context_view((path, required, []), view, bundle.content, None, available)

    def complete(self, snapshot_id, selections, **options):
        try:
            return self._complete(snapshot_id, selections, **options)
        except RevisionConflict as exc:
            raise SelectionError(
                "stale_snapshot", "Source revision changed; refresh and reselect"
            ) from exc
        finally:
            # Returned source metadata must not become mutable input to a later call.
            self._prepared = None

    def _decision_context(self, card, available):
        raise SelectionError("decision_required", "No authorized Record decision source")

    def _complete(
        self,
        snapshot_id,
        selections,
        *,
        conditions=None,
        context_bytes=65536,
        expansion_depth=1,
        expansion_items=5,
        expansion_bytes=32768,
        priority_questions=(),
        **scope,
    ):
        started = perf_counter()
        for name, value, minimum in (
            ("context_bytes", context_bytes, 1),
            ("expansion_depth", expansion_depth, 0),
            ("expansion_items", expansion_items, 0),
            ("expansion_bytes", expansion_bytes, 0),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        explicit_conditions = conditions is not None
        conditions = {} if conditions is None else conditions
        compare_conditions({}, conditions)
        prepared = self._checked(snapshot_id, scope)
        snapshot, bundles, readers = prepared.snapshot, prepared.bundles, prepared.readers
        cards_by_ref = {c["ref"]: c for c in snapshot["cards"]}
        if not isinstance(selections, list):
            raise ValueError("selections must be a list")
        selections_by_ref = {}
        l1_requests_by_ref = {}
        for selection in selections:
            if not isinstance(selection, dict):
                raise ValueError("Each selection must be an object")
            ref = selection.get("ref")
            if not isinstance(ref, str) or ref not in cards_by_ref:
                raise SelectionError(
                    "outside_snapshot", "Select a qualified ref from this snapshot"
                )
            if ref in selections_by_ref:
                raise SelectionError("duplicate_identity", f"Repeated selection: {ref}")
            if not isinstance(selection.get("reason"), str) or not selection["reason"].strip():
                raise ValueError("Each selection needs a reason")
            if not isinstance(selection.get("questions"), list) or any(
                not isinstance(q, str) for q in selection["questions"]
            ):
                raise ValueError("Each selection needs a questions list (possibly empty)")
            if "revision" in selection and selection["revision"] != cards_by_ref[ref]["revision"]:
                raise SelectionError("revision_mismatch", f"Revision outside catalog: {ref}")
            binding = cards_by_ref[ref].get("decision_binding")
            if binding is not None:
                if (selection.get("purpose", binding["purpose"]) != binding["purpose"]
                        or explicit_conditions and hashlib.sha256(encoded(conditions)).hexdigest()
                        != binding["target_sha256"]):
                    raise SelectionError("stale_snapshot", "Record query changed. Repeat Find")
                if selection.get("layer", "L1") != "L1" or "finding" in selection:
                    raise ValueError("A Record decision cannot expand raw layers or findings")
                selections_by_ref[ref] = selection
                continue
            compare_conditions({}, conditions, purpose=selection.get("purpose", "conclusion"))
            if "layer" in selection or "finding" in selection:
                if selection.get("layer") != "L1":
                    raise ValueError("Select layer L1 to request a decision card")
                if cards_by_ref[ref]["kind"] == "case":
                    if not isinstance(selection.get("finding"), str) or not selection["finding"]:
                        raise ValueError("A Case L1 selection needs an original finding selector")
                elif "finding" in selection:
                    raise ValueError("Only Case L1 selections take a finding selector")
                l1_requests_by_ref[ref] = selection
            selections_by_ref[ref] = selection
        priorities = validate_priority_questions(priority_questions)
        queue = deque()
        seen = set()
        decision_bundles = {}
        delivered_contexts, judgments, omissions, paths = [], [], [], []
        context_bytes_used = expansion_bytes_used = expansion_items_used = 0

        def read_entry(ref, depth, via):
            nonlocal context_bytes_used, expansion_bytes_used, expansion_items_used
            card = cards_by_ref[ref]
            identity = (ref, card["revision"])
            if identity in seen:
                paths.append({"ref": ref, "via": via, "stop": "cycle_or_duplicate"})
                return None
            seen.add(identity)
            if depth and expansion_items_used >= expansion_items:
                paths.append({"ref": ref, "via": via, "stop": "item_budget"})
                return None
            if ref not in bundles and "decision_binding" not in card:
                omissions.append({"ref": ref, "scope": "entry", "reason": "unreadable",
                                  "detail": card["unreadable"]})
                return None
            available = (
                context_bytes - context_bytes_used if not depth
                else expansion_bytes - expansion_bytes_used
            )
            if "decision_binding" in card:
                context = self._decision_context(card, available)
                amount = context["content_bytes"]
                if not amount:
                    omissions.append({"ref": ref, "scope": "entry", "reason": "context_limit",
                                      "available_bytes": available, "revision": card["revision"]})
                    return None
                # Record decisions have no implicit resource expansion. The
                # same body already contains each item's evidence and limits.
                context_bytes_used += amount
                delivered_contexts.append(context)
                judgment = {
                    "ref": ref, "revision": card["revision"], "verdict": "unknown",
                    "purpose": card["decision_binding"]["purpose"],
                    "scope": "See individual items in the decision view",
                    "questions": selections_by_ref[ref]["questions"],
                }
                judgments.append(judgment)
                paths.append({"ref": ref, "revision": card["revision"], "via": via,
                              "depth": depth, "status": "delivered", "bytes": amount})
                return context, judgment
            reader = readers[ref]
            resolved = reader.read_resolved(ref, revision=card["revision"])
            context, omission = self._context(
                reader, ref, card["revision"], available, resolved[1],
                required_only=bool(priorities),
            )
            if omission is not None:
                metadata = bundles[ref].metadata
                body = metadata.get("skill_documents", {}).get("original", metadata["entrypoint"])
                omissions.append({"path": body, **omission, "scope": "entry",
                                  "revision": card["revision"], "via": via})
                paths.append({"ref": ref, "via": via, "stop": "context_unavailable"})
                return None
            if ref in l1_requests_by_ref:
                if (context["ref"], context["revision"]) != identity or resolved[0] != ref:
                    raise SelectionError("revision_mismatch", f"Delivery does not match {ref}")
                decision_bundles[ref] = resolved
            amount = context["content_bytes"]
            if depth:
                expansion_bytes_used += amount
                expansion_items_used += 1
            else:
                context_bytes_used += amount
            delivered_contexts.append(context)
            selection = selections_by_ref.get(ref, {})
            judgment = compare_conditions(
                card["conditions"],
                conditions,
                purpose=selection.get("purpose", "conclusion"),
                locators=card["condition_locators"],
            )
            judgment.update(
                ref=ref,
                revision=card["revision"],
                source_state=card["state"],
                verification=bundles[ref].metadata.get("verification"),
                evidence_resources=[r["path"] for r in context["resources"]],
                confirmation="structured_only; Agent must confirm prose bounds",
                questions=selection.get("questions", []),
            )
            judgments.append(judgment)
            paths.append(
                {
                    "ref": ref,
                    "revision": card["revision"],
                    "via": via,
                    "depth": depth,
                    "status": "delivered",
                    "bytes": amount,
                }
            )
            return context, judgment

        linked = deque()

        def expand(ref, depth, context, judgment):
            nonlocal expansion_bytes_used, expansion_items_used
            card = cards_by_ref[ref]
            if not snapshot["references"][ref]:
                paths.append({"ref": ref, "stop": "no_explicit_references"})
            for edge in snapshot["references"][ref]:
                trail = {"from": ref, **edge}
                if edge["kind"] == "entry":
                    if depth >= expansion_depth:
                        paths.append({"via": trail, "stop": "depth_budget"})
                    elif priorities:
                        pair = read_entry(edge["ref"], depth + 1, trail)
                        if pair:
                            linked.append((edge["ref"], depth + 1, *pair))
                    else:
                        queue.append((edge["ref"], depth + 1, trail))
                elif edge["kind"] == "resource":
                    path = edge["path"]
                    delivered_paths = {r["path"] for r in context["resources"]}
                    if path in delivered_paths:
                        paths.append({"via": trail, "stop": "reader_resource_delivered"})
                        continue
                    if depth >= expansion_depth or expansion_items_used >= expansion_items:
                        paths.append({"via": trail, "stop": "depth_or_item_budget"})
                        continue
                    try:
                        extra, omission = self._reference_context(
                            readers[ref], ref, path, card["revision"],
                            expansion_bytes - expansion_bytes_used, delivered_paths=delivered_paths,
                        )
                    except RevisionConflict:
                        raise
                    except (ValueError, KeyError, TypeError, OSError) as exc:
                        omission = {"ref": ref, "reason": "invalid_resource",
                                    "error_type": type(exc).__name__}
                    if omission:
                        paths.append({"via": trail, "stop": omission["reason"]})
                        omissions.append({"path": path, **omission, "scope": "resource",
                                          "via": trail})
                        continue
                    amount = extra["content_bytes"]
                    expansion_bytes_used += amount
                    expansion_items_used += 1
                    context["resources"].extend(extra["resources"])
                    context["content_bytes"] += amount
                    judgment["evidence_resources"].extend(r["path"] for r in extra["resources"])
                    judgments.append(
                        {
                            "ref": ref,
                            "revision": card["revision"],
                            "resource": path,
                            "verdict": "unknown",
                            "source_state": card["state"],
                            "reason": "Resource prose bounds require Agent confirmation",
                            "evidence_resources": [r["path"] for r in extra["resources"]],
                        }
                    )
                    paths.append({"via": trail, "status": "delivered", "bytes": amount})
                else:
                    paths.append({"via": trail, "stop": edge["kind"]})

        read_order_trace = {}
        if priorities:
            pending = set(selections_by_ref)
            delivered_questions = set()
            direct = []
            attempted_read_order = []

            def direct_read_priority(ref):
                new_questions = set(selections_by_ref[ref]["questions"]) - delivered_questions
                first_priority_index = next(
                    (i for i, q in enumerate(priorities) if q in new_questions),
                    len(priorities),
                )
                return first_priority_index, -len(new_questions), ref

            while pending:
                ref = min(pending, key=direct_read_priority)
                pending.remove(ref)
                attempted_read_order.append(ref)
                pair = read_entry(ref, 0, None)
                if pair:
                    delivered_questions.update(selections_by_ref[ref]["questions"])
                    direct.append((ref, pair))
            read_order_trace = {
                "priority_questions": priorities,
                "direct_read_order": attempted_read_order,
                "questions_without_delivery": [
                    q for q in priorities if q not in delivered_questions
                ],
            }
            for ref, pair in direct:
                expand(ref, 0, *pair)
            while linked:
                expand(*linked.popleft())
        else:
            queue.extend((ref, 0, None) for ref in selections_by_ref)
        while queue:
            ref, depth, via = queue.popleft()
            pair = read_entry(ref, depth, via)
            if pair:
                expand(ref, depth, *pair)

        decision_output, decision_assembly = {}, {}
        if l1_requests_by_ref:
            results, missed, charged = _selected_decisions(
                l1_requests_by_ref, cards_by_ref, decision_bundles,
                context_bytes - context_bytes_used,
                self._decision_card,
            )
            decision_output["decision_cards"] = results
            omissions.extend(missed)
            decision_assembly["decision_card_bytes"] = charged
            context_bytes_used += charged
        # Detect mutations during assembly as well as before it; return no stale payload.
        self._checked(snapshot_id, scope)
        trace = observation(
            entrypoint="catalog-select",
            request={"conditions": conditions},
            selection={"method": METHOD, "snapshot_id": snapshot_id,
                       "selections": selections, **read_order_trace},
            items=[
                {
                    "ref": c["ref"],
                    "revision": c["revision"],
                    "delivered": True,
                    "agent_read": "unknown",
                    "adopted": "unknown",
                }
                for c in delivered_contexts
            ],
            counts={
                "candidates": len(cards_by_ref),
                "selected": len(selections_by_ref),
                "delivered": len(delivered_contexts),
            },
            assembly={
                "paths": paths,
                "omissions": omissions,
                "content_bytes": context_bytes_used,
                "expansion_bytes": expansion_bytes_used,
                **decision_assembly,
                "elapsed_seconds": perf_counter() - started,
            },
        )
        return {
            "snapshot_id": snapshot_id,
            "contexts": delivered_contexts,
            **decision_output,
            "judgments": judgments,
            "omissions": omissions,
            "retrieval": trace,
        }
