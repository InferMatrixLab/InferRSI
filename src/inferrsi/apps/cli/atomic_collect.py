"""The host's bounded public inventory of its installed Knowledge generation."""

import sys
from argparse import Namespace

from ...knowledge.knowledge_operations import IdentityError, KnowledgeReader, _json
from ...knowledge.retrieval import observation
from .atomic_knowledge import AtomicKnowledgeCLI, _read_args


def collect_inventory(atomic: AtomicKnowledgeCLI, args: Namespace, revisions: dict) -> dict:
    if args.query.strip() or any((
        args.repo_type, args.tier, args.backend, args.scenario, args.material, args.relevance,
        args.relevance_method, args.context_bytes is not None, args.decision_card,
        args.skill_root is not None, args.store is not None,
    )):
        raise ValueError(
            "Bundled generation Collect supports inventory with --id, --revision, --kind, "
            "--limit and --max-bytes. Use the returned pinned read for L0 content."
        )
    if args.limit < 1 or (args.max_bytes is not None and args.max_bytes < 1):
        raise ValueError("limit and max_bytes require positive integers")

    owners: dict[str, list[str]] = {}
    for ref in sorted(atomic.catalog):
        authority, _, identity = ref.partition(":")
        owners.setdefault(identity, []).append(authority)
    collisions = sorted(identity for identity, owned in owners.items() if len(owned) > 1)
    requested = args.ids if args.ids is not None else sorted(atomic.catalog)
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
        entry = atomic.catalog[ref]
        if args.kind is not None and entry["kind"] != args.kind:
            exclusions["filters"] += 1
            if args.ids is not None:
                omitted.append({"id": name, "reason": "filters"})
            continue
        revision = pinned.get(ref, entry["revision"])
        delivery = atomic.reader.read_selection(
            ref, revision=revision, layer="L0", max_bytes=sys.maxsize, context={},
        )
        receipt = delivery.receipt
        if receipt["status"] != "delivered":
            exclusions["reader"] += 1
            if args.ids is not None:
                omitted.append({"id": name, "reason": receipt["status"]})
            continue
        matched += 1
        if len(items) >= args.limit:
            exclusions["item_limit"] += 1
            omitted.append({"id": name, "reason": "output_limit"})
            continue
        _, bundle = atomic.source.read_resolved(ref, revision=revision)
        item = {
            field: bundle.metadata[field]
            for field in ("id", "kind", "state", "title", "summary", "applicability", "limitations")
            if field in bundle.metadata
        }
        item.update(
            authority=ref.partition(":")[0], ref=ref, revision=revision,
            knowledge_generation=atomic.generation, receipt=receipt,
            read_args=list(_read_args(ref, revision, "L0")),
        )
        size = len(_json(item))
        if args.max_bytes is not None and used + size > args.max_bytes:
            exclusions["material_bytes"] += 1
            omitted.append({"id": name, "reason": "output_limit"})
            continue
        used += size
        items.append(item)

    return {
        "knowledge_generation": atomic.generation,
        "items": items, "omissions": omitted, "no_match": not items,
        "collisions": collisions, "material_bytes": used,
        "limitations": [
            "Items follow explicit ID order or inventory identity order.",
            "max_bytes bounds item payloads, not omission/control metadata.",
            "Read references must be resolved with their returned exact revision.",
        ],
        "retrieval": observation(
            entrypoint="collect", request={
                "query": args.query, "ids": args.ids, "revisions": revisions, "kind": args.kind,
                "limit": args.limit, "max_bytes": args.max_bytes, "sources": ["installed"],
                "knowledge_generation": atomic.generation,
            }, selection={
                "method": None, "scope": "installed-generation", "ranking_applied": False,
                "state": "explicit_ids" if args.ids is not None else "not_requested",
                "tie_break": None,
            }, items=[{"ref": item["ref"], "revision": item["revision"], "rank": rank}
                      for rank, item in enumerate(items, 1)], counts={
                "considered": len(requested), "matched": matched, "returned": len(items),
                "excluded": exclusions,
            }, assembly="not_requested",
        ),
    }
