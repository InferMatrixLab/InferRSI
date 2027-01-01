"""Read the installed MindIE graded catalog using its own retrieval engine.

Run this worker with the approved MindIE interpreter. Read an immutable unified
snapshot or the legacy read-only SQLite catalog. The caller keeps receipts.
"""

import json
import sqlite3
import sys
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from threading import RLock
from time import perf_counter
from types import SimpleNamespace
from urllib.parse import quote


def read(engine_path, domain, action, arguments):
    component = version("mindie-knowledge")
    if component != "0.13.13":
        raise ValueError("The project reader supports mindie-knowledge 0.13.13")
    from mindie_knowledge.graded.index import RoutingIndex
    from mindie_knowledge.graded.repository import GradedRepository
    from mindie_knowledge.state_layout import state_root

    class ReadOnlyRepository(GradedRepository):
        def observe_delivered(self, index, payload, *, delivery, run_id=None):
            """Leave MindIE's delivery counters and feedback state untouched."""

        def _rebuild_index(self, catalog, started):
            # The caller's read transaction already holds one consistent
            # generation. A missing derived index can be rebuilt in memory.
            index = RoutingIndex(self._read(item) for item in catalog["units"])
            if index.generation != catalog["generation"]:
                raise ValueError("MindIE catalog generation mismatch")
            index.build_elapsed_ms = (perf_counter() - started) * 1000
            return index

    engine = json.loads(Path(engine_path).read_text(encoding="utf-8"))
    if engine.get("domain") != domain:
        raise ValueError("The installed MindIE domain differs from the project grant")
    root = state_root(engine["root"], domain)
    database = root / "state-v4.sqlite3"
    drive = database.drive
    if drive.startswith("\\\\?\\") and len(drive) == 6 and drive.endswith(":"):
        # Keep the Windows extended-length drive prefix in the SQLite path.
        # Path.as_uri() treats it as an authority, which SQLite rejects.
        uri = "file:" + quote(str(database), safe="")
    else:
        uri = database.as_uri()
    with closing(sqlite3.connect(uri + "?mode=ro", uri=True, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        store = SimpleNamespace(db=db, root=root, domain=domain, lock=RLock())
        repository = ReadOnlyRepository(store)
        if action == "describe":
            if not repository.available():
                raise ValueError("The approved MindIE domain has no synced graded catalog")
            repository._load()
            return {"domain": domain, "component_version": component}
        if action == "query":
            return repository.query(**arguments, navigation_only=True)
        if action == "explain":
            return repository.explain(**arguments)
        raise ValueError("Unknown MindIE read action")


def _project_ref(domain, unit):
    return f"mindie://{domain}/units/{unit.unit_id}@{unit.revision}"


def _approved_units(snapshot, domain):
    # MindIE resolves IDs across the entire tree, even for a mismatched path.
    # Resolve only exact, synced units whose transitive prerequisites are also
    # covered by this checkout's grant. Never expose the private local layer.
    units = {
        unit.unit_id: unit for unit in snapshot.units
        if unit.source_layer == "feed" and unit.node_path.split("/", 1)[0] == domain
    }
    return {
        _project_ref(domain, unit): unit for unit in units.values()
        if all(dependency in units for dependency in unit.closure)
    }


def _unified_row(unit, ref):
    return {
        "ref": ref, "native_ref": unit.ref, "id": unit.unit_id, "revision": unit.revision,
        "title": unit.title, "ready_to_apply": unit.ready_to_apply,
        "match_status": {"matched": "matched", "unknown": "condition_unknown",
                         "mismatch": "mismatched"}[unit.applicability_state],
        "missing_conditions": unit.missing_conditions,
    }


def _query(engine, domain, approved, arguments):
    from mindie_agent.knowledge import KbQueryRequest

    result = engine.kb_query(KbQueryRequest(
        query=arguments["query"], conditions=arguments.get("conditions", {}),
        node_prefix=domain, navigation_only=True, token_budget=arguments.get("token_budget"),
    ))
    if not result.navigation_only:
        raise ValueError("Expected navigation only")
    cards, unknown = [], []
    excluded = {"unknown": 0, "mismatch": 0}
    limit = arguments.get("limit", 5)
    for card in result.cards:
        ref = _project_ref(domain, card)
        if ref not in approved or approved[ref].ref != card.ref:
            continue
        if card.applicability_state == "matched":
            cards.append({**_unified_row(card, ref), "summary": card.summary})
        else:
            excluded[card.applicability_state] += 1
            if card.applicability_state == "unknown" and arguments.get("include_unknown"):
                unknown.append({**_unified_row(card, ref), "summary": card.summary})
    return {
        "cards": cards[:limit], "unverified_cards": unknown[:max(0, limit - len(cards))],
        "results": [], "excluded_conditions": excluded,
        "usage": {"estimated_tokens": result.usage.estimated_tokens,
                  "has_more": result.omitted_count > 0 or len(cards) + len(unknown) > limit},
        "budget_met": result.budget_met,
    }


def _explain(engine, domain, approved, arguments):
    from mindie_agent.knowledge import KbExplainRequest

    def native(refs):
        if any(ref not in approved for ref in refs):
            raise ValueError("MindIE requires an exact reference in the approved snapshot")
        return tuple(approved[ref].ref for ref in refs)

    requested = arguments["refs"]
    known = arguments.get("known_refs", [])
    result = engine.kb_explain(KbExplainRequest(
        refs=native(requested), known_refs=native(known),
        conditions=arguments.get("conditions", {}), token_budget=arguments.get("token_budget"),
    ))
    dependencies = {uid for ref in requested for uid in approved[ref].closure}
    seen = set()

    def bodies(rows, *, required):
        delivered = []
        for unit in rows:
            ref = _project_ref(domain, unit)
            expected = unit.unit_id in dependencies if required else ref in requested
            if (not expected or ref in seen or ref not in approved or approved[ref].ref != unit.ref
                    or not isinstance(unit.body, str) or not unit.body.strip()):
                raise ValueError("Unexpected MindIE delivery")
            seen.add(ref)
            delivered.append({**_unified_row(unit, ref), "content": unit.body})
        return delivered

    targets = bodies(result.units, required=False)
    requires = bodies(result.requires, required=True)
    known_hits = [ref for ref in known if approved[ref].ref in result.known_ref_hits]
    missing = [ref for ref in requested if ref not in seen and ref not in known_hits]
    # Native error details and suggestions can name units outside the grant.
    return {
        "units": targets, "requires": requires, "budget_met": result.budget_met,
        "unresolved": missing, "known_ref_hits": known_hits,
        "budget_excluded": [ref for ref in missing if approved[ref].ref in result.budget_excluded],
        "ready_to_apply": result.ready_to_apply,
    }


def _unified(root, digest, domain, action, arguments):
    from mindie_agent.knowledge import SnapshotManager, create_read_engine

    root = Path(root)
    snapshot = SnapshotManager(kb_root=root).current(read_only=True)
    if (snapshot.feeds_root is None
            or not snapshot.feeds_root.resolve().is_relative_to(root / "feeds")):
        raise ValueError("The approved MindIE domain has no synced graded catalog")
    if digest and digest != snapshot.snapshot_digest:
        raise ValueError("The MindIE snapshot changed. Re-enable the project reader")
    approved = _approved_units(snapshot, domain)
    if not approved:
        raise ValueError("The approved MindIE domain has no synced graded catalog")
    info = {
        "reader_backend": "unified", "domain": domain, "component_version": version("mindie-agent"),
        "snapshot_digest": snapshot.snapshot_digest,
    }
    # Keep validation and retrieval on one generation even if a sync publishes a new index.
    engine = create_read_engine(snapshot=snapshot)
    if action == "describe":
        if not callable(engine.kb_query) or not callable(engine.kb_explain):
            raise ValueError("Unsupported MindIE read interface")
        return info
    if action == "query":
        return {**info, **_query(engine, domain, approved, arguments)}
    if action == "explain":
        return {**info, **_explain(engine, domain, approved, arguments)}
    raise ValueError("Unknown MindIE read action")


if __name__ == "__main__":
    try:
        backend, source, digest, domain, action = sys.argv[1:]
        arguments = json.load(sys.stdin)
        if backend == "unified":
            result = _unified(source, digest, domain, action, arguments)
        elif backend == "legacy":
            result = read(source, domain, action, arguments)
        else:
            raise ValueError("Unknown MindIE reader backend")
    except ValueError as exc:
        # Only emit the detail for our fixed errors. Corpus and library errors
        # can contain private paths or material.
        detail = str(exc)
        if detail not in {
            "The project reader supports mindie-knowledge 0.13.13",
            "MindIE requires an exact reference in the approved snapshot",
            "The MindIE snapshot changed. Re-enable the project reader",
            "The installed MindIE domain differs from the project grant",
            "The approved MindIE domain has no synced graded catalog",
        }:
            detail = "MindIE rejected the read"
        print(json.dumps({"isError": True, "error": detail}))
        raise SystemExit(1) from None
    except (OSError, RuntimeError, ImportError, KeyError, TypeError, AttributeError, sqlite3.Error):
        print(json.dumps({"isError": True, "error": "The local MindIE catalog is unavailable"}))
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=True, allow_nan=False))
