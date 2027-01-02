"""Translate standalone and installed Knowledge requests into pinned reads."""

import json
import os
from argparse import Namespace
from pathlib import Path

from ...knowledge.atomic.checkout import CheckoutRecords, source_root
from ...knowledge.atomic.generation import GENERATION_SELECTOR, SEAL, InstalledGeneration
from ...knowledge.atomic.json import stable_json
from ...knowledge.atomic.knowledge_find import launcher
from ...knowledge.atomic.knowledge_operations import KnowledgeReader
from ...knowledge.atomic.library import InstalledKnowledge
from ...knowledge.atomic.read_contract import DecisionQuery, PinnedRead
from ...knowledge.atomic.records import ScopedRecords


def _unique_conditions(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate target condition")
    return result


def decision_query(args: Namespace) -> DecisionQuery | None:
    """Bind one explicit purpose to caller facts. Only the reader supplies time."""
    path = getattr(args, "conditions", None)
    purpose = getattr(args, "purpose", None)
    if purpose is None:
        if path is not None:
            raise ValueError("--conditions requires --purpose")
        return None
    target = {} if path is None else json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=_unique_conditions,
    )
    return DecisionQuery.from_request(target, purpose, backend=getattr(args, "backend", None))


def checkout_for(
    args: Namespace, installed, *, standalone: bool, alternate: bool = False,
) -> CheckoutRecords | None:
    """An installed release wins by default. Never fall back from another source."""
    root = getattr(args, "checkout", None)
    if not standalone or alternate or GENERATION_SELECTOR in os.environ:
        if root is not None:
            raise ValueError("--checkout cannot be combined with another source or host")
        return None
    if root is None and installed is None:
        root = source_root()
    return CheckoutRecords(root) if root is not None else None


def resource_output(args: Namespace, path: Path, installed) -> dict:
    """Only an explicit built-in route request may expose candidate keys."""
    result = {"path": str(path)}
    if (args.root is not None or args.skills_action != "resource"
            or args.name != "inference-task-router"
            or args.path != f"references/routes/{path.name}"):
        return result
    from ...knowledge.atomic.package_projection import task_for_route

    task = task_for_route(path.name)
    if not task:
        return result
    card = json.loads(path.read_bytes())
    if "record_cells" not in card:
        return result
    records = installed.records if installed is not None else checkout_for(
        args, installed, standalone=True,
    )
    if records is None:
        return result
    cells = records.decision_reader().route_items(task, card)
    return {
        **result,
        "record_navigation": {
            "task": task,
            "knowledge_generation": records.generation,
            "cells": [{"cell": list(cell), "candidate_keys": list(keys)}
                      for cell, keys in cells.items()],
        },
    }


def bind_decision_reads(
    result: dict, decision: DecisionQuery, *, root: Path | None = None,
) -> None:
    """Standalone Find pins facts, never a mutable filename or a past delivery time."""
    for hit in result["items"]:
        binding = hit["decision_receipt"]["binding"]
        data = stable_json({"target": decision.target, "binding": binding}).decode("utf-8")
        args = ["read", binding["ref"], "--revision", binding["revision"],
                "--decision-binding", data]
        if root is not None:
            args.extend(["--checkout", str(root)])
        hit.update(read_args=args, open_argv=[*launcher(), *args])


def _read_query(args: Namespace) -> tuple[DecisionQuery | None, dict | None]:
    data = getattr(args, "decision_binding", None)
    if data is None:
        return decision_query(args), None
    if args.purpose is not None or args.conditions is not None or args.history:
        raise ValueError("A pinned decision cannot change its purpose or target. Repeat Find")
    value = json.loads(data, object_pairs_hook=_unique_conditions)
    if (not isinstance(value, dict) or set(value) != {"target", "binding"}
            or not isinstance(value["binding"], dict)):
        raise ValueError("Invalid decision binding. Repeat Find")
    binding = value["binding"]
    return DecisionQuery.from_request(value["target"], binding.get("purpose")), binding


def bundled_knowledge_seal(files: dict[str, str]) -> str | None:
    """Select the manifest's generation in a bundle that has cut over to sealed Knowledge."""
    legacy = "inferrsi/knowledge/data/skill_library/records/"
    atomic = "inferrsi/_atomic/"
    # Staging a generation beside the legacy catalog preserves the current source.
    if any(name.startswith(legacy) for name in files):
        return None
    if not any(name.startswith(atomic) for name in files):
        return None
    seal = files.get(atomic + SEAL)
    if not isinstance(seal, str):
        raise ValueError("Plugin manifest is missing its bundled Knowledge generation seal")
    InstalledGeneration.verify_bundled_pin(files)
    return seal


def collect_decisions(records: ScopedRecords, decision: DecisionQuery, **options) -> dict:
    if (options["kind"] not in (None, "knowledge") or options["material"]
            or options["relevance"] or options["relevance_method"]
            or options["decision_cards"]):
        raise ValueError("Record decisions cannot select unscoped material or attachments")
    reader = KnowledgeReader.for_decisions(records.decision_reader())
    options["include_package"] = True
    if options["context_bytes"] is None:
        options["context_bytes"] = 65536
    result = reader.collect(**options, decision=decision)
    return {**result, "knowledge_generation": records.generation,
            "knowledge_source": records.knowledge_source}


class AtomicKnowledgeCLI(InstalledKnowledge):
    def collect_inventory(self, args: Namespace, revisions: dict[str, str]) -> dict:
        if any((
            args.repo_type, args.tier, args.backend, args.scenario, args.material, args.relevance,
            args.relevance_method, args.context_bytes is not None, args.decision_card,
            args.skill_root is not None, args.store is not None,
        )):
            raise ValueError(
                "Installed generation Collect supports inventory with --id, --revision, --kind, "
                "--limit and --max-bytes. Use the returned pinned read for L0 content."
            )
        return super().collect_inventory(
            ids=args.ids, revisions=revisions, kind=args.kind, limit=args.limit,
            max_bytes=args.max_bytes,
        )

    def read(self, args: Namespace) -> dict:
        if args.skill_root is not None or args.store is not None:
            raise ValueError("A pinned installed generation is the only local read source")
        history = getattr(args, "history", False)
        if history and not self.records.scoped(args.id):
            raise ValueError("--history requires a scoped Record")
        return super().read(pinned_read(args))


def pinned_read(args: Namespace) -> PinnedRead:
    decision, registered = _read_query(args)
    return PinnedRead(
        ref=args.id, revision=args.revision, layer=args.layer, finding=args.finding,
        resource=args.resource, max_bytes=args.max_bytes, compact=args.compact,
        material=args.material, omit_resources=args.omit_resources,
        installed_library=getattr(args, "installed_library", False),
        decision=decision, registered=registered, history=getattr(args, "history", False),
    )
