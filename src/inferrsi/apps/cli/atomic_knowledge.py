"""Translate public CLI arguments into installed Knowledge requests."""

from argparse import Namespace

from ...knowledge.atomic.generation import SEAL
from ...knowledge.atomic.library import InstalledKnowledge
from ...knowledge.atomic.read_contract import PinnedRead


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
    return seal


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
        return super().read(PinnedRead(
            ref=args.id, revision=args.revision, layer=args.layer, finding=args.finding,
            resource=args.resource, max_bytes=args.max_bytes, compact=args.compact,
            material=args.material, omit_resources=args.omit_resources,
            installed_library=getattr(args, "installed_library", False),
        ))
