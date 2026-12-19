"""Run from the repository root with python -B -E -S -m tools.doc_navigation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict

from .interface import hints
from .navigation import ENTRIES, inspect
from .snapshot import Snapshot, Unchecked, revisions


def check(refs: dict[str, str]) -> dict:
    counts = Counter()
    trees = {}
    coverage = {}
    inventories = {}
    snapshots = {}
    for side in ("base", "head"):
        if side not in refs:
            continue
        try:
            snapshot = Snapshot.load(refs[side])
            trees[side] = snapshot.tree
            snapshots[side] = snapshot
            coverage[side], findings, facts = inspect(snapshot)
            if facts is not None:
                inventories[side] = asdict(facts)
        except (OSError, ValueError) as error:
            raise Unchecked(f"{side} {refs[side]}: {error}") from error
        if side == "base":
            counts.update(item.key for item in findings)
        elif "base" in coverage:
            missing = set(coverage["base"]) - set(coverage["head"])
            if missing:
                raise Unchecked(f"Missing pilot entries in {refs[side]}: {sorted(missing)}")

    reviews = []
    outside = []
    if "base" in snapshots:
        if len(inventories) == 1:
            raise Unchecked("Knowledge library scopes are not comparable")
        base, head = snapshots["base"], snapshots["head"]
        reviews = hints(base, head)
        outside = sorted(
            path for path in head.blobs.keys() - base.blobs.keys() - ENTRIES.keys()
            if path.rsplit("/", 1)[-1].casefold() == "readme.md"
        )

    added = []
    for item in findings:
        if counts[item.key]:
            counts[item.key] -= 1
        else:
            added.append(asdict(item))
    return {
        "status": "complete", "revisions": refs, "trees": trees, "coverage": coverage,
        "inventory": inventories, "review": reviews, "out_of_scope": outside,
        "entries": {page: asdict(ENTRIES[page]) for page in coverage["head"]},
        "remote_freshness_verified": False,
        "existing": len(findings) - len(added), "fixed": sum(counts.values()), "findings": added,
    }


def render(report: dict) -> str:
    if report["status"] == "unchecked":
        return f"Unchecked: {report['reason']}"
    refs = report["revisions"]
    lines = [f"Revisions: {refs}", f"Trees: {report['trees']}"]
    if refs["mode"] == "ready-merge":
        lines.insert(0, (
            f"Checked the simulated merge against its first parent {refs['base']}. "
            f"Event base {refs['event_base']} was not checked. Current main is unverified."
        ))
    if refs["mode"] == "local":
        lines.append("Local refs only. Remote freshness is unverified.")
    for side, pages in report["coverage"].items():
        lines.append(f"Checked ({side}): {', '.join(pages)}")
        if facts := report["inventory"].get(side):
            lines.append(
                f"{facts['root']} ({side}): {len(facts['registered'])} in Git skill-index.json, "
                f"{len(facts['documents'])} documents, "
                f"{len(facts['unregistered'])} outside that index, "
                f"{len(facts['missing'])} missing"
            )
    for path in report["out_of_scope"]:
        lines.append(f"Outside pilot: {path}")
    for item in report["review"]:
        lines.append(
            "{status}: {symbol} {change}, check {page}#{section} "
            "(skills enter available: {compatibility})".format(**item)
        )
    label = "All" if refs["mode"] == "audit" else "New"
    lines.append(
        f"{label}: {len(report['findings'])}, existing: {report['existing']}, "
        f"fixed: {report['fixed']}"
    )
    for item in report["findings"]:
        lines.append(
            "{page}:{line} #{section} [{rule}] {target} - {advice}".format(**item)
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="committed revision to inspect")
    parser.add_argument("--base", help="use the merge base locally, HEAD^1 in Ready")
    parser.add_argument("--expected-base", help="expected full SHA of the local base tip")
    parser.add_argument("--ready", action="store_true", help="verify PR_BASE_SHA and PR_HEAD_SHA")
    parser.add_argument("--report", choices=["text", "json"], default="text")
    args = parser.parse_args()
    try:
        refs = revisions(
            args.base, args.head, ready=args.ready, expected_base=args.expected_base
        )
        report = check(refs)
    except (OSError, ValueError) as error:
        report = {"status": "unchecked", "reason": str(error)}
    print(json.dumps(report) if args.report == "json" else render(report))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
