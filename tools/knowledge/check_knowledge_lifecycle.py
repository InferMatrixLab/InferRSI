"""Inspect a fixed generation or a PR merge candidate. No publication or archive writes."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from inferrsi.knowledge.atomic.record_contract import _utc
from tools.knowledge.lifecycle_capacity import BASELINE, capacity, measure
from tools.knowledge.lifecycle_inputs import Incomplete, ParentMismatch, Tree, parse_json, revisions
from tools.knowledge.lifecycle_records import Records
from tools.knowledge.lifecycle_release import (
    Release,
    reconcile,
    validate_directory_groups,
    validate_orphan_retention,
    validate_registry_marker,
)
from tools.knowledge.lifecycle_retirement import Snapshot, changes, preview
from tools.knowledge.lifecycle_submission import proposal


def _bound(path: Path, revision: str, field: str) -> list:
    doc = parse_json(path.read_bytes())
    if (not isinstance(doc, dict) or set(doc) != {"revision", field}
            or doc["revision"] != revision or not isinstance(doc[field], list)):
        raise ValueError(f"expected {field} bound to the audited revision")
    return doc[field]


def _events(path: Path, revision: str) -> set[str]:
    """Never interpolate dispatch values into the shared report, including on error."""
    urls = _bound(path, revision, "urls")
    for url in urls:
        if not isinstance(url, str) or not re.fullmatch(
            r"https://[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::443)?"
            r"(?:/[^\s\\?#\x00-\x1f\x7f]*)?(?:#[\w.-]+)?", url,
        ):
            raise ValueError("expected HTTPS source URLs without credentials or query strings")
    return set(urls)


def _summary(report: dict) -> dict:
    def count(name):
        return sum(item["next"] is not None
                   for row in report[name].values() for item in row["items"])

    removals = report["removals"] or {}
    return {
        "authored_review": count("authored"), "pinned_review": count("pinned"),
        "granted": sum(bool(row["candidate"]) for row in report["reconciliation"].values()),
        "publication_review": sum(
            row["author"] not in (None, "matches_pin") or row["distribution"] == "removed"
            for row in report["reconciliation"].values()
        ),
        "submission_review": len((report["proposal"] or {}).get("review", {})),
        "removal_review": any(removals.get(k) for k in ("authored", "pinned", "detached_methods")),
        **{scope + "_impact_review": len(changes)
           for scope, changes in (report["impact"] or {}).items()},
        **{scope + "_trial_review": len(trials["unconfirmed"])
           for scope, trials in report["trials"].items()},
        "unmatched_events": report["unmatched_events"],
        "budget_over": report["capacity"]["over_limit"],
        "budget_regressions": report["capacity"]["regressions"],
        "budget_unknown": report["capacity"]["unknown"],
    }


def _audit(args, report: dict) -> None:
    as_of = _utc(args.as_of, "--as-of", "Knowledge lifecycle")
    pins = report["revisions"] = revisions(args.head, args.base)
    proposal_report = None
    if args.base:
        proposal_report = proposal(
            Tree.load(pins["fork"]), Tree.load(pins["head"]),
            parse_json(args.decisions.read_bytes()) if args.decisions else None,
        )
    elif args.decisions:
        raise ValueError("--decisions requires a PR comparison")
    report["proposal"] = proposal_report
    tree = Tree.load(pins.get("candidate", pins["head"]))
    registry_marker = validate_registry_marker(tree)
    orphan_retention = validate_orphan_retention(tree, registry_marker)
    directory_groups = validate_directory_groups(tree)
    events = _events(args.events, tree.revision) if args.events else set()
    authored = Records.load(tree)
    report["authored"] = authored.inventory(as_of, changed_urls=events)
    prior = previous = None
    if args.base:
        base = Tree.load(pins["base"])
        original = Records.load(base)
        authored.check_against(original)
        prior = Release.load(base)
        previous = Snapshot(base, original, prior)
    release = Release.load(tree)
    if prior:
        release.records.check_against(prior.records)
    current = Snapshot(tree, authored, release)
    publication = reconcile(authored, release, prior)
    grant_changes = {ref for ref, row in publication.items()
                     if bool(row["previous"]) != bool(row["candidate"])}
    referenced = {s["url"] for records in (authored, release.records)
                  for row in records.rows.values() for s in row["sources"]}
    report.update(
        unmatched_events=len(events - referenced),
        registry_marker=registry_marker,
        orphan_retention=orphan_retention,
        directory_groups=directory_groups,
        generation=release.generation, previous_generation=prior.generation if prior else None,
        catalog=release.catalog, legacy=release.legacy,
        pinned=release.records.inventory(as_of, changed_urls=events),
        reconciliation=publication,
        trials={"authored": authored.trials(), "pinned": release.records.trials()},
        impact={"authored": authored.impact(previous.authored),
                "pinned": release.records.impact(previous.release.records, grant_changes)}
        if previous else None,
        removals=changes(previous, current) if previous else None,
        preview=preview(current, _bound(args.retire, tree.revision, "targets"))
        if args.retire else None,
    )
    try:
        anchor = Tree.load(BASELINE)
    except Incomplete:
        anchor = None
    fixtures = set(args.fixture)
    if fixtures - tree.files.keys() - (previous.tree.files.keys() if previous else set()):
        raise ValueError("declared fixture absent from both snapshots")

    def sizes(snapshot):
        return measure(snapshot.tree, snapshot.release.sizes, anchor=anchor,
                       extra_fixtures=fixtures & snapshot.tree.files.keys())

    report["capacity"] = capacity(sizes(current), sizes(previous) if previous else None)
    summary = report["summary"] = _summary(report)
    if summary["budget_unknown"]:
        raise Incomplete("missing fixed fixture baseline")
    review = any(summary[name] for name in summary if name.endswith("_review"))
    if (review or args.retire or args.decisions
            or summary["unmatched_events"] or summary["budget_over"]):
        report["status"] = "review"
    else:
        report["status"] = "checked"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, help="full commit ID, PR head in comparison mode")
    parser.add_argument("--base", help="full PR base ID; HEAD^1 is that commit or a descendant")
    parser.add_argument("--as-of", required=True, help="UTC, YYYY-MM-DDTHH:MM:SSZ")
    parser.add_argument("--events", type=Path, help="public HTTPS sources {revision, urls}")
    parser.add_argument("--retire", type=Path, help="advisory preview {revision, targets}")
    parser.add_argument("--decisions", type=Path, help="proposal scopes {fork, head, scopes}")
    parser.add_argument("--fixture", action="append", default=[], help="additional fixture path")
    args = parser.parse_args(argv)
    report = {"schema_version": 1, "as_of": args.as_of}
    code = 0
    try:
        _audit(args, report)
    except (Incomplete, OSError, subprocess.CalledProcessError) as exc:
        if isinstance(exc, ParentMismatch) and exc.diagnostic:
            print(exc.diagnostic, file=sys.stderr)
        report.update(status="incomplete", error=str(exc))
        code = 3
    except (ValueError, KeyError, TypeError) as exc:
        report.update(status="invalid", error=str(exc))
        code = 2
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    print("Knowledge lifecycle", report["status"], json.dumps(report.get("summary", {})),
          file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
