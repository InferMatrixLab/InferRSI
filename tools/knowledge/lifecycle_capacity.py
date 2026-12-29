"""Report cumulative ceilings and observed candidate changes without offsetting categories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from tools.knowledge.lifecycle_inputs import (
    DATA,
    FIXTURES,
    Tree,
    _bucket,
    _git,
    accounting,
    compare,
)

# RFC #1393 搂6.2. An increase needs a separate decision, never a moving PR baseline.
BASELINE = "47c8b60dabfa6557fb170a2a4ce0e9d6c632a7e5"
BASELINE_BYTES = {
    "source": 5_934_508, "derived": 7_753_128, "fixtures": 936_540,
    "evidence": 23_833_029, "external": 127_714_219, "installed": 25_145_279,
}
# Fixed ceilings. Fixtures and evidence match verified post-R3/R4A main totals
# at ee781a22c; raised under #1519 (fixtures includes the 56,830 B R3 follow-up
# archive) and reset under #1948 after removing 9 unused v0.3.4 snapshot
# fixtures (38,081 B) and accepting approved historical replay fixtures.
# Fixtures exclude E2E infrastructure content (Dockerfiles, *.sh, *.md) inside
# tests/e2e/** under #1997; E2E data and all other fixture rules stay counted.
# Recheck before switching and at first release.
# https://github.com/InferMatrixLab/InferRSI/issues/1393#issuecomment-7668682255
# https://github.com/InferMatrixLab/InferRSI/issues/1948#issuecomment-8123368931
# https://github.com/InferMatrixLab/InferRSI/issues/1997#issuecomment-8178401698
LIMITS = {
    **BASELINE_BYTES,
    "source": 6_136_225,
    "fixtures": 1_870_000,
    "evidence": 24_506_434,
}


@dataclass
class Measurement:
    tree: Tree
    totals: dict
    extra_fixtures: list[str]


def _e2e_infrastructure(path: str) -> bool:
    """E2E Dockerfiles, shell scripts and Markdown docs are not fixture data."""
    if not path.startswith("tests/e2e/"):
        return False
    name = path.rsplit("/", 1)[-1]
    return name.startswith("Dockerfile") or name.endswith((".sh", ".md"))


def _additional(tree: Tree, anchor: Tree, declared: set[str]) -> set[str]:
    """Include new fixture trees, test data, relocated baseline blobs and reviewed paths."""
    copies = {blob.oid for path, blob in anchor.files.items()
              if path.startswith(FIXTURES) and blob.size}
    for path, blob in tree.files.items():
        if blob == anchor.files.get(path) or _bucket(path):
            continue
        if (blob.oid in copies or "fixtures" in path.split("/")[:-1]
                or path.startswith("tests/") and not path.endswith((".py", ".pyi"))
                and not _e2e_infrastructure(path)):
            declared.add(path)
    return {p for p in declared if not _bucket(p)}


def measure(
    tree: Tree, installed: dict, *, anchor: Tree | None, extra_fixtures: Iterable[str] = (),
) -> Measurement:
    declared = set(extra_fixtures)
    if declared - tree.files.keys():
        raise ValueError("missing declared fixture in measured revision")
    if anchor is not None and anchor.revision != BASELINE:
        raise ValueError("unexpected fixture baseline")
    extra = _additional(tree, anchor, declared) if anchor is not None else declared
    totals = accounting(tree, extra_fixtures=extra)
    if anchor is None:
        totals["fixtures"] = {"bytes": None, "files": None}
    return Measurement(tree, {**totals, "installed": installed}, sorted(extra))


def _edits(previous: Tree, current: Tree) -> dict:
    """Source diff volume is observable. Inferring who typed each line is not."""
    raw = _git("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--numstat", "-z",
               "--diff-algorithm=myers", previous.revision, current.revision, "--", DATA)
    result = {}
    for row in raw.split(b"\0"):
        if row:
            added, removed, path = row.decode().split("\t", 2)
            if _bucket(path) == "source":
                result[path] = {"added": None if added == "-" else int(added),
                                "removed": None if removed == "-" else int(removed)}
    return result


def _declarations(previous: Measurement, current: Measurement) -> dict:
    old = previous.totals["external"]["assets"]
    new = current.totals["external"]["assets"]
    for digest in old.keys() & new.keys():
        if old[digest]["bytes"] != new[digest]["bytes"]:
            raise ValueError(f"conflicting archive sizes across revisions: {digest}")
    return {
        "added": sorted(new.keys() - old.keys()), "dropped": sorted(old.keys() - new.keys()),
        "physical_reclaimed": None,
    }


def capacity(current: Measurement, previous: Measurement | None = None) -> dict:
    buckets, over, unknown = {}, [], []
    for name, limit in LIMITS.items():
        before = previous.totals[name]["bytes"] if previous else None
        after = current.totals[name]["bytes"]
        if after is None or (previous and before is None):
            unknown.append(name)
        if after is not None and after > limit:
            over.append(name)
        buckets[name] = {
            "before": before, "after": after, "limit": limit,
            "baseline_bytes": BASELINE_BYTES[name],
            "vs_baseline": after - BASELINE_BYTES[name] if after is not None else None,
            "delta": after - before if None not in (before, after) else None,
            "vs_limit": after - limit if after is not None else None,
        }
    before_extra = set(previous.extra_fixtures) if previous else set()
    after_extra = set(current.extra_fixtures)
    # A single snapshot can exceed a ceiling but cannot establish a regression.
    regressions = [name for name in over if buckets[name]["delta"] is not None
                   and buckets[name]["delta"] > 0] if previous else None
    return {
        "baseline": BASELINE, "buckets": buckets, "unknown": unknown, "over_limit": over,
        "regressions": regressions,
        "changed_files": len(compare(previous.tree, current.tree)) if previous else None,
        "source_edits": _edits(previous.tree, current.tree) if previous else None,
        "declarations": _declarations(previous, current) if previous else None,
        "extra_fixtures": current.extra_fixtures,
        "extra_fixture_bytes": {
            path: {
                "before": previous.tree.files[path].size if path in before_extra else None,
                "after": current.tree.files[path].size if path in after_extra else None,
            }
            for path in sorted(before_extra | after_extra)
        },
        "current": current.totals,
    }
