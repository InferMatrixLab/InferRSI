"""Advisory inventory of a fixed source tree. No reader authority or publication state."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import AbstractSet

from inferrsi.knowledge.atomic.eligibility import review_reasons
from inferrsi.knowledge.atomic.json import member_spans
from inferrsi.knowledge.atomic.record_contract import (
    Key,
    RecordItem,
    index_records,
    validate_transition,
)
from inferrsi.knowledge.atomic.source_catalog import TRIAL_FIELDS, decode_record
from tools.knowledge.lifecycle_inputs import RECORDS, Incomplete, Tree

_MATERIALS = ("/validation_plan", "/skill_documents", "/translations", "/downstream_impact")


def _materials(row: dict, raw: bytes) -> list[str]:
    spans = member_spans(raw)
    result = []
    for root in _MATERIALS:
        if row.get(root[1:]):
            children = [pointer for pointer, span in spans.items() if span.parent == root]
            result.extend(children or [root])
    return result


def _edge(key: Key) -> dict:
    return {"ref": key[0], "id": key[1]}


def _purpose(item: RecordItem) -> str:
    return item.body["use"] if item.is_claim else "action"


def _trial_groups(citations) -> dict:
    """Group only explicit original result pins. Never infer identity from a displayed number."""
    by_arm, by_result = defaultdict(set), defaultdict(set)
    uses, unconfirmed = defaultdict(list), []
    for source, citation in citations:
        if "trial" not in source:
            unconfirmed.append(dict(citation, reason="missing_identity_or_pin"))
            continue
        arm = tuple(source["trial"][k] for k in TRIAL_FIELDS)
        result = (source["content_sha256"], source["locator"])
        by_arm[arm].add(result)
        by_result[result].add(arm)
        uses[arm, result].append(citation)
    groups = defaultdict(list)
    for (arm, result), refs in sorted(uses.items()):
        if len(by_arm[arm]) != 1 or len(by_result[result]) != 1:
            unconfirmed.extend(dict(ref, reason="conflicting_attribution") for ref in refs)
            continue
        groups[arm[:-1]].append({"arm": arm[-1], "content_sha256": result[0],
                                 "locator": result[1], "citations": refs})
    return {"groups": [dict(zip(TRIAL_FIELDS[:-1], run), arms=arms)
                       for run, arms in groups.items()],
            "unconfirmed": unconfirmed}


def _legacy(row: dict, changed_urls: AbstractSet[str]) -> list[dict]:
    """Positions only locate an original in this exact file. Never join two by offset."""
    reasons = ["legacy_unreviewed"]
    if any(source["url"] in changed_urls for source in row["sources"]):
        reasons.append("upstream_change")
    return [
        {"id": None, "pointer": f"/{group}/{index}", "purpose": purpose,
         "reasons": reasons, "next": "review_or_retire", "sources": []}
        for group, purpose in (("claims", "unknown"), ("recommendations", "action"))
        for index in range(len(row.get(group, [])))
    ]


@dataclass
class Records:
    rows: dict[str, dict]
    originals: dict[str, bytes]
    items: dict[Key, RecordItem]

    @classmethod
    def load(cls, tree: Tree) -> Records:
        paths = [p for p in tree.files if p.startswith(RECORDS)]
        if not paths:
            raise Incomplete(f"missing Record directory at {tree.revision}")
        return cls.from_files(tree.read(paths))

    @classmethod
    def from_files(cls, files: dict[str, bytes]) -> Records:
        rows, originals = {}, {}
        for path, raw in files.items():
            name = path.removeprefix(RECORDS)
            if (name in ("README.md", ".DS_Store")
                    or name.casefold() in ("desktop.ini", "thumbs.db")):
                continue
            if "/" in name or not name.endswith(".json"):
                raise ValueError(f"Unexpected authored knowledge resource: {path}")
            row = decode_record(name, raw)
            ref = "package:" + row["id"]
            rows[ref], originals[ref] = row, raw
        return cls(rows, originals, index_records(rows.values()))

    def check_against(self, previous: Records) -> None:
        validate_transition(previous.items, self.items)

    def trials(self) -> dict:
        return _trial_groups(
            (source, dict(_edge(key), pointer=f"/sources/{i}"))
            for key, item in sorted(self.items.items())
            if _purpose(item) in ("observation", "effect", "quality")
            or item.body["review"].get("evidence") == "measurement"
            for i, source in enumerate(self.rows[key[0]]["sources"])
            if source["id"] in item.body.get("evidence_refs", ())
        )

    def impact(self, previous: Records, grant_changes: AbstractSet[str] = frozenset()) -> list:
        """Include both sets of consumers, even for edits that need no explicit rebinding."""
        consumers = defaultdict(set)
        for snapshot in previous, self:
            for key, item in snapshot.items.items():
                for required in item.requires:
                    consumers[required].add(key)
                if item.replacement:
                    consumers[item.replacement].add(key)

        def version(records, key):
            item = records.items.get(key)
            if item:
                return {"revision": item.revision, "purpose": _purpose(item), "state": item.state}
            return None

        result = []
        for key in sorted(previous.items.keys() | self.items.keys()):
            before, after = version(previous, key), version(self, key)
            ref = key[0]
            limits = previous.rows.get(ref, {}).get("limitations") != self.rows.get(ref, {}).get(
                "limitations"
            )
            if before != after or limits or ref in grant_changes:
                result.append(dict(_edge(key), before=before, after=after,
                                   limits_changed=limits, grant_changed=ref in grant_changes,
                                   consumers=list(map(_edge, sorted(consumers[key])))))
        return result

    def inventory(
        self, as_of: datetime, *, changed_urls: AbstractSet[str] = frozenset(),
    ) -> dict[str, dict]:
        """Never turn a clean report into a recommendation or extend a review deadline."""
        report = {}
        for ref, row in self.rows.items():
            raw = self.originals[ref]
            legacy = row["schema_version"] == 1
            report[ref] = {
                "path": RECORDS + row["id"] + ".json",
                "sha256": sha256(raw).hexdigest(), "schema_version": row["schema_version"],
                "materials": _materials(row, raw),
                "scope_review": row.get("scope_review"),
                "scope_warnings": [] if "scope_review" in row else ["legacy_applicability"],
                "sources": [{k: source[k] for k in ("url", "locator", "commit", "content_sha256")
                             if k in source} for source in row["sources"]],
                "items": _legacy(row, changed_urls) if legacy else [],
            }
        findings = review_reasons(self.rows, self.items, as_of)
        actions = defaultdict(list)
        changed = set()
        pointers = {}
        for key, item in self.items.items():
            for required in item.requires:
                actions[required].append(_edge(key))
            pointers[key] = []
            for i, source in enumerate(self.rows[key[0]]["sources"]):
                if source["id"] in item.body.get("evidence_refs", ()):
                    pointers[key].append(f"/sources/{i}")
                    if source["url"] in changed_urls:
                        changed.add(key)
        for key, item in self.items.items():
            reasons = findings[key]
            if key in changed or changed.intersection(item.requires):
                reasons.append("upstream_change")
            next_step = ("check_references" if item.state in ("withdrawn", "superseded")
                         else "review_or_retire" if reasons else None)
            report[key[0]]["items"].append({
                "id": key[1], "pointer": item.pointer, "item_revision": item.revision,
                "purpose": _purpose(item),
                "sources": pointers[key], "reasons": reasons, "next": next_step,
                "affected_actions": actions[key], "requires": list(map(_edge, item.requires)),
                "replaced_by": _edge(item.replacement) if item.replacement else None,
                "recheck_by": item.body["review"].get("recheck_by"),
            })
        return report
