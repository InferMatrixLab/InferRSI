"""Validate reviewed Record items within one source snapshot, before any ranking or delivery."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime

from .conditions import CONDITION_FIELDS, _comparable_value
from .json import stable_json
from .record_scope import ScopeReview, scope_review, validate_scope

Key = tuple[str, str]
_ID = r"[a-z0-9][a-z0-9._-]*"
_USES = ("observation", "mechanism", "effect", "quality", "procedure")
_STATES = ("active", "disputed", "withdrawn", "superseded")


@dataclass(frozen=True)
class RecordItem:
    """A stable key selects a source pointer only in the snapshot that produced this index."""

    key: Key
    pointer: str
    body: dict
    conditions: tuple[dict, ...]
    requires: tuple[Key, ...]
    replacement: Key | None
    revision: str
    scope: ScopeReview | None = None

    @property
    def state(self) -> str:
        return self.body["review"]["state"]

    @property
    def is_claim(self) -> bool:
        return self.pointer.startswith("/claims/")


def _text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _id(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(_ID, value))


def _edge(value, owner: str) -> Key:
    if (not isinstance(value, dict) or value.keys() != {"ref", "id"}
            or not isinstance(value["ref"], str)
            or not re.fullmatch("package:" + _ID, value["ref"]) or not _id(value["id"])):
        raise ValueError(f"{owner}: expected an explicit Record edge with ref and id")
    return value["ref"], value["id"]


def _utc(value, field: str, owner: str) -> datetime:
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value):
        try:
            return datetime.fromisoformat(value[:-1] + "+00:00")
        except ValueError:
            pass
    raise ValueError(f"{owner}: {field} requires a UTC timestamp (YYYY-MM-DDTHH:MM:SSZ)")


def _review(review, use: str | None, owner: str) -> Key | None:
    if (not isinstance(review, dict) or review.get("state") not in _STATES
            or not _text(review.get("reason"))
            or not isinstance(review.get("revisit_when"), list) or not review["revisit_when"]
            or not all(map(_text, review["revisit_when"]))):
        raise ValueError(f"{owner}: expected review state, reason and revisit_when events")
    checked = _utc(review.get("checked_through"), "checked_through", owner)
    if "evidence" in review and review["evidence"] not in ("source", "measurement"):
        raise ValueError(f"{owner}: review.evidence must be source or measurement")
    sensitive = review.get("time_sensitive", False)
    if not isinstance(sensitive, bool):
        raise ValueError(f"{owner}: time_sensitive must be boolean")
    if use in ("effect", "quality") or sensitive or "recheck_by" in review:
        if _utc(review.get("recheck_by"), "recheck_by", owner) <= checked:
            raise ValueError(f"{owner}: recheck_by must follow checked_through")
    if review["state"] == "superseded":
        return _edge(review.get("replaced_by"), owner)
    if "replaced_by" in review:
        raise ValueError(f"{owner}: only superseded items may declare replaced_by")
    return None


def _when(value, owner: str) -> dict:
    if not isinstance(value, dict) or value.keys() - set(CONDITION_FIELDS):
        raise ValueError(f"{owner}: expected documented when fields")
    for field, constraint in value.items():
        values = constraint if isinstance(constraint, list) else [constraint]
        if not values or not all(map(_text, values)):
            raise ValueError(f"{owner}: invalid when.{field}")
    return value


def _check_intersection(conditions: Iterable[dict], owner: str) -> None:
    # Natural language and version ranges are unknown, never proof of disjointness.
    remaining: dict[str, set[str]] = {}
    for clause in conditions:
        for field, constraint in clause.items():
            values = constraint if isinstance(constraint, list) else [constraint]
            if all(_comparable_value(field, v) for v in values):
                literals = {v.casefold() for v in values}
                remaining.setdefault(field, literals).intersection_update(literals)
                if not remaining[field]:
                    raise ValueError(f"{owner}: disjoint when.{field}")


def _digest(value) -> str:
    return "sha256:" + hashlib.sha256(stable_json(value)).hexdigest()


def _items(record: dict) -> Iterable[RecordItem]:
    if not _id(record["id"]):
        raise ValueError(f"Invalid Record id: {record['id']}")
    ref = "package:" + record["id"]
    sources = {}
    for source in record["sources"]:
        name = source.get("id")
        if not _id(name) or name in sources or not _text(source.get("locator")):
            raise ValueError(f"{ref}: expected unique source id and locator")
        sources[name] = source
    reviewed = scope_review(record)
    if reviewed:
        _utc(reviewed.rechecked_at, "scope_review.rechecked_at", ref)
    scope = (_when(record.get("when"), ref),)
    if record["backend"] != "common":
        scope += ({"backend": record["backend"]},)
    for group in ("claims", "recommendations"):
        rows = record.get(group, [])
        if not isinstance(rows, list):
            raise ValueError(f"{ref}: {group} must be an array")
        for pos, body in enumerate(rows):
            pointer = f"/{group}/{pos}"
            if not isinstance(body, dict) or not _id(body.get("id")):
                raise ValueError(f"{ref}{pointer}: expected a stable item id")
            owner = f"{ref}#{body['id']}"
            requires = ()
            use = None
            if group == "claims":
                use = body.get("use")
                if (use not in _USES or not _text(body.get("kind"))
                        or not _text(body.get("description")) or "requires" in body):
                    raise ValueError(f"{owner}: invalid claim kind, description or use")
            else:
                if (not _text(body.get("text")) or not isinstance(body.get("requires"), list)
                        or "use" in body):
                    raise ValueError(f"{owner}: expected action text and explicit requires")
                requires = tuple(_edge(edge, owner) for edge in body["requires"])
                if len(set(requires)) != len(requires):
                    raise ValueError(f"{owner}: duplicate requires")
            refs = body.get("evidence_refs", [])
            if (not isinstance(refs, list) or (not refs and not requires)
                    or not all(_id(k) and k in sources for k in refs)
                    or len(set(refs)) != len(refs)):
                raise ValueError(f"{owner}: invalid or missing evidence_refs")
            replacement = _review(body.get("review"), use, owner)
            conditions = (*scope, _when(body.get("when"), owner))
            _check_intersection(conditions, owner)
            material = [ref, group, body, conditions, [sources[k] for k in refs],
                        record["verification"]]
            if reviewed:
                validate_scope(owner, body, conditions, sources)
                if reviewed.rechecked_at < body["review"]["checked_through"]:
                    raise ValueError(f"{owner}: scope recheck predates item review")
                material.extend((record["scope_review"], reviewed.cells))
            elif body.keys() & {"unrestricted", "analogue_on", "requires_exception"}:
                raise ValueError(f"{owner}: applicability fields require scope_review")
            yield RecordItem((ref, body["id"]), pointer, body, conditions, requires,
                             replacement, _digest(material), reviewed)


def _validate_edges(item: RecordItem, index: Mapping[Key, RecordItem]) -> None:
    if item.replacement:
        target = index.get(item.replacement)
        if (target is None or target.is_claim != item.is_claim
                or target.state not in ("active", "disputed")):
            raise ValueError(f"{item.key}: invalid one-hop replacement {item.replacement}")
    conditions = list(item.conditions)
    for key in item.requires:
        claim = index.get(key)
        if claim is None or not claim.is_claim:
            raise ValueError(f"{item.key}: requires unresolved claim {key}")
        if item.state == "active":
            if claim.state in ("withdrawn", "superseded"):
                raise ValueError(f"{item.key}: requires retired claim {key}")
            conditions.extend(claim.conditions)
    if item.requires and item.state == "active":
        _check_intersection(conditions, f"{item.key} requires {item.requires}")


def index_records(records: Iterable[dict]) -> dict[Key, RecordItem]:
    """Join only qualified keys from the complete set. Legacy records supply no item IDs."""
    seen = set()
    index = {}
    for record in records:
        if record["id"] in seen:
            raise ValueError(f"Duplicate knowledge ID: {record['id']}")
        seen.add(record["id"])
        if record["schema_version"] == 1:
            continue
        for item in _items(record):
            if item.key in index:
                raise ValueError(f"Duplicate Record item: {item.key}")
            index[item.key] = item
    for item in index.values():
        _validate_edges(item, index)
    return index


def binding_revision(action: RecordItem, index: Mapping[Key, RecordItem]) -> str:
    """Bind a review to the selected claims, independent of array order and unrelated edits."""
    return _digest([(key, index[key].revision) for key in sorted(action.requires)])


def _applicability(item: RecordItem) -> tuple:
    return (item.conditions, item.body.get("unrestricted"), item.body.get("analogue_on"),
            item.scope.cells if item.scope else ())


def _check_recheck(
    old: RecordItem, new: RecordItem,
    previous: Mapping[Key, RecordItem], current: Mapping[Key, RecordItem],
) -> None:
    if old.scope and not new.scope:
        raise ValueError(f"{new.key}: cannot remove scope_review")
    if not new.scope:
        return
    dependencies = set(old.requires) & set(new.requires)
    if (_applicability(old) == _applicability(new)
            and all(_applicability(previous[k]) == _applicability(current[k])
                    for k in dependencies)):
        return
    when = old.scope.rechecked_at if old.scope else old.body["review"]["checked_through"]
    if new.scope.rechecked_at <= when or (old.scope and old.scope.reason == new.scope.reason):
        raise ValueError(f"{new.key}: scope change requires a fresh recheck and reason")


def validate_transition(
    previous: Mapping[Key, RecordItem], current: Mapping[Key, RecordItem],
) -> None:
    """For the base-to-candidate check only. Rebuilding one generation needs no history."""
    for key, old in previous.items():
        new = current.get(key)
        if not new:
            continue
        if old.is_claim != new.is_claim:
            raise ValueError(f"{key}: cannot reuse an item id for another type")
        _check_recheck(old, new, previous, current)
        if old.is_claim or new.state != "active":
            continue
        lost = set(old.requires) - set(new.requires)
        changed = {k for k in set(old.requires) & set(new.requires)
                   if previous[k].body["use"] != current[k].body["use"]}
        if lost or changed:
            review = new.body["review"]
            if (not new.requires or review.get("binding_revision") != binding_revision(new, current)
                    or review["reason"] == old.body["review"]["reason"]):
                raise ValueError(f"{key}: unreviewed dependency change {sorted(lost | changed)}")
