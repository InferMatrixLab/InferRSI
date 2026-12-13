"""Per-item decisions over one verified Record snapshot. No I/O, clock or review updates."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

from .conditions import CONDITION_FIELDS, compare_conditions
from .record_contract import Key, RecordItem

POLICY_VERSION = 1
_PURPOSES = ("observation", "mechanism", "effect", "quality", "procedure", "action")


@dataclass(frozen=True)
class AuthorizedSnapshot:
    """Reader input after checking the generation, pin revisions and read permissions.

    Omit inaccessible items entirely. The evidence sets contain item revisions in
    this snapshot, derived from reviewed sources. A verified citation alone cannot
    establish a current measurement. No caller-supplied trust or clock is persisted.
    """

    generation: str
    items: Mapping[Key, RecordItem]
    verified: frozenset[str]
    measured: frozenset[str] = frozenset()
    unscoped_limits: frozenset[Key] = frozenset()


@dataclass(frozen=True)
class Decision:
    """Internal verdict. Only a deliver verdict may select text for a decision view."""

    key: Key
    disposition: Literal["deliver", "warn", "withhold"]
    reasons: tuple[str, ...] = ()
    checked_through: str | None = None
    recheck_by: str | None = None


def _scope(item: RecordItem, target: dict) -> list[str]:
    reasons = []
    for clause in item.conditions:
        # Compare every declared requirement, even if the query omitted it.
        actual = {field: target.get(field) for field in CONDITION_FIELDS if field in clause}
        for field in compare_conditions(clause, actual)["comparisons"]:
            if field["result"] != "match":
                reasons.append(f"{field['result']}.{field['field']}")
    return reasons


def _instant(value: str) -> datetime:
    # The Record decoder already enforces whole-second UTC instants.
    return datetime.fromisoformat(value[:-1] + "+00:00")


def evaluate(
    snapshot: AuthorizedSnapshot,
    key: Key,
    target: dict,
    purpose: str,
    as_of: datetime | None,
    *,
    policy_version: int = POLICY_VERSION,
) -> Decision | None:
    """Select one item by stable key. A missing or inaccessible input leaves no trace.

    A historical observation describes its source conditions only. An action always
    checks every prerequisite against the target, including observation prerequisites.
    The caller supplies the delivery time again on every read.
    """
    if type(policy_version) is not int or policy_version != POLICY_VERSION:
        raise ValueError("Unsupported Record decision policy")
    if purpose not in _PURPOSES:
        raise ValueError("Unknown Record purpose")
    if not isinstance(target, dict) or target.keys() - set(CONDITION_FIELDS):
        raise ValueError("Target must use documented condition fields")

    item = snapshot.items.get(key)
    if item is None:
        return None
    inputs = [item]
    for dependency in item.requires:
        claim = snapshot.items.get(dependency)
        if claim is None:
            return None
        inputs.append(claim)

    if (item.body["use"] if item.is_claim else "action") != purpose:
        return Decision(key, "withhold", ("purpose",))
    if item.state in ("superseded", "withdrawn"):
        return Decision(key, "withhold", (item.state,))

    historical = purpose == "observation"
    now = (as_of.astimezone(timezone.utc)
           if as_of is not None and as_of.utcoffset() is not None else None)
    reasons = []
    deadlines = []
    checked = []
    for source in inputs:
        review = source.body["review"]
        if source.state != "active":
            reasons.append("disputed" if source.state == "disputed" else "retired_basis")
            continue
        if source.key in snapshot.unscoped_limits:
            reasons.append("unscoped_limits")
        if source.body.get("evidence_refs") and source.revision not in snapshot.verified:
            reasons.append("unverified_source")
        checked.append(review["checked_through"])
        if historical:
            continue
        if now is None:
            reasons.append("unknown_time")
        elif now < _instant(review["checked_through"]):
            reasons.append("before_review")
        if "recheck_by" in review:
            deadlines.append(review["recheck_by"])
            if now is not None and now >= _instant(review["recheck_by"]):
                reasons.append("expired")
        if source.body.get("use") in ("effect", "quality"):
            if source.revision not in snapshot.measured:
                reasons.append("missing_measurement")
            # A target's extra constraints must be supported by the measurement
            # itself. An action (or a sibling claim) cannot supply missing scope.
            declared = {field for clause in source.conditions for field in clause}
            if not declared - {"backend"}:
                reasons.append("unknown_scope")
            else:
                reasons.extend(f"unknown.{field}" for field in CONDITION_FIELDS
                               if field in target and field not in declared)
        reasons.extend(_scope(source, target))

    if reasons:
        return Decision(key, "warn", tuple(dict.fromkeys(reasons)))
    return Decision(key, "deliver", ("historical_only",) if historical else (),
                    min(checked), min(deadlines, default=None))


@dataclass(frozen=True)
class Selection:
    """Only visible claims or actions enter a result. Warnings never take a slot."""

    records: Mapping[str, tuple[Decision, ...]]
    warnings: tuple[Decision, ...]
    scanned: int


def select_ranked(
    snapshot: AuthorizedSnapshot,
    ranked_refs: Iterable[str],
    target: dict,
    purpose: str,
    as_of: datetime | None,
    *,
    limit: int,
) -> Selection:
    """Scan an already authorized ranking, without restricting the dependency index.

    Each Record can supply several items but uses at most one result slot.
    Count authorized candidates scanned, including those withheld for this
    purpose or time. Inaccessible Records and prerequisites stay invisible.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    keys: dict[str, list[Key]] = {}
    for key in snapshot.items:
        keys.setdefault(key[0], []).append(key)
    selected = {}
    warnings = []
    scanned = 0
    for ref in ranked_refs:
        visible = []
        for key in keys.get(ref, ()):
            decision = evaluate(snapshot, key, target, purpose, as_of)
            if decision is not None:
                visible.append(decision)
        if not visible:
            continue
        scanned += 1
        warnings.extend(d for d in visible if d.disposition == "warn")
        deliver = tuple(d for d in visible if d.disposition == "deliver")
        if purpose in ("effect", "quality") and not any(
            d.disposition != "withhold" for d in visible
        ):
            # A measurement of a different scope may explain a search match.
            # State the missing proof, never put the old number in the preview.
            observation = next((
                d for d in visible
                if d.reasons == ("purpose",) and snapshot.items[d.key].state == "active"
                and snapshot.items[d.key].body.get("use") == "observation"
            ), None)
            if observation:
                warnings.append(Decision(observation.key, "warn", ("missing_measurement",)))
        if deliver:
            selected[ref] = deliver
            if len(selected) == limit:
                break
    return Selection(selected, tuple(warnings), scanned)
