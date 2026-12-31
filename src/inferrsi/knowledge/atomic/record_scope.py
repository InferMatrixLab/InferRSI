"""Source review and item applicability for newly authored Records."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .conditions import CONDITION_FIELDS, _comparable_value

RESOURCES = {"1": "Accelerator", "2": "RAM/Host", "3": "SSD", "4": "Network", "5": "OS"}
STAGES = ("Observe", "Profile", "Diagnose", "Configure", "Optimize", "Verify")
Cell = tuple[str, str]


def record_cells(value: object) -> tuple[Cell, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("Record coordinates require a nonempty list of SearchSpace cells")
    result = []
    for pair in value:
        if (not isinstance(pair, list) or len(pair) != 2
                or pair[0] not in RESOURCES.values() or pair[1] not in STAGES
                or tuple(pair) in result):
            raise ValueError(f"Invalid or duplicate Record cell: {pair}")
        result.append((pair[0], pair[1]))
    return tuple(result)


def _reason(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class ScopeReview:
    cells: tuple[Cell, ...]
    rechecked_at: str
    reason: str


def scope_review(record: dict) -> ScopeReview | None:
    owner = record["id"]
    if "scope_review" not in record and "searchspace" not in record:
        return None
    review = record.get("scope_review")
    if (not isinstance(review, dict) or review.keys() != {"decision", "reason", "rechecked_at"}
            or review.get("decision") != "confirmed"
            or not _reason(review.get("reason")) or not _reason(review.get("rechecked_at"))):
        raise ValueError(f"{owner}: expected confirmed scope_review, reason and rechecked_at")
    for source in record["sources"]:
        if not source.get("content_sha256"):
            raise ValueError(f"{owner}: source recheck requires content_sha256")
        # The envelope validates ISO source dates and digest syntax.
        checked = source.get("rechecked_at")
        if (not _reason(checked) or checked < source.get("accessed_at", "")
                or checked > review["rechecked_at"][:10]):
            raise ValueError(f"{owner}: invalid source rechecked_at")
    if not record.get("claims") and not record.get("recommendations"):
        raise ValueError(f"{owner}: expected reviewable items")
    return ScopeReview(record_cells(record.get("searchspace")), review["rechecked_at"],
                       review["reason"])


def validate_scope(owner: str, body: dict, conditions: Iterable[dict], sources: dict) -> None:
    if "rechecked_at" in body["review"]:
        raise ValueError(f"{owner}: put rechecked_at on the source and scope_review")
    fields = {k for clause in conditions for k in clause}
    exempt = body.get("unrestricted", {})
    if (not isinstance(exempt, dict) or exempt.keys() - set(CONDITION_FIELDS)
            or fields.intersection(exempt) or not all(map(_reason, exempt.values()))):
        raise ValueError(f"{owner}: justify unrestricted dimensions without overriding when")
    missing = {"backend", "model", "engine"} - fields - exempt.keys()
    if missing:
        raise ValueError(f"{owner}: missing when or unrestricted reason for {sorted(missing)}")
    for clause in conditions:
        for name, constraint in clause.items():
            values = constraint if isinstance(constraint, list) else [constraint]
            if not all(_comparable_value(name, v) for v in values):
                raise ValueError(f"{owner}: expected explicit when.{name}")
    use = body.get("use", "action")
    if "analogue_on" in body and (
        body["analogue_on"] != ["model"] or "model" not in fields
        or use not in ("mechanism", "procedure", "action")
    ):
        raise ValueError(f"{owner}: analogue_on only permits a bounded model comparison")
    if use != "action" and "requires_exception" in body:
        raise ValueError(f"{owner}: only actions may have a requires_exception")
    if use == "action":
        for field in ("anchor", "acceptance"):
            if not _reason(body.get(field)):
                raise ValueError(f"{owner}: missing {field}")
        if body["requires"]:
            if "requires_exception" in body:
                raise ValueError(f"{owner}: requires_exception conflicts with requires")
        elif not _reason(body.get("requires_exception")):
            raise ValueError(f"{owner}: empty requires needs a justified requires_exception")
    refs = body.get("evidence_refs")
    if not refs:
        raise ValueError(f"{owner}: missing evidence_refs")
    evidence = body["review"].get("evidence")
    if use in ("effect", "quality"):
        if (evidence != "measurement" or "workload" not in fields
                or not all(sources[key].get("trial") for key in refs)):
            raise ValueError(f"{owner}: expected workload and bound measurement trial")
    elif evidence != "source":
        raise ValueError(f"{owner}: expected source evidence for {use}")
