"""Synchronous replay for two independent fixture roots and one ordered input stream.

Synthetic contract data, not a hardware result.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

from ...executor.stream_pool.local import deliveries
from ...records.service_io import no_fingerprints
from ...records.stream_pool.receipts import (
    Operation,
    Receipts,
    Selection,
    content,
    identifier,
    sequence,
)


@dataclass
class Slot:
    slot_generation: int
    root: str
    released: bool = False
    pending: Operation | None = None
    best: Operation | None = None
    eligible: bool | None = None
    cleaned: bool = False
    cleanup_seq: int = 0

    def blocked(self, generation: int) -> str | None:
        if self.released or self.slot_generation != generation:
            return "stale"
        if self.pending is not None:
            return "busy"
        return None

    def complete(self, event: dict) -> str:
        """Join the two independent receipts before changing availability or best."""
        if event["event_kind"] == "quality":
            if self.eligible is not None:
                return "conflict"
            assessment = event["assessment"]
            self.eligible = (
                assessment.get("verdict") == "PASS"
                and assessment.get("eligible") is True
                and assessment.get("reason") != "performance_reference_refreshed"
            )
        else:
            if event["stage_seq"] < self.cleanup_seq:
                return "archived"
            self.cleanup_seq = event["stage_seq"]
            self.cleaned = event["cleanup_verified"]
        if self.eligible is None or not self.cleaned:
            return "recorded"
        if self.eligible:
            self.best = self.pending
        self.pending = None
        self.eligible = None
        self.cleaned = False
        self.cleanup_seq = 0
        return "settled"


class _Pool:
    """Reconstruct the projection exclusively from the ordered fixture history."""

    def __init__(self, pool_id: str, slots: list):
        self.pool_id = pool_id
        self.roots: set[Path] = set()
        self.slots = {identifier(slot, "slot_id"): self._allocate(slot) for slot in slots}
        if len(slots) != 2 or len(self.slots) != 2:
            raise ValueError("Expected two distinct slots")
        self.reservations: dict[str, tuple[Operation, str]] = {}
        self.attempts: set[str] = set()
        self.receipts = Receipts()
        self.settled: list[str] = []
        self.selections: dict[str, Selection] = {}

    def _allocate(self, binding: dict) -> Slot:
        """Keep every admitted root exclusive, including after its generation retires."""
        root = Path(identifier(binding, "root"))
        if any(root.is_relative_to(old) or old.is_relative_to(root) for old in self.roots):
            raise ValueError("Each slot generation requires an independent fixture root")
        self.roots.add(root)
        return Slot(sequence(binding, "slot_generation"), str(root))

    def apply(self, event: dict) -> str:
        kind = event["event_kind"]
        slot = self.slots.get(event["slot_id"])
        if event["pool_id"] != self.pool_id or slot is None:
            return "unbound"
        if kind in ("quality", "cleanup"):
            return self._receive(slot, event)
        if kind == "final":
            return self._final(slot, event)
        if kind == "bind":
            if not slot.released:
                return "busy"
            if event["slot_generation"] <= slot.slot_generation:
                return "stale"
            self.slots[event["slot_id"]] = self._allocate(event)
            return "bound"
        if kind == "reserve":
            return self._reserve(slot, event)
        if kind not in ("release", "select_final"):
            raise ValueError(f"Unknown stream pool event kind: {kind}")
        if blocked := slot.blocked(event["slot_generation"]):
            return blocked
        if kind == "release":
            slot.released = True
            return "released"
        selection_id = identifier(event, "selection_id")
        if selection_id in self.selections:
            return "conflict"
        if slot.best is None:
            return "no_candidate"
        self.selections[selection_id] = Selection(slot.best, identifier(event, "final_protocol"))
        return "selected"

    def _reserve(self, slot: Slot, event: dict) -> str:
        operation = Operation.from_event(event)
        previous = self.reservations.get(operation.operation_id)
        if previous is not None:
            return "duplicate" if previous[1] == content(event) else "conflict"
        if blocked := slot.blocked(operation.slot_generation):
            return blocked
        if operation.attempt_id in self.attempts:
            return "conflict"
        self.reservations[operation.operation_id] = (operation, content(event))
        self.attempts.add(operation.attempt_id)
        slot.pending = operation
        return "reserved"

    def _receive(self, slot: Slot, event: dict) -> str:
        operation = Operation.from_event(event)
        stage_seq = sequence(event, "stage_seq")
        stage = (operation, event["event_kind"], stage_seq)
        reservation = self.reservations.get(operation.operation_id)
        bound = reservation is not None and reservation[0] == operation
        status = self.receipts.accept(event, stage, bound=bound)
        if status:
            # Contradictory observations at the current sequence require a newer confirmation.
            if (
                status == "conflict" and operation == slot.pending
                and event["event_kind"] == "cleanup" and stage_seq == slot.cleanup_seq
                and not event["cleanup_verified"]
            ):
                slot.cleaned = False
            return status
        # Preserve a late receipt in the journal under its original binding.
        if operation != slot.pending:
            return "archived"
        status = slot.complete(event)
        if status == "settled":
            self.settled.append(operation.operation_id)
        return status

    def _final(self, slot: Slot, event: dict) -> str:
        """Check identity only. A mismatch retains the actual execution for audit."""
        selection_id = identifier(event, "selection_id")
        attempt = identifier(event, "attempt_id")
        revision = identifier(event, "candidate_revision")
        protocol = identifier(event, "final_protocol")
        status = self.receipts.accept(
            event, ("final", selection_id), bound=selection_id in self.selections,
        )
        if status:
            return status
        selection = self.selections[selection_id]
        if attempt in self.attempts:
            return "conflict"
        self.attempts.add(attempt)
        if (
            slot.blocked(event["slot_generation"]) or slot.best != selection.source
            or event["slot_generation"] != selection.source.slot_generation
            or revision != selection.source.source_revision
            or protocol != selection.final_protocol
        ):
            return "reselect"
        return "matched"


def replay(script: dict) -> dict:
    """Project a validated script without accessing any native session state."""
    pool = _Pool(identifier(script, "pool_id"), script["slots"])
    outcomes = [pool.apply(event) for event in deliveries(pool.pool_id, script.get("events"))]
    report = {
        "notice": "Synthetic contract data, not a hardware result",
        "pool_id": pool.pool_id,
        "outcomes": outcomes,
        "settled": pool.settled,
        "slots": {name: asdict(slot) for name, slot in pool.slots.items()},
        "selections": {name: item.reference() for name, item in pool.selections.items()},
    }
    no_fingerprints(report)
    return report
