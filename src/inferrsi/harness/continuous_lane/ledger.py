"""Append-only Continuous Lane ledger (JSONL + HEAD pointer)."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


TicketStatus = Literal[
    "issued",
    "editing",
    "measuring",
    "done",
    "failed",
    "merged",
    "rejected",
]


@dataclass
class Ticket:
    ticket_id: str
    lane_id: str
    parent_head: str
    budget_spent: int
    status: TicketStatus = "issued"
    work_tree: str | None = None
    metric: float | None = None
    delta_pct: float | None = None
    result: str | None = None
    batch_id: str | None = None
    error: str | None = None
    issued_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Ledger:
    """Thread-safe ledger under campaign_dir/{ledger.jsonl,head.json,tickets/}."""

    def __init__(self, campaign_dir: Path) -> None:
        self.campaign_dir = campaign_dir
        self.campaign_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = campaign_dir / "ledger.jsonl"
        self.head_path = campaign_dir / "head.json"
        self.tickets_dir = campaign_dir / "tickets"
        self.tickets_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._tickets: dict[str, Ticket] = {}
        self._seq = 0
        self._load()

    def _load(self) -> None:
        if not self.ledger_path.exists():
            return
        for line in self.ledger_path.read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("type") == "ticket_upsert":
                ticket = Ticket(**event["ticket"])
                self._tickets[ticket.ticket_id] = ticket
                try:
                    n = int(ticket.ticket_id.split("-")[-1])
                    self._seq = max(self._seq, n)
                except ValueError:
                    pass

    def _append(self, event: dict[str, Any]) -> None:
        event = {**event, "ts": time.time()}
        with self.ledger_path.open("a") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    def read_head(self) -> dict[str, Any]:
        with self._lock:
            if not self.head_path.exists():
                raise FileNotFoundError(f"HEAD missing: {self.head_path}")
            return json.loads(self.head_path.read_text())

    def write_head(self, digest: str, tree: Path, gen: int, note: str = "") -> dict[str, Any]:
        with self._lock:
            payload = {
                "digest": digest,
                "tree": str(tree.resolve()),
                "gen": gen,
                "note": note,
                "updated_at": time.time(),
            }
            self.head_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            self._append({"type": "head", **payload})
            return payload

    def next_ticket_id(self, lane_id: str) -> str:
        with self._lock:
            self._seq += 1
            return f"{lane_id}-t{self._seq:04d}"

    def upsert_ticket(self, ticket: Ticket) -> Ticket:
        with self._lock:
            ticket.updated_at = time.time()
            self._tickets[ticket.ticket_id] = ticket
            path = self.tickets_dir / f"{ticket.ticket_id}.json"
            path.write_text(json.dumps(ticket.to_dict(), indent=2, sort_keys=True) + "\n")
            self._append({"type": "ticket_upsert", "ticket": ticket.to_dict()})
            return ticket

    def get_ticket(self, ticket_id: str) -> Ticket | None:
        with self._lock:
            return self._tickets.get(ticket_id)

    def tickets(self) -> list[Ticket]:
        with self._lock:
            return list(self._tickets.values())

    def done_unmerged(self) -> list[Ticket]:
        with self._lock:
            return [
                t
                for t in self._tickets.values()
                if t.status == "done" and t.result == "better" and t.batch_id is None
            ]
