"""Continuous Lane campaign runtime (flowchart steps 01–12).

Unlike sync parallel_round, lanes keep taking tickets while others measure;
merge is a drain of the better-queue with one stacked measure, not a barrier.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .ledger import Ledger, Ticket
from .merge import BatchMember, drain_batch
from .trees import fork_tree, tree_digest


EditFn = Callable[[Path, str, list[str], dict[str, Any]], None]
MeasureFn = Callable[[Path], float]


@dataclass
class LaneSpec:
    lane_id: str
    globs: list[str]
    edit: EditFn
    edit_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignConfig:
    campaign_dir: Path
    seed_tree: Path
    lanes: list[LaneSpec]
    measure: MeasureFn
    budget_total: int = 12
    improvement_threshold_pct: float = 1.0
    max_inflight: int | None = None
    drain_when_idle_s: float = 0.05
    seed_metric: float | None = None
    # Flowchart default = batch (M1 shape). Contract M0 = max_batch_size=1.
    max_batch_size: int = 8
    remasure_stale: bool = True


class ContinuousLaneCampaign:
    """Owns HEAD, dispatcher, tickets, per-lane workers, and merge drain."""

    def __init__(self, config: CampaignConfig) -> None:
        self.config = config
        self.campaign_dir = config.campaign_dir.resolve()
        self.work_root = self.campaign_dir / "work"
        self.heads_root = self.campaign_dir / "heads"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.heads_root.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.campaign_dir)
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._budget_spent = 0
        self._stop = False
        self._batch_seq = 0
        self._pending_better: list[BatchMember] = []
        self._inflight: dict[str, Future] = {}
        self._head_metric: float = 0.0
        self._events: list[dict[str, Any]] = []
        self.max_inflight = config.max_inflight or len(config.lanes)

    # --- step 01: HEAD -------------------------------------------------
    def bootstrap(self) -> dict[str, Any]:
        seed = self.config.seed_tree.resolve()
        if not seed.is_dir():
            raise FileNotFoundError(seed)
        head0 = self.heads_root / "head_0000"
        fork_tree(seed, head0)
        digest = tree_digest(head0)
        metric = (
            float(self.config.seed_metric)
            if self.config.seed_metric is not None
            else float(self.config.measure(head0))
        )
        self._head_metric = metric
        head = self.ledger.write_head(digest, head0, gen=0, note="seed")
        self._event("bootstrap", digest=digest, metric=metric, tree=str(head0))
        (self.campaign_dir / "config.json").write_text(
            json.dumps(
                {
                    "budget_total": self.config.budget_total,
                    "improvement_threshold_pct": self.config.improvement_threshold_pct,
                    "lanes": [
                        {"lane_id": l.lane_id, "globs": l.globs} for l in self.config.lanes
                    ],
                    "seed_tree": str(seed),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return {**head, "metric": metric}

    def _event(self, kind: str, **payload: Any) -> None:
        row = {"kind": kind, "ts": time.time(), **payload}
        self._events.append(row)
        path = self.campaign_dir / "events.jsonl"
        with path.open("a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    # --- steps 02–04: dispatcher / ticket / budget ---------------------
    def _can_issue(self) -> bool:
        if self._stop:
            return False
        if self._budget_spent >= self.config.budget_total:
            return False
        if len(self._inflight) >= self.max_inflight:
            return False
        return True

    def _issue_ticket(self, lane: LaneSpec) -> Ticket | None:
        with self._cond:
            if not self._can_issue():
                return None
            head = self.ledger.read_head()
            self._budget_spent += 1
            spent = self._budget_spent
            ticket_id = self.ledger.next_ticket_id(lane.lane_id)
            work = self.work_root / ticket_id
            ticket = Ticket(
                ticket_id=ticket_id,
                lane_id=lane.lane_id,
                parent_head=head["digest"],
                budget_spent=spent,
                status="issued",
                work_tree=str(work),
            )
            self.ledger.upsert_ticket(ticket)
            self._event(
                "ticket_issued",
                ticket_id=ticket_id,
                lane_id=lane.lane_id,
                parent_head=head["digest"],
                budget_spent=spent,
            )
            return ticket

    # --- steps 05–08: fork / edit / measure / lane result --------------
    def _run_ticket(self, lane: LaneSpec, ticket: Ticket) -> None:
        try:
            head = self.ledger.read_head()
            head_tree = Path(head["tree"])
            work = Path(ticket.work_tree or self.work_root / ticket.ticket_id)
            # step 05 fork
            fork_tree(head_tree, work)
            ticket.status = "editing"
            self.ledger.upsert_ticket(ticket)
            self._event("fork", ticket_id=ticket.ticket_id, work=str(work))

            # step 06 edit (lane-owned globs only; edit fn is responsible)
            lane.edit(work, lane.lane_id, lane.globs, lane.edit_kwargs)
            ticket.status = "measuring"
            self.ledger.upsert_ticket(ticket)
            self._event("edit_done", ticket_id=ticket.ticket_id)

            # step 07 measure (per-ticket; no wait for other lanes)
            with self._lock:
                baseline = self._head_metric
            metric = float(self.config.measure(work))
            if baseline == 0:
                delta = 0.0 if metric == 0 else float("-inf")
            else:
                delta = (metric - baseline) / abs(baseline) * 100.0
            better = delta <= -abs(self.config.improvement_threshold_pct)
            ticket.metric = metric
            ticket.delta_pct = delta
            ticket.result = "better" if better else "not_better"
            ticket.status = "done"
            self.ledger.upsert_ticket(ticket)
            self._event(
                "lane_result",
                ticket_id=ticket.ticket_id,
                metric=metric,
                delta_pct=delta,
                result=ticket.result,
            )

            # step 08 enqueue better for batch drain (not a barrier)
            if better:
                member = BatchMember(
                    ticket_id=ticket.ticket_id,
                    lane_id=lane.lane_id,
                    globs=list(lane.globs),
                    work_tree=work,
                    metric=metric,
                    parent_head=ticket.parent_head,
                )
                with self._cond:
                    self._pending_better.append(member)
                    self._cond.notify_all()
        except Exception as exc:  # noqa: BLE001 — surface into ticket
            ticket.status = "failed"
            ticket.error = f"{exc}\n{traceback.format_exc()}"
            ticket.result = "failed"
            self.ledger.upsert_ticket(ticket)
            self._event("ticket_failed", ticket_id=ticket.ticket_id, error=str(exc))
        finally:
            with self._cond:
                self._inflight.pop(ticket.ticket_id, None)
                self._cond.notify_all()

    # --- steps 09–11: drain / stack+once / merge HEAD ------------------
    def _try_drain(self) -> bool:
        with self._cond:
            if not self._pending_better:
                return False
            # Prefer draining when no inflight, or when queue has >=1 and idle
            members = list(self._pending_better)
            self._pending_better.clear()
            head = self.ledger.read_head()
            head_metric = self._head_metric
            self._batch_seq += 1
            batch_id = f"b{self._batch_seq:04d}"

        outcome, deferred = drain_batch(
            batch_id=batch_id,
            head_tree=Path(head["tree"]),
            head_digest=head["digest"],
            head_metric=head_metric,
            members=members,
            work_root=self.work_root,
            measure=self.config.measure,
            improvement_threshold_pct=self.config.improvement_threshold_pct,
            max_batch_size=self.config.max_batch_size,
            remasure_stale=self.config.remasure_stale,
        )
        self._event(
            "batch_drain",
            batch_id=batch_id,
            members=outcome.members,
            promoted=outcome.promoted,
            reason=outcome.reason,
            stacked_metric=outcome.stacked_metric,
            stacked_delta_pct=outcome.stacked_delta_pct,
            conflicts=outcome.conflicts,
        )

        with self._cond:
            # re-queue only overlap-deferred fresh tickets (never stale)
            self._pending_better.extend(deferred)
            for tid in outcome.members:
                ticket = self.ledger.get_ticket(tid)
                if ticket is None:
                    continue
                ticket.batch_id = batch_id
                if outcome.promoted:
                    ticket.status = "merged"
                else:
                    ticket.status = "rejected"
                    if outcome.reason.startswith("conflict"):
                        ticket.result = outcome.reason
                self.ledger.upsert_ticket(ticket)
            for tid in outcome.stale_rejected or []:
                ticket = self.ledger.get_ticket(tid)
                if ticket is None:
                    continue
                ticket.batch_id = batch_id
                ticket.status = "rejected"
                ticket.result = "stale_parent"
                self.ledger.upsert_ticket(ticket)

            # Durable commit point: merge receipt first; HEAD is derived from it.
            receipt = {
                "merge_seq": batch_id,
                "target_head_digest": head["digest"],
                "members": outcome.members,
                "stale_rejected": outcome.stale_rejected or [],
                "stacked_metric": outcome.stacked_metric,
                "stacked_delta_pct": outcome.stacked_delta_pct,
                "conflicts": outcome.conflicts,
                "close_metric_source": "stack_measure",
                "verdict": "promote" if outcome.promoted else "discard_members",
                "new_head_digest": outcome.new_head_digest if outcome.promoted else None,
                "reason": outcome.reason,
            }
            receipt_path = self.campaign_dir / "merges" / f"{batch_id}.json"
            receipt_path.parent.mkdir(parents=True, exist_ok=True)
            receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
            self._event("merge_receipt", **receipt)

            if outcome.promoted and outcome.stacked_tree is not None and outcome.new_head_digest:
                gen = int(head["gen"]) + 1
                dest = self.heads_root / f"head_{gen:04d}"
                fork_tree(outcome.stacked_tree, dest)
                self._head_metric = float(outcome.stacked_metric or head_metric)
                self.ledger.write_head(
                    outcome.new_head_digest,
                    dest,
                    gen=gen,
                    note=f"batch:{batch_id}",
                )
                self._event(
                    "head_promoted",
                    batch_id=batch_id,
                    digest=outcome.new_head_digest,
                    gen=gen,
                    metric=self._head_metric,
                )
            self._cond.notify_all()
        return outcome.promoted

    # --- step 12: budget stop + run loop -------------------------------
    def run(self) -> dict[str, Any]:
        if not self.ledger.head_path.exists():
            self.bootstrap()

        lanes = {l.lane_id: l for l in self.config.lanes}
        lane_list = list(self.config.lanes)

        with ThreadPoolExecutor(max_workers=self.max_inflight) as pool:
            lane_cursor = 0
            while True:
                with self._cond:
                    busy_lanes = set()
                    for tid in self._inflight:
                        t = self.ledger.get_ticket(tid)
                        if t is not None:
                            busy_lanes.add(t.lane_id)

                    # issue tickets continuously (no barrier across lanes)
                    issued_this_pass = 0
                    for _ in range(len(lane_list)):
                        if not self._can_issue():
                            break
                        lane = lane_list[lane_cursor % len(lane_list)]
                        lane_cursor += 1
                        if lane.lane_id in busy_lanes:
                            continue
                        ticket = self._issue_ticket(lane)
                        if ticket is None:
                            break
                        fut = pool.submit(self._run_ticket, lane, ticket)
                        self._inflight[ticket.ticket_id] = fut
                        busy_lanes.add(lane.lane_id)
                        issued_this_pass += 1

                    budget_done = self._budget_spent >= self.config.budget_total
                    idle = not self._inflight and not self._pending_better
                    if budget_done and idle:
                        self._stop = True
                        break

                    should_drain = bool(self._pending_better) and (
                        not self._inflight or budget_done
                    )
                    if not should_drain:
                        # Always wait when we cannot drain; avoid busy-spin.
                        self._cond.wait(timeout=self.config.drain_when_idle_s)

                if should_drain or (self._pending_better and not self._inflight):
                    self._try_drain()

            # final drains for any leftover better tickets
            while True:
                with self._cond:
                    if not self._pending_better:
                        break
                self._try_drain()

        return self.summary()

    def summary(self) -> dict[str, Any]:
        head = self.ledger.read_head()
        tickets = [t.to_dict() for t in self.ledger.tickets()]
        summary = {
            "campaign_dir": str(self.campaign_dir),
            "head": head,
            "head_metric": self._head_metric,
            "budget_spent": self._budget_spent,
            "budget_total": self.config.budget_total,
            "tickets": tickets,
            "n_merged": sum(1 for t in tickets if t.get("status") == "merged"),
            "n_rejected": sum(1 for t in tickets if t.get("status") == "rejected"),
            "n_failed": sum(1 for t in tickets if t.get("status") == "failed"),
            "n_better": sum(1 for t in tickets if t.get("result") == "better"),
        }
        (self.campaign_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        return summary
