"""Project reviewed Record items from exact, newly authorized source bytes."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from typing import TYPE_CHECKING

from .eligibility import (
    POLICY_VERSION,
    AuthorizedSnapshot,
    Decision,
    Selection,
    has_scoped_limits,
    reviewed_evidence,
    select_ranked,
)
from .json import stable_json
from .record_contract import Key, RecordItem, _items, _validate_edges
from .source_catalog import decode_record

if TYPE_CHECKING:
    from .knowledge_find import Document
    from .read_contract import DecisionQuery


@dataclass(frozen=True)
class RecordPin:
    """Trusted release or retained snapshot input. Never taken from a request or hit."""

    ref: str
    revision: str
    sha256: str
    verified: frozenset[str] = frozenset()
    measured: frozenset[str] = frozenset()

    @classmethod
    def from_reviewed(cls, ref: str, revision: str, digest: str, record: dict) -> RecordPin:
        """Derive the strength of each reviewed item inside a trusted generation.

        The source pin authenticates bytes, not the type of evidence. Neither
        locally_verified nor the intended use attests a measurement.
        """
        return cls(ref, revision, digest, *reviewed_evidence(_items(record)))

    def identity(self, *, by_value: bool = False) -> dict:
        identity = {"ref": self.ref, "revision": self.revision}
        if not by_value:
            identity["sha256"] = self.sha256
        return identity


@dataclass(frozen=True)
class DecisionView:
    body: bytes
    receipt: dict

    def payload(self) -> dict:
        binding = self.receipt["binding"]
        return {
            "ref": binding["ref"], "revision": binding["revision"],
            "knowledge_generation": binding["generation"],
            "status": "delivered" if self.body else "over_budget",
            "decision_view": json.loads(self.body) if self.body else None,
            "decision_receipt": self.receipt,
        }

    def matches(self, expected: DecisionView) -> bool:
        """Compare against an independent reconstruction, including its actual bytes."""
        return self.body == expected.body and stable_json(self.receipt) == stable_json(
            expected.receipt
        )

    def context(self) -> dict:
        binding = self.receipt["binding"]
        return {
            "kind": "decision_view", "ref": binding["ref"], "revision": binding["revision"],
            "content": self.body.decode("utf-8"), "content_bytes": len(self.body),
            "decision_receipt": self.receipt,
        }


@dataclass(frozen=True)
class DecisionCandidate:
    """A scoped context competes with other Find bodies for the same byte budget."""

    reader: DecisionReader
    query: DecisionQuery
    binding: dict
    clock: Callable[[], datetime | None]

    def context(self, available: int) -> tuple[dict | None, dict | None]:
        ref = self.binding["ref"]
        view = self.reader.read(
            ref, target=self.query.target, purpose=self.query.purpose,
            registered=self.binding, as_of=self.clock, max_bytes=available,
        )
        if view is None:
            raise ValueError("Record decision unavailable. Repeat Find")
        if not view.body:
            return None, {"ref": ref, "reason": "context_limit", "available_bytes": available}
        return view.context(), None


def _dependencies(item: RecordItem) -> tuple[Key, ...]:
    return (*item.requires, item.replacement) if item.replacement else item.requires


def _citations(record: dict, item: RecordItem, *, by_value: bool) -> list[dict]:
    refs = item.body.get("evidence_refs", ())
    fields = ("url", "locator", "commit")
    if not by_value:
        fields += ("content_sha256",)
    if item.scope:
        fields += ("rechecked_at",)
    return [
        {field: source[field] for field in fields if field in source}
        for source in record["sources"] if source["id"] in refs
    ]


def _as_of(now: datetime | None) -> str | None:
    if now is None or now.utcoffset() is None:
        return None
    # Review instants are whole UTC seconds. Truncation preserves every
    # decision boundary without adding seven bytes on a fractional tick.
    return now.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@dataclass(frozen=True)
class _Inputs:
    snapshot: AuthorizedSnapshot
    records: dict[str, dict]
    pins: dict[str, RecordPin]
    by_value: bool

    def binding(self, ref: str, target: dict, purpose: str) -> dict:
        return {
            **self.pins[ref].identity(by_value=self.by_value),
            "generation": self.snapshot.generation, "purpose": purpose,
            **({"target": dict(target)} if self.by_value else
               {"target_sha256": sha256(stable_json(target)).hexdigest()}),
            "policy_version": POLICY_VERSION,
        }

    def read(
        self, ref: str, *, target: dict, purpose: str,
        as_of: datetime | None | Callable[[], datetime | None],
        max_bytes: int | None, registered: dict | None,
    ) -> DecisionView | None:
        if ref not in self.pins:
            return None
        binding = self.binding(ref, target, purpose)
        if registered is not None and stable_json(binding) != stable_json(registered):
            raise ValueError("Record decision request changed. Repeat Find")
        # A historical reconstruction supplies its exact timestamp. Live reads
        # may cross a deadline while reopening the last dependency or grant.
        now = as_of() if callable(as_of) else as_of
        selected = select_ranked(self.snapshot, (ref,), target, purpose, now, limit=1)
        return self.project(ref, selected, binding, now, max_bytes)

    def _basis(self, item: RecordItem) -> dict:
        ref, identity = item.key
        basis = {
            "ref": ref, "id": identity, "pointer": item.pointer,
            "item_revision": item.revision, "when": [c for c in item.conditions if c],
            "limitations": item.body.get("limitations", []),
            "evidence": _citations(self.records[ref], item, by_value=self.by_value),
        }
        if item.scope:
            for field in ("unrestricted", "anchor", "acceptance", "requires_exception"):
                if field in item.body:
                    basis[field] = item.body[field]
        if item.is_claim:
            basis.update(use=item.body["use"], kind=item.body["kind"])
        return basis

    def _item(self, decision: Decision) -> dict:
        item = self.snapshot.items[decision.key]
        basis = self._basis(item)
        if item.scope:
            # Keep the full review rationale on the original, outside the per-item budget.
            basis.update(searchspace=[list(cell) for cell in item.scope.cells],
                         rechecked_at=item.scope.rechecked_at)
            if not decision.reasons:
                basis["verdict"] = "match"
        return {
            **basis,
            "text": item.body["description" if item.is_claim else "text"],
            "requires": [self._basis(self.snapshot.items[k]) for k in item.requires],
            "checked_through": decision.checked_through, "recheck_by": decision.recheck_by,
            "restrictions": list(decision.reasons),
        }

    def _warning(self, decision: Decision) -> dict:
        ref, identity = decision.key
        warning = {"ref": ref, "id": identity, "reasons": list(decision.reasons)}
        item = self.snapshot.items[decision.key]
        if item.scope:
            states = {reason.partition(".")[0] for reason in decision.reasons}
            for state in ("conflict", "unknown", "analogue"):
                if state in states:
                    warning["verdict"] = state
                    break
        if "disputed" in decision.reasons:
            warning["evidence"] = [
                citation for key in (item.key, *item.requires)
                if self.snapshot.items[key].state == "disputed"
                for citation in _citations(self.records[key[0]], self.snapshot.items[key],
                                           by_value=self.by_value)
            ]
        return warning

    def _sources(self, selected: list[Key]) -> list[dict]:
        # Replay needs the same edges as _open, including replacements of
        # disputed actions' prerequisites. Follow items, not whole Records.
        pending = deque(selected)
        sources, seen = {}, set()
        while pending:
            key = pending.popleft()
            if key in seen:
                continue
            seen.add(key)
            sources[key[0]] = self.pins[key[0]].identity(by_value=self.by_value)
            pending.extend(_dependencies(self.snapshot.items[key]))
        return list(sources.values())

    def project(
        self, ref: str, selected: Selection, binding: dict, as_of: datetime | None,
        max_bytes: int | None,
    ) -> DecisionView | None:
        if max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("Decision budget must be a nonnegative integer")
        rows = selected.records.get(ref, ())
        warnings = [w for w in selected.warnings if w.key[0] == ref]
        if not rows and not warnings:
            return None
        items, notices = [], []
        envelope = {"kind": "decision_view", "binding": binding, "as_of": _as_of(as_of)}
        content = {**envelope, "items": items, "warnings": notices}
        included = []
        omitted = 0
        size = len(stable_json(content))
        for decision in (*rows, *warnings):
            deliver = decision.disposition == "deliver"
            group = items if deliver else notices
            value = self._item(decision) if deliver else self._warning(decision)
            cost = len(stable_json(value)) + int(bool(group))
            if max_bytes is not None and size + cost > max_bytes:
                omitted += 1
                continue
            size += cost
            group.append(value)
            included.append(decision.key)
        body = stable_json(content) if items or notices else b""
        receipt = {
            **envelope, "sources": self._sources(included),
            "delivered": [
                {key: item[key] for key in (
                    "id", "item_revision", "pointer", "checked_through", "recheck_by",
                )} for item in items
            ],
            "omitted": omitted, "max_bytes": max_bytes, "bytes": len(body),
        }
        if not self.by_value:
            receipt["sha256"] = sha256(body).hexdigest()
        return DecisionView(body, receipt)


@dataclass(frozen=True)
class DecisionReader:
    """Bind the policy to an existing authority's pins and permission-checked opener.

    The authority verifies the complete graph at build time. At delivery it must
    check the requested generation, revision and current grants before returning
    bytes. Missing sources and denied sources have the same result (None).
    """

    generation: str
    pins: tuple[RecordPin, ...]
    open_record: Callable[[str, RecordPin], bytes | None]
    allow_actions: Callable[[RecordPin], bool] | None = None
    # A service may renew the grant for an older retained generation without
    # having to keep the live source tree mounted.
    authorize_retained: Callable[[str, RecordPin], bool] | None = None
    # Host-selected service protocol. Normalize before budgeting or serializing.
    by_value: bool = False

    def _open(self, *refs: str) -> _Inputs:
        pins, records, index = {}, {}, {}
        verified, measured, unscoped = set(), set(), set()
        if not self.generation:
            raise ValueError("Missing Record generation")
        # Ranking needs the whole authorized snapshot. Projection and Read
        # only follow edges from the requested Records, once per source.
        available = {pin.ref: pin for pin in self.pins}
        if len(available) != len(self.pins):
            raise ValueError("Duplicate Record pin")
        pending = deque(refs or available)
        while pending:
            pin = available.pop(pending.popleft(), None)
            if pin is None:
                continue
            raw = self.open_record(self.generation, pin)
            if raw is None:
                continue
            if (not pin.ref.startswith("package:") or not pin.revision
                    or sha256(raw).hexdigest() != pin.sha256):
                raise ValueError("Invalid authorized Record pin")
            record = decode_record(pin.ref.removeprefix("package:") + ".json", raw)
            if record["schema_version"] != 2:
                raise ValueError("Decision view requires Record v2")
            pins[pin.ref] = pin
            records[pin.ref] = record
            actions = (not record.get("recommendations") or self.allow_actions is None
                       or self.allow_actions(pin))
            for item in _items(record):
                if not item.is_claim and not actions:
                    continue
                if item.key in index:
                    raise ValueError("Duplicate Record item")
                index[item.key] = item
                if refs:
                    pending.extend(key[0] for key in _dependencies(item))
                if not has_scoped_limits(record, item):
                    unscoped.add(item.key)
                if item.revision in pin.verified:
                    verified.add(item.revision)
                if item.revision in pin.measured:
                    measured.add(item.revision)
        # A replacement action can itself require a claim with a replacement.
        # A lost grant removes every dependent, even for historical reads.
        visible = index
        while True:
            remaining = {
                key: item for key, item in visible.items()
                if all(dep in visible for dep in _dependencies(item))
            }
            if len(remaining) == len(visible):
                break
            visible = remaining
        for item in visible.values():
            _validate_edges(item, visible)
        return _Inputs(AuthorizedSnapshot(
            self.generation, visible, frozenset(verified), frozenset(measured),
            frozenset(unscoped),
        ), records, pins, self.by_value)

    def route_items(self, task: str, card: dict) -> dict:
        """Resolve optional navigation against this generation's permission-checked items."""
        from .searchspace_index import resolve_record_cells

        return resolve_record_cells(task, card, self._open().snapshot.items)

    def allows_original(self, ref: str) -> bool:
        """An exact original cannot be redacted if it names an inaccessible edge."""
        inputs = self._open(ref)
        record = inputs.records.get(ref)
        return record is not None and all(
            (ref, item["id"]) in inputs.snapshot.items
            for group in ("claims", "recommendations") for item in record.get(group, ())
        )

    def read(
        self, ref: str, *, target: dict, purpose: str,
        as_of: datetime | None | Callable[[], datetime | None],
        max_bytes: int | None = None, registered: dict | None = None,
    ) -> DecisionView | None:
        """For a hit, the host supplies its separately registered binding. Recheck now."""
        return self._open(ref).read(
            ref, target=target, purpose=purpose, as_of=as_of,
            max_bytes=max_bytes, registered=registered,
        )

    def read_many(
        self, refs: list[str], *, target: dict, purpose: str, clock: Callable[[], datetime | None],
        budgets: dict[str, int | None] | None = None,
    ) -> dict[str, DecisionView]:
        """Open shared evidence once and evaluate the whole response at one instant."""
        if not refs:
            return {}
        unique = tuple(dict.fromkeys(refs))
        inputs = self._open(*unique)
        now = clock()
        selected = select_ranked(inputs.snapshot, unique, target, purpose, now, limit=len(unique))
        views = {}
        for ref in unique:
            if ref not in inputs.pins:
                continue
            binding = inputs.binding(ref, target, purpose)
            budget = budgets[ref] if budgets is not None else None
            view = inputs.project(ref, selected, binding, now, budget)
            if view is not None:
                views[ref] = view
        return views

    def _refresh(
        self, target: dict, purpose: str, clock: Callable[[], datetime | None],
        previous: list[DecisionView],
    ) -> list[DecisionView]:
        """Reopen delivered items and warning dependencies after assembling the response."""
        refs = [view.receipt["binding"]["ref"] for view in previous]
        budgets = {view.receipt["binding"]["ref"]: view.receipt["max_bytes"] for view in previous}
        try:
            views = self.read_many(
                refs, target=target, purpose=purpose, clock=clock, budgets=budgets,
            )
        except ValueError as exc:
            raise ValueError("Record changed during Find. Repeat Find") from exc
        refreshed = []
        for ref, initial in zip(refs, previous, strict=True):
            current = views.get(ref)
            # Only the clock may advance. A different binding, selected set,
            # warning or dependency can invalidate the original ranking.
            if current is None or not current.body or (
                current.receipt["sources"] != initial.receipt["sources"] or
                dict(json.loads(initial.body), as_of=current.receipt["as_of"])
                != json.loads(current.body)
            ):
                raise ValueError("Record changed during Find. Repeat Find")
            refreshed.append(current)
        return refreshed

    def refresh_contexts(
        self, query: DecisionQuery, clock: Callable[[], datetime | None],
        contexts: list[dict], notices: list[DecisionView] | None = None,
    ) -> None:
        """Other entries may take time to pack. Check even warning-only decisions."""
        scoped = [c for c in contexts if c.get("kind") == "decision_view"]
        previous = [
            DecisionView(c["content"].encode("utf-8"), c["decision_receipt"]) for c in scoped
        ]
        previous.extend(notices or ())
        if not previous:
            return
        fresh = self._refresh(query.target, query.purpose, clock, previous)
        for context, view in zip(scoped, fresh[:len(scoped)], strict=True):
            if context["content_bytes"] != len(view.body):
                raise ValueError("Record decision budget changed. Repeat Find")
            context.update(view.context())

    def documents(
        self, *, target: dict, purpose: str, as_of: datetime | None,
        repo: str | None = None, tier: str | None = None, scenario: str | None = None,
        backend: str | None = None,
        clock: Callable[[], datetime | None] | None = None,
    ) -> list[Document]:
        """Prepare one Find invocation. Reopen the pins for every subsequent Read."""
        from .knowledge_find import load_documents
        from .source_catalog import _scoped_records

        inputs = self._open()
        if not inputs.records:
            return []
        selected = select_ranked(
            inputs.snapshot, inputs.records, target, purpose, as_of, limit=len(inputs.records),
        )
        documents = []
        refresh = partial(self._refresh, target, purpose, clock) if clock is not None else None
        eligible, _ = _scoped_records(
            records=inputs.records.values(), repo=repo, tier=tier,
            scenario=scenario, backend=backend,
        )
        for record in eligible:
            ref = "package:" + record["id"]
            # A hidden prerequisite also hides the dependent text from ranking.
            # Omit unsplittable summary fields from any partially visible row.
            groups = {
                name: [item for item in record.get(name, ())
                       if (ref, item["id"]) in inputs.snapshot.items]
                for name in ("claims", "recommendations")
            }
            if not any(groups.values()):
                continue
            if any(len(rows) != len(record.get(k, ())) for k, rows in groups.items()):
                record = dict(record, title="", summary="", tags=[], **groups)
            doc, = load_documents(kinds=("record",), records=[record], capture_sources=False)
            binding = inputs.binding(ref, target, purpose)
            doc.decision = inputs.project(ref, selected, binding, as_of, None)
            if doc.decision is not None:
                doc.refresh_decisions = refresh
            documents.append(doc)
        return documents
