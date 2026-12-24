"""Project an offline v1 index or replay an explicitly synthetic MAP-Elites log."""

from dataclasses import dataclass, field

from ._evidence import candidate, settlement_key
from ._rules import beats, canonical, integer, require, snapshots, text, validate_json

SYNTHETIC = "Synthetic contract data, not a hardware result"


def index_history(report: dict) -> dict:
    """Keep native eligibility and missing evidence visible without creating challenges."""
    validate_json(report)
    require(isinstance(report, dict) and type(report.get("version")) is int
            and report["version"] == 1, "Expected collection version 1")
    require(not {"rules", "events"} & report.keys(), "mixed archive inputs")
    sessions = report.get("sessions")
    if not isinstance(sessions, list):
        raise ValueError("sessions")
    index = []
    for session in sessions:
        require(isinstance(session, dict)
                and session.get("status") in ("observed", "pending", "quarantined"),
                "session.status")
        records = session.get("records")
        require(isinstance(records, list) and isinstance(session.get("gaps"), list)
                and (session["status"] == "observed" or not records), "session.records")
        item = {k: session[k] for k in (
            "session_id", "protocol_id", "reference_epoch", "binding", "request_indices",
            "status", "gaps", "pool_gaps", "pool_receipts", "accepted_attempt_ids", "root",
            "conflict_key",
        ) if k in session}
        item["records"] = []
        for record in records:
            require(isinstance(record, dict), "record")
            item["records"].append({k: record[k] for k in (
                "kind", "category", "attempt_id", "revision", "reference_epoch", "conditions",
                "protocol_path", "sampling", "assessment", "current_eligible", "gaps",
            ) if k in record})
        index.append({**item, "excluded": "history_only"})
    return {"version": 1, "index": index, "archives": []}


def _ordered(events: object, rules: dict) -> list[dict]:
    """Validate identity before deduplication. No arrival-order fallback is defined."""
    if not isinstance(events, list):
        raise ValueError("events")
    seen: dict[str, str] = {}
    ordered: dict[int, dict] = {}
    for event in events:
        require(isinstance(event, dict) and event.get("label") == SYNTHETIC, "synthetic event")
        require(text(event.get("kind")) and text(event.get("source_revision")), "event source")
        require(integer(event.get("reference_epoch")), "reference_epoch")
        version = event.get("rule_version")
        require(text(version) and version in rules, "unknown rule version")
        key, seq = event.get("event_id"), event.get("commit_seq")
        require(text(key), "event_id")
        require(integer(seq), "commit_seq")
        content = canonical(event)
        if key in seen:
            require(content == seen[key], "conflicting event_id")
            continue
        require(seq not in ordered, "conflicting commit_seq")
        seen[key] = content
        ordered[seq] = event
    return [ordered[seq] for seq in sorted(ordered)]


def _cells(challenges: dict, rule: dict) -> dict:
    """Reduce surviving observations in commit order, including superseded contenders."""
    cells: dict[str, dict] = {}
    for row in challenges.values():
        key = row["cell_key"]
        current = cells.get(key)
        if current is None or beats(row["values"], current["values"], rule):
            cells[key] = {**row, "stagnation_rounds": 0}
        else:
            current["stagnation_rounds"] += 1
    return cells


@dataclass
class _Stream:
    """Retain delivery identities after removing their eligibility for competition."""

    rule: dict
    epoch: int
    state: str = "active"
    active: dict[str, dict] = field(default_factory=dict)
    known: dict[str, str] = field(default_factory=dict)
    audit: list[dict] = field(default_factory=list)
    revoked: list[dict] = field(default_factory=list)

    def revoke(self, event: dict, reason: str, target: str | None = None) -> None:
        """A single withdrawal touches only its target. Epoch retirement visits all survivors."""
        ids = (target,) if target is not None else tuple(self.active)
        for key in ids:
            row = self.active.pop(key)
            self.revoked.append({
                "rule_version": row["rule_version"], "reference_epoch": row["reference_epoch"],
                "event_id": key, "revision": row["revision"], "attempt_id": row["attempt_id"],
                "binding": row["binding"], "cause_event_id": event["event_id"],
                "source_revision": event["source_revision"], "reason": reason,
            })

    def result(self) -> dict:
        cells = _cells(self.active, self.rule)
        total = len(self.rule["grid"]["reachable"])
        return {
            "rule_version": self.rule["version"], "reference_epoch": self.epoch,
            "reference_valid": self.state == "active", "domain": self.rule["domain"],
            "accepted_attempt_ids": [r["attempt_id"] for r in self.active.values()],
            "accepted_event_ids": list(self.active),
            "cells": cells, "coverage": len(cells) / total if total else None,
            "coverage_reason": None if total else "no_reachable_cells",
            "events": self.audit, "revocations": self.revoked,
        }


def _streams(rules: dict, ordered: list[dict]) -> dict[str, _Stream]:
    """Reserve transition targets before replay so early arrivals cannot activate a domain."""
    streams = {v: _Stream(rules[v], rules[v]["initial_epoch"]) for v in sorted(rules)}
    sources: dict[str, str] = {}
    for event in ordered:
        if event["kind"] != "refresh":
            continue
        source = event["rule_version"]
        target = event.get("target_rule_version", source)
        require(text(target) and target in streams, "unknown refresh target")
        domain = rules[target]["domain"]
        if "domain" in event:
            require(canonical(event["domain"]) == canonical(domain), "refresh.domain")
        if "switch_target" in event:
            require(target != source and text(event["switch_target"])
                    and event["switch_target"] == domain.get("stage_id"), "refresh.switch_target")
        for key in domain.keys() & event.keys():
            require(canonical(event[key]) == canonical(domain[key]), f"refresh.{key}")
        if target != source:
            require(streams[source].epoch < streams[target].epoch == event["reference_epoch"],
                    "refresh target epoch")
            require(sources.setdefault(target, source) == source, "ambiguous refresh source")
            streams[target].state = "waiting"
    return streams


def _refresh(stream: _Stream, target: _Stream, event: dict, entry: dict) -> None:
    """A native refresh names the proposed epoch. Only a settled PASS installs that epoch."""
    assessment = event.get("assessment")
    if not isinstance(assessment, dict) or not text(assessment.get("reason")):
        raise ValueError("refresh.assessment")
    verdict = assessment.get("verdict")
    require(verdict in ("PASS", "FAIL", "INCONCLUSIVE"), "refresh.verdict")
    require(event.get("resulting_state") in ("active", "blocked"), "refresh.state")
    if "previous_epoch" in event:
        require(integer(event["previous_epoch"]) and event["previous_epoch"] == stream.epoch,
                "refresh previous epoch")
    if "switch_target" in event:
        entry["switch_target"] = event["switch_target"]
    require(event["reference_epoch"] == stream.epoch + 1, "refresh target epoch")
    entry.update(excluded="refresh", verdict=verdict, reason=assessment["reason"],
                 previous_epoch=stream.epoch, target_rule_version=target.rule["version"],
                 resulting_state=event["resulting_state"])
    if verdict == "PASS":
        require(event.get("committed") is True and assessment.get("status") == "completed",
                "unsettled refresh")
        require(event["resulting_state"] == "active", "refresh.state")
        if target is not stream:
            require(target.state == "waiting", "refresh target already activated")
            stream.state = "retired"
        stream.revoke(event, "successful_refresh")
        target.state = "active"
        target.epoch = event["reference_epoch"]
    current = target if verdict == "PASS" else stream
    entry.update(resulting_epoch=current.epoch, reference_valid=current.state == "active")


def _control(stream: _Stream, event: dict, entry: dict) -> None:
    if event.get("committed") is not True or event.get("status", "completed") != "completed":
        entry["excluded"] = "uncommitted_control"
        return
    require(text(event.get("reason")), "revocation reason")
    entry["reason"] = event["reason"]
    if event["kind"] == "withdraw":
        target = event.get("target_event_id")
        if not text(target) or target not in stream.known:
            raise ValueError("unknown withdrawal target")
        entry["target_event_id"] = target
        original = stream.known[target]
        if original not in stream.active:
            entry["excluded"] = "already_inactive"
        elif event["reference_epoch"] != stream.epoch:
            entry["excluded"] = "epoch_mismatch"
        else:
            stream.revoke(event, event["reason"], original)
    elif event["reference_epoch"] != stream.epoch:
        entry["excluded"] = "epoch_mismatch"
    elif stream.state != "active":
        entry["excluded"] = "already_inactive"
    else:
        stream.revoke(event, event["reason"])
        stream.state = "invalid"
    entry["reference_valid"] = stream.state == "active"


def _round(stream: _Stream, event: dict, entry: dict, settlements: dict) -> None:
    event_id = event["event_id"]
    stream.known[event_id] = event_id
    if event.get("committed") is not True:
        entry["excluded"] = "committed"
        return
    try:
        key = settlement_key(event)
    except ValueError as exc:
        entry["excluded"] = str(exc)
        return

    # A delivery may be renamed or resent. Neither operation changes its settlement evidence.
    content = canonical({k: v for k, v in event.items() if k not in ("event_id", "commit_seq")})
    original, prior = settlements.setdefault(key, (event_id, content))
    require(prior == content, "conflicting settlement")
    stream.known[event_id] = original
    if original != event_id:
        entry.update(excluded="attempt_already_settled", original_event_id=original)
    elif stream.state in ("waiting", "retired"):
        entry["excluded"] = "inactive_domain"
    elif event["reference_epoch"] != stream.epoch:
        entry["excluded"] = "epoch_mismatch"
    elif stream.state != "active":
        entry["excluded"] = "invalid_reference"
    else:
        try:
            row = candidate(event, stream.rule)
        except ValueError as exc:
            entry["excluded"] = str(exc)
            return
        stream.active[event_id] = row
        entry.update(cell_key=row["cell_key"], attempt_id=row["attempt_id"], binding=row["binding"])


def replay_archive(log: dict) -> dict:
    """Rebuild each domain independently from the complete synthetic log."""
    validate_json(log)
    require(isinstance(log, dict) and log.get("label") == SYNTHETIC, "Expected synthetic log")
    require("sessions" not in log, "mixed archive inputs")
    rules = snapshots(log.get("rules"))
    ordered = _ordered(log.get("events"), rules)
    streams = _streams(rules, ordered)
    settlements: dict[tuple, tuple[str, str]] = {}
    for event in ordered:
        stream = streams[event["rule_version"]]
        entry = {k: event[k] for k in (
            "event_id", "kind", "commit_seq", "rule_version", "reference_epoch", "source_revision",
        )}
        stream.audit.append(entry)
        kind = event["kind"]
        if kind == "round":
            _round(stream, event, entry, settlements)
        elif kind in ("withdraw", "invalidate_reference"):
            _control(stream, event, entry)
        elif kind == "refresh":
            if stream.state in ("waiting", "retired"):
                entry["excluded"] = "inactive_domain"
                continue
            target = streams[event.get("target_rule_version", event["rule_version"])]
            _refresh(stream, target, event, entry)
        else:
            entry["excluded"] = "not_ordinary_round"
    return {
        "label": SYNTHETIC,
        "archives": [stream.result() for stream in streams.values()],
    }
