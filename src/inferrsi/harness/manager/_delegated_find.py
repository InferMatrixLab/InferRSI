"""Manager's ticket and settlement protocol for an ordinary, sealed, local Find."""

import hashlib
import json
import re
from dataclasses import asdict
from functools import partial

from ..indexer import find as indexer_find
from ..indexer import ranking as indexer_ranking
from ..records import decision_capture, knowledge_capture, service_io
from ..records.artifact_primitives import digest, file_lock
from ..records.atomic_json import durable_write_json
from . import _state
from ._runtime import session_runtime_identity


def _record_path(root, key, name):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid delegated Find ticket")
    return service_io.safe_path(root, f"indexer-tickets/{key}/{name}")


def _read(path):
    with path.open("rb") as stream:
        raw = stream.read(knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES + 1)
    if len(raw) > knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES:
        raise ValueError("Oversized delegated Find record")
    return json.loads(raw)


def _binding(plan, state, options, generation):
    if service_io.is_service_record(plan):
        raise ValueError("Delegated Find requires an ordinary session")
    if plan["runtime_identity"] != session_runtime_identity():
        raise ValueError("Use the session's frozen runtime")
    number = _state._knowledge_round(plan, state)
    diagnosis = _state._diagnosis_reference(plan, state)
    return {"plan_digest": state["plan_digest"], "session_started": state["started_at"],
            "round": number,
            "diagnosis_id": diagnosis.get("diagnosis_id"), "epoch": state.get("reference_epoch"),
            "options": options, "generation": generation}


def issue(root, options, sealed):
    """Identical in-flight requests in this scope share one durable Manager-issued ticket."""
    if sealed is None or not options["no_external"] or options["revisions"]:
        raise ValueError("Delegated Find requires a sealed installed generation and --no-external")
    if not 1 <= options["limit"] <= 50 or len(options["query"].encode()) > 4096:
        raise ValueError("Delegated Find supports up to 50 hits and 4096 query bytes")
    root = root.resolve()
    with _state._locked(root):
        plan, state = _state._load(root, read_only=True)
        binding = _binding(plan, state, options, sealed.generation)
        key = digest(binding)
        path = _record_path(root, key, "request.json")
        if not path.exists():
            ticket = _state._knowledge_request(plan, state, action="find",
                                               round_number=binding["round"])
            path.parent.mkdir(parents=True, exist_ok=True)
            durable_write_json(path, {"binding": binding, "ticket": asdict(ticket)})
        record = _read(path)
        if record["binding"] != binding or record.get("cancelled"):
            raise ValueError("Conflicting or cancelled delegated Find ticket")
        return {"ticket": key, "context_id": record["ticket"]["context_id"],
                "query": options["query"], "generation": sealed.generation}


def _current(root, key, record, sealed):
    try:
        if record.get("cancelled") or sealed is None:
            raise ValueError("Delegated Find cancelled or generation unavailable")
        plan, state = _state._load(root, read_only=True)
        expected = _binding(plan, state, record["binding"]["options"], sealed.generation)
        ticket = _state._KnowledgeRequest(**record["ticket"])
        if (digest(expected) != key or expected != record["binding"]
                or ticket.round_number != expected["round"]
                or ticket.diagnosis_id != expected["diagnosis_id"]
                or ticket.reference_epoch != expected["epoch"]):
            raise ValueError("Stale delegated Find scope")
        return plan, state
    except ValueError as exc:
        durable_write_json(_record_path(root, key, "rejection.json"), {"reason": str(exc)})
        raise


def _prepared(root, key, record):
    try:
        delivery = _read(_record_path(root, key, "prepared.json"))
        context, ref = delivery["context"], delivery["reference"]
        ticket = _state._KnowledgeRequest(**record["ticket"])
        request, binding = context["request"], record["binding"]
        expected_ref = {
            "path": f"knowledge/{ticket.context_id}.json",
            "kind": "knowledge_search",
            "sha256": hashlib.sha256(knowledge_capture.capture_bytes(context)).hexdigest(),
        }
        options = binding["options"]
        fixed_fields = ("query", "limit", "scenario", "kinds", "repo", "tier")
        if (digest(binding) != key or ticket.round_number != binding["round"]
                or ticket.diagnosis_id != binding["diagnosis_id"]
                or ticket.reference_epoch != binding["epoch"]
                or any(request[field] != options[field] for field in fixed_fields)
                or request.get("decision") != options.get("decision")
                or (options["backend"] is not None and request["backend"] != options["backend"])
                or request["external_source"] != "none" or len(context["items"]) > options["limit"]
                or ref != expected_ref or context["context_id"] != ticket.context_id
                or context.get("diagnosis_binding") != ticket.binding
                or context["retrieval"]["entrypoint"] != "find"
                or request["knowledge_generation"] != binding["generation"]):
            raise ValueError("Prepared Find differs from its ticket")
        if "decision" in options:
            decision_capture.verify(context)
    except (KeyError, TypeError, ValueError) as exc:
        durable_write_json(_record_path(root, key, "rejection.json"),
                           {"reason": "Invalid prepared Find"})
        raise ValueError("Invalid prepared Find") from exc
    return delivery


def _summary(key, delivery):
    return {"ticket": key, "reference": delivery["reference"],
            "returned": len(delivery["context"]["items"])}


def prepare(root, key, *, sealed, ranking_policy_for, assemble_context):
    """Host-side Indexer tool. Prepare outside the session lock, then checkpoint the bytes."""
    root = root.resolve()
    lease = _record_path(root, key, "worker.lock")
    staged = _record_path(root, key, "prepared.json")
    with file_lock(lease):
        with _state._locked(root):
            record = _read(_record_path(root, key, "request.json"))
            plan, state = _current(root, key, record, sealed)
            if staged.exists():
                return _summary(key, _prepared(root, key, record))
            ticket = _state._KnowledgeRequest(**record["ticket"])
            policy = indexer_ranking.resolve_frozen_ranking(plan, ranking_policy_for)
            campaign = knowledge_capture.capture_campaign(root, ticket.context_id)
        options = record["binding"]["options"]
        prepared = indexer_find.prepare_find(
            ticket, options, options["query"], reader=None,
            campaign_backend=campaign.get("backend"),
            plan=plan, policy=policy, sealed=sealed, retained_source=None,
            external_provider_for=None, remaining_time=lambda: _state._knowledge_time(plan, state),
            prepare_delivery=partial(
                _state._prepare_scoped_knowledge, campaign, (ticket.round_number, ticket.binding),
                context_id=ticket.context_id, action="find", assemble_context=assemble_context,
            ),
        )
        delivery = prepared.delivery
        knowledge_capture.capture_bytes(delivery)  # enforce the staged envelope byte limit
        durable_write_json(staged, delivery)
        with _state._locked(root):
            _current(root, key, record=_read(_record_path(root, key, "request.json")),
                     sealed=sealed)
        return _summary(key, delivery)


def settle(root, key, *, sealed_source_for, cancel=False):
    """Manager alone publishes the staged delivery. state.json is the commit record."""
    root = root.resolve()
    path = _record_path(root, key, "request.json")
    with _state._locked(root):
        record = _read(path)
        ticket = _state._KnowledgeRequest(**record["ticket"])
        ref_path = f"knowledge/{ticket.context_id}.json"
        _, state = _state._control(root)
        prior = next((r for r in state["contexts"] if r["path"] == ref_path), None)
        if cancel:
            if prior is not None:
                raise ValueError("Cannot cancel a committed Find")
            durable_write_json(path, {**record, "cancelled": True})
            return {"ticket": key, "status": "cancelled"}
        staged = _record_path(root, key, "prepared.json")
        if not staged.exists():
            raise ValueError("No prepared Find to commit")
        delivery = _prepared(root, key, record)
        if prior is not None:
            # Commit may have completed before the caller received a response. Replay only.
            if (knowledge_capture.read_retained(root, prior) != delivery["context"] or
                    any(prior.get(k) != v for k, v in delivery["reference"].items())):
                durable_write_json(_record_path(root, key, "rejection.json"),
                                  {"reason": "Conflicting replay"})
                raise ValueError("Conflicting delegated Find replay")
        else:
            plan, _ = _current(root, key, record, sealed_source_for())
            try:
                indexer_ranking.check_context_ranking(plan, delivery["context"])
                _state._commit_knowledge(root, ticket, delivery)
            except ValueError as exc:
                durable_write_json(_record_path(root, key, "rejection.json"), {"reason": str(exc)})
                raise
        return {**_summary(key, delivery), "status": "committed"}
