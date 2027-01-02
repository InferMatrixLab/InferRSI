"""Read-only search history from a validated managed session. No log or transcript import."""

import json
import math
import re
from pathlib import Path

from inferrsi.harness.manager import observe_service_records, read_session_records
from inferrsi.harness.records import atomic_capture, service_io
from inferrsi.harness.records.evidence import bounded_record_bytes, sanitized_text
from inferrsi.harness.records.knowledge_capture import delivered_contexts, read_retained

from ..integrations.mindie.context import UNIT_REFERENCE
from .retrieval_projection import knowledge_selection, managed_knowledge

_PRIVATE = re.compile(
    r"(?i)(?:[\r\n\x00]|--[a-z]|(?:^|\s)-[a-z](?:\s|$)|\b(?:credentials?|bearer|"
    r"authorization|password|passwd|cookie|[a-z0-9_]+_(?:key|secret|token)|"
    r"(?:access[_-]?|auth[_-]?|refresh[_-]?)token|secret|api[_-]?key|prompt|argv|body)"
    r"\b\s*[:= ]|\btoken\s*(?:[:=]|[ \t]+[a-z0-9._-]{12,})|\b(?:sk-|gh[pousr]_|github_pat_)"
    r"|\\\\|\b\w+=\S+|(?<![\w])(?:[a-z]:)?[/\\][^\s])"
)
_CAPTURE = re.compile(r"knowledge/([\w.-]{1,128})\.json")


def _text(value, default=None):
    if not isinstance(value, str) or not value.strip():
        return default
    if UNIT_REFERENCE.fullmatch(value) and not _PRIVATE.search(value.removeprefix("mindie://")):
        return value
    if _PRIVATE.search(value):
        return "[redacted]"
    return sanitized_text(value.strip(), limit=200)


def _item(hit, delivered):
    return {"ref": _text(hit.get("ref")), "revision": _text(hit.get("revision")),
            "title": _text(hit.get("title")), "delivered": delivered,
            "declared_used": False, "rejected_reason": None}


def _sealed_read(root, campaign_id, ref, found, row, search):
    """A generation-pinned Read selects a Find hit and may deliver different child atoms."""
    capture = read_retained(root, ref)
    request = capture.get("request", {})
    generation = request.get("knowledge_generation")
    try:
        atomic_capture.verify_stored(capture)
        expected = ("delivered_context" if capture["selection"]["status"] == "delivered"
                    else "knowledge_refusal")
        valid = (
            request.get("mode") == "pinned_selection" and ref["kind"] == expected
            and capture["campaign_id"] == found["campaign_id"] == campaign_id
            and capture["context_id"] == row["context_id"]
            and found["context_id"] == search["context_id"]
            and found["retrieval"]["entrypoint"] == "find"
            and request["search_ref"] == ref["search_ref"]
            and isinstance(generation, str) and generation
            and generation == found["request"]["knowledge_generation"]
            and sum((i["ref"], i["revision"]) == (request["ref"], request["revision"])
                    for i in found["items"]) == 1
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        valid = False
    if not valid:
        row.update(state="search_binding_mismatch", items=[])
    else:
        row.update(state="verified", entrypoint="read", search_context_id=search["context_id"],
                   query=search["query"], selection_ref=_text(request["ref"]),
                   selection_revision=_text(request["revision"]),
                   delivery_status=capture["selection"]["status"],
                   items=[_item(i, True) for i in capture["items"]])


def _external_reads(root, contexts, queries, citations, rows):
    # managed_knowledge verified channel, locator, revision and digest against a registered hit.
    for query in queries:
        if external := query.get("external"):
            owner = rows[query["path"]]
            rows[external["path"]].update(
                entrypoint="external_search", channel=_text(external["channel"]),
                state="verified" if external["state"] == "ok" else "unavailable",
                query=owner["query"], search_context_id=owner["context_id"],
                items=[_item({"ref": i["locator"], "revision": i.get(
                    "revision", external.get("revision"))}, False) for i in external["items"]],
            )
    for ref in contexts:
        path = ref["path"]
        if ref["kind"] != "external_read" or path not in citations:
            continue
        parent = rows.get(read_retained(root, ref)["search_ref"])
        citation = citations[path]
        if (parent and parent["state"] == "verified"
                and parent.get("channel") == citation["source"]):
            rows[path].update(state="verified", entrypoint="read", channel=parent["channel"],
                              search_context_id=parent["context_id"], query=parent["query"],
                              page=citation["page"], items=[_item(citation, True)])


def _retrievals(root, campaign_id, contexts, queries, captures, citations):
    """Unfold Dashboard's grouped reads and preserve the separate service receipts."""
    rows = {}
    for ref in contexts:
        path = ref["path"]
        match = _CAPTURE.fullmatch(path)
        if not match or path in rows:
            raise ValueError("Invalid or duplicate managed knowledge reference")
        number = ref.get("round")
        rows[path] = {
            "context_id": _text(match[1]), "round": number if type(number) is int else None,
            "diagnosis_id": _text(ref.get("diagnosis_id")), "state": "unavailable",
            "entrypoint": "unknown", "query": None, "items": [],
        }
    for query in queries:
        if query.get("state") == "unavailable":
            continue
        row = rows[query["path"]]
        find = query.get("kind") == "knowledge_search"
        parent = query.get("search_ref")
        if captures is not None:
            # Service receipts are checked by value. Do not hash them or reopen a source.
            retained = captures[query["path"]]
            if (retained.get("context_id") != row["context_id"]
                    or retained["request"].get("search_ref") != parent):
                row.update(state="identity_mismatch")
                continue
            delivered = {(c["ref"], c["revision"]) for c in delivered_contexts(retained)}
            if retained.get("prepared_not_consumed"):
                row["prepared_not_consumed"] = True
        row.update(state="verified", query=_text(query.get("query")),
                   entrypoint="find" if find else "read" if parent else "unknown")
        for hit in query["items"]:
            sent = hit["delivered"] if captures is None else (
                hit["ref"], hit.get("revision")) in delivered
            row["items"].append(_item(hit, not find and sent))
            # A find may have many reads of the same resource, including budget omissions.
            for read in hit.get("reads", ()):
                linked = rows[read["path"]]
                linked.update(state="verified", entrypoint="read",
                              search_context_id=row["context_id"], query=row["query"])
                item = _item(hit, not read.get("omission"))
                if item not in linked["items"]:
                    linked["items"].append(item)
    registered = {ref["path"]: ref for ref in contexts}
    sealed = {}
    if captures is None:
        _external_reads(root, contexts, queries, citations, rows)
    for ref in contexts:
        if not (parent := ref.get("search_ref")):
            continue
        row, search = rows[ref["path"]], rows.get(parent)
        if captures is None and search and search["entrypoint"] == "find":
            if parent not in sealed:
                found = read_retained(root, registered[parent])
                request = found["request"]
                sealed[parent] = (found if "knowledge_generation" in request
                                  and "decision" not in request else None)
            if sealed[parent]:
                _sealed_read(root, campaign_id, ref, sealed[parent], row, search)
                continue
        if row["state"] != "verified":
            continue
        identities = {(i["ref"], i["revision"]) for i in (search or {}).get("items", [])
                      if i["ref"] and i["revision"] and "[redacted]" not in
                      (i["ref"], i["revision"])}
        if (not search or search["entrypoint"] != "find" or not row["items"]
                or any((i["ref"], i["revision"]) not in identities for i in row["items"])):
            row.update(state="search_binding_mismatch", items=[])
            continue
        row.update(search_context_id=search["context_id"], query=search["query"])
    return rows


def _citations(attempt, rows):
    """The snapshot lists available contexts. A receipt citation declares use separately."""
    state = knowledge_selection(attempt)
    ids, refs, missing = [], [], 0
    if state != "selected":
        return {"context_ids": ids, "knowledge_refs": refs, "unresolved_citations": missing,
                "knowledge_selection": state}
    for citation in attempt.get("knowledge_refs") or ():
        path, _, target = citation.partition("#")
        row = rows.get(path)
        if not row or row["state"] != "verified" or row["entrypoint"] != "read":
            missing += 1
            continue
        ids.append(row["context_id"])
        matches = [i for i in row["items"] if i["delivered"] and (not target or i["ref"] == target)]
        if len(matches) == 1:
            matches[0]["declared_used"] = True
            refs.append(matches[0]["ref"])
        else:
            missing += 1
    return {"context_ids": list(dict.fromkeys(ids)), "knowledge_refs": list(dict.fromkeys(refs)),
            "unresolved_citations": missing, "knowledge_selection": state}


def _attempt_id(record):
    return _text(record.get("attempt_id") or Path(record.get("path", "")).name)


def _candidate(record):
    if not record:
        return None
    return {"candidate_id": _text(record.get("candidate_id"),
                                  "baseline" if record.get("kind") == "baseline" else None),
            "attempt_id": _text(record.get("attempt_id"))}


def _assessment(record):
    assessment = record.get("assessment") or {}
    return {"attempt_id": _attempt_id(record), "candidate_id": _text(record.get("candidate_id")),
            "verdict": _text(assessment.get("verdict")), "reason": _text(assessment.get("reason"))}


def _iteration(record, index, rows, accepted, pending):
    number = record.get("round_number") or index
    if type(number) is not int or number < 1:
        raise ValueError("Invalid managed round number")
    choice = (record.get("selection") or {}).get("outcome")
    result = _assessment(record)
    assessment = record.get("assessment") or {}
    score = assessment.get("score")
    if not pending and type(score) in (int, float) and math.isfinite(score):
        result["score"] = score
    result["status"] = "pending" if pending else _text(assessment.get("status"))
    if pending:
        outcome = "pending"
    elif record.get("recovery") or (record.get("execution") or {}).get("status") == "interrupted":
        outcome = "interrupted"
    elif result["verdict"] == "INCONCLUSIVE":
        outcome = "inconclusive"
    elif record.get("selected") or choice == "adopted":
        outcome = "adopted"
    elif result["attempt_id"] in accepted:
        outcome = "accepted"
    elif choice or result["verdict"] == "FAIL":
        outcome = "rejected"
    else:
        outcome = "not_recorded"
    policy = record.get("direction_policy") or {}
    why = _text(record.get("selection_reason") or record.get("repair_reason")
                or policy.get("kind"), "not_recorded")
    hypothesis = _text(record.get("hypothesis"), "not_recorded")
    direction = _text(policy.get("mechanism_id")
                      or (record.get("mechanism") or {}).get("mechanism")
                      or record.get("strategy"), hypothesis)
    citations = _citations(record, rows)
    alternatives = list(record.get("alternatives") or ())
    alternatives.extend(arm for arm in policy.get("available", ())
                        if arm != policy.get("mechanism_id") and arm not in alternatives)
    dimension = {"id": f"submission-{index}", "name": direction, "options": [
        {"id": "candidate", "description": direction, "status": "pending" if pending else "tried",
         "reason": why, "source_refs": citations["knowledge_refs"]},
        *({"id": f"alternative-{n}", "description": _text(option), "status": "untried",
           "reason": "not_selected_for_this_submission"}
          for n, option in enumerate(alternatives, 1)),
    ]}
    candidate = {"candidate_id": result["candidate_id"], "why": why,
                 "option_ids": [dimension["id"] + ".candidate"]}
    return dimension, {
        "round": number, "attempt_id": result["attempt_id"],
        "retry_of": _text(record.get("retry_of")),
        "comparison_parent": _candidate(record.get("parent")),
        "best_after": _candidate(record.get("best_after")),
        "diagnosis_id": _text(record.get("diagnosis_id")), "hypothesis": hypothesis,
        "rationale": why, "direction": direction, "candidates": [candidate],
        **citations,
        "decision": {**result, "outcome": outcome, "assessment_reason": result["reason"],
                     "reason": _text(choice) or result["reason"] or "not_recorded"},
    }


def managed_path(root: Path) -> dict:
    """Project only the committed session snapshot, preserving pending and repeated attempts."""
    root = Path(root)
    raw, _ = bounded_record_bytes(root, "campaign.json", 4 * 1024 * 1024)
    manifest = json.loads(raw or b"{}")
    if not isinstance(manifest, dict) or manifest.get("managed_optimization") is not True:
        raise ValueError("Expected a managed campaign")
    captures, citations = None, {}
    if service_io.is_service_record(manifest):
        from .dashboard_service import service_inputs

        plan, state, summary, captures = observe_service_records(root, search_only=True)
        queries = service_inputs(plan, state, captures)["managed_retrievals"]
    else:
        plan, state, summary = read_session_records(root)
        queries, citations = managed_knowledge(root, state["contexts"], state["rounds"])
    rows = _retrievals(root, manifest["campaign_id"], state["contexts"], queries, captures,
                       citations)
    attempts = [a for a in state.get("attempts", state["rounds"]) if a["kind"] == "round"]
    pending = state.get("pending")
    if pending and pending["kind"] == "round":
        attempts.append(pending)
    dimensions, iterations = [], []
    for index, record in enumerate(attempts, 1):
        dimension, iteration = _iteration(
            record, index, rows, state.get("accepted_attempt_ids", ()), record is pending,
        )
        dimensions.append(dimension)
        iterations.append(iteration)
    exclusions = (state.get("direction_policy") or {}).get("exclusions", ())
    if exclusions:
        dimensions.append({"id": "exclusions", "name": "Recorded mechanism exclusions",
                           "options": [
            {"id": f"excluded-{n}", "description": _text(e["mechanism_id"]), "status": "pruned",
             "reason": _text(e["reason"]), "epoch": e["epoch"]}
            for n, e in enumerate(exclusions, 1)
        ]})
    finals = [a for a in state.get("attempts", state.get("final_attempts", ()))
              if a["kind"] == "final"]
    if state.get("final") and not finals:
        finals.append(state["final"])
    final = summary.get("final_assessment")
    current = summary.get("current_final_attempt_id")
    current_record = (next((a for a in finals if _attempt_id(a) == current), None)
                      if current else state.get("final"))
    selection = plan.get("selection") or {}
    return {
        "campaign_id": _text(manifest.get("campaign_id")), "source": "managed",
        "selection": {k: _text(selection.get(k)) for k in ("metric", "direction")},
        "goal": _text(plan.get("task"), "not_recorded"), "state": _text(state["state"]),
        "planned_rounds": summary["planned_rounds"], "allowed_use": "review_only",
        "eligible_for_evolver": False,
        "diagnoses": [{"diagnosis_id": _text(d["id"]), "bottleneck": _text(d["bottleneck"])}
                      for d in state.get("diagnoses", ())],
        "retrievals": list(rows.values()), "iterations": iterations,
        "unrun_attempts": [_assessment(a) for a in state.get("unrun_attempts", ())],
        "search_space": {"state": "partial", "dimensions": dimensions,
                         "missing_reason": "Only recorded submissions and alternatives are known."},
        "best": _candidate(state.get("best")), "final_attempts": [_assessment(a) for a in finals],
        "final": {**_assessment(current_record or {}), "verdict": _text(final.get("verdict")),
                  "reason": _text(final.get("reason")),
                  **({"attempt_id": _text(current)} if current else {})} if final else None,
    }
