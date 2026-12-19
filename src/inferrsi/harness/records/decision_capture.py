"""Verify registered decision envelopes and exact output bytes, never item eligibility."""

import hashlib
import json
import os

from . import service_io

_ITEM_FIELDS = ("id", "item_revision", "pointer", "checked_through", "recheck_by")


def _bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode()


def find_display(request, matched, returned):
    """Managed Find offers only the registered Read, never legacy rendering hints."""
    if type(matched) is not int or matched < returned or returned > request["limit"]:
        raise ValueError("Invalid Record decision count")
    return {
        "query": request["query"], "matched": matched, "no_match": not matched,
        "sources": request["sources"], "ranking_policy": request["ranking_policy"],
        "knowledge_generation": request["knowledge_generation"], "context_bytes_used": 0,
    }


def _check_sources(receipt, identity):
    sources = receipt["sources"]
    if not isinstance(sources, list):
        raise ValueError("Invalid Record decision sources")
    for source in sources:
        if (set(source) != identity
                or any(not isinstance(source[k], str) or not source[k] for k in identity)):
            raise ValueError("Invalid Record decision source")
    owner = {key: receipt["binding"][key] for key in identity}
    if (len({source["ref"] for source in sources}) != len(sources)
            or (receipt["bytes"] and owner not in sources)
            or (not receipt["bytes"] and (sources or receipt["delivered"]))):
        raise ValueError("Inconsistent Record decision sources")


def _check_delivered(items):
    """A delegated Find may carry opaque item identifiers and dates, never a body."""
    if not isinstance(items, list):
        raise ValueError("Invalid Record decision items")
    seen = set()
    for item in items:
        if (not isinstance(item, dict) or set(item) != set(_ITEM_FIELDS)
                or any(not isinstance(item[k], str) or not item[k] for k in _ITEM_FIELDS[:3])
                or any(item[k] is not None and not isinstance(item[k], str)
                       for k in _ITEM_FIELDS[3:])
                or item["id"] in seen):
            raise ValueError("Invalid Record decision item")
        seen.add(item["id"])


def _check_binding(receipt, request, ref, revision, *, service):
    binding = receipt["binding"]
    facts = request["decision"]
    fields = {"binding", "kind", "as_of", "sources", "delivered", "omitted", "max_bytes", "bytes"}
    identity = {"ref", "revision"}
    if not service:
        fields.add("sha256")
        identity.add("sha256")
    target = _bytes(facts["target"])
    _check_sources(receipt, identity)
    _check_delivered(receipt["delivered"])
    if (set(facts) != {"purpose", "target"}
            or not isinstance(facts["target"], dict)
            or not all(isinstance(x, str) and x
                       for x in (ref, revision, facts["purpose"], binding["generation"]))
            or type(binding["policy_version"]) is not int
            or set(receipt) != fields
            or type(receipt["bytes"]) is not int or receipt["bytes"] < 0
            or type(receipt["omitted"]) is not int or receipt["omitted"] < 0
            or (receipt["max_bytes"] is None and receipt["omitted"] != 0)
            or (receipt["as_of"] is not None and not isinstance(receipt["as_of"], str))
            or (not service and not isinstance(receipt["sha256"], str))
            or set(binding) != identity | {"generation", "purpose", "policy_version",
                                           "target" if service else "target_sha256"}
            or receipt["kind"] != "decision_view" or binding["ref"] != ref
            or binding["revision"] != revision or binding["purpose"] != facts["purpose"]
            or binding["generation"] != request["knowledge_generation"]
            or (_bytes(binding["target"]) != target if service else
                binding["target_sha256"] != hashlib.sha256(target).hexdigest())):
        raise ValueError("Record decision differs from its registered target")


def _check_body(receipt, view, budget, *, service):
    if service:
        service_io.no_fingerprints(view)
    raw = _bytes(view) if view is not None else b""
    if (receipt["max_bytes"] != budget or type(receipt["max_bytes"]) is not type(budget)
            or (budget is not None and (type(budget) is not int or budget < 0))
            or len(raw) != receipt["bytes"] or (budget is not None and len(raw) > budget)
            or (not service and hashlib.sha256(raw).hexdigest() != receipt["sha256"])):
        raise ValueError("Record decision byte mismatch")
    if view is not None:
        delivered = [{key: item[key] for key in _ITEM_FIELDS} for item in view["items"]]
        if (set(view) != {"kind", "binding", "as_of", "items", "warnings"}
                or any(view[key] != receipt[key] for key in ("binding", "kind", "as_of"))
                or _bytes(receipt["delivered"]) != _bytes(delivered)):
            raise ValueError("Decision content differs from its receipt")
    return raw


def register(hit, request, *, service=False):
    """Retain the Find binding for Read, never a reusable recommendation body."""
    try:
        receipt = hit["decision_receipt"]
        ref = "package:" + hit["id"]
        revision = receipt["binding"]["revision"]
        _check_binding(receipt, request, ref, revision, service=service)
        _check_body(receipt, hit["decision_view"], None, service=service)
        if hit["kind"] != "record" or hit["authority"] != "package" or not receipt["delivered"]:
            raise ValueError("Invalid Record decision hit")
        return {"ref": ref, "revision": revision, "authority": "package", "kind": "record",
                "score": hit["score"], "id": hit["id"], "decision_receipt": receipt}
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed Record decision hit") from exc


def check_read(request, item, display, context, *, service=False):
    receipt = display["decision_receipt"]
    ref, revision = item["ref"], item["revision"]
    _check_binding(receipt, request, ref, revision, service=service)
    expected = {
        "ref": ref, "revision": revision, "decision_receipt": receipt,
        "knowledge_generation": request["knowledge_generation"],
        "status": "delivered" if context else "over_budget",
    }
    if _bytes(display) != _bytes(expected):
        raise ValueError("Invalid decision display")
    view = json.loads(context["content"]) if context else None
    raw = _check_body(receipt, view, request["max_bytes"], service=service)
    if context is not None and (not raw or _bytes(context) != _bytes({
        "ref": ref, "revision": revision, "kind": "decision_view",
        "content": raw.decode(), "content_bytes": len(raw), "decision_receipt": receipt,
    })):
        raise ValueError("Retained decision differs from the delivered bytes")
    return view


def requires_verification(document):
    """Never let an absent request flag route decision content to a resource-only check."""
    request = document.get("request")
    if isinstance(request, dict) and (
        "decision" in request or request.get("mode") == "decision_view"
    ):
        return True
    for field in ("contexts", "items"):
        rows = document.get(field, [])
        if not isinstance(rows, list):
            raise ValueError("Invalid capture rows")
        if any(isinstance(row, dict) and (
            row.get("kind") == "decision_view" or "decision_receipt" in row
        ) for row in rows):
            return True
    return False


def verify(document, *, service=False):
    """Validate only the two managed decision capture shapes, never pinned resources."""
    request, contexts = document["request"], document["contexts"]
    if not isinstance(request, dict) or "decision" not in request:
        raise ValueError("Missing decision request")
    if not isinstance(contexts, list) or any(not isinstance(row, dict) for row in contexts):
        raise ValueError("Invalid decision contexts")
    retrieval = document["retrieval"]
    if service:
        service_io.no_fingerprints(document)
        if (document["kind"] != "service_knowledge_context" or "assembled_text" in document
                or document["prepared_not_consumed"] is not True):
            raise ValueError("Invalid service decision envelope")
    if (_bytes(retrieval["request"]) != _bytes(request) or not request.get("knowledge_generation")
            or retrieval["items"] != [{"ref": item["ref"], "revision": item["revision"]}
                                      for item in document["items"]]):
        raise ValueError("Decision capture request mismatch")
    if retrieval["entrypoint"] == "find":
        display = find_display(request, retrieval["counts"]["matched"], len(document["items"]))
        if (contexts or (not service and document["assembled_text"]) or "mode" in request
                or request["sources"] != (["package"] if service else ["installed"])
                or _bytes(retrieval["display"]) != _bytes(display)
                or document["context_bytes_used"] or document["context_omissions"]):
            raise ValueError("Find cannot retain decision content")
        if service and document["source_snapshot"] != f"knowledge/sources/{document['context_id']}":
            raise ValueError("Wrong decision snapshot")
        for item in document["items"]:
            if (set(item) != {"id", "ref", "authority", "kind", "score", "revision",
                              "decision_receipt"}
                    or item["ref"] != "package:" + item["id"] or item["authority"] != "package"
                    or type(item["score"]) not in (int, float)
                    or item["kind"] != "record" or not item["decision_receipt"]["delivered"]
                    or item["decision_receipt"]["max_bytes"] is not None):
                raise ValueError("Unexpected decision Find item")
            _check_binding(item["decision_receipt"], request, item["ref"], item["revision"],
                           service=service)
        return
    if retrieval["entrypoint"] != "read" or request.get("mode") != "decision_view":
        raise ValueError("Unexpected decision capture")
    item, = document["items"]
    if set(item) != {"ref", "revision", "kind"} or item["kind"] != "record":
        raise ValueError("Unexpected decision Read item")
    context = contexts[0] if contexts else None
    check_read(request, item, retrieval["display"], context, service=service)
    size = context["content_bytes"] if context else 0
    if (len(contexts) > 1 or size != document["context_bytes_used"]
            or request["max_bytes"] != document["context_budget"]
            or (not service and document["assembled_text"] != (
                context["content"] if context else ""
            ))):
        raise ValueError("Decision context mismatch")


def service_registration(document, *, publishing=False):
    """Freeze selection facts in the existing reference, without copying visible text."""
    try:
        verify(document, service=True)
        # The service reader bounds the complete on-disk JSON, including
        # escaping and the platform newlines written by atomic_write_json.
        if publishing:
            payload = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            if len(payload.replace("\n", os.linesep).encode()) > service_io.JSON_SIZE_LIMIT:
                raise ValueError("Service decision exceeds the capture limit")
        request = document["request"]
        retrieval = document["retrieval"]
        receipts = ([item["decision_receipt"] for item in document["items"]]
                    if retrieval["entrypoint"] == "find" else
                    [retrieval["display"]["decision_receipt"]])
        return {
            "decision": request["decision"], "generation": request["knowledge_generation"],
            "backend": request["backend"], "query": request["query"],
            "entries": [{
                "ref": receipt["binding"]["ref"], "revision": receipt["binding"]["revision"],
                "policy_version": receipt["binding"]["policy_version"], "as_of": receipt["as_of"],
                "sources": receipt["sources"], "max_bytes": receipt["max_bytes"],
                "items": [[item["id"], item["item_revision"]] for item in receipt["delivered"]],
                "bytes": receipt["bytes"], "omitted": receipt["omitted"],
            } for receipt in receipts],
        }
    except (KeyError, TypeError, RecursionError) as exc:
        raise ValueError("Malformed service decision") from exc


def check_service(reference, document):
    if "decision_registration" not in reference and not requires_verification(document):
        return
    registered = service_registration(document)
    if (reference["path"] != f"knowledge/{document.get('context_id')}.json"
            or _bytes(reference.get("decision_registration")) != _bytes(registered)
            or reference.get("search_ref") != document["request"].get("search_ref")):
        raise ValueError("Service decision differs from its registration")
