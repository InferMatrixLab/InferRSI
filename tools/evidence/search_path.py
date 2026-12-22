"""Read a reviewed optimization-log v2 and only its explicitly pinned local captures."""
import hashlib
import json
import re
import sys
from pathlib import Path

from .evidence_archives import parse_json
from .optimization_records import SECRET, sanitize_prompt

# Support python -m tools.evidence.trace_view in an uninstalled source checkout.
src = str(Path(__file__).resolve().parents[2] / "src")
if src not in sys.path:
    sys.path.insert(0, src)

from inferrsi.apps.workflows.campaign import verify_capture  # noqa: E402
from inferrsi.harness.records.evidence import bounded_record_bytes  # noqa: E402
from inferrsi.harness.records.knowledge_capture import (  # noqa: E402
    MAX_CONTEXT_CAPTURE_BYTES,
    delivered_contexts,
)
from inferrsi.harness.records.optimization_log import (  # noqa: E402
    MAX_LOG_BYTES,
    parse_optimization_log,
    read_latest_log,
)

MAX_ITEMS = 200
REF = re.compile(r"[a-z]+:[A-Za-z0-9_.:/-]{1,240}")
REVISION = re.compile(r"[A-Za-z0-9_.:+-]{1,256}")
ENTRYPOINTS = ("find", "read", "collect", "knowledge search", "campaign capture-context")
NARRATIVE = {"name", "description", "reason", "rationale", "hypothesis", "expected", "why",
             "next_step", "missing_reason"}


def _text(value):
    if isinstance(value, str) and value.strip():
        return sanitize_prompt(value)[:512]
    return None


def _reviewed(value):
    """Scrub prose without rewriting authority-qualified identities and option IDs."""
    if isinstance(value, list):
        return [_reviewed(item) for item in value]
    if isinstance(value, dict):
        return {k: sanitize_prompt(v) if k in NARRATIVE else _reviewed(v)
                for k, v in value.items()}
    return value


def _gap(context_id, state):
    return {"context_id": context_id, "state": state, "query": None, "items": []}


def _capture(entry, raw, campaign_id):
    cid = entry["context_id"]
    if not isinstance(raw, bytes) or len(raw) > MAX_CONTEXT_CAPTURE_BYTES:
        return _gap(cid, "invalid_format")
    if hashlib.sha256(raw).hexdigest() != entry["sha256"].lower():
        return _gap(cid, "hash_mismatch")
    try:
        parse_json(raw)  # Refuse duplicate keys before verifying the same immutable bytes.
        doc, state = verify_capture(raw)
    except (ValueError, TypeError, KeyError, RecursionError):
        return _gap(cid, "invalid_format")
    if doc is None:
        return _gap(cid, state)
    if doc["campaign_id"] != campaign_id or doc["context_id"] != cid:
        return _gap(cid, "identity_mismatch")
    if len(doc["items"]) > MAX_ITEMS or len(entry.get("rejected_refs", [])) > MAX_ITEMS:
        return _gap(cid, "too_many_items")

    rejected = {r["ref"]: r["reason"] for r in entry.get("rejected_refs", [])}
    if (len(rejected) != len(entry.get("rejected_refs", []))
            or rejected.keys() & set(entry["used_refs"])):
        return _gap(cid, "ambiguous")
    delivered = {(c["ref"], c["revision"]) for c in delivered_contexts(doc)}
    items = {}
    for item in doc["items"]:
        ref, rev = item.get("ref"), item.get("revision")
        if (not isinstance(ref, str) or not REF.fullmatch(ref)
                or SECRET.match(ref.partition(":")[2])
                or ref.partition(":")[2].startswith("/") or ".." in ref.split("/")
                or rev is not None and (not isinstance(rev, str) or not REVISION.fullmatch(rev)
                                        or SECRET.search(rev))):
            return _gap(cid, "invalid_format")
        if ref in items:
            # The log declares use by ref, so multiple revisions cannot disambiguate it.
            return _gap(cid, "ambiguous")
        items[ref] = {"ref": ref, "revision": rev, "title": _text(item.get("title")),
                      "delivered": (ref, rev) in delivered,
                      "declared_used": ref in entry["used_refs"],
                      "rejected_reason": _text(rejected.get(ref))}
    if any(ref not in items or items[ref]["revision"] != rev for ref, rev in delivered):
        return _gap(cid, "identity_mismatch")
    request = doc["request"]
    observation = doc.get("retrieval")
    op = observation.get("entrypoint") if isinstance(observation, dict) else None
    if request.get("mode") == "pinned_selection" and "search_ref" in request:
        op = "read"
    if op == "find" and (delivered or "search_ref" in request):
        return _gap(cid, "identity_mismatch")
    if op == "read" and request.get("mode") != "pinned_selection":
        if len(items) != 1:
            return _gap(cid, "ambiguous")
        item, = items.values()
        for binding in (request, observation.get("display", {})):
            if not isinstance(binding, dict) or any(
                k in binding and binding[k] != item[k] for k in ("ref", "revision")
            ):
                return _gap(cid, "identity_mismatch")
    # A parent locator is an opaque key, never a filename to open.
    return {"context_id": cid, "state": "verified", "items": list(items.values()),
            "entrypoint": op if op in ENTRYPOINTS else "unknown",
            "query": _text(request.get("query")), "relevance": _text(request.get("relevance")),
            "purpose": _text(entry["purpose"]), "_search": request.get("search_ref")}


def _link_reads(rows):
    finds = {
        f"knowledge/{r['context_id']}.json": (
            r["context_id"], {(m["ref"], m["revision"]) for m in r["items"] if m["revision"]},
        )
        for r in rows if r.get("entrypoint") == "find"
    }
    for i, row in enumerate(rows):
        link = row.pop("_search", None)
        if row.get("entrypoint") != "read" and link is None:
            continue
        parent = finds.get(link) if isinstance(link, str) else None
        if (row.get("entrypoint") != "read" or not parent or not row["items"]
                or any((hit["ref"], hit["revision"]) not in parent[1] for hit in row["items"])):
            rows[i] = _gap(row["context_id"], "search_binding_mismatch")
            continue
        row["search_context_id"] = parent[0]


def _project(log, rows, source):
    _link_reads(rows)
    iterations = []
    for step in log["iterations"]:
        ids = [candidate["candidate_id"] for candidate in step["candidates"]]
        chosen = step["decision"].get("candidate_id")
        if (len(ids) > MAX_ITEMS or len(set(ids)) != len(ids)
                or chosen is not None and chosen not in ids):
            raise ValueError("Ambiguous or invalid candidate identity within a round")
        iterations.append({k: step[k] for k in ("round", "hypothesis", "rationale", "context_ids",
                                               "knowledge_refs", "candidates", "decision",
                                               "next_step") if k in step})
    space = log["search_space"]
    if space["state"] == "redacted":
        space = {**space, "dimensions": []}
        for step in iterations:
            for candidate in step["candidates"]:
                candidate["option_ids"] = []
    return {"campaign_id": log["campaign_id"], "source": source,
            "goal": sanitize_prompt(log["goal"]["statement"]), "allowed_use": "review_only",
            "eligible_for_evolver": False, "retrievals": rows,
            "search_space": _reviewed(space), "iterations": _reviewed(iterations)}


def from_log(log, *, retrievals=(), source="reconstructed"):
    """Accept a reviewed v2 dict or bytes and optional (context_id, exact bytes) pairs."""
    if source not in ("campaign", "reconstructed", "simulated"):
        raise ValueError("Unknown search path source")
    try:
        raw = log if isinstance(log, bytes) else json.dumps(
            log, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        ).encode()
        document = parse_optimization_log(raw)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Invalid reviewed optimization-log v2") from None
    entries = {entry["context_id"]: entry for entry in document["knowledge"]}
    by_id = {}
    for pair in retrievals:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Expected context ID and raw capture bytes")
        cid, data = pair
        if not isinstance(cid, str) or cid not in entries or cid in by_id:
            raise ValueError("Unknown or duplicate capture identity")
        by_id[cid] = _capture(entries[cid], data, document["campaign_id"])
    rows = [by_id.get(cid, _gap(cid, "not_provided")) for cid in entries]
    return _project(document, rows, source)


def from_campaign(root):
    """Read the latest intact log only, never a prior version after a failed check."""
    root = Path(root)
    raw, state = bounded_record_bytes(root, "campaign.json", MAX_LOG_BYTES)
    if raw is None:
        raise ValueError(f"Invalid campaign manifest ({state})")
    manifest = parse_json(raw)
    if not isinstance(manifest, dict) or type(manifest.get("synthetic", False)) is not bool:
        raise ValueError("Invalid campaign manifest")
    log, _, state = read_latest_log(root)
    if log is None:
        raise ValueError(f"Unavailable optimization log ({state})")
    if log["campaign_id"] != manifest.get("campaign_id"):
        raise ValueError("Campaign and optimization log identity mismatch")
    rows = []
    for entry in log["knowledge"]:
        cid = entry["context_id"]
        raw, state = bounded_record_bytes(root, f"knowledge/{cid}.json", MAX_CONTEXT_CAPTURE_BYTES)
        rows.append(_gap(cid, state) if raw is None else _capture(entry, raw, log["campaign_id"]))
    return _project(log, rows, "simulated" if manifest.get("synthetic") else "campaign")
