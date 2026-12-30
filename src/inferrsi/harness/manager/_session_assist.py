"""Opt-in knowledge retrieval for an ordinary session."""

import hashlib
import json
import os
import time
from pathlib import Path

from ..records import knowledge_capture, service_io
from . import _state
from ._runtime import session_runtime_identity


def _scope(root, *, public=False):
    with _state._locked(root):
        return _scope_locked(root, public=public)


def _scope_locked(root, *, public):
    plan, state = _state._load(root, read_only=True)
    if service_io.is_service_record(plan):
        raise ValueError("Assistant prototype requires an ordinary session")
    if plan["runtime_identity"] != session_runtime_identity():
        raise ValueError("Session requires its frozen runtime")
    _state._active(state, reserve=plan["final_reserve_seconds"])
    if _state._knowledge_round(plan, state) is None:
        raise ValueError("No remaining knowledge round")
    _state._diagnosis_reference(plan, state)
    diagnosis = _state._diagnosis(state)
    scope = {
        "plan_digest": state["plan_digest"], "reference_epoch": state.get("reference_epoch"),
        "round": _state._next_knowledge_round(plan, state),
        "attempts": len(state.get("attempts", ())),
        "diagnosis_id": diagnosis["id"] if diagnosis else None,
    }
    if public:
        if plan.get("task_source") != "project" or not isinstance(plan.get("public_repo"), dict):
            raise ValueError("Public search requires --public-sources at start")
        scope["public_repo"] = plan["public_repo"]
        scope["project_id"] = hashlib.sha256(os.fsencode(plan["working_candidate"])).hexdigest()
    return scope, state["deadline"] - plan["final_reserve_seconds"]


def _text(value, byte_limit):
    if not isinstance(value, str) or len(value.encode()) > byte_limit:
        raise ValueError("Expected text within the assistant byte budget")
    if not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def _consult(provider, question, sources):
    # Only text actually sent in this call is eligible for citation.
    exposed = [body.encode()[:4096].decode("utf-8", errors="ignore") for _, body in sources]
    has_evidence = any(text.strip() for text in exposed)
    reply = None
    if has_evidence:
        reply = provider("advise", {"question": question, "excerpts": exposed})
    if reply is None:
        return {"status": "no_evidence"}
    if not isinstance(reply, dict):
        raise ValueError("Expected an advice response")
    index = reply.get("excerpt")
    if type(index) is not int or not 0 <= index < len(sources):
        raise ValueError("Unknown excerpt")
    quote = _text(reply.get("quote"), 1024)
    start = exposed[index].encode().find(quote.encode())
    if start < 0:
        raise ValueError("Quote was not in the delivered excerpt")
    return {"status": "advice", "suggestion": _text(reply.get("suggestion"), 2048),
            "citation": {**sources[index][0], "start_byte": start,
                         "end_byte": start + len(quote.encode()), "quote": quote}}


def _previews(hits):
    return [{"title": hit["title"][:256], "summary": (hit.get("summary") or "")[:512]}
            for hit in hits]


def _literal(literal):
    literal = _text(literal, 256)
    if any(c in literal for c in "\r\n\0"):
        raise ValueError("Expected one single-line public search literal")
    return literal.strip()


def _public_lookup(question, previews, provider, registry, check_scope, scope, deadline, *,
                   queries=()):
    sources = registry.discovery_names()
    if not sources or sources != tuple(e["source"] for e in scope["public_repo"]["sources"]):
        return {"state": "not_enabled", "items": []}, ()
    eligible = {}
    for i, query in enumerate(queries):
        try:
            eligible[i] = _literal(query)
        except ValueError:
            continue
    if not eligible:
        return {"state": "unavailable", "reason": "invalid_literal", "items": []}, ()
    choice = provider("public_source", {
        "question": question, "hits": previews, "sources": list(sources), "queries": list(queries),
        "eligible_query_indices": list(eligible),
    })
    check_scope()
    if choice is None:
        return {"state": "skipped", "items": []}, ()
    if (not isinstance(choice, dict) or set(choice) != {"source_index", "query_index"}
            or type(choice["source_index"]) is not int
            or not 0 <= choice["source_index"] < len(sources)
            or type(choice["query_index"]) is not int
            or not 0 <= choice["query_index"] < len(queries)):
        return {"state": "unavailable", "reason": "invalid_selection", "items": []}, ()
    index = choice["query_index"]
    if index not in eligible:
        return {"state": "unavailable", "reason": "invalid_literal", "items": []}, ()
    spec, literal = sources[choice["source_index"]], eligible[index]
    selection = {"source": spec, "query_index": index}
    result = registry.discover(spec, literal, deadline=deadline, limit=12)
    check_scope()
    report = {**result.record, **selection,
              "literal_sha256": hashlib.sha256(literal.encode()).hexdigest()}
    return report, result.previews


def _retain_public(root, scope, cutoff, report, references):
    with _state._locked(root):
        if _scope_locked(root, public=True) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")
        record = {**report, "scope": scope, "local_searches": references}
        ref = _state._store_knowledge(root, "public_search", scope["round"], record)
    fields = ("state", "matched", "truncated", "selection", "source", "query_index",
              "provider",
              "preview_count", "reason")
    return {"reference": ref, **{k: report[k] for k in fields if k in report}}


def _source_key(hit):
    return hit.get("authority"), hit["kind"], hit["id"], hit.get("revision")


_MATCH_READ_BYTES = 1024


def _read_match(root, hit, search, read):
    """Use only bytes delivered by this search's pinned, bounded Read."""
    start = hit["match_read_start"]
    if type(start) is not int or start < 0:
        raise ValueError("Invalid match Read start")
    argv = [*hit["read_args"], "--byte-range", str(start), str(_MATCH_READ_BYTES)]
    reference = read(argv)["reference"]
    capture = knowledge_capture.read_retained(root, reference)
    request = capture["request"]
    context, = capture["contexts"]
    resource, = knowledge_capture.delivered_resources(context)
    raw = resource["content"].encode("utf-8")
    if (reference["kind"] != "delivered_context"
            or request.get("search_ref") != search["path"]
            or request.get("byte_range") != [start, _MATCH_READ_BYTES]
            or context["ref"] != hit["ref"] or context["revision"] != hit["revision"]
            or resource["path"] != hit["body_resource"]
            or resource["content_range"]["start"] != start
            or not 0 < len(raw) <= _MATCH_READ_BYTES
            or capture["context_bytes_used"] != len(raw)
            or resource["sha256"] != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Read does not match the pinned search hit and byte range")
    return reference, resource["content"]


def _ripgrep_shortlist(root, question, provider, find, check_scope, *, read):
    searches, references, reads = [], [], []
    by_source, matches = {}, {}

    def previews():
        return [dict(view, matches=list(matches[key]))
                for key, view in zip(by_source, _previews(by_source.values()), strict=True)]

    for remaining in (3, 2, 1):
        check_scope()
        query = provider("literal", {"question": question, "searches": list(searches),
                                     "hits": previews(), "remaining": remaining})
        if query is None and searches:
            break
        query = _text(query, 512)
        if any(c in query for c in "\r\n\0"):
            raise ValueError("ripgrep requires single-line search literals")
        query = query.strip()
        if any(query.casefold() == row["literal"].casefold() for row in searches):
            raise ValueError("Expected a new search literal")

        check_scope()
        found = find(root, query, search_mode="ripgrep")
        references.append(found["reference"])
        searches.append({"literal": query, "matched": found["matched"],
                         "truncated": found["truncated"]})
        readable = {}
        for hit in found["items"]:
            if not hit.get("read_args"):
                continue
            key = _source_key(hit)
            by_source.setdefault(key, hit)
            matches.setdefault(key, []).append({"literal": query})
            if "match_read_start" in hit:
                readable.setdefault(key, hit)

        # Only this search's handles are eligible. A sealed or differently
        # projected body may be searchable without a corresponding byte range.
        if readable:
            check_scope()
            choice = provider("open_hit", {"question": question, "literal": query,
                                           "hits": _previews(readable.values())})
            if choice is not None:
                if type(choice) is not int or not 0 <= choice < len(readable):
                    raise ValueError("Unknown ripgrep Read choice")
                check_scope()
                hit = list(readable.values())[choice]
                ref, excerpt = _read_match(root, hit, found["reference"], read)
                matches[_source_key(hit)][-1]["excerpt"] = excerpt
                reads.append(ref)

    check_scope()
    result = _select_shortlist(question, provider, references, list(by_source.values()), previews())
    return {**result, "read_references": reads}


def _shortlist(root, question, provider, find, check_scope, *, public_lookup=None):
    queries = provider("plan", {"question": question})
    if not isinstance(queries, list) or len(queries) != 3:
        raise ValueError("Expected three search queries")
    queries = [_text(query, 512).strip() for query in queries]
    if len({" ".join(query.casefold().split()) for query in queries}) != 3:
        raise ValueError("Expected three distinct search queries")

    references, by_source = [], {}
    for query in queries:
        check_scope()
        found = find(root, query)
        if public_lookup and "knowledge_generation" in found:
            raise ValueError("Public search is unavailable for sealed knowledge")
        references.append(found["reference"])
        for hit in found["items"]:
            if hit.get("read_args"):
                by_source.setdefault(_source_key(hit), hit)

    hits = list(by_source.values())
    check_scope()
    return _select_shortlist(question, provider, references, hits, _previews(hits),
                             public_lookup=public_lookup, queries=queries)


def _select_shortlist(question, provider, references, hits, previews, *,
                      public_lookup=None, queries=()):
    previews = [dict(hit, index=i) for i, hit in enumerate(previews)]
    public, leads = public_lookup(previews, references, queries) if public_lookup else (None, [])
    local_count = len(hits)
    for item in leads:
        previews.append({"index": len(hits), "unverified_public_source": item["repository"],
                         "revision": item["revision"],
                         "title": item["title"], "snippet": item["snippet"]})
        hits.append({k: v for k, v in item.items() if k != "snippet"})
    count = min(5, len(hits))
    request = {"question": question, "hits": previews, "count": count}
    stage = "public_shortlist" if leads else "shortlist"
    indices = provider(stage, request) if hits else []
    if (not isinstance(indices, list) or len(indices) > count
            or (not leads and len(indices) != count)
            or any(type(i) is not int or not 0 <= i < len(hits) for i in indices)
            or len(set(indices)) != len(indices)):
        expected = f"up to {count}" if leads else str(count)
        raise ValueError(f"Expected {expected} distinct search hit indices")
    result = {"status": "shortlist", "references": references,
              "items": [hits[i] for i in indices if i < local_count]}
    if public:
        result["public_search"] = public
        result["public_leads"] = [dict(hits[i], rank=rank)
                                  for rank, i in enumerate(indices, 1) if i >= local_count]
    return result


def _case_excerpts(sources):
    selected = {}
    for source in sources:
        body = source[1].lstrip()
        try:
            if body.startswith("{"):
                fields = json.loads(body)
                if {"direction", "outcome", "reason"} <= fields.keys():
                    selected["finding"] = source
            else:
                fields = json.loads("{" + body + "}")
                for key in ("applicability", "limitations"):
                    if key in fields:
                        selected.setdefault(key, source)
        except json.JSONDecodeError:
            continue
    return sorted(sources, key=lambda source: source not in selected.values())


def _research(root, question, provider, find, read, check_scope):
    query = _text(provider("query", {"question": question}), 512)
    check_scope()
    found = find(root, query)
    hits = [hit for hit in found["items"] if hit.get("read_args")]
    previews = _previews(hits)
    check_scope()
    choice = provider("select", {"question": question, "hits": previews}) if hits else None
    if choice is None:
        return []
    if type(choice) is not int or not 0 <= choice < len(hits):
        raise ValueError("Unknown search hit")
    check_scope()
    reference = read(hits[choice]["read_args"])["reference"]
    delivery = knowledge_capture.read_retained(root, reference)
    if delivery["request"].get("search_ref") != found["reference"]["path"]:
        raise ValueError("Read did not belong to this search")
    sources = []
    for context in delivery["contexts"]:
        for resource in knowledge_capture.delivered_resources(context):
            if resource.get("content_encoding", "utf-8") == "utf-8":
                sources.append(({"receipt": reference, "ref": context["ref"],
                                 "revision": context["revision"],
                                 "resource": resource["path"]}, resource["content"]))
    request = delivery["request"]
    if request.get("layer") == "L1" and request.get("finding"):
        sources = _case_excerpts(sources)
    return sources[:3]


def consult_session(root, question, *, provider=None, find=None, read=None, advice=False,
                    search_mode="find", public_registry_for=None):
    """Return ranked, readable Find hits, or explicit advice from a pinned Read."""
    if provider is None:
        return {"status": "disabled"}
    if find is None or ((advice or search_mode == "ripgrep") and read is None):
        raise ValueError("Missing session knowledge adapter")
    if public_registry_for is not None and (advice or search_mode != "find"):
        raise ValueError("--search-public requires Find mode without --advice")
    if search_mode not in ("find", "ripgrep") or (advice and search_mode != "find"):
        raise ValueError("Use find for --advice or choose find or ripgrep for a shortlist")
    _text(question, 2048)
    root = Path(root).resolve()
    scope, cutoff = _scope(root, public=public_registry_for is not None)
    deadline = time.monotonic() + (cutoff - time.time())

    def check_scope():
        if _scope(root, public=public_registry_for is not None) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")

    def ask(stage, payload):
        return provider(stage, payload, deadline=deadline)

    if advice:
        sources = _research(root, question, ask, find, read, check_scope)
        check_scope()
        result = _consult(ask, question, sources)
    elif public_registry_for is not None:
        def lookup(previews, references, queries):
            registry = public_registry_for(scope["project_id"], scope["public_repo"])
            report, excerpts = _public_lookup(question, previews, ask, registry, check_scope,
                                               scope, deadline, queries=queries)
            if report["state"] == "ok":
                report["preview_count"] = len(excerpts)
            receipt = _retain_public(root, scope, cutoff, report, references)
            if not excerpts:
                return receipt, []
            source = registry.discovery_named(report["source"])
            if source is None or source.approval() != report["grant_sha256"]:
                return {**receipt, "previews_withheld": True}, []
            return receipt, [dict(item, snippet=text)
                             for item, text in zip(report["items"], excerpts, strict=True)]

        result = _shortlist(root, question, ask, find, check_scope, public_lookup=lookup)
    elif search_mode == "ripgrep":
        result = _ripgrep_shortlist(root, question, ask, find, check_scope, read=read)
        result["search_mode"] = search_mode
    else:
        result = _shortlist(root, question, ask, find, check_scope)
    check_scope()
    return {**result, "scope": scope}
