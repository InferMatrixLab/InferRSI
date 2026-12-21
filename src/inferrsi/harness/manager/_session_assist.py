"""Opt-in knowledge retrieval for an ordinary session."""

import hashlib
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
        if plan.get("task_source") != "project" or not plan.get("public_repo"):
            raise ValueError("Public search requires --public-repo or --public-sources at start")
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
    policy = scope["public_repo"]
    sources = registry.discovery_names()
    pins = (tuple(e["source"] for e in policy["sources"]) if isinstance(policy, dict)
            else (policy,))
    if not sources or sources != pins:
        return {"state": "not_enabled", "items": []}, ()
    payload = {"question": question, "hits": previews}
    selection = {}
    if isinstance(policy, dict):
        eligible = {}
        for i, query in enumerate(queries):
            try:
                eligible[i] = _literal(query)
            except ValueError:
                continue
        if not eligible:
            return {"state": "unavailable", "reason": "invalid_literal", "items": []}, ()
        allowed = {}
        for i, name in enumerate(sources):
            accepts = getattr(registry.discovery_named(name), "allows_query", None)
            indices = [j for j, query in eligible.items() if accepts is None or accepts(query)]
            if indices:
                allowed[i] = indices
        if not allowed:
            return {"state": "not_enabled", "reason": "query_export_disabled", "items": []}, ()
        choice = provider("public_source", {
            **payload, "sources": list(sources), "queries": list(queries),
            "eligible_source_indices": list(allowed), "queries_by_source": allowed,
            "eligible_query_indices": list(eligible),
        })
        check_scope()
        if choice is None:
            return {"state": "skipped", "items": []}, ()
        if (not isinstance(choice, dict) or set(choice) != {"source_index", "query_index"}
                or type(choice["source_index"]) is not int
                or choice["source_index"] not in allowed
                or type(choice["query_index"]) is not int
                or not 0 <= choice["query_index"] < len(queries)):
            return {"state": "unavailable", "reason": "invalid_selection", "items": []}, ()
        index = choice["query_index"]
        if index not in eligible:
            return {"state": "unavailable", "reason": "invalid_literal", "items": []}, ()
        if index not in allowed[choice["source_index"]]:
            return {"state": "not_enabled", "reason": "query_export_disabled", "items": []}, ()
        spec, literal = sources[choice["source_index"]], eligible[index]
        selection = {"source": spec, "query_index": index}
    else:
        spec, = sources
        literal = provider("public_query", {**payload, "source": spec})
        check_scope()
        if literal is None:
            return {"state": "skipped", "items": []}, ()
        literal = _literal(literal)
    result = registry.discover(spec, literal, deadline=deadline, limit=12)
    check_scope()
    report = {**result.record, **selection,
              "literal_sha256": hashlib.sha256(literal.encode()).hexdigest()}
    return report, result.previews


def _retain_public(root, scope, cutoff, report, references):
    # Keep discovery separate from the session's citable Read deliveries.
    with _state._locked(root):
        if _scope_locked(root, public=True) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")
        record = {**report, "scope": scope, "local_searches": references}
        if report.get("query_exported"):
            # Remote titles and URLs can echo the query. Retain fingerprints only.
            record["items"] = [{"sha256": item["sha256"]} for item in report["items"]]
        ref = _state._store_knowledge(root, "public_search", scope["round"], record)
    fields = ("state", "matched", "truncated", "selection", "source", "query_index",
              "provider", "query_exported",
              "preview_count", "reason")
    return {"reference": ref, **{k: report[k] for k in fields if k in report}}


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
                key = (hit.get("authority"), hit["kind"], hit["id"], hit.get("revision"))
                by_source.setdefault(key, hit)

    hits = list(by_source.values())
    check_scope()
    previews = [dict(hit, index=i) for i, hit in enumerate(_previews(hits))]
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
    return sources[:3]


def consult_session(root, question, *, provider=None, find=None, read=None, advice=False,
                    public_registry_for=None):
    """Return ranked, readable Find hits, or explicit advice from a pinned Read."""
    if provider is None:
        return {"status": "disabled"}
    if find is None or (advice and read is None):
        raise ValueError("Missing session knowledge adapter")
    if public_registry_for is not None and advice:
        raise ValueError("--search-public cannot be combined with --advice")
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
            # Commit only metadata. Revalidate the pin before releasing any excerpt.
            receipt = _retain_public(root, scope, cutoff, report, references)
            if not excerpts:
                return receipt, []
            source = registry.discovery_named(report.get("source", scope["public_repo"]))
            if source is None or source.approval() != report["grant_sha256"]:
                return {**receipt, "previews_withheld": True}, []
            return receipt, [dict(item, snippet=text)
                             for item, text in zip(report["items"], excerpts, strict=True)]

        result = _shortlist(root, question, ask, find, check_scope, public_lookup=lookup)
    else:
        result = _shortlist(root, question, ask, find, check_scope)
    check_scope()
    return {**result, "scope": scope}
