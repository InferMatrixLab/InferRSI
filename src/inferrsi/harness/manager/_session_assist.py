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


def _public_lookup(question, previews, provider, search, check_scope, scope, deadline):
    spec = scope["public_repo"]
    literal = provider("public_query", {"question": question, "hits": previews, "source": spec})
    check_scope()
    if literal is None:
        return {"state": "skipped", "items": []}
    literal = _literal(literal)
    found = search(spec, literal, project_id=scope["project_id"], deadline=deadline)
    check_scope()
    return {"literal_sha256": hashlib.sha256(literal.encode()).hexdigest(), **found}


def _retain_public(root, scope, cutoff, report, references):
    # Keep discovery separate from the session's citable Read deliveries.
    with _state._locked(root):
        if _scope_locked(root, public=True) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")
        record = {**report, "scope": scope, "local_searches": references,
                  "items": [{k: v for k, v in item.items() if k != "snippet"}
                            for item in report["items"]]}
        ref = _state._store_knowledge(root, "public_search", scope["round"], record)
    fields = ("state", "matched", "truncated", "selection", "source", "cache_hit",
              "preview_count", "reason")
    return {"reference": ref, **{k: report[k] for k in fields if k in report}}


def _source_action(action, sources, seen):
    if (not isinstance(action, dict) or set(action) != {"source_index", "literal"}
            or type(action["source_index"]) is not int
            or not 0 <= action["source_index"] < len(sources)):
        raise ValueError("Expected a public source index and a literal")
    source = sources[action["source_index"]]
    literal = _literal(action["literal"])
    # Use a conservative duplicate check even when rg's simple case fold differs.
    key = source, literal.casefold()
    if key in seen:
        raise ValueError("Expected a new public source or literal")
    seen.add(key)
    return source, literal


def _search_sources(question, previews, ask, search, check_scope, scope, deadline,
                    current_grant, retain):
    """Choose approved pins by index. Persist each scan before the next model turn."""
    catalog = scope["public_repo"]
    sources = [entry["source"] for entry in catalog["sources"]]
    expected = catalog["grant_sha256"]
    steps, history, seen, leads = [], [], set(), {}

    def withheld():
        status = retain({"state": "not_enabled", "items": []})
        return {**status, "steps": steps, "previews_withheld": bool(leads)}, []

    for _ in range(3):
        check_scope()
        if current_grant() != expected:
            return withheld()
        action = ask("public_step", {"question": question, "hits": previews,
                                     "sources": sources, "previous": history})
        check_scope()
        if current_grant() != expected:
            return withheld()
        if action is None:
            if not steps:
                return retain({"state": "skipped", "items": []}), []
            break
        try:
            source, literal = _source_action(action, sources, seen)
        except ValueError:
            steps.append(retain({"state": "unavailable", "reason": "invalid_action", "items": []}))
            break
        found = search(source, literal, project_id=scope["project_id"], deadline=deadline,
                       catalog=catalog)
        check_scope()
        matches = found["items"][:12]
        report = {**found, "source": source, "preview_count": len(matches),
                  "literal_sha256": hashlib.sha256(literal.encode()).hexdigest()}
        steps.append(retain(report))
        if (current_grant() != expected or found["state"] == "not_enabled"
                or (found["state"] == "ok" and found["grant_sha256"] != expected)):
            return withheld()
        history.append({"source": source, "literal": literal, "state": found["state"],
                        "truncated": found.get("truncated"), "matched": found.get("matched"),
                        "matches": [{"path": h["path"], "snippet": h["snippet"]}
                                    for h in matches]})
        for hit in matches:
            # Let the final ranking see the refined match for a revisited file.
            leads[hit["url"]] = hit
    if current_grant() != expected:
        return withheld()
    completed = sum(step["state"] == "ok" for step in steps)
    state = "ok" if completed == len(steps) else "partial" if completed else "unavailable"
    summary = {"state": state, "steps": steps, "reference": steps[-1]["reference"]}
    return summary, list(leads.values())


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
    public, leads = public_lookup(previews, references) if public_lookup else (None, [])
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
                    public_search=None, public_approval=None):
    """Return ranked, readable Find hits, or explicit advice from a pinned Read."""
    if provider is None:
        return {"status": "disabled"}
    if find is None or (advice and read is None):
        raise ValueError("Missing session knowledge adapter")
    if public_search is not None and advice:
        raise ValueError("--search-public cannot be combined with --advice")
    if public_search is not None and public_approval is None:
        raise ValueError("Missing public repository authorization adapter")
    _text(question, 2048)
    root = Path(root).resolve()
    scope, cutoff = _scope(root, public=public_search is not None)
    deadline = time.monotonic() + (cutoff - time.time())

    def check_scope():
        if _scope(root, public=public_search is not None) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")

    def ask(stage, payload):
        return provider(stage, payload, deadline=deadline)

    if advice:
        sources = _research(root, question, ask, find, read, check_scope)
        check_scope()
        result = _consult(ask, question, sources)
    elif public_search is not None:
        def current_grant():
            return public_approval(scope["project_id"], scope["public_repo"])

        def lookup(previews, references):
            if isinstance(scope["public_repo"], dict):
                return _search_sources(
                    question, previews, ask, public_search, check_scope, scope, deadline,
                    current_grant,
                    lambda report: _retain_public(root, scope, cutoff, report, references),
                )
            if current_grant() is None:
                report = {"state": "not_enabled", "items": []}
            else:
                report = _public_lookup(question, previews, ask, public_search, check_scope,
                                        scope, deadline)
            # Commit the search independently of the model's subsequent ranking.
            receipt = _retain_public(root, scope, cutoff, report, references)
            if report["items"] and current_grant() != report["grant_sha256"]:
                return {**receipt, "previews_withheld": True}, []
            return receipt, report["items"]

        result = _shortlist(root, question, ask, find, check_scope, public_lookup=lookup)
    else:
        result = _shortlist(root, question, ask, find, check_scope)
    check_scope()
    return {**result, "scope": scope}
