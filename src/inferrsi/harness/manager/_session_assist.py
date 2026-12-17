"""Opt-in knowledge retrieval for an ordinary session."""

import time
from pathlib import Path

from ..records import knowledge_capture, service_io
from . import _state
from ._runtime import session_runtime_identity


def _scope(root):
    with _state._locked(root):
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


def _shortlist(root, question, provider, find, check_scope, *, search_mode="find"):
    literal = search_mode == "ripgrep"
    queries = provider("literals" if literal else "plan", {"question": question})
    if not isinstance(queries, list) or len(queries) != 3:
        raise ValueError("Expected three search queries")
    queries = [_text(query, 512) for query in queries]
    if literal and any(c in query for query in queries for c in "\r\n\0"):
        raise ValueError("ripgrep requires single-line search literals")
    queries = [query.strip() for query in queries]
    if len({" ".join(query.casefold().split()) for query in queries}) != 3:
        raise ValueError("Expected three distinct search queries")

    references, by_source = [], {}
    matches = {}
    for query in queries:
        check_scope()
        found = find(root, query, search_mode=search_mode) if literal else find(root, query)
        references.append(found["reference"])
        for hit in found["items"]:
            if hit.get("read_args"):
                key = (hit.get("authority"), hit["kind"], hit["id"], hit.get("revision"))
                by_source.setdefault(key, hit)
                if literal:
                    matches.setdefault(key, []).append(query)

    hits = list(by_source.values())
    count = min(5, len(hits))
    check_scope()
    previews = [dict(hit, index=i) for i, hit in enumerate(_previews(hits))]
    if literal:
        for preview, key in zip(previews, by_source, strict=True):
            preview["matched_literals"] = matches[key]
    request = {"question": question, "hits": previews, "count": count}
    indices = provider("shortlist", request) if hits else []
    if (not isinstance(indices, list) or len(indices) != count
            or any(type(i) is not int or not 0 <= i < len(hits) for i in indices)
            or len(set(indices)) != count):
        raise ValueError(f"Expected {count} distinct search hit indices")
    return {"status": "shortlist", "references": references, "items": [hits[i] for i in indices]}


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
                    search_mode="find"):
    """Return ranked, readable Find hits, or explicit advice from a pinned Read."""
    if provider is None:
        return {"status": "disabled"}
    if find is None or (advice and read is None):
        raise ValueError("Missing session knowledge adapter")
    if search_mode not in ("find", "ripgrep") or (advice and search_mode != "find"):
        raise ValueError("Use find for --advice or choose find or ripgrep for a shortlist")
    _text(question, 2048)
    root = Path(root).resolve()
    scope, cutoff = _scope(root)
    deadline = time.monotonic() + (cutoff - time.time())

    def check_scope():
        if _scope(root) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")

    def ask(stage, payload):
        return provider(stage, payload, deadline=deadline)

    if advice:
        sources = _research(root, question, ask, find, read, check_scope)
        check_scope()
        result = _consult(ask, question, sources)
    else:
        result = _shortlist(root, question, ask, find, check_scope, search_mode=search_mode)
        if search_mode != "find":
            result["search_mode"] = search_mode
    check_scope()
    return {**result, "scope": scope}
