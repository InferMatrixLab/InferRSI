"""Experimental synchronous advice for one ordinary session, explicitly requested by Apps."""

import time
from pathlib import Path

from ..records import knowledge_capture
from . import _state
from ._runtime import session_runtime_identity


def _scope(root):
    with _state._locked(root):
        plan, state = _state._load(root, read_only=True)
        if plan.get("evaluation_mode") == "service_reuse":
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


def _research(root, question, provider, find, read, check_scope):
    query = _text(provider("query", {"question": question}), 512)
    check_scope()
    found = find(root, query)
    hits = [hit for hit in found["items"] if hit.get("read_args")]
    previews = [{"title": h["title"][:256], "summary": (h.get("summary") or "")[:512]}
                for h in hits]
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
        for resource in context["resources"]:
            if resource.get("content_encoding", "utf-8") == "utf-8":
                sources.append(({"receipt": reference, "ref": context["ref"],
                                 "revision": context["revision"],
                                 "resource": resource["path"]}, resource["content"]))
    return sources[:3]


def consult_session(root, question, *, provider=None, find=None, read=None):
    """Consult local knowledge through the session-scoped Find and Read adapters.

    The provider accepts an absolute monotonic deadline and returns a query, a zero-based index
    or cited advice. None at selection or advice time means abstain. Only Manager calls tools.
    """
    if provider is None:
        return {"status": "disabled"}
    if find is None or read is None:
        raise ValueError("Knowledge consultation requires Find and Read adapters")
    _text(question, 2048)
    root = Path(root).resolve()
    scope, cutoff = _scope(root)
    deadline = time.monotonic() + (cutoff - time.time())

    def check_scope():
        if _scope(root) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")

    def ask(stage, payload):
        return provider(stage, payload, deadline=deadline)

    sources = _research(root, question, ask, find, read, check_scope)
    check_scope()
    result = _consult(ask, question, sources)
    check_scope()
    return {**result, "scope": scope}
