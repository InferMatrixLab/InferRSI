"""Experimental synchronous advice for one ordinary session, explicitly requested by Apps."""

import time
from hashlib import sha256
from pathlib import Path

from ..records import knowledge_capture
from . import _state
from ._runtime import session_runtime_identity


def _scope(root, *, knowledge):
    with _state._locked(root):
        plan, state = _state._load(root, read_only=True)
        if plan.get("evaluation_mode") == "service_reuse":
            raise ValueError("Assistant prototype requires an ordinary session")
        if plan["runtime_identity"] != session_runtime_identity():
            raise ValueError("Session requires its frozen runtime")
        _state._active(state, reserve=plan["final_reserve_seconds"])
        if knowledge:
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


def _text(value, byte_limit, *, allow_blank=False):
    if not isinstance(value, str) or len(value.encode()) > byte_limit:
        raise ValueError("Expected text within the assistant byte budget")
    if not allow_blank and not value.strip():
        raise ValueError("Expected nonempty text")
    return value


def _consult(provider, question, sources, *, measurement):
    # Only text actually sent in this call is eligible for citation.
    exposed = [body.encode()[:4096].decode("utf-8", errors="ignore") for _, body in sources]
    has_evidence = any(text.strip() for text in exposed)
    details = {}
    if measurement is not None:
        input_bytes = len(measurement.encode())
        sent = exposed[0].encode() if has_evidence else b""
        details["measurement"] = {
            "input_bytes": input_bytes, "sent_bytes": len(sent),
            "sent_sha256": sha256(sent).hexdigest(), "truncated": len(sent) < input_bytes,
        }
    reply = None
    if has_evidence:
        reply = provider("advise", {"question": question, "excerpts": exposed})
    if reply is None:
        return {"status": "no_evidence", **details}
    if not isinstance(reply, dict):
        raise ValueError("Expected an advice response")
    index = reply.get("excerpt")
    if type(index) is not int or not 0 <= index < len(sources):
        raise ValueError("Unknown excerpt")
    quote = _text(reply.get("quote"), 1024)
    start = exposed[index].encode().find(quote.encode())
    if start < 0:
        raise ValueError("Quote was not in the delivered excerpt")
    return {**details, "status": "advice", "suggestion": _text(reply.get("suggestion"), 2048),
            "citation": {**sources[index][0], "start_byte": start,
                         "end_byte": start + len(quote.encode()), "quote": quote}}


def _research(root, question, provider, find, read, check_scope):
    query = _text(provider("query", {"question": question}), 512)
    check_scope()
    found = find(root, query)
    hits = [hit for hit in found["items"] if hit.get("read_args")][:5]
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


def consult_session(root, question, *, provider=None, measurement=None, find=None, read=None):
    """Apps selects one role: supply measurement text, or scoped Find and Read adapters.

    The provider accepts an absolute monotonic deadline and returns a query, a zero-based index
    or cited advice. None at selection or advice time means abstain. Only Manager calls tools.
    """
    if provider is None:
        return {"status": "disabled"}
    knowledge = measurement is None
    if (knowledge and (find is None or read is None)) or (
        not knowledge and (find is not None or read is not None)
    ):
        raise ValueError("Select exactly one assistant role")
    _text(question, 2048)
    root = Path(root).resolve()
    scope, cutoff = _scope(root, knowledge=knowledge)
    deadline = time.monotonic() + (cutoff - time.time())

    def check_scope():
        if _scope(root, knowledge=knowledge) != (scope, cutoff):
            raise ValueError("Assistant session scope changed")

    def ask(stage, payload):
        return provider(stage, payload, deadline=deadline)

    if knowledge:
        sources = _research(root, question, ask, find, read, check_scope)
    else:
        text = _text(measurement, 65536, allow_blank=True)
        sources = [({"kind": "caller_measurement", "sha256": sha256(text.encode()).hexdigest()},
                    text)]
    check_scope()
    result = _consult(ask, question, sources, measurement=measurement)
    check_scope()
    return {**result, "scope": scope}
