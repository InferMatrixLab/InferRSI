"""Prepare and check managed knowledge deliveries against their frozen policy."""

import hashlib
from typing import NamedTuple

from ..records import atomic_capture, knowledge_capture
from ..records.evidence import sanitized_text


def require_ranking_policy(recorded, effective):
    if (not isinstance(recorded, dict) or not isinstance(effective, dict)
            or type(recorded.get("version")) is not int
            or not isinstance(recorded.get("weights"), dict)
            or any(type(value) not in (int, float) for value in recorded["weights"].values())
            or recorded != effective):
        raise ValueError("Frozen ranking policy changed or is incomplete, use its original runtime")


def resolve_frozen_ranking(plan, ranking_policy_for, *, read_only=False):
    if read_only and "ranking_policy" not in plan:
        return None
    recorded = plan.get("ranking_policy")
    if not isinstance(recorded, dict) or not isinstance(recorded.get("id"), str):
        raise ValueError("Missing frozen ranking policy, use the original runtime to resume")
    if ranking_policy_for is None:
        raise ValueError("A resolver for the frozen ranking policy is required")
    source = plan.get("ranking_policy_source")
    if source is None:
        policy = ranking_policy_for(recorded["id"])
    elif source == "configuration":
        try:
            policy = ranking_policy_for(recorded)
        except ValueError as error:
            raise ValueError(
                "Frozen ranking policy changed or is incomplete, use its original runtime"
            ) from error
    else:
        raise ValueError("Unknown frozen ranking policy source, use the original runtime")
    effective = (policy.configuration() if plan.get("evaluation_mode") == "service_reuse"
                 else policy.receipt())
    require_ranking_policy(recorded, effective)
    return policy


def check_context_ranking(plan, context):
    if "ranking_policy" in plan:
        request = context.get("request") if isinstance(context, dict) else None
        recorded = request.get("ranking_policy") if isinstance(request, dict) else None
        require_ranking_policy(recorded, plan["ranking_policy"])


def check_returned_ranking(observation, effective):
    selection = observation.get("selection") if isinstance(observation, dict) else None
    recorded = selection.get("ranking_policy") if isinstance(selection, dict) else None
    try:
        require_ranking_policy(recorded, effective)
    except ValueError as error:
        raise ValueError("Delivered ranking policy differs from the frozen session") from error


def _check_dispatched_request(recorded, expected, lane):
    if not isinstance(recorded, dict) or any(
        key not in recorded or type(recorded[key]) is not type(value) or recorded[key] != value
        for key, value in expected.items()
    ):
        raise ValueError(f"{lane} knowledge receipt differs from its dispatched request")


def ordinary_delivery(root, plan, *, context_id, binding, reader, prepare_context, **request):
    """Validate the prepared capture and its underlying retrieval before Manager retains it."""
    context = prepare_context(root, context_id=context_id, reader=reader,
                              diagnosis_binding=binding, **request)
    if (not isinstance(context, dict) or context.get("context_id") != context_id
            or context.get("diagnosis_binding") != binding):
        raise ValueError("Knowledge capture differs from its dispatched request")
    expected = {key: request[key] for key in ("query", "relevance", "scenario", "limit",
                                             "context_bytes")}
    expected["relevance_method"] = request["relevance_method"] or "find-lexical-v1"
    _check_dispatched_request(context.get("request"), expected, "Ordinary")
    observation = context.get("retrieval")
    _check_dispatched_request(observation.get("request") if isinstance(observation, dict) else None,
                              expected, "Ordinary")
    check_context_ranking(plan, context)
    if "ranking_policy" in plan:
        check_returned_ranking(observation, plan["ranking_policy"])
    return _capture_delivery(context_id, context, "delivered_context")


def pinned_delivery(root, plan, *, context_id, binding, reader, assemble_text, **request):
    """Verify the exact bodies and record refusals against the frozen session policy."""
    context = atomic_capture.prepare_selection(
        root, context_id=context_id, reader=reader, assemble_text=assemble_text,
        diagnosis_binding=binding, ranking_policy=plan.get("ranking_policy"), **request,
    )
    check_context_ranking(plan, context)
    delivered = context["selection"]["status"] == "delivered"
    return _capture_delivery(context_id, context,
                             "delivered_context" if delivered else "knowledge_refusal")


def _capture_delivery(context_id, context, kind):
    reference = {"path": f"knowledge/{context_id}.json",
                 "sha256": hashlib.sha256(knowledge_capture.capture_bytes(context)).hexdigest(),
                 "kind": kind}
    return {"reference": reference, "context": context}


def check_find_return(plan, result, *, query, limit):
    """Check the reader's Find result before retaining a search receipt."""
    if (not isinstance(result, dict) or result.get("query") != query
            or not isinstance(result.get("items"), list) or len(result["items"]) > limit):
        raise ValueError("Find receipt differs from its dispatched request")
    check_context_ranking(plan, {"request": result})


# Only portable Find data goes in an immutable capture. The installed launcher and
# session directory belong to this invocation, not the material's identity.
_HIT = (
    "material_ref", "revision", "body_resource", "material_read_args", "id", "authority", "kind",
    "path", "title", "summary", "state", "score", "source", "source_location", "applicability",
    "limitations", "limitations_withheld", "findings", "findings_withheld",
    "next_read_content_bytes", "matched", "unreadable",
    "repo", "backend", "scenario", "tier", "sources", "locally_verified",
)


class PreparedFind(NamedTuple):
    delivery: dict
    external_search: dict | None


def prepare_find(
    ticket, scope, query, *, reader, campaign_backend, plan, policy, prepare_delivery,
    external_provider_for, remaining_time, retained_source, sealed,
) -> PreparedFind:
    """Run a scoped search and prepare its delivery under the caller's session lock."""
    backend = scope["backend"] or campaign_backend
    settings = plan.get("external_knowledge")
    external_enabled = (
        settings and not scope["no_external"]
        and (backend is None or backend == settings["backend"])
    )
    if external_enabled:
        if ticket.round_number is None:
            raise ValueError("Round budget consumed, run independent final evaluation")
        query = sanitized_text(query, "", limit=None)
    find_options = dict(
        kinds=tuple(k.strip() for k in scope["kinds"].split(",") if k.strip()),
        backend=backend, repo=scope["repo"], tier=scope["tier"], scenario=scope["scenario"],
        revisions=scope["revisions"],
        limit=scope["limit"], explain=scope["explain"], ranking_policy=policy,
    )
    if sealed is None:
        result = reader.find(query, **find_options, retained_source=retained_source,
                             pin_material=True)
    else:
        result = sealed.find_scoped(query, **find_options)
    check_find_return(plan, result, query=query, limit=scope["limit"])
    request = {
        "query": query, "relevance": query, "relevance_method": "find-lexical-v1",
        "ranking_policy": result["ranking_policy"], "backend": backend,
        "scenario": scope["scenario"], "limit": scope["limit"], "kinds": scope["kinds"],
        "repo": scope["repo"], "tier": scope["tier"], "sources": result["sources"],
    }
    if scope["no_external"]:
        request["external_source"] = "none"
    if scope["revisions"]:
        request["revisions"] = scope["revisions"]
    if sealed is not None:
        request["knowledge_generation"] = sealed.generation
        result["knowledge_generation"] = sealed.generation
    items = [{key: hit[key] for key in _HIT if key in hit} for hit in result["items"]]
    for item in items:
        item["ref"] = item.get("material_ref") or f"{item['authority']}:{item['id']}"
        argv = list(item.get("material_read_args", ()))
        for flag in ("--skill-root", "--store"):
            if flag in argv:
                argv[argv.index(flag) + 1] = flag[2:].upper().replace("-", "_")
        if argv:
            item["material_read_args"] = argv
    external = None
    if external_enabled:
        remaining = remaining_time()
        external = (external_provider_for(plan).search(
            query, settings=settings, limit=scope["limit"], timeout=remaining,
        ) if remaining > 0 else {"state": "timeout", "items": [], "count": 0})
        result["no_match"] = (
            False if result["matched"] or external["items"]
            else (True if external["state"] == "ok" else None)
        )
    display = {key: value for key, value in result.items()
               if key not in ("items", "external", "searchspace_source")}
    display["context_bytes_used"] = 0
    delivery = prepare_delivery(request=request, items=items, display=display)
    external_search = {**external, **settings} if external is not None else None
    return PreparedFind(delivery, external_search)
