"""Prepare and validate managed knowledge searches."""

from typing import NamedTuple

from ..records import decision_capture
from ..records.evidence import sanitized_text
from .ranking import check_context_ranking


def check_find_return(plan, result, *, query, limit):
    """Check the projected Find result before retaining a search receipt."""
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
    mode = scope.get("search_mode", "find")
    if mode not in ("find", "ripgrep"):
        raise ValueError("Unknown session search mode")
    if mode == "ripgrep" and (not plan or not scope["no_external"] or "decision" in scope
                              or retained_source is not None or scope["explain"]):
        raise ValueError("ripgrep requires an ordinary local knowledge search")
    backend = scope["backend"] or campaign_backend
    settings = plan.get("external_knowledge")
    external_enabled = (
        settings and not scope["no_external"]
        and sealed is None and plan.get("evaluation_mode") != "service_reuse"
        and (backend is None or backend == settings["backend"])
    )
    if external_enabled:
        query = sanitized_text(query, "", limit=None)
    find_options = dict(
        kinds=tuple(k.strip() for k in scope["kinds"].split(",") if k.strip()),
        backend=backend, repo=scope["repo"], tier=scope["tier"], scenario=scope["scenario"],
        revisions=scope["revisions"],
        limit=scope["limit"], explain=scope["explain"], ranking_policy=policy,
    )
    if "decision" in scope:
        if sealed is None or not scope["no_external"]:
            raise ValueError("Session decisions require a sealed local source")
        local, decision = sealed.session_decisions(
            scope["decision"], backend=backend, service=retained_source is not None,
        )
        source = local.find_source(
            query, **find_options, decision=decision, retained_source=retained_source,
        )
    else:
        source = (reader.find_source(query, **find_options, retained_source=retained_source)
                  if sealed is None else sealed.find_source(query, **find_options))
    if mode == "ripgrep":
        if source.ripgrep is None:
            raise ValueError("This knowledge source does not support ripgrep")
        result = source.ripgrep(remaining_time)
    else:
        tokens, expanded, ranked = source.rank()
        result = source.project(tokens, expanded, len(ranked), ranked[:scope["limit"]])
    check_find_return(plan, result, query=query, limit=scope["limit"])
    request = {
        "query": query, "relevance": query, "relevance_method": "find-lexical-v1",
        "ranking_policy": result["ranking_policy"], "backend": backend,
        "scenario": scope["scenario"], "limit": scope["limit"], "kinds": scope["kinds"],
        "repo": scope["repo"], "tier": scope["tier"], "sources": result["sources"],
    }
    if mode == "ripgrep":
        request["relevance_method"] = "ripgrep-literal-v1"
        request["search_mode"] = result["search_mode"] = mode
    if scope["no_external"]:
        request["external_source"] = "none"
    if scope["revisions"]:
        request["revisions"] = scope["revisions"]
    if sealed is not None:
        request["knowledge_generation"] = sealed.generation
        result["knowledge_generation"] = sealed.generation
    if "decision" in scope:
        request["decision"] = scope["decision"]
        items = [decision_capture.register(hit, request, service=retained_source is not None)
                 for hit in result["items"]]
    else:
        fields = (*_HIT, "match_read_start") if mode == "ripgrep" else _HIT
        items = [{key: hit[key] for key in fields if key in hit} for hit in result["items"]]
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
    if "decision" in request:
        display = decision_capture.find_display(request, result["matched"], len(items))
    else:
        display = {key: value for key, value in result.items()
                   if key not in ("items", "external", "searchspace_source")}
        display["context_bytes_used"] = 0
    delivery = prepare_delivery(request=request, items=items, display=display)
    external_search = {**external, **settings} if external is not None else None
    return PreparedFind(delivery, external_search)
