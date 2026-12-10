"""Prepare and check managed knowledge deliveries against their frozen policy."""

import hashlib
import re
from typing import NamedTuple

from ..records import atomic_capture, knowledge_capture, service_io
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
    effective = (policy.configuration() if service_io.is_service_record(plan)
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
    source = (reader.find_source(query, **find_options, retained_source=retained_source)
              if sealed is None else sealed.find_source(query, **find_options))
    tokens, expanded, ranked = source.rank()
    result = source.project(tokens, expanded, len(ranked), ranked[:scope["limit"]])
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


def prepare_external_read(provider, search, *, search_ref, locator, page, timeout):
    """Deliver a pinned channel hit and return the scalar record for Manager."""
    if type(page) is not int or page < 1:
        raise ValueError("The knowledge page must be a positive integer")
    hit = next((item for item in search.get("items", ()) if item["locator"] == locator), None)
    if search.get("state") != "ok" or hit is None:
        raise ValueError("Supply a versioned hit from the recorded external Find")
    revision = hit.get("revision") or search.get("revision")
    if not revision:
        raise ValueError("The recorded external hit is missing its revision")
    expected_sha256 = hit.get("content_sha256") or hit.get("card_sha256")
    result = provider.read(locator, revision=revision, expected_sha256=expected_sha256,
                           page=page, timeout=timeout)
    if not isinstance(result, dict):
        raise ValueError("Invalid native knowledge delivery")
    digest = result.get("content_sha256")
    body = result.get("text")
    if (result.get("state") != "ok" or result.get("locator") != locator
            or result.get("revision") != revision or type(result.get("page")) is not int
            or result["page"] != page or type(result.get("pages")) is not int
            or result["pages"] < page or not isinstance(body, str) or not body.strip()
            or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("Invalid native knowledge delivery")
    expected_digest = expected_sha256 or hashlib.sha256(body.encode("utf-8")).hexdigest()
    if digest != expected_digest:
        raise ValueError("Native knowledge delivery differs from its recorded digest")
    receipt = {"search_ref": search_ref, "channel": search["channel"], "locator": locator,
               "revision": revision, "status": "delivered", "content_sha256": digest, "page": page}
    return receipt, {"text": body, "page": page, "pages": result["pages"]}


_READ_DISPLAY = (
    "id", "ref", "revision", "kind", "title", "entrypoint", "content_resource",
    "body_resource", "content_view", "content_range", "next_byte_range",
    "sources", "limitations", "applicability",
)


class PreparedRead(NamedTuple):
    delivery: dict


def prepare_read(
    ticket, registered_find, selection, *, reader, plan, prepare_delivery, prepare_pinned,
    retained_source_for=None, sealed_source_for=None,
) -> PreparedRead:
    """Read one pinned hit from a registered Find and prepare its delivery."""
    location = selection["search_ref"]
    hit = next(
        (row for row in registered_find["items"] if row.get("material_ref") == selection["ref"]),
        None,
    )
    if not hit or not hit.get("revision") or hit["revision"] != selection["revision"]:
        raise ValueError("Read requires a hit and revision returned by this Find")
    material_args = hit["material_read_args"]
    for flag in ("--skill-root", "--store", "--installed-library"):
        if (flag in material_args) != (flag in selection["source_flags"]):
            raise ValueError("Use the source arguments returned by the original Find")
    generation = registered_find["request"].get("knowledge_generation")
    if generation is not None:
        sealed = sealed_source_for() if sealed_source_for is not None else None
        if sealed is None or sealed.generation != generation:
            raise ValueError("Use the original Find generation for this session Read")
        if (selection.get("byte_range") is not None or selection.get("material")
                or selection.get("omit_resources")):
            raise ValueError(
                "Sealed session Read accepts --layer, --resource, --finding and --max-bytes"
            )
        resource = selection.get("resource")
        layer = selection.get("layer") or ("L3" if resource is not None else "L0")
        budget = selection.get("max_bytes")
        if budget is None:
            budget = knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES
        delivery = prepare_pinned(
            reader=sealed.retaining_reader(),
            reference=hit["ref"], revision=hit["revision"], layer=layer, resource=resource,
            finding=selection.get("finding"), max_bytes=budget, context={}, search_ref=location,
            knowledge_generation=generation,
        )
        return PreparedRead(delivery)
    if any(selection.get(key) is not None for key in ("layer", "finding", "max_bytes")):
        raise ValueError("Session Find supports a pinned body or --resource read")
    retained_source = None
    if retained_source_for is not None:
        snapshot = f"knowledge/sources/{registered_find['context_id']}"
        if registered_find.get("source_snapshot") != snapshot:
            raise ValueError("This Find has no retained source bytes; run Find again "
                             "before reading")
        retained_source = retained_source_for(snapshot, hit["id"])
    resource = selection.get("resource")
    byte_range = selection.get("byte_range")
    view, context = reader.read_hit(
        hit, resource=resource, byte_range=byte_range, retained_source=retained_source,
    )
    delivered, = context["resources"]
    if (context["ref"] != hit["ref"] or context["revision"] != hit["revision"]
            or delivered["path"] != view["content_resource"]
            or delivered["content"] != view["content"]
            or context["content_bytes"] != len(delivered["content"].encode("utf-8"))):
        raise ValueError("Read did not deliver the pinned resource bytes")
    request = {
        **registered_find["request"], "search_ref": location, "resource": view["content_resource"],
    }
    if byte_range is not None:
        request["byte_range"] = byte_range
    request.pop("context_bytes", None)  # An earlier manual Find may carry a packing budget.
    check_context_ranking(plan, {"request": request})
    display = {key: value for key, value in view.items() if key in _READ_DISPLAY}
    if "next_byte_range" in view:
        argv = list(material_args)
        if resource is not None:
            argv.extend(("--resource", resource))
        display["next_read_args"] = [
            *argv, "--session", ".", "--search-ref", location,
            "--byte-range", *map(str, view["next_byte_range"]),
        ]
    item = {key: hit[key] for key in ("ref", "revision", "title", "kind") if key in hit}
    delivery = prepare_delivery(
        request=request, items=[item], display=display, contexts=[context],
    )
    return PreparedRead(delivery)


_UNSET = object()


def verify_knowledge_refs(contexts, refs, *, read_retained) -> list[str]:
    """Verify candidate knowledge citations against registered session deliveries."""
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        raise ValueError("Knowledge references must be a list of delivered references")
    if len(set(refs)) != len(refs):
        raise ValueError("Cite unique delivered knowledge references")
    delivered = {entry["path"]: entry for entry in contexts
                 if entry["kind"] in ("delivered_context", "external_read")}
    for ref in refs:
        path, separator, item = ref.partition("#")
        reference = delivered.get(path)
        if reference is None or (separator and reference["kind"] != "delivered_context"):
            raise ValueError("Cite a delivered context or external read receipt from this session")
        if reference["kind"] == "delivered_context":
            capture = read_retained(reference)
            if not any(not separator or entry["ref"] == item
                       for entry in knowledge_capture.delivered_contexts(capture)):
                raise ValueError("Cite an item with delivered resources from this context")
            if (
                capture.get("retrieval", {}).get("entrypoint") != "read"
                or not reference.get("search_ref")
                or capture["request"].get("search_ref") != reference["search_ref"]
            ):
                raise ValueError("Cite a scoped Read receipt; legacy captures are audit-only")
    return list(refs)


def verify_service_round_refs(
    contexts, refs, *, reference_epoch, read_capture, stage_id=_UNSET,
) -> list[str]:
    """Verify service-reuse candidate citations against same-session Read receipts."""
    if not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs):
        raise ValueError("Knowledge references must be a list of delivered references")
    if len(set(refs)) != len(refs):
        raise ValueError("Cite unique delivered knowledge references")
    registered = {entry["path"]: entry for entry in contexts}
    searches = {entry["path"] for entry in contexts
                if entry.get("kind") == "knowledge_search"}
    for ref in refs:
        path, separator, item = ref.partition("#")
        reference = registered.get(path)
        if reference is None:
            raise ValueError("Cite a Read receipt retained by this service-reuse session")
        if reference.get("kind") != "delivered_context":
            raise ValueError("Cite a local Read receipt, not a Find or external result")
        search_ref = reference.get("search_ref")
        if not isinstance(search_ref, str) or search_ref not in searches:
            raise ValueError("Cite a local Read receipt retained from a registered Find")
        if reference.get("reference_epoch") != reference_epoch:
            raise ValueError(
                "Cite a Read receipt from the current reference epoch; "
                "read the material again after refreshing references"
            )
        if stage_id is not _UNSET and reference.get("stage_id") != stage_id:
            raise ValueError("Cite a Read receipt from the current evaluation stage")
        capture = read_capture(path)
        retrieval, request = capture.get("retrieval"), capture.get("request")
        if (
            not isinstance(retrieval, dict) or retrieval.get("entrypoint") != "read"
            or not isinstance(request, dict) or request.get("search_ref") != search_ref
        ):
            raise ValueError("Cite a scoped Read receipt from this service-reuse session")
        delivered = capture.get("contexts")
        if not isinstance(delivered, list) or not any(
            isinstance(entry, dict)
            and any(
                isinstance(resource, dict) and resource.get("content")
                for resource in entry.get("resources") or ()
            )
            for entry in delivered
        ):
            raise ValueError("Cite a Read receipt that delivered resources")
        if separator and not any(
            isinstance(entry, dict) and entry.get("ref") == item for entry in delivered
        ):
            raise ValueError("Cite an item delivered by this Read receipt")
    return list(refs)
