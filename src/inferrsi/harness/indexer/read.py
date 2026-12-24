"""Prepare pinned knowledge reads and external page continuations."""

import hashlib
import re
from typing import NamedTuple

from ..records import atomic_capture, decision_capture, knowledge_capture
from .ranking import check_context_ranking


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


def _retained_source(search, hit, retained_source_for):
    if retained_source_for is None:
        return None
    snapshot = f"knowledge/sources/{search['context_id']}"
    if search.get("source_snapshot") != snapshot:
        raise ValueError("This Find has no retained source bytes; run Find again before reading")
    return retained_source_for(snapshot, hit["id"])


def _decision_read(search, selection, plan, prepare_delivery, sealed_source_for,
                   retained_source_for):
    request = search["request"]
    hit = next((item for item in search["items"] if item["ref"] == selection["ref"]), None)
    if (not hit or hit["revision"] != selection["revision"] or selection["source_flags"]
            or selection.get("material") or selection.get("omit_resources")
            or any(selection.get(k) is not None
                   for k in ("layer", "finding", "resource", "byte_range"))):
        raise ValueError("Use the registered Record decision and optional --max-bytes")
    budget = selection.get("max_bytes")
    if budget is None:
        budget = knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES
    if type(budget) is not int or not 0 <= budget <= knowledge_capture.MAX_CONTEXT_CAPTURE_BYTES:
        raise ValueError("Invalid decision budget")
    sealed = sealed_source_for() if sealed_source_for else None
    if sealed is None or sealed.generation != request["knowledge_generation"]:
        raise ValueError("Use the original Find generation for this session Read")
    check_context_ranking(plan, search)
    service = retained_source_for is not None
    reader, query = sealed.session_decisions(
        request["decision"], backend=request["backend"], service=service,
    )
    registered = hit["decision_receipt"]
    view, context = reader.verified_decision_hit(
        hit, decision=query, registered=registered, max_bytes=budget,
        retained_source=_retained_source(search, hit, retained_source_for),
    )
    request = {**request, "search_ref": selection["search_ref"], "mode": "decision_view",
               "max_bytes": budget}
    item = {key: hit[key] for key in ("ref", "revision", "kind")}
    display = {k: v for k, v in view.items() if k != "decision_view"}
    body = context if context["content"] else None
    expected = decision_capture.check_read(request, item, display, body, service=service)
    if (view["decision_view"] != expected
            or view["decision_receipt"]["binding"] != registered["binding"]):
        raise ValueError("Read differs from the registered Record decision")
    return PreparedRead(prepare_delivery(
        request=request, items=[item], display=display, contexts=[body] if body else [],
    ))


def prepare_read(
    ticket, registered_find, selection, *, reader, plan, prepare_delivery, prepare_pinned,
    retained_source_for=None, sealed_source_for=None,
) -> PreparedRead:
    """Read one pinned hit from a registered Find and prepare its delivery."""
    if "decision" in registered_find["request"]:
        return _decision_read(registered_find, selection, plan, prepare_delivery,
                              sealed_source_for, retained_source_for)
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
    retained_source = _retained_source(registered_find, hit, retained_source_for)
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
            if resource.startswith("-"):
                argv.append(f"--resource={resource}")
            else:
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
