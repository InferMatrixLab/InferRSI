"""Verify retained knowledge references in candidate rounds."""

from ..records import atomic_capture, decision_capture, knowledge_capture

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
            # Sealed Reads retain the atomic receipt instead of a retrieval display.
            pinned = capture.get("request", {}).get("mode") == "pinned_selection"
            if pinned:
                search = next((entry for entry in contexts if entry["kind"] == "knowledge_search"
                               and entry["path"] == reference.get("search_ref")), None)
                scope = ("diagnosis_id", "reference_epoch", "stage_id")
                if (not search or any(search.get(key) != reference.get(key) for key in scope)
                        or not atomic_capture.matches_scoped_read(
                            capture, reference, read_retained(search),
                        )):
                    raise ValueError("Cite a sealed Read bound to its registered Find")
            if not any(not separator or entry["ref"] == item
                       for entry in knowledge_capture.delivered_contexts(capture)):
                raise ValueError("Cite an item with delivered resources from this context")
            if not pinned and (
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
        if not isinstance(delivered, list):
            raise ValueError("Cite a Read receipt that delivered resources")
        decision_capture.check_service(reference, capture)
        if "decision_registration" in reference:
            if not any(not separator or context["ref"] == item
                       for context in knowledge_capture.delivered_contexts(capture)):
                raise ValueError("Cite a delivered Record decision")
            continue
        if not any(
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
