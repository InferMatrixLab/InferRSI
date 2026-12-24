"""Project Knowledge contexts and retrieval observations into caller output."""

from __future__ import annotations

_IDENTITY_FIELDS = ("ref", "revision", "title", "kind", "backend", "scenario")
PROVENANCE_FIELDS = ("authority", "sources", "entrypoint", "skill_documents")


def assemble_context_text(contexts: list[dict]) -> str:
    """Render context views exactly as ``inferrsi collect`` prints them."""
    # A single decision already has a complete JSON envelope. Its receipt
    # covers precisely these bytes. Only combined views need separators.
    if len(contexts) == 1 and contexts[0].get("kind") == "decision_view":
        return contexts[0]["content"]
    lines = []
    for context in contexts:
        if context.get("kind") == "decision_view":
            lines.append(
                f"--- begin context {context['ref']} @ {context['revision']} decision_view ---\n"
            )
            lines.append(context["content"] + "\n")
            lines.append("--- end context decision_view ---\n")
            continue
        for resource in context["resources"]:
            content = resource["content"]
            encoding = " [base64]" if resource.get("content_encoding") == "base64" else ""
            extent = ""
            if bounds := resource.get("content_range"):
                extent = f" [bytes {bounds['start']}..{bounds['end']} of {bounds['total_bytes']}]"
            lines.append(
                f"--- begin context {context['ref']} @ {context['revision']} "
                f"{resource['path']}{extent}{encoding} ---\n"
            )
            lines.append(content if content.endswith("\n") else content + "\n")
            lines.append(f"--- end context {resource['path']} ---\n")
        for omission in context["omissions"]:
            lines.append(f"{omission['path']}\tcontext_omitted\t{omission['reason']}\n")
    return "".join(lines)


def context_item(view: dict, *, provenance: bool = False) -> dict:
    """Keep the identity fields of one collected item.

    ``provenance`` also keeps the item's authority, sources, entrypoint and
    skill documents. It is off by default: an item projected without it has
    exactly the six identity fields, so a caller that supplies no provenance
    stores no empty provenance fields.
    """
    fields = _IDENTITY_FIELDS + PROVENANCE_FIELDS if provenance else _IDENTITY_FIELDS
    return {key: view.get(key) for key in fields}


def observation(*, entrypoint, request, selection, items, counts, assembly):
    """Describe the retrieval separately from its budgeted content."""
    from ... import __version__

    return {
        "schema_version": 1, "entrypoint": entrypoint, "calls": [entrypoint],
        "implementation": {"package": "inferrsi", "version": __version__},
        "request": request, "selection": selection, "items": items, "counts": counts,
        "assembly": assembly,
        "candidate_details": "not_recorded",
    }
