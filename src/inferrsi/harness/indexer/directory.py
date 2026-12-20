"""Session-local views of authorized catalog material. No query, ranking or model."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

from inferrsi import __version__

from ..records import knowledge_capture
from ..records.evidence import bounded_record_bytes, relative_location

_MAX_BYTES = 64 << 20
_MAX_FILE = 1 << 20


def _location(context, resource):
    source = resource["path"]
    path = source.removeprefix("data/skill_library/")
    if (relative_location(path) != path or ":" in path
            or any(p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved()
                   for p in PurePosixPath(path).parts)
            or PurePosixPath(path).suffix.lower() not in {".md", ".txt", ".json"}):
        return None
    if "/" not in path:
        group = "cases" if context["ref"].startswith("checkout:case.") else "records"
        path = f"{group}/{hashlib.sha256(context['ref'].encode()).hexdigest()[:12]}/{path}"
    return path


def _portable(root, path, identifier):
    if os.name == "nt":
        root = root / ("." + identifier)
        if len(str(root / path).encode("utf-16-le")) >= 248 * 2:
            key = hashlib.sha256(path.encode()).hexdigest()[:16]
            short = f"long/{key}{PurePosixPath(path).suffix}"
            if len(str(root / short).encode("utf-16-le")) >= 260 * 2:
                raise ValueError("Choose a shorter session path for the knowledge directory")
            return short
    return path


def _omission(ref, path, reason):
    """Retain only portable identifiers and a reason code, never skipped content or details."""
    row = {"reason": reason}
    for key, value in (("ref", ref), ("path", path)):
        if value and relative_location(value) == value:
            row[key] = value
    return row


def export(root: Path, catalog, campaign, plan, ticket):
    """Use the same scoped snapshot and grant checks as explicit catalog selection."""
    backend = campaign.get("backend")
    identifier = ticket.context_id
    snapshot = catalog.snapshot(backend=backend)
    selections = [
        {"ref": card["ref"], "revision": card["revision"], "questions": [],
         "reason": "Make authorized material available for local browsing"}
        for card in snapshot["cards"]
        if not (card.get("unreadable") or card.get("decision_binding"))
    ]
    result = catalog.complete(snapshot["snapshot_id"], selections, backend=backend,
                              context_bytes=_MAX_BYTES, expansion_depth=0)
    contents = {}
    files = {}
    directories = set()
    total = 0
    omissions = [_omission(o.get("ref"), o.get("path"), o["reason"]) for o in result["omissions"]]
    for context in result["contexts"]:
        ref = context["ref"]
        omissions.extend(_omission(ref, o.get("path"), o["reason"])
                         for o in context.get("omissions", ()))
        for resource in context["resources"]:
            path = _location(context, resource)
            raw = resource["content"].encode("utf-8")
            if not path:
                omissions.append(_omission(ref, resource["path"], "unsupported_path"))
                continue
            if resource.get("content_encoding"):
                omissions.append(_omission(ref, resource["path"], "unsupported_encoding"))
                continue
            if not raw or len(raw) > _MAX_FILE:
                reason = "file_too_large" if raw else "empty_content"
                omissions.append(_omission(ref, resource["path"], reason))
                continue
            digest = hashlib.sha256(raw).hexdigest()
            prior = files.get(path.casefold())
            if prior and prior["sha256"] != digest:
                path = f"variants/{digest[:16]}/{path}"
            path = _portable(root, path, identifier)
            key = path.casefold()
            if prior := files.get(key):
                reason = "duplicate_resource" if prior["sha256"] == digest else "path_collision"
                omissions.append(_omission(ref, resource["path"], reason))
                continue
            # Different catalog entries can use the same location as a file and a folder.
            parents = [parent.as_posix() for parent in PurePosixPath(key).parents]
            if key in directories or any(parent in files for parent in parents):
                omissions.append(_omission(ref, resource["path"], "path_collision"))
                continue
            directories.update(parents)
            total += len(raw)
            if total > _MAX_BYTES:
                raise ValueError("Directory exceeds the local snapshot limit")
            contents[path] = raw
            files[key] = {
                "file": path, "resource": resource["path"], "ref": context["ref"],
                "revision": context["revision"], "sha256": digest, "bytes": len(raw),
            }
    if not files:
        raise ValueError("No readable material in the authorized catalog")
    info = {"snapshot_id": snapshot["snapshot_id"], "files": len(files), "bytes": total,
            "omitted": len(omissions),
            "groups": sorted({f["file"].split("/")[0] for f in files.values()})}
    request = {"relevance_method": "directory-v1", "ranking_policy": plan["ranking_policy"],
               "snapshot_id": snapshot["snapshot_id"], "backend": backend}
    selection = {"method": "directory-v1", "ranking_applied": False,
                 "state": "explicit_ids", "ranking_policy": plan["ranking_policy"]}
    observation = {"schema_version": 1, "entrypoint": "directory", "calls": ["directory"],
                   "request": request, "selection": selection, "display": info,
                   "counts": {"matched": None, "returned": len(files)},
                   "items": [{"ref": f["ref"], "revision": f["revision"]} for f in files.values()]}
    inventory = knowledge_capture.prepare_capture(
        campaign_id=campaign["campaign_id"], context_id=identifier,
        captured_by=f"inferrsi directory {__version__}", diagnosis_binding=ticket.binding,
        request=request, selection=selection, items=list(files.values()), omissions=omissions,
        contexts=[], context_omissions=[], context_budget=None, context_bytes_used=0,
        assembled_text="", retrieval=observation,
    )
    digest = hashlib.sha256(knowledge_capture.capture_bytes(inventory)).hexdigest()
    reference = {"path": f"knowledge/{identifier}.json", "kind": "knowledge_directory",
                 "sha256": digest}
    return {"reference": reference, "context": inventory}, contents


def verified_file(root, folder, item):
    location = f"{folder}/{item['file']}"
    raw, _ = bounded_record_bytes(root, location, _MAX_FILE)
    if (not raw or len(raw) != item["bytes"]
            or hashlib.sha256(raw).hexdigest() != item["sha256"]):
        raise ValueError("Knowledge file has changed or is unavailable")
    return raw


def citation(root, reference, path, prepare):
    """Bind a declared selection to one verified file, never the whole directory."""
    inventory = knowledge_capture.read_retained(root, reference)
    item = next((i for i in inventory["items"] if i["file"] == path), None)
    if item is None:
        raise ValueError("Cite an exact file from the session directory")
    raw = verified_file(root, inventory["context_id"], item)
    resource = {"path": item["resource"], "role": "reference",
                "content": raw.decode("utf-8"), "sha256": item["sha256"]}
    context = {"ref": item["ref"], "revision": item["revision"], "resources": [resource],
               "content_bytes": len(raw), "omissions": []}
    request = {**inventory["request"], "search_ref": reference["path"], "file": path,
               "resource": item["resource"], "mode": "directory_selection"}
    return prepare(action="read", request=request, items=[item], contexts=[context],
                   display={"file": path, "content_resource": item["resource"]})
