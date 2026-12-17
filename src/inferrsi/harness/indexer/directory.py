"""Session-local views of authorized catalog material. No query, ranking or model."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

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


def _portable(staging, path, identifier):
    # Some Windows hosts still enforce MAX_PATH. Keep the source path in the
    # manifest when presenting a shorter browse name under a deep session.
    if os.name == "nt":
        root = staging.parents[1] / identifier
        if len(str(root / path).encode("utf-16-le")) >= 248 * 2:
            key = hashlib.sha256(path.encode()).hexdigest()[:16]
            short = f"long/{key}{PurePosixPath(path).suffix}"
            if len(str(root / short).encode("utf-16-le")) >= 260 * 2:
                raise ValueError("Choose a shorter session path for the knowledge directory")
            return short
    return path


def export(staging: Path, catalog, backend, plan, prepare, identifier):
    """Use the same scoped snapshot and grant checks as explicit catalog selection."""
    snapshot = catalog.snapshot(backend=backend)
    selections = [
        {"ref": card["ref"], "revision": card["revision"], "questions": [],
         "reason": "Make authorized material available for local browsing"}
        for card in snapshot["cards"]
        if not (card.get("unreadable") or card.get("decision_binding"))
    ]
    result = catalog.complete(snapshot["snapshot_id"], selections, backend=backend,
                              context_bytes=_MAX_BYTES, expansion_depth=0)
    staging.mkdir(mode=0o700)
    files = {}
    total = 0
    omitted = len(result["omissions"])
    for context in result["contexts"]:
        for resource in context["resources"]:
            path = _location(context, resource)
            raw = resource["content"].encode("utf-8")
            if not path or not raw or len(raw) > _MAX_FILE or resource.get("content_encoding"):
                omitted += 1
                continue
            digest = hashlib.sha256(raw).hexdigest()
            prior = files.get(path.casefold())
            if prior:
                if prior["sha256"] == digest:
                    continue
                path = f"variants/{digest[:16]}/{path}"
            path = _portable(staging, path, identifier)
            if path.casefold() in files:
                continue
            total += len(raw)
            if total > _MAX_BYTES:
                raise ValueError("Directory exceeds the local snapshot limit")
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(raw)
            target.chmod(0o444)
            files[path.casefold()] = {
                "file": path, "resource": resource["path"], "ref": context["ref"],
                "revision": context["revision"], "sha256": digest, "bytes": len(raw),
            }
    if not files:
        raise ValueError("No readable material in the authorized catalog")
    info = {"snapshot_id": snapshot["snapshot_id"], "files": len(files), "bytes": total,
            "omitted": omitted, "groups": sorted({f["file"].split("/")[0] for f in files.values()})}
    request = {"relevance_method": "directory-v1", "ranking_policy": plan["ranking_policy"],
               "snapshot_id": snapshot["snapshot_id"], "backend": backend}
    receipt = prepare(action="directory", request=request, items=list(files.values()), display=info)
    return receipt, info


def citation(root, reference, path, prepare):
    """Bind a declared selection to one verified file, never the whole directory."""
    inventory = knowledge_capture.read_retained(root, reference)
    item = next((i for i in inventory["items"] if i["file"] == path), None)
    if item is None:
        raise ValueError("Cite an exact file from the session directory")
    location = f"{inventory['context_id']}/{path}"
    raw, _ = bounded_record_bytes(root, location, _MAX_FILE)
    if (not raw or len(raw) != item["bytes"]
            or hashlib.sha256(raw).hexdigest() != item["sha256"]):
        raise ValueError("Knowledge file has changed or is unavailable")
    resource = {"path": item["resource"], "role": "reference",
                "content": raw.decode("utf-8"), "sha256": item["sha256"]}
    context = {"ref": item["ref"], "revision": item["revision"], "resources": [resource],
               "content_bytes": len(raw), "omissions": []}
    request = {**inventory["request"], "search_ref": reference["path"], "file": path,
               "resource": item["resource"], "mode": "directory_selection"}
    return prepare(action="read", request=request, items=[item], contexts=[context],
                   display={"file": path, "content_resource": item["resource"]})
