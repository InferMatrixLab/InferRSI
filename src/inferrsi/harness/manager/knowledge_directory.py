"""Optional knowledge delivery. The managed runtime never imports this adapter."""

from __future__ import annotations

import json
import re
import shutil
import time
from functools import partial
from pathlib import Path

from ..indexer import directory, ranking
from ..records import knowledge_capture, service_io
from ..records.atomic_json import (
    REPLACE_ATTEMPTS,
    REPLACE_DELAY_SECONDS,
    durable_write_json,
    sync_directory,
)
from ..records.evidence import bounded_record_bytes
from . import _state
from ._runtime import session_runtime_identity

_PENDING = ".directory.pending"


def _rename(staging, target):
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            staging.rename(target)
            return
        except PermissionError as error:
            if (getattr(error, "winerror", None) not in (5, 32) or target.exists()
                    or attempt + 1 == REPLACE_ATTEMPTS):
                raise
            time.sleep(REPLACE_DELAY_SECONDS * (attempt + 1))


def _finish_directory(root, staging, target, items):
    folder = staging if staging.exists() else target
    if not folder.is_dir():
        raise ValueError("Missing registered knowledge directory")
    if folder == staging and target.exists():
        raise ValueError("Conflicting knowledge directory")
    for item in items:
        path = service_io.safe_path(folder, item["file"])
        if path.stat().st_nlink != 1:
            raise ValueError("Linked file in knowledge directory")
        directory.verified_file(root, folder.name, item)
        if folder == staging:
            path.chmod(0o444)
    if folder == staging:
        _rename(staging, target)


def _recover(root):
    """Reconcile only the marked delivery against durable state under the session lock."""
    marker = service_io.safe_path(root, _PENDING)
    if not marker.exists():
        return None
    raw, _ = bounded_record_bytes(root, _PENDING, 1024)
    reference = json.loads(raw) if raw else None
    if (not isinstance(reference, dict) or reference.keys() != {"path", "kind", "sha256"}
            or not re.fullmatch(r"knowledge/directory-[0-9a-f]{32}\.json",
                                str(reference.get("path")))
            or not re.fullmatch(r"[0-9a-f]{64}", str(reference.get("sha256")))
            or reference.get("kind") not in ("knowledge_directory", "delivered_context")):
        raise ValueError("Invalid pending directory record")
    capture = service_io.safe_path(root, reference["path"])
    identifier = capture.stem
    _, state = _state._control(root)
    matches = [r for r in state["contexts"] if r["path"] == reference["path"]]
    if matches and (len(matches) != 1 or any(matches[0].get(k) != v for k, v in reference.items())):
        raise ValueError("Pending directory differs from registered delivery")
    if matches or capture.exists():
        record = knowledge_capture.read_retained(root, reference)
        if record.get("context_id") != identifier:
            raise ValueError("Pending directory differs from retained capture")
    if reference["kind"] == "knowledge_directory":
        staging = service_io.safe_path(root, "." + identifier)
        target = service_io.safe_path(root, identifier)
        if matches:
            _finish_directory(root, staging, target, record["items"])
        elif staging.exists():
            shutil.rmtree(staging)
    if not matches:
        capture.unlink(missing_ok=True)
    marker.unlink()
    sync_directory(root)
    return matches[0] if matches else None


def _publish(root, plan, state, ticket, delivery, contents):
    """Stage privately and expose a directory only after registration has committed."""
    reference = delivery["reference"]
    staging = service_io.safe_path(root, "." + ticket.context_id)
    if (staging.exists() or service_io.safe_path(root, ticket.context_id).exists()
            or service_io.safe_path(root, reference["path"]).exists()):
        raise ValueError("Knowledge delivery already exists")
    durable_write_json(root / _PENDING, reference, exclusive=True)
    try:
        if contents:
            staging.mkdir(mode=0o700)
            for path, raw in contents.items():
                target = staging / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as stream:
                    stream.write(raw)
        _state._active(state, reserve=plan["final_reserve_seconds"])
        _state._commit_knowledge(root, ticket, delivery)
    finally:
        _recover(root)


def _response(root, reference, record):
    if reference["kind"] == "delivered_context":
        source = Path(record["request"]["search_ref"]).stem
        return {"file": f"{source}/{record['request']['file']}", "reference": reference}
    identifier = record["context_id"]
    return {**record["retrieval"]["display"], "id": identifier, "path": str(root / identifier),
            "reference": reference}


def session_directory(root: Path, *, cite, catalog, ranking_policy_for, assemble_context):
    """Admit browsing and citation through the existing managed knowledge checks."""
    root = root.resolve()
    campaign = knowledge_capture.capture_campaign(root, "directory")
    if not campaign.get("managed_optimization") or service_io.is_service_record(campaign):
        raise ValueError("A knowledge directory requires an eligible optimization session")
    with _state._locked(root):
        plan, state = _state._load(root)
        if service_io.is_service_record(plan):
            raise ValueError("A knowledge directory requires an eligible optimization session")
        number = _state._knowledge_round(plan, state)
        if plan.get("knowledge_allowed") is not True or number is None:
            raise ValueError("No remaining knowledge round")
        ticket = _state._knowledge_request(plan, state, action="directory", round_number=number)
        if plan["runtime_identity"] != session_runtime_identity():
            raise ValueError("Optimization runtime changed, use its frozen runtime to resume")
        ranking.resolve_frozen_ranking(plan, ranking_policy_for)
        recovered = _recover(root)

        def registered(location, kind):
            return _state._registered_knowledge_search(state, ticket, location, kind)

        if (recovered and recovered["round"] == number
                and registered(recovered["path"], recovered["kind"])):
            ref = {key: recovered[key] for key in ("path", "kind", "sha256")}
            response = _response(root, ref, knowledge_capture.read_retained(root, ref))
            if response.get("file") == cite:
                return response
        if cite is None:
            delivery, contents = directory.export(root, catalog(), campaign, plan, ticket)
        else:
            identifier, _, path = cite.partition("/")
            ref = registered(f"knowledge/{identifier}.json", "knowledge_directory")
            if ref is None:
                raise ValueError("Use a directory from this session and current diagnosis")
            prepare = partial(
                _state._prepare_scoped_knowledge, campaign, (number, ticket.binding),
                context_id=ticket.context_id, assemble_context=assemble_context,
            )
            delivery = directory.citation(root, ref, path, prepare)
            contents = {}
        _publish(root, plan, state, ticket, delivery, contents)
        return _response(root, delivery["reference"], delivery["context"])
