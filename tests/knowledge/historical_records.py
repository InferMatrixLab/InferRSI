"""Replay pre-cutover descriptors using the frozen Record originals, offline."""

import hashlib
import json
from itertools import groupby

from inferrsi.knowledge.atomic.atom_parts import atom_part
from inferrsi.knowledge.atomic.json import member_spans, stable_json
from inferrsi.knowledge.atomic.knowledge_operations import Bundle
from inferrsi.knowledge.atomic.skill_directory import skill_spans

_MLX_ORIGINAL = {
    "ref": "checkout:lazy-evaluation-stream-lifetimes.original",
    "revision": "sha256:4f4b37b88eaa8720f203ca3c8e087b4a7314b530b2dd7df79c5c97e3ae37192f",
}
_IDENTITY = {"schema_version", "tier", "repo", "backend", "component", "id", "scenario",
             "title", "tags"}
_NAMES = {
    "translations": "translation", "applicability": "scope", "limitations": "limits",
    "skill_documents": "skill-documents", "recommendations": "actions",
    "validation_plan": "validation", "downstream_impact": "transfer",
}


def restore_skill_pins(author, pinned, commit, expected):
    """Replay unchanged attachments only if every affected historical descriptor matches."""
    paired = "61f486ddf6225a66eb75fae9eab37845e8521b47"
    restored = {}
    revisions = {}
    for family in ("atoms", "compositions"):
        for path in (author / family).glob("*.json"):
            spec = json.loads(path.read_bytes())
            meta = spec["metadata"]
            if not meta.get("sources") or meta["sources"][0].get("commit") != paired:
                continue
            for source in [*meta["sources"], *meta.get("attribution", [])]:
                if source.get("commit") == paired:
                    source["commit"] = commit
            restored[path.relative_to(author).as_posix()] = spec
            if family == "compositions":
                for node in meta["composition"]["nodes"].values():
                    node["revision"] = revisions[node["ref"]]
                continue
            (name,) = spec["content"]
            body = (pinned / meta["sources"][0]["path"]).read_bytes()
            bundle = Bundle(meta, {name: body}, {})
            ref = f"{spec['authority']}:{meta['id']}"
            revisions[ref] = bundle.revision
            for key, part in spec.get("parts", {}).items():
                child = atom_part(bundle, body, key, part, skill_spans(body), is_skill=True)
                revisions[f"{ref}.{key}"] = child.revision
    # Computed independently from the tracked descriptors at afed53d2.
    assert hashlib.sha256(stable_json(restored)).hexdigest() == expected
    for name, spec in restored.items():
        (author / name).write_bytes(stable_json(spec))


def _groups(record):
    identity = 0
    for is_identity, fields in groupby(record, _IDENTITY.__contains__):
        if is_identity:
            identity += 1
            name = "identity" if identity == 1 else f"identity-{identity}"
            yield name, "L0", ["/" + key for key in fields]
            continue
        for field in fields:
            if field == "claims":
                for index in range(len(record[field])):
                    yield f"claim-{index}", "L1", [f"/claims/{index}"]
                continue
            name = _NAMES.get(field, field)
            layer = {"translation": "L0", "actions": "L2", "validation": "L2"}.get(name, "L1")
            yield name, layer, ["/" + field]


def historical_pair(raw, commit):
    """Recover the 30 standalone Records and the MLX attachment case used in replay."""
    record = json.loads(raw)
    name = record["id"]
    path = "src/inferrsi/knowledge/data/skill_library/records/" + name + ".json"
    source = {
        "type": "git", "repo": "https://github.com/InferMatrixLab/InferRSI",
        "commit": commit, "path": path, "sha256": hashlib.sha256(raw).hexdigest(),
    }
    metadata = {
        "kind": "knowledge", "state": record["status"], "sources": [source, *record["sources"]],
        "attribution": record.get("attribution", record["sources"]), "entrypoint": "record.json",
        **{key: record[key] for key in ("title", "summary", "applicability", "limitations",
                                         "verification", "repo", "backend", "scenario")},
    }
    policy = {
        "when": {}, "license": "Apache-2.0",
        "permissions": {"read": True, "retain": True, "redistribute": True},
    }
    atom = {
        **policy, "layer": "L3", "source_pointers": [""],
        "source_span": {"source_index": 0, "path": path, "byte_range": [0, len(raw)],
                        "sha256": source["sha256"]},
    }
    parent = Bundle({**metadata, "id": name + ".original", "atom": atom}, {"record.json": raw}, {})
    ref = "package:" + name + ".original"
    nodes = {"original": {"ref": ref, "revision": parent.revision}}
    parts = {}
    members = member_spans(raw)
    navigate, decide = [], []
    for key, layer, pointers in _groups(record):
        start, end = members[pointers[0]].start, members[pointers[-1]].end
        part = {"layer": layer, "byte_range": [start, end], "pointers": pointers,
                "sha256": hashlib.sha256(raw[start:end]).hexdigest()}
        if "skill_documents" in record:
            part["title"] = record["title"] + " — " + ", ".join(p[1:] for p in pointers)
            part["summary"] = record["summary"]
        if key.startswith("claim-"):
            part["summary"] = json.loads(raw[start:end])["description"]
        parts[key] = part
        child = atom_part(parent, raw, key, part, members)
        node = {"ref": ref + "." + key, "revision": child.revision}
        if key.startswith("claim-") or key in {"transfer", "actions"}:
            node["requires"] = ["scope", "limits", "verification", "sources", "status"]
        nodes[key] = node
        if key.startswith("identity") or key in {"summary", "status", "verification"}:
            navigate.append(key)
        if "requires" in node or key in {"summary", "validation", "attribution"}:
            decide.append(key)
    original = {"metadata": parent.metadata, "content": {"record.json": {"source_span": True}},
                "parts": parts}
    routes = {
        "navigate": {"layer": "L0", "required": navigate},
        "decide": {"layer": "L1", "required": decide},
        "act": {"layer": "L2", "required": ["actions", "validation"]},
        "source": {"layer": "L3", "required": ["original"]},
    }
    if "translation" in parts:
        routes["translated-navigation"] = {
            "layer": "L0", "when": {"locale": ["zh-CN"]}, "required": ["translation"],
        }
    resources = ["record.json"]
    spec = {"content": {"record.json": {"record_node": "original"}}}
    if "skill_documents" in record:
        attachment = record["skill_documents"]["original"]
        resources.insert(0, attachment)
        nodes["attachment-1"] = _MLX_ORIGINAL
        routes["source"]["required"].insert(0, "attachment-1")
        spec = {"record_resources": {attachment: "attachment-1", "record.json": "original"}}
    spec["metadata"] = {
        **metadata, "id": name, "required_resources": resources,
        "composition": {**policy, "nodes": nodes, "routes": routes},
    }
    return original, spec
