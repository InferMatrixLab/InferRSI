"""Read-only package-data catalog. Knowledge text is never executable."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable
from datetime import date
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from ...resources.repository_packs import REPO_TYPES
from . import _source_snapshot
from .delivery import observation
from .ranking_policy import DEFAULT_RANKING_POLICY, RankingPolicy
from .record_contract import index_records

if TYPE_CHECKING:
    from .knowledge_find import Corpus

# Learning scope does not imply that a repository has a runnable target adapter.
# Legacy repository-pack records retain their contribution tier; an independent
# peer card can describe a different learning use case for the same source repo.
KNOWLEDGE_SCOPES = {
    "contribution": (*REPO_TYPES, "vllm_ascend", "inferrsi"),
    "dependency": (
        "flashinfer", "flashattention", "pytorch", "triton", "diffusers", "transformers", "mlx"
    ),
    "peer": (
        "sglang", "tensorrt_llm", "lmdeploy", "xdit", "cache_dit", "qwen3_tts_engine", "deepinfer",
        "edge_dit", "ready"
    ),
}
KNOWLEDGE_REPOS = tuple(
    dict.fromkeys(repo for repos in KNOWLEDGE_SCOPES.values() for repo in repos)
)
BACKENDS = ("cpu", "cuda", "rocm", "ascend", "musa", "mlx")
SCENARIO_ALIASES = {
    "diffusion.t2i": "diffusion.image_generation",
    "diffusion.t2v": "diffusion.video_generation",
}

# These package references were published before their scope was narrowed to MLX.
# Keep the old namespace for identity only. Filtering uses the registered backend.
_PUBLISHED_COMMON_MLX_SKILLS = frozenset({
    "audit-h3-metal-fasth3-semantics", "audit-h3-runtime-residency",
    "generation-cache-lifecycle", "lazy-evaluation-stream-lifetimes", "lithos-metal",
})


def packaged_skill_id(name: str, backend: str) -> str:
    """Return the stable catalog ID for a skill registered by name and backend."""
    namespace = "common" if backend == "mlx" and name in _PUBLISHED_COMMON_MLX_SKILLS else backend
    return f"inferrsi.{namespace}.skills.{name.replace('-', '_')}"


def _package_files(root):
    """Use extended Windows paths for physical package I/O, leaving Traversables intact."""
    if os.name == "nt" and isinstance(root, Path):
        from .generation import filesystem_root

        return filesystem_root(root)
    return root


def _is_installed_library(root, installed: Path) -> bool:
    """Compare resolved roots before using a Windows alias for package I/O."""
    return root == installed or (
        os.name == "nt" and _package_files(root) == _package_files(installed)
    )


def _walk(root, prefix=()):
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        parts = (*prefix, child.name)
        if child.is_dir():
            yield from _walk(child, parts)
        else:
            yield parts, child


def _validate_source_fields(source: dict, record_id: str) -> None:
    extra = source.keys() - {
        "id", "url", "locator", "commit", "content_sha256",
        "type", "authors", "accessed_at", "rechecked_at", "trial",
    }
    if extra:
        raise ValueError(f"{record_id}: unsupported v2 source fields: {sorted(extra)}")
    if "type" in source and (not isinstance(source["type"], str) or not source["type"].strip()):
        raise ValueError(f"{record_id}: invalid source type")
    if "authors" in source:
        authors = source["authors"]
        if not isinstance(authors, list) or not authors or not all(
            isinstance(author, str) and author.strip() for author in authors
        ):
            raise ValueError(f"{record_id}: invalid source authors")
    for field in ("accessed_at", "rechecked_at"):
        if field not in source:
            continue
        value = source[field]
        try:
            if date.fromisoformat(value).isoformat() != value:
                raise ValueError
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{record_id}: expected YYYY-MM-DD for source {field}") from exc


def _validate_attribution(source, version: int, record_id: str) -> None:
    if (not isinstance(source, dict) or not isinstance(source.get("url"), str)
            or not re.fullmatch(r"https://[^/\s]+(?:/\S*)?", source["url"])):
        raise ValueError(f"Knowledge requires source attribution and revision: {record_id}")
    if version == 2:
        _validate_source_fields(source, record_id)
    if version == 2 and "content_sha256" in source:
        digest = source["content_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid source content_sha256: {record_id}")
        if "commit" not in source:
            return
    commit = source.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Knowledge requires source attribution and revision: {record_id}")


TRIAL_FIELDS = ("project", "session", "id", "arm")


def _validate_trial(source: dict, record_id: str) -> None:
    trial = source["trial"]
    if ("content_sha256" not in source or not isinstance(trial, dict)
            or trial.keys() != set(TRIAL_FIELDS)
            or not all(isinstance(s, str) and s and s == s.strip() for s in trial.values())):
        raise ValueError(f"{record_id}: expected exact trial identity and content_sha256")


def _validate_record(
    record: dict, repo: str, parts: tuple[str, ...], tier: str = "contribution"
) -> None:
    required = ("id", "title", "repo", "backend", "component", "scenario", "status", "summary")
    if not isinstance(record, dict) or any(
        not isinstance(record.get(key), str) or not record[key].strip() for key in required
    ):
        raise ValueError(f"Incomplete knowledge record: {repo}/{'/'.join(parts)}")
    version = record.get("schema_version")
    versions = (1,) if record.get("index_type") == "packaged-skill" else (1, 2)
    if type(version) is not int or version not in versions:
        raise ValueError(f"Unsupported knowledge schema: {record['id']}")
    if version == 1 and record.get("index_type") != "packaged-skill":
        claims = record.get("claims", [])
        actions = record.get("recommendations", [])
        item_fields = {"id", "review", "use", "when", "evidence_refs"}
        if ("when" in record or not isinstance(claims, list) or not isinstance(actions, list)
                or any(not isinstance(action, str) for action in actions)
                or any(not isinstance(c, dict) or c.keys() & item_fields for c in claims)):
            raise ValueError(f"Item-level fields require Record v2: {record['id']}")
    # Existing schema-v1 records retain their IDs and default to contribution.
    if record.get("tier", "contribution") != tier:
        raise ValueError(f"Knowledge tier disagrees with path: {record['id']}")
    if len(parts) != 3:
        raise ValueError("Knowledge path must be BACKEND/COMPONENT/ENTRY.json")
    backend, component, filename = parts
    if backend not in (*BACKENDS, "common"):
        raise ValueError(f"Unknown knowledge backend: {backend}")
    if (record["repo"], record["backend"], record["component"]) != (repo, backend, component):
        raise ValueError(f"Knowledge scope disagrees with path: {record['id']}")
    if record.get("index_type") == "packaged-skill" and (repo, component) == ("inferrsi", "skills"):
        expected_id = packaged_skill_id(filename[:-5], backend)
    else:
        expected_id = f"{repo}.{backend}.{component}.{filename[:-5].replace('-', '_')}"
    if record["id"] != expected_id:
        raise ValueError(f"Knowledge ID disagrees with path: {record['id']}")
    if not record["scenario"].startswith(component + "."):
        raise ValueError(f"Knowledge scenario disagrees with component: {record['id']}")
    sources = record.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"Knowledge has no source: {record['id']}")
    for source in sources:
        _validate_attribution(source, version, record["id"])
        if version == 2 and "trial" in source:
            _validate_trial(source, record["id"])
    verification = record.get("verification", {})
    if not isinstance(verification, dict) or not isinstance(
        verification.get("locally_verified"), bool
    ):
        raise ValueError(f"Knowledge requires an explicit verification state: {record['id']}")
    if record["status"] == "imported" and verification["locally_verified"]:
        raise ValueError(f"Imported knowledge must state locally_verified=false: {record['id']}")


REPOSITORY = _source_snapshot.REPOSITORY
COMPILED = "_compiled"
INPUTS = "inputs.json"


DEFAULT_RECOMMENDATIONS = [
    "Read the pinned SKILL.md and its prerequisites before choosing this procedure.",
    "Read the packaged references and owner-local cases alongside the procedure.",
]


def recommendations(metadata: dict) -> list[str]:
    """Owner-supplied procedure advice, or generic navigation when absent.

    A declared empty list means the owner states there is no procedure-specific
    advice; it is not the same as an absent field and does not fall back.
    """
    if "recommendations" in metadata:
        return list(metadata["recommendations"])
    return list(DEFAULT_RECOMMENDATIONS)


def _split_skill_metadata(header: str) -> tuple[str, dict | None]:
    """Separate the Agent Skills metadata.inferrsi block without importing YAML."""
    # Only the canonical literal-block representation is read without PyYAML.
    # The source builder checks its interpretation against the full YAML mapping.
    section = re.search(r"^metadata:[ \t]*(?:#[^\n]*)?\r?\n", header, re.MULTILINE)
    if section is None:
        if re.search(r"""^metadata:.*\binferrsi['"]?\s*:""", header, re.MULTILINE):
            raise ValueError("Use a metadata.inferrsi literal block of JSON with 2/4-space indents")
        return header, None
    rest = header[section.end():]
    next_field = re.search(r"^[^ \t#\r\n]", rest, re.MULTILINE)
    end = section.end() + next_field.start() if next_field else len(header)
    children = header[section.end():end]
    marker = re.search(
        r"^  inferrsi:[ \t]+\|[+-]?[ \t]*(?:#[^\n]*)?\r?\n", children, re.MULTILINE,
    )
    if marker is None:
        if re.search(r"""^ +['"]?inferrsi['"]?\s*:""", children, re.MULTILINE):
            raise ValueError("Use a metadata.inferrsi literal block of JSON with 2/4-space indents")
        return header, None
    block = re.match(r"(?:    [^\n]*(?:\n|$)|\r?\n)+", children[marker.end():])
    if block is None:
        raise ValueError("Missing metadata.inferrsi JSON object")
    data = json.loads(block.group())
    if not isinstance(data, dict):
        raise ValueError("Skill metadata.inferrsi must contain a JSON object")
    siblings = children[:marker.start()] + children[marker.end()+block.end():]
    if any(line.strip() and not line.lstrip().startswith("#") for line in siblings.splitlines()):
        return header[:section.end()] + siblings + header[end:], data
    return header[:section.start()] + header[end:], data


def _skill_search_source(text: str) -> tuple[str, dict | None]:
    """Preserve the original lexical fields. Structured metadata has its own weights."""
    if "inferrsi" not in text:
        return text, None
    match = re.match(r"\A---[ \t]*\r?\n(.*?)^---[ \t]*\r?$", text, re.MULTILINE | re.DOTALL)
    if match is None:
        return text, None
    header, metadata = _split_skill_metadata(match[1])
    return text[:match.start(1)] + header + text[match.end(1):], metadata


def _skill_catalog(root) -> tuple[bytes, bytes, bytes | None]:
    """Return registry and manifest bytes, plus compiled inputs for a local overlay."""
    from ._skill_build import checkout_catalog

    overlay = checkout_catalog(root)
    if overlay is not None:
        return (
            overlay["skill-index.json"].encode(),
            overlay[f"{COMPILED}/{_source_snapshot.MANIFEST}"].encode(),
            overlay[f"{COMPILED}/{INPUTS}"].encode(),
        )
    registry = root.joinpath("skill-index.json").read_bytes()
    return registry, root.joinpath(COMPILED).joinpath(_source_snapshot.MANIFEST).read_bytes(), None


def skill_views(root, *, file_fingerprints=True, record_id: str | None = None,
                _catalog=_skill_catalog):
    """The only compiled inputs are YAML headers and immutable source hashes."""
    raw, manifest, compiled = _catalog(root)
    snapshot = json.loads(manifest)
    # Retained-source Find omits v1 fingerprints. A derived registry always
    # requires proof of the bytes served, even for the hash-free projection.
    version = snapshot.get("schema_version") if isinstance(snapshot, dict) else None
    revision, registry_hash = _source_snapshot._snapshot(
        snapshot, registry_bytes=raw if file_fingerprints or version == 2 else None,
    )
    registry = json.loads(raw)
    if registry.get("schema_version") != 1 or not isinstance(registry.get("skills"), dict):
        raise ValueError("Invalid packaged skill registry")
    entries = registry["skills"]
    if compiled is None:
        compiled = root.joinpath(COMPILED).joinpath(INPUTS).read_bytes()
    inputs = json.loads(compiled)
    if not isinstance(inputs, dict) or (record_id is None and entries.keys() != inputs.keys()):
        raise ValueError("Compiled skill IDs disagree with registry")
    for name, registration in entries.items():
        if record_id is not None and packaged_skill_id(name, registration["backend"]) != record_id:
            continue
        relative = registration["path"]
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or path.name != name or "\\" in relative:
            raise ValueError(f"Invalid registered skill path: {relative}")
        directory = f"{_source_snapshot.LIBRARY}/{relative}"
        owner = root.joinpath(*path.parts)
        data = inputs.get(name)
        if (not isinstance(data, dict) or set(data) != {"header", "files"}
                or not isinstance(data["header"], dict) or not isinstance(data["files"], dict)):
            raise ValueError(f"Invalid compiled inputs for {name}")
        metadata = dict(data["header"])
        if metadata.get("name") != name or not metadata.get("description"):
            raise ValueError(f"Invalid compiled header for {name}")
        fingerprints = data["files"]
        if "SKILL.md" not in fingerprints:
            raise ValueError(f"Missing entry fingerprint for {name}")
        for key, digest in fingerprints.items():
            if (not key or key.startswith("/") or "\\" in key
                    or any(p in {"", ".", ".."} for p in key.split("/"))
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                raise ValueError(f"Invalid source fingerprint for {name}: {key}")
        raw = owner.joinpath("SKILL.md").read_bytes()
        if file_fingerprints and hashlib.sha256(raw).hexdigest() != fingerprints["SKILL.md"]:
            raise ValueError(f"Stale skill metadata for {name}")
        _, embedded = _skill_search_source(raw.decode("utf-8"))
        if embedded is not None:
            if "metadata.json" in fingerprints:
                raise ValueError(f"Skill declares metadata in two files: {name}")
            metadata.update(embedded)
        elif "metadata.json" in fingerprints:
            # A historical compiled snapshot can still be opened at its own pin.
            legacy = owner.joinpath("metadata.json").read_bytes()
            if (file_fingerprints
                    and hashlib.sha256(legacy).hexdigest() != fingerprints["metadata.json"]):
                raise ValueError(f"Stale skill metadata for {name}")
            metadata.update(json.loads(legacy))
        backend = registration["backend"]
        state = metadata.get("status", "unspecified")
        entry = directory + "/SKILL.md"
        hashes = {}
        if file_fingerprints:
            hashes = dict(sorted({
                _source_snapshot.REGISTRY: registry_hash,
                **{f"{directory}/{k}": v for k, v in fingerprints.items()},
            }.items()))
        paths = list(hashes)
        yield {
            "schema_version": 1,
            "id": packaged_skill_id(name, backend),
            "title": name,
            "repo": "inferrsi",
            "tier": "contribution",
            "backend": backend,
            "component": "skills",
            "scenario": "skills.discovery",
            "status": "imported",
            "summary": metadata["description"],
            "tags": metadata.get("tags", []),
            "origin": metadata.get("origin", ["unknown"]),
            "sources": ([{
                "type": "git",
                "url": f"{REPOSITORY}/blob/{revision}/{entry}",
                "commit": revision,
                "paths": paths,
                "content_sha256": hashes[entry],
            }] if file_fingerprints else [{
                "type": "git", "commit": revision, "url": f"{REPOSITORY}/tree/{revision}",
            }]),
            "index_type": "packaged-skill",
            "skill_documents": {
                "original": f"data/skill_library/{relative}/SKILL.md",
            },
            "checkout_ref": f"checkout:{name}",
            "source_files": hashes,
            "skill_metadata": metadata,
            "applicability": metadata.get("applicability", {}),
            "recommendations": recommendations(metadata),
            "limitations": [
                "This generated abstract points to the complete packaged skill; "
                "external evidence and upstream repositories remain source links.",
                "The imported status describes this index, not the original skill; "
                f"its declared status is {state}.",
                "Reading or indexing does not authorize execution, validate efficacy, "
                "promote a candidate or grant a license.",
                "The backend categorizes the procedure's hardware dependency; it does not "
                "certify compatibility, and skills.discovery is a discovery scenario.",
                *metadata.get("limitations", []),
            ],
            "verification": {"locally_verified": False, "evidence_level": "guidance"},
        }


def _unique_members(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate Record field: {name}")
        result[name] = value
    return result


def decode_record(filename: str, raw: bytes) -> dict:
    """Decode the Record envelope. Resolve item identity and edges over the entire snapshot."""
    parts = filename[:-5].split(".", 3)
    if not filename.endswith(".json") or len(parts) != 4:
        raise ValueError(f"Invalid knowledge filename: {filename}")
    repo, backend, component, entry = parts
    record = json.loads(raw, object_pairs_hook=_unique_members)
    if not isinstance(record, dict) or record.get("index_type") == "packaged-skill":
        raise ValueError(f"Invalid authored knowledge record: {filename}")
    tier = record.get("tier", "contribution")
    if not isinstance(tier, str) or repo not in KNOWLEDGE_SCOPES.get(tier, ()):
        raise ValueError(f"Knowledge tier disagrees with repository scope: {filename}")
    _validate_record(record, repo, (backend, component, entry + ".json"), tier)
    if filename != record["id"] + ".json":
        raise ValueError(f"Knowledge ID disagrees with filename: {filename}")
    return record


def authored_records(root) -> list[dict]:
    """Validate all author files, including items that cannot yet be served by this reader."""
    records = []
    authored = root.joinpath("records")
    for item in sorted(authored.iterdir(), key=lambda p: p.name):
        if item.is_file() and (
            item.name in {"README.md", ".DS_Store"}
            or item.name.casefold() in {"desktop.ini", "thumbs.db"}
        ):
            continue
        if not item.is_file() or not item.name.endswith(".json"):
            raise ValueError(f"Unexpected authored knowledge resource: {item.name}")
        records.append(decode_record(item.name, item.read_bytes()))
    index_records(records)
    return records


def knowledge_records(
    *, file_fingerprints: bool = True, include_skill_views: bool = True, _catalog=_skill_catalog,
) -> list[dict[str, Any]]:
    root = _package_files(files("inferrsi")).joinpath("knowledge", "data", "skill_library")
    records = authored_records(root)
    if include_skill_views:
        for view in skill_views(root, file_fingerprints=file_fingerprints, _catalog=_catalog):
            parts = (view["backend"], "skills", view["title"] + ".json")
            _validate_record(view, "inferrsi", parts)
            records.append(view)
    order = {(tier, repo): (t, r) for t, (tier, repos) in enumerate(KNOWLEDGE_SCOPES.items())
             for r, repo in enumerate(repos)}
    records.sort(key=lambda row: (
        order[row.get("tier", "contribution"), row["repo"]], row["id"]
    ))
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Duplicate knowledge ID")
    # The legacy whole-record reader cannot enforce per-item applicability and review.
    records = [row for row in records if row["schema_version"] == 1]
    return records if file_fingerprints else without_file_fingerprints(records)


def without_file_fingerprints(value):
    """Project source attribution without computing or validating file identities."""
    if isinstance(value, dict):
        return {key: without_file_fingerprints(item) for key, item in value.items()
                if key != "source_files" and not any(
                    part in key.lower() for part in ("sha256", "fingerprint", "digest"))}
    if isinstance(value, list):
        return [without_file_fingerprints(item) for item in value]
    return value


def _scoped_records(
    *,
    records: Iterable[dict[str, Any]] | None = None,
    repo: str | None = None,
    tier: str | None = None,
    backend: str | None = None,
    scenario: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if tier is not None and tier not in KNOWLEDGE_SCOPES:
        raise ValueError(f"Unknown knowledge tier: {tier}")
    scenario = SCENARIO_ALIASES.get(scenario, scenario)
    eligible = []
    excluded = {"tier": 0, "repo": 0, "backend": 0, "scenario": 0}
    source = knowledge_records() if records is None else records
    for record in source:
        if tier and record.get("tier", "contribution") != tier:
            excluded["tier"] += 1
            continue
        if repo and record["repo"] != repo:
            excluded["repo"] += 1
            continue
        if backend and record["backend"] not in (backend, "common"):
            excluded["backend"] += 1
            continue
        if scenario:
            declared = record.get("scenario", "")
            if declared != scenario and not (
                declared.endswith(".*") and scenario.startswith(declared[:-1])
            ):
                excluded["scenario"] += 1
                continue
        eligible.append(record)
    return eligible, excluded


def _catalog_corpus(
    records: list[dict[str, Any]], *, file_fingerprints: bool = True,
) -> tuple[Corpus, list[dict[str, Any]]]:
    from .knowledge_find import Corpus, installed_skill_projection, load_documents

    by_id = {record["id"]: record for record in records}
    kinds = ("record",)
    if any(record.get("index_type") == "packaged-skill" for record in records):
        kinds = ("skill", "record")
    documents, document_records = [], []
    for document in load_documents(kinds=kinds, records=records, capture_sources=file_fingerprints):
        record = (
            by_id[document.identity] if document.kind == "record"
            else installed_skill_projection(document, by_id)
        )
        if record is not None:
            # Keep the native identity and source state for Find's ties. The
            # corresponding record supplies the exact package ID and payload.
            documents.append(document)
            document_records.append(record)
    return Corpus(documents), document_records


def list_knowledge(
    *,
    records: Iterable[dict[str, Any]] | None = None,
    repo: str | None = None,
    tier: str | None = None,
    backend: str | None = None,
    scenario: str | None = None,
    limit: int = 10,
    explain: bool = False,
) -> list[dict[str, Any]] | dict[str, Any]:
    """List package records in stable ID order after applying inventory filters."""
    if limit < 1:
        raise ValueError("limit must be positive")
    eligible, excluded = _scoped_records(
        records=records, repo=repo, tier=tier, backend=backend, scenario=scenario,
    )
    items = sorted(eligible, key=lambda record: record["id"])[:limit]
    if not explain:
        return items
    observed = []
    for position, record in enumerate(items, 1):
        data = json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
        observed.append({"ref": "package:" + record["id"], "rank": position,
                         "revision": "catalog-sha256:" + hashlib.sha256(data).hexdigest()})
    retrieval = observation(
        entrypoint="knowledge list",
        request={"query": "", "repo": repo, "tier": tier, "backend": backend,
                 "scenario": SCENARIO_ALIASES.get(scenario, scenario), "limit": limit,
                 "sources": ["package"]},
        selection={"method": None, "scope": "package-records", "ranking_applied": False,
                   "state": "not_requested", "tie_break": None},
        items=observed,
        counts={"considered": len(eligible) + sum(excluded.values()),
                "matched": len(eligible), "returned": len(items),
                "excluded": {**excluded, "query": 0, "item_limit": len(eligible) - len(items)}},
        assembly="not_requested",
    )
    return {"items": items, "retrieval": retrieval}


def search_knowledge(query: str = "", *, ranking_policy: RankingPolicy = DEFAULT_RANKING_POLICY,
                     **filters) -> list[dict[str, Any]] | dict[str, Any]:
    """Historical spelling for filtered inventory. Use find(query, load_corpus(...)) for text."""
    if query.strip():
        raise ValueError("Use find(query, load_corpus(...)) to search for material.")
    result = list_knowledge(**filters)
    if isinstance(result, dict):
        result["retrieval"].update(entrypoint="knowledge search", calls=["knowledge search"])
        result["retrieval"]["request"]["query"] = query
    return result


def lookup_record(
    record_id: str, *, file_fingerprints: bool = True, package_root=None, _catalog=_skill_catalog,
) -> dict | None:
    """Validate a single package owner without parsing unrelated records or skill sidecars."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", record_id):
        return None
    if package_root is None:
        package_root = _package_files(files("inferrsi")).joinpath(
            "knowledge", "data", "skill_library"
        )
    item = package_root.joinpath("records", record_id + ".json")
    record = decode_record(item.name, item.read_bytes()) if item.is_file() else None
    if re.fullmatch(r"inferrsi\.[a-z0-9]+\.skills\.[a-z0-9_]+", record_id):
        for view in skill_views(
            package_root, record_id=record_id, file_fingerprints=file_fingerprints,
            _catalog=_catalog,
        ):
            if record is not None:
                raise ValueError(f"Duplicate knowledge ID: {record_id}")
            _validate_record(view, "inferrsi", (view["backend"], "skills", view["title"] + ".json"))
            record = view
    if record is not None and record["schema_version"] != 1:
        return None
    return record if file_fingerprints else without_file_fingerprints(record)


def get_knowledge(record_id: str) -> dict[str, Any]:
    record = lookup_record(record_id)
    if record is None:
        raise ValueError(f"Unknown knowledge ID: {record_id}")
    return record
