"""Assemble deterministic CPU Indexer comparisons from Knowledge and Benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from inferrsi.benchmark.indexer_comparison import (
    DEFAULT_COMPARISON_POLICY,
    compare_arms,
    matches_any_label,
    matches_label,
    validate_comparison_policy,
    validate_query_suite,
)
from inferrsi.knowledge.atomic._skill_selection import candidate_contexts
from inferrsi.knowledge.atomic.knowledge_find import find, installed_skill_root, load_corpus
from inferrsi.knowledge.atomic.knowledge_operations import KnowledgeReader
from inferrsi.knowledge.atomic.ranking_policy import (
    DEFAULT_RANKING_POLICY,
    MANAGED_RANKING_POLICIES,
    RankingPolicy,
    RankingSpace,
)
from inferrsi.knowledge.atomic.ranking_replay import (
    corpus_digest,
    delivery_difference,
    ranked_items,
    replay_binding,
)
from inferrsi.knowledge.atomic.source_catalog import BACKENDS, KNOWLEDGE_SCOPES, packaged_skill_id

from .knowledge import open_knowledge_store

MAX_POLICY_BYTES = 64 * 1024
MAX_SUITE_BYTES = 2 * 1024 * 1024


def _write_json_exclusive(path: Path, value: object) -> None:
    """Publish a complete JSON report atomically without overwriting an existing path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    staged = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent,
        prefix=f"{path.name}.", suffix=".tmp", delete=False,
    )
    temporary = Path(staged.name)
    try:
        with staged as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise ValueError("Output path must not already exist") from exc
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_json_object(path: Path, *, label: str, max_bytes: int) -> tuple[dict, str]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must name a regular JSON file")
    with path.open("rb") as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{label} exceeds {max_bytes} bytes")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError(f"{label} must contain a UTF-8 JSON object") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must contain a UTF-8 JSON object")
    return parsed, _sha256_bytes(raw)


def _item_id(item: Mapping) -> str:
    ref = item.get("material_ref") or item.get("ref") or item.get("id", "")
    return str(ref)


def _verify_registered_identity(
    resolved: RankingPolicy, *, role: str, via_file: bool,
) -> str:
    if resolved.policy_id not in MANAGED_RANKING_POLICIES:
        return "configuration"
    registered = MANAGED_RANKING_POLICIES[resolved.policy_id]
    if via_file and role == "candidate":
        raise ValueError(
            f"Candidate ranking policy cannot reuse a registered policy id: {resolved.policy_id}"
        )
    if resolved.receipt() != registered.receipt():
        raise ValueError(
            f"{role.capitalize()} ranking policy cannot reuse registered policy id "
            f"{resolved.policy_id!r} with a different configuration"
        )
    return "registry"


def _resolve_policy(
    *,
    name: str | None = None,
    config_path: Path | None = None,
    policy: RankingPolicy | None = None,
    role: str,
) -> tuple[RankingPolicy, dict]:
    provided = sum(value is not None for value in (name, config_path, policy))
    if provided != 1:
        raise ValueError(f"Supply exactly one {role} ranking policy source")
    if policy is not None:
        if not isinstance(policy, RankingPolicy):
            raise ValueError(f"{role} policy must be a RankingPolicy")
        source = _verify_registered_identity(policy, role=role, via_file=False)
        return policy, {"source": source, "receipt": policy.receipt()}
    if name is not None:
        if name not in MANAGED_RANKING_POLICIES:
            raise ValueError(
                f"Unknown registered {role} ranking policy: {name}. "
                f"Choose one of: {', '.join(sorted(MANAGED_RANKING_POLICIES))}"
            )
        resolved = MANAGED_RANKING_POLICIES[name]
        return resolved, {"source": "registry", "receipt": resolved.receipt()}
    assert config_path is not None
    config, digest = _read_json_object(
        config_path, label=f"--{role}-file", max_bytes=MAX_POLICY_BYTES,
    )
    resolved = RankingPolicy.from_configuration(config)
    source = _verify_registered_identity(resolved, role=role, via_file=True)
    return resolved, {
        "source": source,
        "file_sha256": digest,
        "receipt": resolved.receipt(),
    }


def _space_from_document(document: Mapping) -> RankingSpace:
    allowed = {"version", "bounds", "base", "fixed", "space_sha256"}
    if not isinstance(document, Mapping) or document.keys() - allowed:
        raise ValueError("Ranking space document contains unknown fields")
    if "bounds" not in document:
        raise ValueError("Ranking space document requires bounds")
    base = (
        RankingPolicy.from_configuration(document["base"])
        if "base" in document
        else DEFAULT_RANKING_POLICY
    )
    if "version" in document and (
        type(document["version"]) is not int or document["version"] != base.version
    ):
        raise ValueError(f"Unsupported ranking space version: {document['version']!r} for base")
    space = RankingSpace(bounds=document["bounds"], base=base)
    if "fixed" in document:
        expected_fixed = space.document()["fixed"]
        if not isinstance(document["fixed"], Mapping) or dict(document["fixed"]) != expected_fixed:
            raise ValueError("Ranking space fixed weights disagree with base and bounds")
    if "space_sha256" in document:
        expected_digest = space.digest()
        if not isinstance(document["space_sha256"], str) or (
            document["space_sha256"] != expected_digest
        ):
            raise ValueError("Ranking space digest mismatch")
    return space


def _scope_key(scope: Mapping) -> tuple[tuple[str, object], ...]:
    items = []
    for key in sorted(scope):
        value = scope[key]
        items.append((key, tuple(value) if isinstance(value, list) else value))
    return tuple(items)


def _scope_label(key: tuple[tuple[str, object], ...]) -> str:
    if not key:
        return "default"
    return ",".join(
        f"{name}={'|'.join(value) if isinstance(value, tuple) else value}"
        for name, value in key
    )


_EXPLICIT_AUTHORITY_PREFIXES = ("package:", "checkout:", "store:")


def _validate_suite_scopes(suite: Mapping) -> None:
    """Validate case scope filters against registered Knowledge vocabularies."""
    for case in suite["cases"]:
        scope = case["scope"]
        backend = scope.get("backend")
        if backend is not None and backend not in BACKENDS:
            raise ValueError(
                f"Unknown knowledge backend {backend!r}. Choose one of {', '.join(BACKENDS)}."
            )
        tier = scope.get("tier")
        if tier is not None and tier not in KNOWLEDGE_SCOPES:
            raise ValueError(f"Unknown knowledge tier: {tier}")


def _installed_skill_aliases(atomic) -> dict[str, str]:
    """Map unqualified stable Skill IDs to their registered refs in one generation."""
    aliases: dict[str, str] = {}
    for ref, entry in atomic.catalog.items():
        registration = entry.get("skill_registration")
        if not isinstance(registration, Mapping):
            continue
        name = registration.get("name")
        backend = registration.get("backend")
        if not isinstance(name, str) or not isinstance(backend, str):
            continue
        stable_id = packaged_skill_id(name, backend)
        if f"package:{stable_id}" in atomic.catalog:
            continue
        existing = aliases.get(stable_id)
        if existing is not None and existing != ref:
            raise ValueError(
                f"Ambiguous installed skill registration for {stable_id}: {existing}, {ref}"
            )
        aliases[stable_id] = ref
    return aliases


def _resolve_unqualified_labels(labels: list[str], aliases: Mapping[str, str]) -> list[str]:
    resolved: list[str] = []
    for label in labels:
        mapped = (
            label
            if label.startswith(_EXPLICIT_AUTHORITY_PREFIXES)
            else aliases.get(label, label)
        )
        if mapped not in resolved:
            resolved.append(mapped)
    return resolved


def _resolve_suite_skill_labels(suite: Mapping, aliases: Mapping[str, str]) -> dict:
    """Resolve unqualified stable Skill IDs from the installed generation's registrations."""
    if not aliases:
        return dict(suite)
    resolved_cases: list[dict] = []
    for case in suite["cases"]:
        relevant = _resolve_unqualified_labels(case["relevant_ids"], aliases)
        forbidden = _resolve_unqualified_labels(case["forbidden_ids"], aliases)
        for rel in relevant:
            for forb in forbidden:
                if matches_label(rel, forb) or matches_label(forb, rel):
                    raise ValueError(
                        f"{case['id']}: relevant_ids and forbidden_ids overlap after "
                        "resolving installed skill IDs"
                    )
        resolved_cases.append({
            **case,
            "relevant_ids": relevant,
            "forbidden_ids": forbidden,
        })
    return {**suite, "cases": resolved_cases}


class _InstalledGenerationReader:
    """Pack and verify pinned hits directly from one installed atomic generation."""

    def __init__(self, atomic) -> None:
        self._atomic = atomic
        self._source = atomic.source
        self._catalog = atomic.catalog
        self._records_by_ref: dict[str, dict] = {}

    def read(self, reference: str, *, revision: str | None = None):
        entry = self._catalog.get(reference)
        if entry is None:
            raise ValueError(f"Unknown installed generation reference: {reference}")
        if revision is None:
            revision = entry["revision"]
        _, bundle = self._source.read_resolved(reference, revision=revision)
        return bundle

    def _record_for(self, reference: str, bundle) -> dict:
        if reference not in self._records_by_ref:
            record: dict = {}
            if self._atomic.records.supports(reference):
                raw = bundle.content.get("record.json")
                if raw is not None:
                    record = json.loads(raw.decode("utf-8"))
            self._records_by_ref[reference] = record
        return self._records_by_ref[reference]

    def pack_find_hits(
        self,
        hits: list[dict],
        *,
        cue: str,
        limit: int,
        context_bytes: int,
        ranking_policy: RankingPolicy = DEFAULT_RANKING_POLICY,
    ) -> dict:
        if type(context_bytes) is not int or context_bytes < 0:
            raise ValueError("A candidate context requires a nonnegative byte limit")
        found_entries = []
        for hit in hits[:limit]:
            ref = hit["material_ref"]
            revision = hit["revision"]
            bundle = self.read(ref, revision=revision)
            authority, _, identity = ref.partition(":")
            view = {**bundle.view(), "authority": authority, "ref": ref}
            if view.get("kind") == "case":
                view.setdefault("title", identity.removeprefix("case."))
            record = self._record_for(ref, bundle)
            found_entries.append((view, record, bundle, hit["body_resource"]))
        if not found_entries:
            return {"contexts": [], "context_omissions": [], "context_bytes": 0}
        contexts, context_omissions, context_used = candidate_contexts(
            found_entries, cue, context_bytes, ranking_policy,
        )
        return {
            "contexts": contexts,
            "context_omissions": context_omissions,
            "context_bytes": context_used,
        }


def _include_legacy_catalog(bundled_seal: str | None = None) -> bool:
    from importlib.resources import files

    from inferrsi.knowledge.atomic.generation import GENERATION_SELECTOR, RELEASE_INTAKE_PIN

    return (
        bundled_seal is None
        and GENERATION_SELECTOR not in os.environ
        and not files("inferrsi").joinpath(RELEASE_INTAKE_PIN).is_file()
    )


def _installed_atomic_generation(bundled_seal: str | None = None):
    from ...knowledge.atomic.library import InstalledKnowledge

    return InstalledKnowledge.for_request(bundled_seal, release_default=True)


def _load_installed_corpus(atomic, scope: Mapping):
    kinds = tuple(scope.get("kinds", ("case", "skill", "record")))
    corpus = atomic.corpus(
        kinds,
        backend=scope.get("backend"),
        repo=scope.get("repo"),
        tier=scope.get("tier"),
        scenario=scope.get("scenario"),
    )
    for document in corpus.documents:
        entry = atomic.catalog.get(document.qualified)
        if entry is None:
            raise ValueError(f"Unknown installed generation reference: {document.qualified}")
        _, bundle = atomic.source.read_resolved(
            document.qualified, revision=entry["revision"],
        )
        document.stored_bundle = bundle
    return corpus


def _verify_context_complete(
    reader: KnowledgeReader | _InstalledGenerationReader,
    context: Mapping,
    required_suffixes: list[str],
) -> bool:
    bundle = reader.read(context["ref"], revision=context["revision"])
    if bundle.revision != context["revision"]:
        return False
    paths: list[str] = []
    for resource in context.get("resources", ()):
        path = resource["path"]
        paths.append(path)
        if path not in bundle.content:
            return False
        data = bundle.content[path]
        if resource.get("locator") == "skill-procedure":
            if _sha256_bytes(data) != resource["source_sha256"]:
                return False
            data = b"".join(data[start:end] for start, end in resource["source_byte_ranges"])
        encoded = resource["content"].encode("utf-8")
        if data != encoded or _sha256_bytes(data) != resource["sha256"]:
            return False
    return all(any(path.endswith(suffix) for path in paths) for suffix in required_suffixes)


def _evaluate_arm(
    cases: list[dict],
    policy: RankingPolicy,
    corpora: Mapping[tuple[tuple[str, object], ...], object],
    reader: KnowledgeReader | _InstalledGenerationReader,
) -> tuple[dict[str, dict], dict[str, list[dict]], dict[str, list[dict]]]:
    observations: dict[str, dict] = {}
    ranked_by_case: dict[str, list[dict]] = {}
    delivered_by_case: dict[str, list[dict]] = {}
    for case in cases:
        cid = case["id"]
        corpus = corpora[_scope_key(case["scope"])]
        backend = case["scope"].get("backend")
        unreadable: list[dict] = []
        found = find(
            case["question"],
            corpus,
            limit=case["limit"],
            pin_material=True,
            unreadable_hits=unreadable,
            ranking_policy=policy,
            backend=backend,
        )
        if unreadable:
            raise ValueError(f"Indexer case {cid} lost a ranked hit during preview")
        hits = [item for item in found["items"] if "revision" in item]
        packed = reader.pack_find_hits(
            hits,
            cue=case["question"],
            limit=case["limit"],
            context_bytes=case["context_bytes"],
            ranking_policy=policy,
        )
        # An unreadable body can hide a forbidden hit even without a top-level omission.
        # Only intentional context budget cuts are scoreable.
        if packed.get("omissions") or any(
            item["reason"] != "context_limit" for item in packed["context_omissions"]
        ):
            raise ValueError(f"Indexer case {cid} lost a ranked hit during packing")
        relevant_ids = case["relevant_ids"]
        delivered_ids: list[str] = []
        complete_relevant_ids: list[str] = []
        delivered_refs: list[dict] = []
        delivered_ref_strs: list[str] = []
        for context in packed["contexts"]:
            ref = context["ref"]
            delivered_ids.append(ref)
            delivered_ref_strs.append(ref)
            delivered_refs.append({"ref": ref})
            if matches_any_label(ref, relevant_ids) and _verify_context_complete(
                reader, context, case["required_resource_suffixes"],
            ):
                complete_relevant_ids.append(ref)
        omitted_ref_strs = [item["ref"] for item in packed["context_omissions"]]

        binding = replay_binding(
            query=case["question"],
            limit=case["limit"],
            ranking_policy=policy.receipt(),
            corpus=corpus,
            backend=backend,
            context_bytes=case["context_bytes"],
        )
        items_projection = ranked_items(found["items"])
        ranked_by_case[cid] = items_projection
        delivered_by_case[cid] = delivered_refs
        observations[cid] = {
            "returned_ids": [_item_id(item) for item in found["items"]],
            "delivered_ids": delivered_ids,
            "omitted_ids": omitted_ref_strs,
            "complete_relevant_ids": complete_relevant_ids,
            "context_bytes_used": packed["context_bytes"],
            "ranked_items": items_projection,
            "delivered_refs": delivered_ref_strs,
            "omitted_refs": omitted_ref_strs,
            "replay_binding": binding,
        }
    return observations, ranked_by_case, delivered_by_case


def compare_indexer_policies(
    *,
    queries_path: Path | None = None,
    query_suite: Mapping | None = None,
    baseline_name: str | None = None,
    baseline_file: Path | None = None,
    baseline_policy: RankingPolicy | None = None,
    candidate_name: str | None = None,
    candidate_file: Path | None = None,
    candidate_policy: RankingPolicy | None = None,
    space_file: Path | None = None,
    space: RankingSpace | None = None,
    context_bytes_override: int | None = None,
    allowed_splits: Iterable[str] | None = None,
    comparison_policy: Mapping | None = None,
    skill_root: Path | None = None,
    installed_library: bool = False,
    store_root: Path | None = None,
    sealed_source=None,
    bundled_seal: str | None = None,
    output_path: Path | None = None,
) -> dict:
    """Compare two Indexer RankingPolicies on CPU against a pinned corpus and query suite."""
    if (queries_path is None) == (query_suite is None):
        raise ValueError("Supply exactly one of queries_path or query_suite")
    if installed_library and skill_root is not None:
        raise ValueError("Specify at most one of --skill-root and --installed-library")
    if context_bytes_override is not None and (
        type(context_bytes_override) is not int or context_bytes_override < 0
    ):
        raise ValueError("--context-bytes must be a nonnegative integer")
    if space_file is not None and space is not None:
        raise ValueError("Specify at most one of space_file and space")
    if output_path is not None:
        if output_path.is_symlink() or output_path.exists():
            raise ValueError("Comparison --output path must not already exist")
        if output_path.parent.exists() and not output_path.parent.is_dir():
            raise ValueError("Comparison --output parent must be a directory")

    validated_policy = validate_comparison_policy(comparison_policy)

    suite_sha256: str | None = None
    if queries_path is not None:
        raw_suite, suite_sha256 = _read_json_object(
            queries_path, label="--queries", max_bytes=MAX_SUITE_BYTES,
        )
    else:
        assert query_suite is not None
        raw_suite = dict(query_suite)
    suite = validate_query_suite(raw_suite, allowed_splits=allowed_splits)
    _validate_suite_scopes(suite)

    if context_bytes_override is not None:
        suite = {
            **suite,
            "cases": [{**case, "context_bytes": context_bytes_override} for case in suite["cases"]],
        }

    base_policy, base_meta = _resolve_policy(
        name=baseline_name, config_path=baseline_file, policy=baseline_policy, role="baseline",
    )
    cand_policy, cand_meta = _resolve_policy(
        name=candidate_name, config_path=candidate_file, policy=candidate_policy, role="candidate",
    )

    space_meta: dict | None = None
    if space_file is not None:
        space_doc, space_sha = _read_json_object(
            space_file, label="--space-file", max_bytes=MAX_POLICY_BYTES,
        )
        space = _space_from_document(space_doc)
        space_meta = {
            "file_sha256": space_sha,
            "space_sha256": space.digest(),
            "document": space.document(),
        }
    elif space is not None:
        if not isinstance(space, RankingSpace):
            raise ValueError("space must be a RankingSpace")
        space_meta = {
            "space_sha256": space.digest(),
            "document": space.document(),
        }

    if space is not None:
        space.check(cand_policy)

    alternate_source = skill_root is not None or store_root is not None
    if sealed_source is not None:
        if alternate_source:
            raise ValueError(
                "Sealed Knowledge generation cannot be combined with --skill-root or --store"
            )
        atomic = sealed_source
    else:
        from inferrsi.knowledge.atomic.generation import GENERATION_SELECTOR

        explicit_generation = GENERATION_SELECTOR in os.environ
        if alternate_source:
            if explicit_generation:
                raise ValueError(
                    "Pinned Knowledge generation cannot be combined with --skill-root or --store"
                )
            if installed_library and _installed_atomic_generation(bundled_seal) is not None:
                raise ValueError("Installed Knowledge generation cannot be combined with --store")
            atomic = None
        else:
            atomic = _installed_atomic_generation(bundled_seal)

    corpora = {}
    corpora_meta = {}
    scoring_suite = suite
    if atomic is not None:
        scoring_suite = _resolve_suite_skill_labels(suite, _installed_skill_aliases(atomic))
        reader = _InstalledGenerationReader(atomic)
        for case in scoring_suite["cases"]:
            key = _scope_key(case["scope"])
            if key not in corpora:
                corpus = _load_installed_corpus(atomic, case["scope"])
                corpora[key] = corpus
                corpora_meta[_scope_label(key)] = {
                    "document_count": len(corpus.documents),
                    "corpus_sha256": corpus_digest(corpus),
                    "sources": list(corpus.sources),
                    "knowledge_generation": atomic.generation,
                }
    else:
        include_package = _include_legacy_catalog(bundled_seal)
        effective_skill_root = installed_skill_root() if installed_library else skill_root
        store = (
            open_knowledge_store(
                store_root=store_root, skill_root=effective_skill_root, writable=False,
            )
            if store_root is not None
            else None
        )
        reader_root = (
            installed_skill_root()
            if effective_skill_root is None and store is None
            else effective_skill_root
        )
        reader = KnowledgeReader(
            skill_root=reader_root, store=store, include_package=include_package,
        )
        for case in scoring_suite["cases"]:
            key = _scope_key(case["scope"])
            if key not in corpora:
                kwargs = {
                    name: (tuple(val) if isinstance(val, list) else val)
                    for name, val in case["scope"].items()
                }
                corpus = load_corpus(
                    effective_skill_root, store=store, include_package=include_package, **kwargs,
                )
                corpora[key] = corpus
                corpora_meta[_scope_label(key)] = {
                    "document_count": len(corpus.documents),
                    "corpus_sha256": corpus_digest(corpus),
                    "sources": list(corpus.sources),
                }

    base_obs, base_ranked, base_delivered = _evaluate_arm(
        scoring_suite["cases"], base_policy, corpora, reader,
    )
    cand_obs, cand_ranked, cand_delivered = _evaluate_arm(
        scoring_suite["cases"], cand_policy, corpora, reader,
    )

    diffs = {
        case["id"]: {
            "ranked": delivery_difference(base_ranked[case["id"]], cand_ranked[case["id"]]),
            "delivered": delivery_difference(
                base_delivered[case["id"]], cand_delivered[case["id"]],
            ),
        }
        for case in scoring_suite["cases"]
    }

    metadata = {
        "baseline_policy": base_meta,
        "candidate_policy": cand_meta,
        "corpora": corpora_meta,
        "context_bytes_override": context_bytes_override,
    }
    if base_policy.version == cand_policy.version:
        metadata["scoring_version"] = base_policy.version
    else:
        metadata["scoring_versions"] = {
            "baseline": base_policy.version, "candidate": cand_policy.version,
        }
    if atomic is not None:
        metadata["knowledge_generation"] = atomic.generation
    if suite_sha256 is not None:
        metadata["query_set_sha256"] = suite_sha256
    if space_meta is not None:
        metadata["ranking_space"] = space_meta

    result = compare_arms(
        scoring_suite,
        base_obs,
        cand_obs,
        policy=validated_policy,
        delivery_differences=diffs,
        metadata=metadata,
    )
    if output_path is not None:
        _write_json_exclusive(output_path, result)
    return result


def indexer_compare_command(args, *, bundled_seal: str | None = None) -> dict:
    """CLI entry point for ``inferrsi benchmarks indexer-compare``."""
    policy = {
        "metrics": list(args.metric) if args.metric else list(DEFAULT_COMPARISON_POLICY["metrics"]),
        "tolerance": args.tolerance,
    }
    baseline_name = None if args.baseline_file is not None else args.baseline
    candidate_name = None if args.candidate_file is not None else args.candidate
    return compare_indexer_policies(
        queries_path=args.queries,
        baseline_name=baseline_name,
        baseline_file=args.baseline_file,
        candidate_name=candidate_name,
        candidate_file=args.candidate_file,
        space_file=args.space_file,
        context_bytes_override=args.context_bytes,
        allowed_splits=args.allowed_split or None,
        comparison_policy=policy,
        skill_root=args.skill_root,
        installed_library=args.installed_library,
        store_root=args.store,
        bundled_seal=bundled_seal,
        output_path=args.output,
    )
