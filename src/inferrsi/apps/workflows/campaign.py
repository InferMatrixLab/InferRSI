"""Connect Knowledge values to the campaign records that Harness keeps.

Harness records never import Knowledge. This module supplies the backend
vocabulary, the selection default, the context projection and the capture
orchestration they need: it calls the reader, keeps the retrieval envelope
the reader returned and hands Harness only the bytes to store.
"""

from __future__ import annotations

from pathlib import Path

from inferrsi.harness import executor, manager
from inferrsi.harness.indexer import ranking as indexer_ranking
from inferrsi.harness.records import atomic_capture, campaign_records, knowledge_capture
from inferrsi.knowledge.atomic._skill_selection import validate_relevance_method
from inferrsi.knowledge.atomic.delivery import (
    PROVENANCE_FIELDS,
    assemble_context_text,
    context_item,
)
from inferrsi.knowledge.atomic.ranking_policy import managed_ranking_policy
from inferrsi.knowledge.atomic.reader import AtomicReader, PinnedSource
from inferrsi.knowledge.atomic.source_catalog import BACKENDS

from .knowledge import capture_contexts, prepare_retrieval


def create_campaign(root: Path, campaign_id: str, *, target: float | None = None,
                    noise: float | None = None, synthetic: bool = False,
                    backend: str | None = None, profile_first: bool = False) -> Path:
    """Create a campaign manifest that accepts the Knowledge backend names."""
    return campaign_records.create_campaign(
        root, campaign_id, target=target, noise=noise, synthetic=synthetic, backend=backend,
        profile_first=profile_first, backends=BACKENDS,
    )


def capture_selection(root: Path, source: PinnedSource, reference: str, *,
                      permits, **request) -> dict:
    """Supply the same Reader as an ordinary read to the managed campaign."""
    return manager.run_session(
        manager.SelectSessionKnowledge(session=root, reference=reference, **request),
        knowledge_reader=AtomicReader(source, permits=permits), assemble_text=assemble_context_text,
        ranking_policy_for=managed_ranking_policy, assess_packaged=executor.assess_packaged_task,
    )


def capture_context(root: Path, *, context_id: str, reader, query: str = "",
                    relevance: str | None = None,
                    relevance_method: str | None = None,
                    ids: list[str] | None = None, revisions: dict[str, str] | None = None,
                    kind: str | None = None, repo: str | None = None, tier: str | None = None,
                    backend: str | None = None, scenario: str | None = None,
                    limit: int = 5, context_bytes: int = 65536,
                    sources: tuple[str, ...] = ("package",),
                    ranking_policy=None,
                    diagnosis_binding: dict | None = None) -> tuple[Path, str]:
    """Save a bounded snapshot of explicit materials or a filtered inventory."""
    document = prepare_context(
        root, context_id=context_id, reader=reader, query=query, relevance=relevance,
        relevance_method=relevance_method, ids=ids, revisions=revisions, kind=kind, repo=repo,
        tier=tier, backend=backend, scenario=scenario, limit=limit, context_bytes=context_bytes,
        sources=sources, ranking_policy=ranking_policy, diagnosis_binding=diagnosis_binding,
    )
    return knowledge_capture.store_capture(root, document)


def prepare_context(root: Path, *, context_id: str, reader, query: str = "",
                    relevance: str | None = None,
                    relevance_method: str | None = None,
                    ids: list[str] | None = None, revisions: dict[str, str] | None = None,
                    kind: str | None = None, repo: str | None = None, tier: str | None = None,
                    backend: str | None = None, scenario: str | None = None,
                    limit: int = 5, context_bytes: int = 65536,
                    sources: tuple[str, ...] = ("package",),
                    ranking_policy=None,
                    diagnosis_binding: dict | None = None) -> dict:
    """Collect and project a context in memory for validation by its caller."""
    if revisions and not ids:
        raise ValueError("Revision pins require explicit IDs (--id-ref)")
    validate_relevance_method(relevance_method)
    if query.strip() or (relevance is not None and not ids):
        raise ValueError("Use find QUERY --session DIR for discovery. "
                         "A snapshot accepts --relevance only with --id-ref.")
    campaign = knowledge_capture.capture_campaign(root, context_id)
    pins = {"revisions": revisions} if revisions else {}
    ranking = {"ranking_policy": ranking_policy} if ranking_policy is not None else {}
    result = reader.collect(
        query, ids=ids, kind=kind, repo=repo, tier=tier, backend=backend,
        scenario=scenario, limit=limit, relevance=relevance,
        relevance_method=relevance_method, context_bytes=context_bytes, **pins, **ranking,
    )
    observation = result.get("retrieval")
    source_types = list(sources)
    if isinstance(observation, dict):
        source_types = observation.get("request", {}).get("sources", source_types)
    selection = result.get("selection") or {}
    request = {
        "query": query, "relevance": relevance,
        "relevance_method": selection.get("method") or relevance_method,
        "ids": ids, "kind": kind, "repo": repo, "tier": tier,
        "backend": backend, "scenario": scenario, "limit": limit,
        "context_bytes": context_bytes, "sources": source_types, **pins,
    }
    if ranking_policy is not None:
        effective = ranking_policy.receipt()
        indexer_ranking.check_returned_ranking(observation, effective)
        request["ranking_policy"] = effective
    if _supplies_no_observation(result):
        # Such a reader gets the record this entry wrote before observations
        # existed: the same fields, order and bytes, with no empty provenance.
        contexts = capture_contexts(result)
        return knowledge_capture.prepare_capture(
            campaign_id=campaign["campaign_id"], context_id=context_id,
            # Only the source categories are kept; store and checkout paths can be private.
            request={**request, "ids": ids or []},
            selection=result.get("selection"),
            items=[context_item(view) for view in result.get("items", [])],
            omissions=result.get("omissions", []),
            context_omissions=result.get("context_omissions", []),
            context_budget=result.get("context_budget"),
            context_bytes_used=result.get("context_bytes"),
            contexts=contexts,
            assembled_text=assemble_context_text(contexts),
            diagnosis_binding=diagnosis_binding,
        )
    return prepare_retrieval(campaign, context_id, result, request,
                              "campaign capture-context", diagnosis_binding)


def _supplies_no_observation(result: dict) -> bool:
    """Whether a result has neither a retrieval observation nor any item provenance."""
    return not isinstance(result.get("retrieval"), dict) and not any(
        key in view for view in result.get("items", []) for key in PROVENANCE_FIELDS)


def save_retrieval(root: Path, *, context_id: str, result: dict,
                   request: dict | None = None, wrapper: str | None = None,
                   diagnosis_binding: dict | None = None) -> tuple[Path, str]:
    """Explicitly retain a search/collect result without executing another search.

    The caller owns this local capture. Review/redact the bundle before sharing;
    hashes attest bytes, not publication permission or actual model use.
    """
    campaign = knowledge_capture.capture_campaign(root, context_id)
    document = prepare_retrieval(campaign, context_id, result, request, wrapper, diagnosis_binding)
    return knowledge_capture.store_capture(root, document)


def verify_capture(raw: bytes) -> tuple[dict | None, str]:
    """Return the capture and ``verified``, or ``None`` and a fixed reason code.

    Harness checks the stored bytes. This adds that the assembled text is the
    Knowledge projection of the listed resources, so a reader sees exactly the
    text those resources produce.
    """
    document, state = knowledge_capture.verify_capture(raw)
    if document is None:
        return None, state
    if document["request"].get("mode") == "pinned_selection":
        try:
            atomic_capture.verify_stored(document)
        except (KeyError, TypeError, ValueError, AttributeError):
            return None, "atomic_receipt_mismatch"
    if assemble_context_text(document["contexts"]) != document["assembled_text"]:
        return None, "assembly_mismatch"
    return document, "verified"
