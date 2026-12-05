"""Assemble bounded P1 Indexer evolution from Knowledge, Benchmark and Harness."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from inferrsi.benchmark.indexer_comparison import (
    DEFAULT_COMPARISON_POLICY,
    validate_query_suite,
)
from inferrsi.benchmark.indexer_evolution import (
    canonical_weight_key,
    check_rerun_agreement,
    evaluate_holdout_gate,
    propose_deterministic_weights,
    select_development_candidate,
    validate_disjoint_query_suites,
    validate_evolution_config,
    validate_proposal_envelope,
)
from inferrsi.harness.manager.search.indexer_evolution import (
    IndexerEvolutionController,
    collect_session_trace_evidence,
    validate_dev_session_dirs,
)
from inferrsi.knowledge.atomic.knowledge_find import installed_skill_root, load_corpus
from inferrsi.knowledge.atomic.ranking_policy import (
    MANAGED_RANKING_POLICIES,
    RankingPolicy,
    RankingSpace,
)
from inferrsi.knowledge.atomic.ranking_replay import corpus_digest
from inferrsi.knowledge.atomic.source_catalog import SCENARIO_ALIASES

from ..storage.artifacts import atomic_write_json
from .indexer_comparison import (
    MAX_POLICY_BYTES,
    MAX_SUITE_BYTES,
    _include_legacy_catalog,
    _installed_atomic_generation,
    _installed_skill_aliases,
    _load_installed_corpus,
    _read_json_object,
    _resolve_policy,
    _resolve_suite_skill_labels,
    _scope_key,
    _scope_label,
    _space_from_document,
    _validate_suite_scopes,
    compare_indexer_policies,
)
from .knowledge import open_knowledge_store


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_query_suite_mapping(suite: Mapping) -> str:
    raw = json.dumps(
        suite, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _load_and_pin_query_suite(
    *,
    path: Path | None,
    suite: Mapping | None,
    label: str,
    allowed_split: str,
) -> tuple[dict, str]:
    """Read, validate, and SHA-256-pin a query suite before creating the evolution plan."""
    if path is not None:
        raw_doc, suite_sha256 = _read_json_object(
            path, label=label, max_bytes=MAX_SUITE_BYTES,
        )
    else:
        assert suite is not None
        if not isinstance(suite, Mapping):
            raise ValueError(f"{label} must be a mapping")
        raw_doc = dict(suite)
        suite_sha256 = _hash_query_suite_mapping(raw_doc)
    validate_query_suite(raw_doc, allowed_splits=(allowed_split,))
    return raw_doc, suite_sha256


def _verify_pinned_query_suite(
    *,
    path: Path | None,
    suite: Mapping | None,
    expected_sha256: str,
    label: str,
    allowed_split: str,
) -> dict:
    """Re-read and verify a query suite still matches the SHA-256 frozen in plan.json."""
    raw_doc, actual_sha256 = _load_and_pin_query_suite(
        path=path, suite=suite, label=label, allowed_split=allowed_split,
    )
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{label} changed after evolution plan freeze")
    return raw_doc


def _resolve_evolution_atomic_source(
    *,
    skill_root: Path | None,
    installed_library: bool,
    store_root: Path | None,
    sealed_source=None,
    bundled_seal: str | None = None,
):
    if installed_library and skill_root is not None:
        raise ValueError("Specify at most one of --skill-root and --installed-library")
    alternate_source = skill_root is not None or store_root is not None
    if sealed_source is not None:
        if alternate_source:
            raise ValueError(
                "Sealed Knowledge generation cannot be combined with --skill-root or --store"
            )
        return sealed_source
    from inferrsi.knowledge.atomic.generation import GENERATION_SELECTOR

    explicit_generation = GENERATION_SELECTOR in os.environ
    if alternate_source:
        if explicit_generation:
            raise ValueError(
                "Pinned Knowledge generation cannot be combined with --skill-root or --store"
            )
        if installed_library and _installed_atomic_generation(bundled_seal) is not None:
            raise ValueError("Installed Knowledge generation cannot be combined with --store")
        return None
    return _installed_atomic_generation(bundled_seal)


def _snapshot_corpora_sha256(
    validated_suite: Mapping,
    *,
    skill_root: Path | None,
    installed_library: bool,
    store_root: Path | None,
    atomic=None,
    bundled_seal: str | None = None,
) -> dict[str, str]:
    """Compute per-scope corpus SHA-256 digests for a validated query suite."""
    _validate_suite_scopes(validated_suite)
    digests: dict[str, str] = {}
    if atomic is not None:
        for case in validated_suite["cases"]:
            key = _scope_key(case["scope"])
            label = _scope_label(key)
            if label not in digests:
                corpus = _load_installed_corpus(atomic, case["scope"])
                digests[label] = corpus_digest(corpus)
        return dict(sorted(digests.items()))

    include_package = _include_legacy_catalog(bundled_seal)
    effective_skill_root = installed_skill_root() if installed_library else skill_root
    store = (
        open_knowledge_store(store_root=store_root, skill_root=effective_skill_root, writable=False)
        if store_root is not None
        else None
    )
    for case in validated_suite["cases"]:
        key = _scope_key(case["scope"])
        label = _scope_label(key)
        if label not in digests:
            kwargs = {
                name: (tuple(val) if isinstance(val, list) else val)
                for name, val in case["scope"].items()
            }
            corpus = load_corpus(
                effective_skill_root, store=store, include_package=include_package, **kwargs,
            )
            digests[label] = corpus_digest(corpus)
    return dict(sorted(digests.items()))


def _report_corpora_sha256(report: Mapping) -> dict[str, str]:
    corpora = report.get("metadata", {}).get("corpora", {})
    return dict(sorted((str(scope), info["corpus_sha256"]) for scope, info in corpora.items()))


def _summarize_dev_baseline(report: Mapping) -> dict:
    """Compact development-only failure/ranking summary for Evolver evidence."""
    return {
        "kind": "h0_development_baseline",
        "splits": report["splits"],
        "summary": report["summary"]["baseline"],
        "cases": [
            {
                "id": case["id"],
                "question": case["question"],
                "limit": case["limit"],
                "context_bytes": case["context_bytes"],
                "rank_of_first_relevant": case["baseline"]["rank_of_first_relevant"],
                "delivered_relevant": case["baseline"]["delivered_relevant"],
                "returned_ids": case["baseline"]["returned_ids"],
                "delivered_ids": case["baseline"]["delivered_ids"],
                "omitted_ids": case["baseline"]["omitted_ids"],
            }
            for case in report["cases"]
        ],
    }


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP redirects so provider credentials and prompts stay on the configured origin."""

    def _reject(self, fp, code: int) -> None:
        if fp is not None:
            fp.close()
        raise ValueError(
            f"Provider HTTP redirects are not permitted (status {code}); "
            "credentials and evidence stay bound to the configured origin"
        )

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self._reject(fp, code)

    def http_error_302(self, req, fp, code, msg, headers):
        self._reject(fp, code)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


_MAX_PROPOSAL_JSON_DEPTH = 128


def _reject_nonfinite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant in proposal: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float in proposal: {token}")
    return value


def _check_json_depth(value: object) -> None:
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_PROPOSAL_JSON_DEPTH:
            raise ValueError(
                f"Proposal exceeds maximum JSON nesting depth ({_MAX_PROPOSAL_JSON_DEPTH})"
            )
        if isinstance(current, Mapping):
            for item in current.values():
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1))
        elif isinstance(current, (list, tuple)):
            for item in current:
                if isinstance(item, (Mapping, list, tuple)):
                    stack.append((item, depth + 1))


def _valid_session_id(raw_id: object) -> str | None:
    if not isinstance(raw_id, str):
        return None
    candidate = raw_id.strip()
    if not candidate or len(candidate) > 16384:
        return None
    try:
        candidate.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return candidate


def _valid_usage(raw_usage: object) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    prompt_tokens = raw_usage.get("prompt_tokens")
    completion_tokens = raw_usage.get("completion_tokens")
    if (
        type(prompt_tokens) is not int
        or type(completion_tokens) is not int
        or prompt_tokens < 0
        or completion_tokens < 0
    ):
        return None
    if "total_tokens" in raw_usage:
        total_tokens = raw_usage["total_tokens"]
        if type(total_tokens) is not int or total_tokens < 0:
            return None
    return {"input_tokens": prompt_tokens, "output_tokens": completion_tokens}


def _open_provider_request(
    request: urllib.request.Request, *, timeout: float, direct_only: bool = False,
):
    handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
    if direct_only:
        handlers.append(urllib.request.ProxyHandler({}))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(request, timeout=timeout)


def make_openai_compatible_provider(
    *,
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    timeout_seconds: float = 60.0,
    call_budget_units: float = 1.0,
) -> Callable[[str, Mapping, Mapping], Mapping | None]:
    """Create a real LLM Evolver submit callback reading credentials only at call time.

    Remote endpoints must use ``https://`` (TLS); plaintext ``http://`` is restricted
    to loopback development endpoints (``localhost``, ``127.0.0.1``, ``::1``) with an
    explicit no-credential boundary (no ``api_key_env`` / ``Authorization`` header).
    Credentials are never persisted into prompts, receipts or state files.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base_url must be a nonempty https:// or loopback http:// URL")
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("base_url must be a valid https:// or loopback http:// URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not embed credentials in userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query parameters or fragments")
    # Accessing parsed.port validates the port syntax at construction time.
    _ = parsed.port
    if parsed.scheme == "http":
        if not _is_loopback_host(parsed.hostname):
            raise ValueError(
                "Remote provider base_url must use https://; plaintext http:// is only "
                "permitted for unauthenticated loopback endpoints (localhost, 127.0.0.1, ::1)"
            )
        if api_key_env is not None:
            raise ValueError(
                "Plaintext loopback http:// endpoints cannot send Bearer credentials; "
                "omit --api-key-env / api_key_env for an unauthenticated local endpoint "
                "or use https://"
            )
        env_var: str | None = None
    else:
        resolved_env = "OPENAI_API_KEY" if api_key_env is None else api_key_env
        if not isinstance(resolved_env, str) or not resolved_env.strip():
            raise ValueError("api_key_env must be a nonempty environment variable name")
        env_var = resolved_env.strip()
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    if (
        type(call_budget_units) not in (int, float)
        or not math.isfinite(call_budget_units)
        or call_budget_units <= 0
    ):
        raise ValueError("call_budget_units must be finite and positive")
    fixed_units = float(call_budget_units)

    endpoint = base_url.strip().rstrip("/") + "/chat/completions"
    direct_only = parsed.scheme == "http"

    def _preflight() -> None:
        if env_var is not None and not os.environ.get(env_var, ""):
            raise ValueError(
                f"Missing required environment variable for Evolver API: {env_var}"
            )

    def _submit(job_id: str, handoff: Mapping, delivery_receipt: Mapping) -> Mapping | None:
        headers = {
            "Content-Type": "application/json",
            "X-InferRSI-Job-Id": job_id,
        }
        if env_var is not None:
            api_key = os.environ.get(env_var, "")
            if not api_key:
                return {
                    "job_id": job_id,
                    "host": "openai_compatible",
                    "creation_outcome": "not_created",
                    "native_receipt": {
                        "job_id": job_id,
                        "error": (
                            f"Missing required environment variable for Evolver API: {env_var}"
                        ),
                    },
                }
            headers["Authorization"] = f"Bearer {api_key}"
        system_prompt = (
            "You are the InferRSI Indexer Evolver. Given the delivered verified development "
            "evidence and RankingSpace JSON, propose ONE weight change JSON object with exact "
            "keys: parent_rule_id, parent_config_sha256, candidate_id, weight_overrides, "
            "hypothesis, cited_evidence (list of {evidence_id, sha256} strictly from "
            "delivered_evidence), and applicability. Return JSON only."
        )
        body = json.dumps({
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": handoff["prompt"]},
            ],
        }).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        with _open_provider_request(
            request, timeout=timeout_seconds, direct_only=direct_only,
        ) as response:
            raw = json.loads(response.read().decode("utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Provider response body must be a JSON object")
        session_id = _valid_session_id(raw.get("id"))
        if session_id is None:
            raise ValueError("Provider response requires a confirmed id")
        raw_usage = raw.get("usage")
        if raw_usage is None:
            usage = None
        else:
            usage = _valid_usage(raw_usage)
            if usage is None:
                raise ValueError("Provider response usage must contain nonnegative integer tokens")
        proposal = None
        native_receipt: dict[str, object] = {
            "job_id": job_id,
            "response_id": session_id,
            "model": model,
        }
        try:
            choice = raw["choices"][0]["message"]["content"]
            if not isinstance(choice, str):
                raise TypeError("Completion message content must be a JSON string")
            parsed_proposal = json.loads(
                choice,
                parse_float=_parse_finite_float,
                parse_constant=_reject_nonfinite_json,
            )
            _check_json_depth(parsed_proposal)
            if not isinstance(parsed_proposal, dict):
                raise TypeError("Proposal JSON must be an object")
            json.dumps(parsed_proposal, ensure_ascii=False, allow_nan=False).encode("utf-8")
            proposal = parsed_proposal
        except (KeyError, IndexError, TypeError, ValueError, RecursionError) as exc:
            if usage is None:
                raise ValueError(
                    "Provider response with malformed proposal requires confirmed integer usage"
                ) from exc
            native_receipt["proposal_parse_error"] = type(exc).__name__
        return {
            "job_id": job_id,
            "host": "openai_compatible",
            "session_id": session_id,
            "state": "completed",
            "creation_receipt": {"job_id": job_id, "response_id": session_id, "model": model},
            "native_receipt": native_receipt,
            "usage": usage,
            "budget_units_used": fixed_units,
            "proposal": proposal,
        }

    _submit.call_budget_units = fixed_units  # type: ignore[attr-defined]
    _submit.preflight = _preflight  # type: ignore[attr-defined]
    return _submit


def run_indexer_evolution(
    *,
    output_dir: Path,
    dev_queries_path: Path | None = None,
    dev_query_suite: Mapping | None = None,
    heldout_queries_path: Path | None = None,
    heldout_query_suite: Mapping | None = None,
    baseline_name: str | None = None,
    baseline_file: Path | None = None,
    baseline_policy: RankingPolicy | None = None,
    space_file: Path | None = None,
    space: RankingSpace | None = None,
    evolution_config: Mapping,
    evolver_mode: str = "deterministic",
    dev_sessions: Sequence[Path] | None = None,
    evidence_inputs: Sequence[Mapping] | None = None,
    provider_submit_fn: Callable[[str, Mapping, Mapping], Mapping | None] | None = None,
    provider_reconcile_fn: Callable[[str], Mapping | None] | None = None,
    model: str | None = None,
    effort: str | None = None,
    context_bytes_override: int | None = None,
    skill_root: Path | None = None,
    installed_library: bool = False,
    store_root: Path | None = None,
    sealed_source=None,
    bundled_seal: str | None = None,
) -> dict:
    """Run a bounded P1 Indexer evolution loop and optional single-use held-out gate."""
    if (dev_queries_path is None) == (dev_query_suite is None):
        raise ValueError("Supply exactly one of dev_queries_path or dev_query_suite")
    if heldout_queries_path is not None and heldout_query_suite is not None:
        raise ValueError("Supply at most one of heldout_queries_path or heldout_query_suite")
    if (space_file is None) == (space is None):
        raise ValueError("Supply exactly one of space_file or space")
    if context_bytes_override is not None and (
        type(context_bytes_override) is not int or context_bytes_override < 0
    ):
        raise ValueError("--context-bytes must be a nonnegative integer")

    config = validate_evolution_config(evolution_config)
    h0_policy, _ = _resolve_policy(
        name=baseline_name, config_path=baseline_file, policy=baseline_policy, role="baseline",
    )
    if space_file is not None:
        space_doc, _ = _read_json_object(
            space_file, label="--space-file", max_bytes=MAX_POLICY_BYTES,
        )
        resolved_space = _space_from_document(space_doc)
    else:
        assert space is not None
        if not isinstance(space, RankingSpace):
            raise ValueError("space must be a RankingSpace")
        resolved_space = space

    if dev_sessions:
        validate_dev_session_dirs(dev_sessions, heldout_split=config["heldout_split"])

    if evolver_mode == "provider":
        if provider_submit_fn is None:
            raise ValueError("provider_submit_fn is required in provider mode")
        preflight = getattr(provider_submit_fn, "preflight", None)
        if callable(preflight):
            preflight()

    atomic = _resolve_evolution_atomic_source(
        skill_root=skill_root,
        installed_library=installed_library,
        store_root=store_root,
        sealed_source=sealed_source,
        bundled_seal=bundled_seal,
    )

    # Pin and validate both dev and (optional) held-out query suites AND per-scope corpora
    # BEFORE creating plan.json so missing suites fail with zero writes and only digests freeze.
    pinned_dev_suite, dev_suite_sha256 = _load_and_pin_query_suite(
        path=dev_queries_path,
        suite=dev_query_suite,
        label="--dev-queries",
        allowed_split=config["development_split"],
    )
    validated_dev_suite = validate_query_suite(
        pinned_dev_suite, allowed_splits=(config["development_split"],),
    )
    dev_corpora_sha256 = _snapshot_corpora_sha256(
        validated_dev_suite,
        skill_root=skill_root,
        installed_library=installed_library,
        store_root=store_root,
        atomic=atomic,
        bundled_seal=bundled_seal,
    )
    has_holdout = heldout_queries_path is not None or heldout_query_suite is not None
    heldout_suite_sha256: str | None = None
    heldout_corpora_sha256: dict[str, str] | None = None
    if has_holdout:
        pinned_holdout_suite, heldout_suite_sha256 = _load_and_pin_query_suite(
            path=heldout_queries_path,
            suite=heldout_query_suite,
            label="--heldout-queries",
            allowed_split=config["heldout_split"],
        )
        validated_holdout_suite = validate_query_suite(
            pinned_holdout_suite, allowed_splits=(config["heldout_split"],),
        )
        if atomic is not None:
            aliases = _installed_skill_aliases(atomic)
            validate_disjoint_query_suites(
                _resolve_suite_skill_labels(validated_dev_suite, aliases),
                _resolve_suite_skill_labels(validated_holdout_suite, aliases),
                scenario_aliases=SCENARIO_ALIASES,
            )
        validate_disjoint_query_suites(
            validated_dev_suite, validated_holdout_suite, scenario_aliases=SCENARIO_ALIASES,
        )
        heldout_corpora_sha256 = _snapshot_corpora_sha256(
            validated_holdout_suite,
            skill_root=skill_root,
            installed_library=installed_library,
            store_root=store_root,
            atomic=atomic,
            bundled_seal=bundled_seal,
        )

    controller = IndexerEvolutionController.prepare(
        output_dir,
        config=config,
        h0_receipt=h0_policy.receipt(),
        space_document=resolved_space.document(),
        space_sha256=resolved_space.digest(),
        evolver_mode=evolver_mode,
        model=model,
        effort=effort,
        dev_query_suite_sha256=dev_suite_sha256,
        heldout_query_suite_sha256=heldout_suite_sha256,
        dev_corpora_sha256=dev_corpora_sha256,
        heldout_corpora_sha256=heldout_corpora_sha256,
        retrieval_context_bytes_override=context_bytes_override,
    )
    frozen_context_bytes_override = controller.frozen_plan()["retrieval_context_bytes_override"]

    session_evidence: list[dict] = []
    if dev_sessions:
        session_evidence = collect_session_trace_evidence(
            dev_sessions,
            output_dir=controller.root / "trace_evidence",
            development_split=config["development_split"],
            heldout_split=config["heldout_split"],
        )

    session_summaries = [
        item for item in session_evidence if item.get("kind") == "development_summary"
    ]
    session_captures = [
        item for item in session_evidence if item.get("kind") != "development_summary"
    ]

    if evidence_inputs is None:
        baseline_report = compare_indexer_policies(
            query_suite=pinned_dev_suite,
            baseline_policy=h0_policy,
            candidate_policy=h0_policy,
            context_bytes_override=frozen_context_bytes_override,
            allowed_splits=(config["development_split"],),
            comparison_policy=config["comparison_policy"],
            skill_root=skill_root,
            installed_library=installed_library,
            store_root=store_root,
            sealed_source=atomic,
            bundled_seal=bundled_seal,
        )
        diag_path = controller.root / "diagnostics" / "h0_dev_baseline.json"
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(diag_path, _summarize_dev_baseline(baseline_report))
        h0_baseline_entry = {
            "evidence_id": "h0_dev_baseline",
            "split": config["development_split"],
            "kind": "development_summary",
            "path": diag_path,
            "expected_sha256": _sha256_file(diag_path),
        }
        # Always prioritize compact summaries (h0_dev_baseline + session traces) ahead of
        # raw session captures so long sessions cannot crowd out baseline diagnostics.
        leading_evidence: list[dict] = [h0_baseline_entry, *session_summaries]
        trailing_evidence: list[dict] = [*session_captures]
    else:
        caller_items = [dict(item) for item in evidence_inputs]
        caller_summaries = [
            item for item in caller_items if item.get("kind") == "development_summary"
        ]
        caller_others = [
            item for item in caller_items if item.get("kind") != "development_summary"
        ]
        leading_evidence = [*caller_summaries, *session_summaries]
        trailing_evidence = [*session_captures, *caller_others]

    tried_vectors: set[tuple[tuple[str, float], ...]] = {canonical_weight_key(h0_policy.weights)}

    def _validate_proposal(proposal: Mapping, parent: Mapping, delivery: Mapping) -> dict:
        return validate_proposal_envelope(
            proposal,
            parent_receipt=parent,
            delivery_receipt=delivery,
            registered_ids=MANAGED_RANKING_POLICIES.keys(),
        )

    def _build_candidate(validated_proposal: dict) -> dict:
        overrides = validated_proposal["weight_overrides"]
        for field in overrides:
            if field not in resolved_space.bounds:
                raise ValueError(
                    f"Ranking weight for {field} is fixed at "
                    f"{resolved_space.base.weights[field]} in this space"
                )
        # Apply overrides on top of the frozen H0 parent weights, then verify the full
        # resulting weight vector lies inside the declared RankingSpace.
        merged_weights = {**h0_policy.weights, **overrides}
        cand = resolved_space.check(
            RankingPolicy(validated_proposal["candidate_id"], merged_weights)
        )
        tried_vectors.add(canonical_weight_key(cand.weights))
        return cand.receipt()

    def _evaluate_dev(candidate_receipt: Mapping, _stage: str) -> dict:
        verified_dev_suite = _verify_pinned_query_suite(
            path=dev_queries_path,
            suite=dev_query_suite,
            expected_sha256=dev_suite_sha256,
            label="--dev-queries",
            allowed_split=config["development_split"],
        )
        cand_policy = RankingPolicy.from_configuration(candidate_receipt)
        dev_report = compare_indexer_policies(
            query_suite=verified_dev_suite,
            baseline_policy=h0_policy,
            candidate_policy=cand_policy,
            space=resolved_space,
            context_bytes_override=frozen_context_bytes_override,
            allowed_splits=(config["development_split"],),
            comparison_policy=config["comparison_policy"],
            skill_root=skill_root,
            installed_library=installed_library,
            store_root=store_root,
            sealed_source=atomic,
            bundled_seal=bundled_seal,
        )
        if _report_corpora_sha256(dev_report) != dev_corpora_sha256:
            raise ValueError("Development knowledge corpus changed after evolution plan freeze")
        return dev_report

    def _select_dev(dev_report: dict) -> dict:
        return select_development_candidate(
            dev_report,
            development_split=config["development_split"],
            require_zero_regressions=config["require_zero_regressions"],
        )

    def _check_rerun(dev_report: dict, rerun_report: dict) -> dict:
        return check_rerun_agreement(
            dev_report,
            rerun_report,
            development_split=config["development_split"],
            require_zero_regressions=config["require_zero_regressions"],
            require_corpora_metadata=True,
        )

    def _deterministic_propose(
        round_index: int, delivery_receipt: Mapping, parent_receipt: Mapping,
    ) -> dict | None:
        return propose_deterministic_weights(
            resolved_space.document(),
            h0_policy.weights,
            tried_vectors,
            delivery_receipt=delivery_receipt,
            parent_receipt=parent_receipt,
            round_index=round_index,
        )

    adapter_min_units = (
        getattr(provider_submit_fn, "call_budget_units", None)
        if evolver_mode == "provider"
        else None
    )
    effective_reservation = (
        max(float(config["call_reservation_units"]), float(adapter_min_units))
        if adapter_min_units is not None
        else None
    )

    round_outcomes: list[dict] = []
    prior_round_summaries: list[dict] = []
    history_entry: dict | None = None
    for _ in range(config["max_rounds"]):
        round_evidence = (
            [*leading_evidence, history_entry, *trailing_evidence]
            if history_entry is not None
            else [*leading_evidence, *trailing_evidence]
        )
        step = controller.run_round(
            evidence_inputs=round_evidence,
            validate_proposal_fn=_validate_proposal,
            build_candidate_fn=_build_candidate,
            evaluate_dev_fn=_evaluate_dev,
            select_dev_fn=_select_dev,
            check_rerun_fn=_check_rerun,
            provider_submit_fn=provider_submit_fn,
            provider_reconcile_fn=provider_reconcile_fn,
            deterministic_propose_fn=(
                _deterministic_propose if evolver_mode == "deterministic" else None
            ),
            call_reservation_units=effective_reservation,
        )
        round_outcomes.append(step)
        terminal = ("frozen_for_holdout", "stopped", "declined", "interrupted_uncertain")
        if (
            step["outcome"] in terminal
            or step["state"]["status"] == "completed_h0_retained"
        ):
            break
        round_rec = step.get("round")
        if isinstance(round_rec, Mapping):
            proposal = round_rec.get("proposal") or {}
            prior_round_summaries.append({
                "round": round_rec.get("round"),
                "outcome": round_rec.get("outcome"),
                "reason": round_rec.get("reason"),
                "candidate_id": proposal.get("candidate_id"),
                "weight_overrides": proposal.get("weight_overrides"),
                "dev_conclusion": round_rec.get("dev_conclusion"),
                "dev_summary": round_rec.get("dev_summary"),
            })
            history_path = (
                controller.root
                / "diagnostics"
                / f"round_history_through_{len(prior_round_summaries):03d}.json"
            )
            history_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                history_path,
                {
                    "kind": "development_round_history",
                    "split": config["development_split"],
                    "rounds": list(prior_round_summaries),
                },
            )
            history_entry = {
                "evidence_id": f"dev_round_history_r{len(prior_round_summaries):03d}",
                "split": config["development_split"],
                "kind": "development_summary",
                "path": history_path,
                "expected_sha256": _sha256_file(history_path),
            }

    holdout_outcome: dict | None = None
    current_state = controller.status()
    if current_state["frozen_candidate"] is not None and has_holdout:
        assert heldout_suite_sha256 is not None
        assert heldout_corpora_sha256 is not None
        # Verify BOTH the pinned held-out suite AND its corpus snapshot BEFORE claiming the gate.
        pre_holdout_suite = _verify_pinned_query_suite(
            path=heldout_queries_path,
            suite=heldout_query_suite,
            expected_sha256=heldout_suite_sha256,
            label="--heldout-queries",
            allowed_split=config["heldout_split"],
        )
        pre_holdout_validated = validate_query_suite(
            pre_holdout_suite, allowed_splits=(config["heldout_split"],),
        )
        if (
            _snapshot_corpora_sha256(
                pre_holdout_validated,
                skill_root=skill_root,
                installed_library=installed_library,
                store_root=store_root,
                atomic=atomic,
                bundled_seal=bundled_seal,
            )
            != heldout_corpora_sha256
        ):
            raise ValueError("Held-out knowledge corpus changed after evolution plan freeze")

        def _evaluate_holdout(candidate_receipt: Mapping) -> dict:
            verified_holdout_suite = _verify_pinned_query_suite(
                path=heldout_queries_path,
                suite=heldout_query_suite,
                expected_sha256=heldout_suite_sha256,
                label="--heldout-queries",
                allowed_split=config["heldout_split"],
            )
            cand_policy = RankingPolicy.from_configuration(candidate_receipt)
            holdout_report = compare_indexer_policies(
                query_suite=verified_holdout_suite,
                baseline_policy=h0_policy,
                candidate_policy=cand_policy,
                space=resolved_space,
                context_bytes_override=frozen_context_bytes_override,
                allowed_splits=(config["heldout_split"],),
                comparison_policy=config["comparison_policy"],
                skill_root=skill_root,
                installed_library=installed_library,
                store_root=store_root,
                sealed_source=atomic,
                bundled_seal=bundled_seal,
            )
            if _report_corpora_sha256(holdout_report) != heldout_corpora_sha256:
                raise ValueError("Held-out knowledge corpus changed after evolution plan freeze")
            return holdout_report

        def _gate_holdout(holdout_report: dict) -> dict:
            return evaluate_holdout_gate(
                holdout_report,
                heldout_split=config["heldout_split"],
                require_zero_regressions=config["require_zero_regressions"],
            )

        holdout_outcome = controller.run_holdout_gate(
            evaluate_holdout_fn=_evaluate_holdout,
            gate_holdout_fn=_gate_holdout,
        )

    final_state = controller.status()
    report = {
        "schema_version": 1,
        "kind": "indexer_evolution_report",
        "scope": "cpu_retrieval_only",
        "inference": "descriptive_only",
        "limitation": (
            "Bounded offline CPU Indexer evolution and retrieval comparison only; "
            "establishes no end-to-end optimization task gain or service-level PASS."
        ),
        "evolver_mode": evolver_mode,
        "dev_sessions_ingested": len(dev_sessions or ()),
        "dev_query_suite_sha256": dev_suite_sha256,
        "heldout_query_suite_sha256": heldout_suite_sha256,
        "dev_corpora_sha256": dev_corpora_sha256,
        "heldout_corpora_sha256": heldout_corpora_sha256,
        "retrieval_context_bytes_override": frozen_context_bytes_override,
        "status": final_state["status"],
        "stop_reason": final_state["stop_reason"],
        "h0_receipt": final_state["h0_receipt"],
        "selected_rule": final_state["selected_rule"],
        "frozen_candidate": final_state["frozen_candidate"],
        "holdout_claimed": final_state["holdout_claimed"],
        "holdout_decision": final_state["holdout_decision"],
        "budget": final_state["budget"],
        "rounds_attempted": len(final_state["rounds"]),
        "rounds": final_state["rounds"],
    }
    if atomic is not None:
        report["knowledge_generation"] = atomic.generation
    if final_state["frozen_candidate"] is not None:
        report["candidate_policy_file"] = "candidate_policy.json"
    if holdout_outcome is not None:
        report["selected_policy_file"] = "selected_policy.json"
        holdout_report = holdout_outcome.get("holdout_report")
        if isinstance(holdout_report, Mapping):
            report["holdout_summary"] = holdout_report.get("summary")
            report["holdout_delta"] = holdout_report.get("delta")
        else:
            report["holdout_summary"] = None
            report["holdout_delta"] = None
    atomic_write_json(controller.root / "report.json", report)
    return report


def indexer_evolve_command(args, *, bundled_seal: str | None = None) -> dict:
    """CLI entry point for ``inferrsi benchmarks indexer-evolve``."""
    policy = {
        "metrics": list(args.metric) if args.metric else list(DEFAULT_COMPARISON_POLICY["metrics"]),
        "tolerance": args.tolerance,
    }
    evolution_config = {
        "schema_version": 1,
        "max_rounds": args.max_rounds,
        "total_budget_units": args.budget_units,
        "call_reservation_units": args.call_reservation_units,
        "context_bytes": args.evolver_context_bytes,
        "development_split": args.dev_split,
        "heldout_split": args.heldout_split,
        "require_zero_regressions": not args.allow_case_regressions,
        "comparison_policy": policy,
    }
    provider_submit_fn = None
    if args.mode == "provider":
        if not args.provider_base_url or not args.model:
            raise ValueError(
                "--mode provider requires --provider-base-url and --model "
                "(credentials stay in the environment variable named by --api-key-env)"
            )
        provider_submit_fn = make_openai_compatible_provider(
            base_url=args.provider_base_url,
            model=args.model,
            api_key_env=args.api_key_env,
        )
    baseline_name = None if args.baseline_file is not None else args.baseline
    return run_indexer_evolution(
        output_dir=args.output,
        dev_queries_path=args.dev_queries,
        heldout_queries_path=args.heldout_queries,
        baseline_name=baseline_name,
        baseline_file=args.baseline_file,
        space_file=args.space_file,
        evolution_config=evolution_config,
        evolver_mode=args.mode,
        dev_sessions=args.dev_session or None,
        provider_submit_fn=provider_submit_fn,
        model=args.model,
        effort=args.effort,
        context_bytes_override=args.context_bytes,
        skill_root=args.skill_root,
        installed_library=args.installed_library,
        store_root=args.store,
        bundled_seal=bundled_seal,
    )
