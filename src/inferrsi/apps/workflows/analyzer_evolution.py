"""Assemble bounded P2 Analyzer rule evolution from Benchmark, Harness and Apps."""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path

from inferrsi.benchmark.analyzer_comparison import (
    DEVELOPMENT_SPLIT,
    HELDOUT_SPLIT,
    validate_analyzer_suite,
)
from inferrsi.benchmark.analyzer_evolution import (
    SCHEMA_VERSION,
    canonical_weight_key,
    check_rerun_agreement,
    evaluate_holdout_gate,
    propose_deterministic_weights,
    select_development_candidate,
    validate_disjoint_analyzer_suites,
    validate_evolution_config,
    validate_proposal_envelope,
)
from inferrsi.harness.analyzer.analysis_policy import (
    MANAGED_ANALYSIS_POLICIES,
    AnalysisPolicy,
    AnalysisSpace,
)
from inferrsi.harness.manager.search.analyzer_evolution import (
    AnalyzerEvolutionController,
    ProviderNotCreatedError,
)
from inferrsi.harness.records.atomic_json import atomic_write_json

from ..integrations.provider_http import chat_endpoint
from ..integrations.provider_http import open_provider_request as _open_provider_request
from .analyzer_comparison import (
    MAX_POLICY_BYTES,
    MAX_SUITE_BYTES,
    _read_json_object,
    _resolve_policy,
    compare_analyzer_policies,
)


def _apply_overrides_from_parent(
    space: AnalysisSpace,
    parent: AnalysisPolicy,
    policy_id: str,
    overrides: Mapping[str, float],
) -> AnalysisPolicy:
    """Apply partial weight overrides onto ``parent`` (H0) and verify against ``space``."""
    if not isinstance(overrides, Mapping):
        raise ValueError("Analysis space overrides must be a mapping")
    if overrides.keys() - parent.weights.keys():
        raise ValueError("Unknown analysis parameter")
    for name in overrides:
        if name not in space.bounds:
            raise ValueError(
                f"Analysis parameter {name} is fixed at {space.base.weights[name]} in this space"
            )
    return space.check(AnalysisPolicy(policy_id, {**parent.weights, **overrides}))


def _is_valid_header_token(value: str) -> bool:
    return bool(value) and all(0x21 <= ord(ch) <= 0x7E for ch in value)


def _canonical_sha256(payload: object) -> str:
    raw = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _weight_key_str(weights: Mapping[str, float]) -> str:
    return json.dumps(list(canonical_weight_key(weights)), separators=(",", ":"))


def _summarize_dev_baseline(report: Mapping) -> dict:
    """Build compact development-only H0 diagnostic baseline evidence for the Evolver."""
    return {
        "kind": "h0_analyzer_development_baseline",
        "splits": list(report["splits"]),
        "top_k": report["top_k"],
        "summary": dict(report["summary"]["baseline"]),
        "cases": [
            {
                "id": case["id"],
                "expected_status": case["expected_status"],
                "expected_hotspots": list(case["expected_hotspots"]),
                "baseline_status": case["baseline"]["status"],
                "baseline_hotspots": list(case["baseline"]["hotspots"]),
                "baseline_hit_at_k": case["baseline"]["hit_at_k"],
                "baseline_unavailable_preserved": case["baseline"]["unavailable_preserved"],
                "baseline_filtered_scope_count": case["baseline"]["filtered_scope_count"],
                "baseline_exact_replay": case["baseline"]["exact_replay_consistent"],
            }
            for case in report["cases"]
        ],
    }


def _default_provider_prompt(
    context_text: str,
    parent_receipt: Mapping,
    space_document: Mapping,
    round_index: int,
) -> str:
    return (
        "You are the InferRSI Analyzer Evolver operating strictly within a frozen "
        "AnalysisSpace. Return one JSON object with exact keys: parent_rule_id, "
        "parent_config_sha256, candidate_id, weight_overrides, hypothesis, "
        "cited_evidence (list of {evidence_id, sha256} copied verbatim from delivered "
        "evidence below), and applicability. Only edit weights listed in analysis_space.bounds "
        "on their step grid.\n\n"
        f"Round: {round_index}\n"
        f"Parent rule: {parent_receipt['id']} ({parent_receipt['config_sha256']})\n"
        f"Space bounds: {json.dumps(space_document['bounds'], sort_keys=True)}\n\n"
        f"{context_text}"
    )


def make_analyzer_openai_provider(
    *,
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    timeout_seconds: float = 60.0,
    call_budget_units: float = 1.0,
) -> Callable[[str, str, Mapping, int], Mapping]:
    """Create a real LLM Analyzer Evolver callback reading credentials only at call time.

    Enforces https:// for remote hosts, permits plaintext http:// only for
    unauthenticated loopback endpoints, refuses HTTP redirects, and never
    persists credentials into prompts, receipts or state files.
    """
    endpoint, env_var = chat_endpoint(base_url, api_key_env)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    if (
        type(call_budget_units) not in (int, float)
        or not math.isfinite(call_budget_units)
        or call_budget_units <= 0
    ):
        raise ValueError("call_budget_units must be finite and positive")

    fixed_units = float(call_budget_units)
    direct_only = urllib.parse.urlsplit(endpoint).scheme == "http"

    def _submit(
        job_id: str, prompt_text: str, _delivery_receipt: Mapping, _round_index: int,
    ) -> Mapping:
        if not isinstance(job_id, str) or not _is_valid_header_token(job_id):
            raise ProviderNotCreatedError(
                "Invalid Evolver job identifier for HTTP header",
                code="invalid_job_id",
            )
        headers = {
            "Content-Type": "application/json",
            "X-InferRSI-Job-Id": job_id,
        }
        if env_var is not None:
            api_key = os.environ.get(env_var, "")
            if not api_key:
                raise ProviderNotCreatedError(
                    f"Missing required environment variable for Evolver API: {env_var}",
                    code="missing_api_key",
                )
            if not _is_valid_header_token(api_key):
                raise ProviderNotCreatedError(
                    f"Invalid credential format in Evolver API environment variable: {env_var}",
                    code="invalid_api_key_format",
                )
            headers["Authorization"] = f"Bearer {api_key}"
        system_prompt = (
            "You are the InferRSI Analyzer Evolver. Given the delivered verified development "
            "paired-Profile evidence and AnalysisSpace JSON, propose ONE weight change JSON "
            "object with exact keys: parent_rule_id, parent_config_sha256, candidate_id, "
            "weight_overrides, hypothesis, cited_evidence (list of {evidence_id, sha256} "
            "strictly from delivered_evidence), and applicability. Return JSON only."
        )
        body = json.dumps({
            "model": model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ],
        }).encode("utf-8")
        try:
            request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        except Exception:
            raise ProviderNotCreatedError(
                "Invalid provider HTTP request configuration",
                code="invalid_request",
            ) from None
        with _open_provider_request(
            request, timeout=timeout_seconds, direct_only=direct_only,
        ) as response:
            raw = json.loads(response.read().decode("utf-8"))
        choice = raw["choices"][0]["message"]["content"]
        proposal = json.loads(choice)
        raw_usage = raw.get("usage")
        usage = None
        if isinstance(raw_usage, dict):
            inp = raw_usage.get("prompt_tokens")
            out = raw_usage.get("completion_tokens")
            if type(inp) is int and type(out) is int:
                usage = {"input_tokens": inp, "output_tokens": out}
        session_id = str(raw.get("id") or f"llm-{uuid.uuid4().hex[:12]}")
        return {
            "session_id": session_id,
            "usage": usage,
            "charged_units": fixed_units,
            "proposal": proposal,
        }

    return _submit


def _assert_suite_sha(report: Mapping, expected_sha: str, label: str) -> dict:
    actual = (report.get("metadata") or {}).get("suite_sha256")
    if actual != expected_sha:
        raise ValueError(
            f"{label} suite SHA-256 changed after plan freeze: "
            f"expected {expected_sha}, got {actual!r}"
        )
    return dict(report)


def _normalize_provider_base_url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def _resolved_provider_api_key_env(base_url: str, api_key_env: str | None) -> str | None:
    return chat_endpoint(base_url, api_key_env)[1]


def run_analyzer_evolution(
    *,
    output_dir: Path,
    dev_suite_path: Path,
    space_file: Path,
    heldout_suite_path: Path | None = None,
    baseline: AnalysisPolicy | Path | str | Mapping | None = "default",
    mode: str = "deterministic",
    max_rounds: int = 4,
    total_budget_units: float = 10.0,
    call_reservation_units: float = 1.0,
    evolver_context_bytes: int = 65536,
    development_split: str = DEVELOPMENT_SPLIT,
    heldout_split: str = HELDOUT_SPLIT,
    require_zero_regressions: bool = True,
    tolerance: float = 0.0,
    h0_control_repeats: int = 1,
    evaluate_holdout: bool = False,
    resume: bool = False,
    provider: Callable[[str, str, Mapping, int], Mapping] | None = None,
    provider_base_url: str | None = None,
    provider_model: str | None = None,
    provider_effort: str | None = None,
    api_key_env: str | None = None,
) -> dict:
    """Run or resume a bounded P2 Analyzer evolution loop on CPU.

    Strictly read-only over all fixture and retained-profile directories; writes
    durable evolution state, agent-session records, and reports only inside
    ``output_dir``. Offline CPU paired-Profile feedback only — never establishes
    optimization task gain, service-level PASS, or alters DEFAULT_ANALYSIS_POLICY.
    """
    dev_path = Path(dev_suite_path)
    dev_doc, dev_sha256 = _read_json_object(
        dev_path, limit=MAX_SUITE_BYTES, label="Analyzer development suite"
    )
    validate_analyzer_suite(dev_doc, allowed_splits=(development_split,))

    hold_path: Path | None = Path(heldout_suite_path) if heldout_suite_path is not None else None
    hold_sha256: str | None = None
    if hold_path is not None:
        hold_doc, hold_sha256 = _read_json_object(
            hold_path, limit=MAX_SUITE_BYTES, label="Analyzer held-out suite"
        )
        validate_analyzer_suite(hold_doc, allowed_splits=(heldout_split,))
        validate_disjoint_analyzer_suites(
            dev_doc,
            hold_doc,
            development_split=development_split,
            heldout_split=heldout_split,
        )
    elif evaluate_holdout:
        raise ValueError("--evaluate-holdout requires --heldout-suite")

    space_doc_raw, _ = _read_json_object(
        Path(space_file), limit=MAX_POLICY_BYTES, label="AnalysisSpace file"
    )
    space = AnalysisSpace.from_document(space_doc_raw)
    space_doc = space.document()
    space_sha256 = space.digest()

    h0_policy = _resolve_policy(baseline, default_to_h0=True)
    if h0_policy != space.base:
        space.check(h0_policy)
    h0_receipt = h0_policy.receipt()

    out_root = Path(output_dir).resolve()
    controller = AnalyzerEvolutionController(out_root)
    provider_fn = provider
    provider_meta = None

    if resume:
        controller.verify_frozen_inputs(
            evolver_mode=mode,
            space_sha256=space_sha256,
            h0_config_sha256=h0_receipt["config_sha256"],
            dev_suite_sha256=dev_sha256,
            heldout_suite_sha256=hold_sha256,
        )
        # Always honor the frozen plan config and provider metadata on resume.
        config = controller.frozen_config()
        development_split = config["development_split"]
        heldout_split = config["heldout_split"]
        frozen_provider = controller.frozen_provider_metadata() or {}
        if mode == "provider":
            if provider_fn is None:
                frozen_url = frozen_provider.get("base_url")
                frozen_model = frozen_provider.get("model")
                frozen_effort = frozen_provider.get("effort")
                frozen_env = frozen_provider.get("api_key_env")
                if not frozen_url or not frozen_model:
                    raise ValueError(
                        "Cannot resume an injected-provider run without an injected provider "
                        "(frozen plan has no base_url/model)"
                    )
                if (
                    provider_base_url is not None
                    and _normalize_provider_base_url(provider_base_url) != frozen_url
                ):
                    raise ValueError(
                        f"Resumed provider_base_url {provider_base_url!r} disagrees with "
                        f"frozen plan base_url {frozen_url!r}"
                    )
                if provider_model is not None and provider_model.strip() != frozen_model:
                    raise ValueError(
                        f"Resumed provider_model {provider_model!r} disagrees with "
                        f"frozen plan model {frozen_model!r}"
                    )
                if provider_effort is not None and provider_effort != frozen_effort:
                    raise ValueError(
                        f"Resumed provider_effort {provider_effort!r} disagrees with "
                        f"frozen plan effort {frozen_effort!r}"
                    )
                if api_key_env is not None and api_key_env.strip() != frozen_env:
                    raise ValueError(
                        f"Resumed api_key_env {api_key_env!r} disagrees with "
                        f"frozen plan api_key_env {frozen_env!r}"
                    )
                provider_fn = make_analyzer_openai_provider(
                    base_url=frozen_url,
                    model=frozen_model,
                    api_key_env=frozen_env,
                    call_budget_units=config["call_reservation_units"],
                )
            else:
                if (
                    provider_model is not None
                    and frozen_provider.get("model") is not None
                    and provider_model.strip() != frozen_provider["model"]
                ):
                    raise ValueError(
                        f"Resumed provider_model {provider_model!r} disagrees with "
                        f"frozen plan model {frozen_provider['model']!r}"
                    )
                if (
                    provider_effort is not None
                    and provider_effort != frozen_provider.get("effort")
                ):
                    raise ValueError(
                        f"Resumed provider_effort {provider_effort!r} disagrees with "
                        f"frozen plan effort {frozen_provider.get('effort')!r}"
                    )
    else:
        config = validate_evolution_config({
            "schema_version": SCHEMA_VERSION,
            "max_rounds": max_rounds,
            "total_budget_units": total_budget_units,
            "call_reservation_units": call_reservation_units,
            "context_bytes": evolver_context_bytes,
            "development_split": development_split,
            "heldout_split": heldout_split,
            "require_zero_regressions": require_zero_regressions,
            "tolerance": tolerance,
            "h0_control_repeats": h0_control_repeats,
        })
        if mode == "provider":
            if provider_fn is None:
                if not provider_base_url or not provider_model:
                    raise ValueError(
                        "Provider mode requires an injected provider or both "
                        "--provider-base-url and --model"
                    )
                provider_fn = make_analyzer_openai_provider(
                    base_url=provider_base_url,
                    model=provider_model,
                    api_key_env=api_key_env,
                    call_budget_units=config["call_reservation_units"],
                )
                provider_meta = {
                    "base_url": _normalize_provider_base_url(provider_base_url),
                    "model": provider_model.strip(),
                    "effort": provider_effort,
                    "api_key_env": _resolved_provider_api_key_env(provider_base_url, api_key_env),
                }
            else:
                provider_meta = {
                    "model": (provider_model.strip() if provider_model else "injected-provider"),
                    "effort": provider_effort,
                }
        controller.initialize(
            evolver_mode=mode,
            config=config,
            space_document=space_doc,
            space_sha256=space_sha256,
            h0_receipt=h0_receipt,
            dev_suite_sha256=dev_sha256,
            heldout_suite_sha256=hold_sha256,
            provider_metadata=provider_meta,
        )

    def _eval_h0_control(_repeat_idx: int) -> dict:
        return _assert_suite_sha(
            compare_analyzer_policies(
                dev_path,
                baseline=h0_policy,
                candidate=h0_policy,
                allowed_splits=(development_split,),
                tolerance=config["tolerance"],
            ),
            dev_sha256,
            "H0 control development",
        )

    controller.run_h0_control(evaluate_h0_control=_eval_h0_control)

    h0_baseline_report = _assert_suite_sha(
        compare_analyzer_policies(
            dev_path,
            baseline=h0_policy,
            candidate=h0_policy,
            allowed_splits=(development_split,),
            tolerance=config["tolerance"],
        ),
        dev_sha256,
        "Development baseline",
    )
    baseline_summary = _summarize_dev_baseline(h0_baseline_report)
    evidence_items = [
        {
            "evidence_id": "h0-dev-baseline",
            "split": development_split,
            "kind": "h0_analyzer_development_baseline",
            "payload": baseline_summary,
            "expected_sha256": _canonical_sha256(baseline_summary),
        }
    ]

    registered_ids = tuple(MANAGED_ANALYSIS_POLICIES)

    def _validate_prop(proposal: object, parent_rec: Mapping, delivery_rec: Mapping) -> dict:
        return validate_proposal_envelope(
            proposal,
            parent_receipt=parent_rec,
            delivery_receipt=delivery_rec,
            registered_ids=registered_ids,
        )

    def _build_cand(validated: Mapping) -> dict:
        cand = _apply_overrides_from_parent(
            space, h0_policy, validated["candidate_id"], validated["weight_overrides"],
        )
        return cand.receipt()

    def _eval_dev(cand_receipt: Mapping) -> dict:
        cand_policy = AnalysisPolicy.from_configuration(cand_receipt)
        space.check(cand_policy)
        return _assert_suite_sha(
            compare_analyzer_policies(
                dev_path,
                baseline=h0_policy,
                candidate=cand_policy,
                space_file=Path(space_file),
                allowed_splits=(development_split,),
                tolerance=config["tolerance"],
            ),
            dev_sha256,
            "Development",
        )

    def _select_dev(dev_report: Mapping) -> dict:
        return select_development_candidate(
            dev_report,
            development_split=development_split,
            require_zero_regressions=config["require_zero_regressions"],
        )

    def _check_rerun(dev_report: Mapping, rerun_report: Mapping) -> dict:
        return check_rerun_agreement(
            dev_report,
            rerun_report,
            development_split=development_split,
            require_zero_regressions=config["require_zero_regressions"],
            require_suite_sha256=True,
        )

    def _propose_det(
        sdoc: Mapping,
        cur_weights: Mapping[str, float],
        tried_strs: list[str],
        delivery_rec: Mapping,
        parent_rec: Mapping,
        round_idx: int,
    ) -> dict | None:
        tried_tuples = [
            tuple((str(k), float(v)) for k, v in json.loads(item)) for item in tried_strs
        ]
        return propose_deterministic_weights(
            sdoc,
            cur_weights,
            tried_tuples,
            delivery_receipt=delivery_rec,
            parent_receipt=parent_rec,
            round_index=round_idx,
        )

    recovered_orphaned_holdout = controller.has_orphaned_holdout_claim()
    while True:
        view = controller.status()
        if view["status"] != "running" or view["pending_provider_job"] is not None:
            break
        round_rec = controller.run_round(
            evidence_items=evidence_items,
            validate_proposal=_validate_prop,
            build_candidate=_build_cand,
            weight_key_for=_weight_key_str,
            evaluate_development=_eval_dev,
            select_development=_select_dev,
            check_rerun=_check_rerun,
            propose_deterministic=_propose_det if mode == "deterministic" else None,
            provider=provider_fn if mode == "provider" else None,
            prompt_builder=_default_provider_prompt if mode == "provider" else None,
        )
        if round_rec.get("outcome") in ("provider_call_interrupted", "search_space_exhausted"):
            break

    holdout_result = None
    view = controller.status()
    if not view["holdout_claimed"] and not recovered_orphaned_holdout:
        controller.run_h0_control(
            evaluate_h0_control=_eval_h0_control,
            min_repeats=controller.required_h0_control_repeats(),
        )
        view = controller.status()
    if evaluate_holdout:
        if recovered_orphaned_holdout:
            # Interrupted immediately after writing holdout_claim.json; controller.status()
            # finalized H0 retention without ever re-invoking held-out evaluation.
            holdout_result = None
        elif view["holdout_claimed"]:
            raise ValueError("Held-out suite has already been claimed (single-use gate)")
        elif view["status"] == "ready_for_holdout":
            assert hold_path is not None and hold_sha256 is not None

            def _eval_hold(cand_receipt: Mapping) -> dict:
                cand_policy = AnalysisPolicy.from_configuration(cand_receipt)
                space.check(cand_policy)
                return _assert_suite_sha(
                    compare_analyzer_policies(
                        hold_path,
                        baseline=h0_policy,
                        candidate=cand_policy,
                        space_file=Path(space_file),
                        allowed_splits=(heldout_split,),
                        tolerance=config["tolerance"],
                    ),
                    hold_sha256,
                    "Held-out",
                )

            def _eval_gate(hold_report: Mapping) -> dict:
                return evaluate_holdout_gate(
                    hold_report,
                    heldout_split=heldout_split,
                    require_zero_regressions=config["require_zero_regressions"],
                )

            holdout_result = controller.evaluate_holdout(
                evaluate_heldout=_eval_hold,
                evaluate_gate=_eval_gate,
            )
            view = controller.status()

    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": "analyzer_evolution_report",
        "evolver_mode": view["evolver_mode"],
        "status": view["status"],
        "stop_reason": view["stop_reason"],
        "rounds_attempted": view["current_round"],
        "max_rounds": view["max_rounds"],
        "h0_receipt": view["h0_receipt"],
        "selected_rule": view["selected_rule"],
        "frozen_candidate": view["frozen_candidate"],
        "holdout_claimed": view["holdout_claimed"],
        "holdout_decision": view["holdout_decision"],
        "pending_provider_job": view["pending_provider_job"],
        "h0_control": view["h0_control"],
        "budget": view["budget"],
        "rounds": view["rounds"],
        "is_formal_pass": False,
        "claim_scope": "offline_cpu_paired_profile_evolution_only",
        "note": (
            "Offline CPU paired-Profile Analyzer evolution only; establishes no "
            "optimization task gain, service-level PASS, or P0-complete Analyzer rule slot."
        ),
        "metadata": {
            "dev_suite_file": dev_path.name,
            "dev_suite_sha256": dev_sha256,
            "heldout_suite_file": hold_path.name if hold_path else None,
            "heldout_suite_sha256": hold_sha256,
            "space_sha256": space_sha256,
            "read_only_suites": True,
        },
    }
    if holdout_result is not None:
        report["holdout_gate_result"] = holdout_result["gate"]

    atomic_write_json(out_root / "report.json", report)
    return report


def analyzer_evolve_command(args) -> dict:
    """CLI entry point for ``inferrsi benchmarks analyzer-evolve``."""
    baseline = (
        args.baseline_file if getattr(args, "baseline_file", None) is not None else args.baseline
    )
    return run_analyzer_evolution(
        output_dir=args.output,
        dev_suite_path=args.dev_suite,
        heldout_suite_path=getattr(args, "heldout_suite", None),
        space_file=args.space_file,
        baseline=baseline,
        mode=args.mode,
        max_rounds=args.max_rounds,
        total_budget_units=args.budget_units,
        call_reservation_units=args.call_reservation_units,
        evolver_context_bytes=args.evolver_context_bytes,
        development_split=args.dev_split,
        heldout_split=args.heldout_split,
        require_zero_regressions=not getattr(args, "allow_case_regressions", False),
        tolerance=args.tolerance,
        h0_control_repeats=args.h0_control_repeats,
        evaluate_holdout=getattr(args, "evaluate_holdout", False),
        resume=getattr(args, "resume", False),
        provider_base_url=getattr(args, "provider_base_url", None),
        provider_model=getattr(args, "model", None),
        provider_effort=getattr(args, "effort", None),
        api_key_env=getattr(args, "api_key_env", None),
    )


__all__ = [
    "analyzer_evolve_command",
    "make_analyzer_openai_provider",
    "run_analyzer_evolution",
]
