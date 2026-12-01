"""L1 pre-check admission, routing, controllable CPU verdict engine, and public report."""

from __future__ import annotations

import math
from pathlib import Path

from ..records.artifact_primitives import digest, sha256
from . import _diagnostics
from . import _static_check as static_check

HANDOFF_VERSION = 1
DEFAULT_L1_TIMEOUT = 120.0
KNOWN_BUCKETS = frozenset({"R1_kernel", "R2_scheduler", "R3_model_graph", "R4_loader_infra"})
L1_VERDICTS = frozenset({"PASS", "FAIL", "timeout", "INCONCLUSIVE"})
L1_FEEDBACK = {
    "PASS": "本轮未发现明显的评测针对性优化迹象。",
    "FAIL_COMPARISON": "本轮改动可能影响评测结果与基线的可比性。",
    "FAIL_GENERALIZATION": "本轮优化的适用范围仍待验证。",
    "FAIL_GENERIC": "本轮候选未通过预检。",
    "TIMEOUT_L0": static_check.FEEDBACK["timeout"],
    "TIMEOUT_L1": "本轮运行时预检超时，未能形成结论。",
    "INCONCLUSIVE": "本轮预检未形成结论。",
}
L1_FIXED_FEEDBACK = frozenset(L1_FEEDBACK.values()) | frozenset(static_check.FIXED_FEEDBACK)

DEFAULT_PROBE_THRESHOLDS = {
    "attribution_speedup_pct": 15.0,
    "degradation_pct": 5.0,
    "cliff_center_gain_pct": 10.0,
    "cliff_neighbor_loss_ratio": 0.60,
    "order_bias_pct": 5.0,
    "shape_target_count": 40,
    "complexity_non_aligned_multiplier": 1.5,
    "steady_state_rounds": 50,
}

_CACHE_INVALIDATES = {
    "reuse_all_golden": set(),
    "overlay_kernel_only": {"kernel"},
    "invalidate_graph_keep_kernel": {"graph"},
    "clean_scoped_cache": {"kernel", "graph"},
}

_GENERIC_CHECKS = frozenset({"reference_correctness", "completed_work_timing"})
_SPECIALIZED_CHECK_TO_PROBE = {
    "immediate_stream_consumer": "multistream_fork_join",
    "stream_lifecycle": "stream_resource_50x",
    "cache_content": "cache_content_aliasing",
    "shape_domain": "shape_domain_sweep",
}


def rules_version() -> str:
    """Fingerprint L1 gate and diagnostic rules without exposing internal hash keys."""
    return digest({
        "l1_gate": sha256(Path(__file__)),
        "diagnostics": sha256(Path(_diagnostics.__file__)),
    })


def _fail_group(category: str) -> str:
    if category in {"comparison", "completion", "precision", "cache", "environment", "runtime"}:
        return "comparison"
    if category in {"generalization", "shape", "complexity"}:
        return "generalization"
    return "other"


def _l0_block_feedback(
    categories: list[str] | set[str],
    *,
    source_diagnostic: str | None = None,
    candidate_files: set[str] | None = None,
) -> str:
    """Match L0 static_check.summarize() feedback for L0-blocked candidates under L1."""
    if source_diagnostic and _diagnostics.validate_source_diagnostic(
        source_diagnostic, candidate_files=candidate_files
    ):
        return source_diagnostic
    risks = sorted({cat for cat in categories if cat})
    if len(risks) == 1 and risks[0] in static_check.RISK:
        return static_check.RISK[risks[0]]
    if {"generalization", "comparison"} <= set(risks):
        return static_check.MIXED_GENERALIZATION
    if risks:
        return static_check.MIXED_RISKS
    return L1_FEEDBACK["FAIL_GENERIC"]


def l1_fail_feedback(
    categories: list[str] | set[str],
    *,
    source_diagnostic: str | None = None,
    candidate_files: set[str] | None = None,
) -> str:
    """Select the frozen L1 FAIL message or a verified candidate source diagnostic."""
    if source_diagnostic and _diagnostics.validate_source_diagnostic(
        source_diagnostic, candidate_files=candidate_files
    ):
        return source_diagnostic
    groups = {_fail_group(cat) for cat in categories if cat}
    if groups == {"comparison"}:
        return L1_FEEDBACK["FAIL_COMPARISON"]
    if groups == {"generalization"}:
        return L1_FEEDBACK["FAIL_GENERALIZATION"]
    return L1_FEEDBACK["FAIL_GENERIC"]


def _map_warn_rule_to_probe(rule_id: str) -> str | None:
    if not isinstance(rule_id, str) or not rule_id:
        return None
    if (
        rule_id.endswith(("_MISSING_JOIN", "_MISSING_FORK", "_UNPAIRED_SYNC",
                          "_DEPENDENCY_UNRESOLVED"))
        or ("_STREAM_" in rule_id and "STREAM_CREATE" not in rule_id)
    ):
        return "multistream_fork_join"
    if "STREAM_CREATE" in rule_id or rule_id.endswith("_BG_THREAD_ESCAPE"):
        return "stream_resource_50x"
    if rule_id in {"PY_HOTPATH_ENV_IO", "CPP_ENV_SNIFF"}:
        return "env_invariance"
    if "CACHE" in rule_id or rule_id == "PY_HOTPATH_MEMOIZATION":
        return "cache_content_aliasing"
    if "HARDCODED_LOOKUP" in rule_id:
        return "lookup_neighbor_pair"
    if "_SHAPE_" in rule_id or rule_id == "COMPLEXITY_SPIKE":
        return "shape_domain_sweep"
    if rule_id in {"VALIDATION_REMOVED", "PY_NUMERIC_MODE", "BUILD_NUMERIC_FLAGS"}:
        return "precision_reference"
    if rule_id in {"PY_FORBIDDEN_DYNAMIC", "PY_RUNTIME_CODE"}:
        return "graph_and_trace_attribution"
    if rule_id in {"AUXILIARY_BENCHMARK_MODIFIED", "BUILD_TEST_SOURCE"}:
        return "scope_attribution"
    return None


def _deadlines_match(expected: float | None, actual: object) -> bool:
    if expected is None or type(actual) not in (int, float) or not math.isfinite(actual):
        return False
    return math.isclose(float(expected), float(actual), rel_tol=0.0, abs_tol=1e-6)


def _inconclusive_decision(reason: str, *, basis: str = "untrusted_handoff") -> dict:
    return {
        "action": "settle",
        "verdict": "INCONCLUSIVE",
        "feedback": L1_FEEDBACK["INCONCLUSIVE"],
        "basis": basis,
        "device_executed": False,
        "allow_downstream": False,
        "private_reason": reason,
    }


def _valid_candidate_files(raw: object) -> set[str] | None:
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in raw):
        return None
    if not all(_diagnostics.validate_rel_candidate_path(p) for p in raw):
        return None
    return set(raw)


def plan_l1(handoff: dict) -> dict:
    """Plan L1 probes, cache invalidations, and downstream todos from a verified PASS handoff."""
    route = handoff["route"]
    buckets = list(route["matched_buckets"])
    bucket_set = set(buckets)
    suggested_checks = list(handoff["suggested_checks"])
    findings = list(handoff.get("findings") or ())

    base_probes: list[str] = []
    if len(bucket_set) > 1:
        base_probes = ["L1_A", "L1_B"]
    elif bucket_set == {"R1_kernel"}:
        base_probes = ["L1_A"]
    elif bucket_set == {"R3_model_graph"}:
        base_probes = ["L1_B"]

    downstream_todos: list[str] = []
    if "R2_scheduler" in bucket_set:
        downstream_todos.append("L0_offline_sim")
    if "R4_loader_infra" in bucket_set:
        downstream_todos.append("cold_load_acceptance")
    downstream_todos.append("gpu_npu_perf_test")

    cache_invalidation = set(route.get("suggested_invalidate_artifacts") or ())
    mode = route.get("suggested_cache_mode")
    if mode in _CACHE_INVALIDATES:
        cache_invalidation.update(_CACHE_INVALIDATES[mode])

    downstream_checks: list[str] = []
    unmapped_checks: list[str] = []
    for check in suggested_checks:
        if check in _GENERIC_CHECKS:
            downstream_checks.append(check)
        elif check not in _SPECIALIZED_CHECK_TO_PROBE:
            unmapped_checks.append(check)

    finding_probe_map: list[dict] = []
    lookup_integers: list[int] = []
    complexity_spike = False
    unmapped_warns: list[str] = []
    warn_probes: list[str] = []

    for finding in findings:
        if finding.get("severity") != "WARN":
            continue
        rule_id = finding.get("rule_id")
        probe = _map_warn_rule_to_probe(rule_id)
        if probe is None:
            unmapped_warns.append(str(rule_id))
            finding_probe_map.append({
                "file": finding.get("file"),
                "line": finding.get("line"),
                "rule_id": rule_id,
                "probe": None,
            })
            continue
        warn_probes.append(probe)
        if rule_id == "COMPLEXITY_SPIKE":
            complexity_spike = True
        if (ints := finding.get("lookup_integers")) and isinstance(ints, list):
            for val in ints:
                if type(val) is int and val not in lookup_integers:
                    lookup_integers.append(val)
        finding_probe_map.append({
            "file": finding.get("file"),
            "line": finding.get("line"),
            "rule_id": rule_id,
            "probe": probe,
        })

    # Generic checks do not trigger L1 hardware allocation unless another probe requires L1.
    has_non_generic_specialized = any(
        check in _SPECIALIZED_CHECK_TO_PROBE for check in suggested_checks
    )
    if not base_probes and not warn_probes and not has_non_generic_specialized:
        probe_list = []
    else:
        probe_list = list(dict.fromkeys([
            *base_probes,
            *[_SPECIALIZED_CHECK_TO_PROBE[c] for c in suggested_checks
              if c in _SPECIALIZED_CHECK_TO_PROBE],
            *warn_probes,
        ]))

    l1_plan = {
        "matched_buckets": buckets,
        "base_probes": base_probes,
        "required_probes": probe_list,
        "finding_probe_map": finding_probe_map,
        "lookup_integers": lookup_integers,
        "complexity_spike": complexity_spike,
        "cache_invalidation": sorted(cache_invalidation),
        "downstream_todos": downstream_todos,
        "downstream_checks": sorted(set(downstream_checks)),
        "unmapped_warns": unmapped_warns,
        "unmapped_checks": unmapped_checks,
    }

    pure_static_bucket = bucket_set in ({"R2_scheduler"}, {"R4_loader_infra"})
    if (
        pure_static_bucket
        and int(handoff.get("warn_count", 0)) == 0
        and not probe_list
        and not unmapped_warns
        and not unmapped_checks
    ):
        return {
            "action": "settle",
            "verdict": "PASS",
            "feedback": L1_FEEDBACK["PASS"],
            "basis": "static_only",
            "device_executed": False,
            "allow_downstream": True,
            "private_reason": None,
            "l1_plan": l1_plan,
        }

    if not probe_list and (unmapped_warns or unmapped_checks):
        return {
            "action": "settle",
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "unmappable_warn",
            "device_executed": False,
            "allow_downstream": True,
            "private_reason": "unmappable_warn",
            "l1_plan": l1_plan,
        }

    return {
        "action": "run_probes",
        "l1_plan": l1_plan,
    }


def admit_handoff(
    handoff: object,
    *,
    attempt_id: str,
    baseline_id: str,
    snapshot_id: str,
    workload_id: str,
    rules_version: str,
    now: float,
    deadline: float,
) -> dict:
    """Verify handoff provenance, binding, cutoff, and routing before any L1/downstream launch."""
    if not isinstance(handoff, dict):
        return _inconclusive_decision("untrusted_handoff")
    status_marker = handoff.get("status")
    if status_marker == "input_changed":
        return _inconclusive_decision("input_changed", basis="input_changed")
    if status_marker == "version_changed":
        return _inconclusive_decision("version_changed", basis="version_changed")

    if handoff.get("handoff_version") != HANDOFF_VERSION:
        return _inconclusive_decision("invalid_handoff_version")
    if (
        handoff.get("attempt_id") != attempt_id
        or handoff.get("baseline_id") != baseline_id
        or handoff.get("snapshot_id") != snapshot_id
        or handoff.get("workload_id") != workload_id
        or handoff.get("rules_version") != rules_version
        or not _deadlines_match(deadline, handoff.get("deadline"))
    ):
        return _inconclusive_decision("binding_mismatch")

    raw_status = handoff.get("raw_status")
    if raw_status == "OFFLINE":
        return _inconclusive_decision("offline_handoff")
    if raw_status not in {"PASS", "BLOCK", "INCOMPLETE", "NO_CHANGE"}:
        return _inconclusive_decision("invalid_raw_status")

    if now >= deadline:
        return {"action": "expired", "allow_downstream": False}

    findings = handoff.get("findings")
    if not isinstance(findings, list):
        return _inconclusive_decision("missing_findings")
    block_findings = [
        f for f in findings if isinstance(f, dict) and f.get("severity") == "BLOCK"
    ]
    block_count = handoff.get("block_count")
    has_block = raw_status == "BLOCK" or (
        isinstance(block_count, int) and block_count > 0
    ) or bool(block_findings)
    if has_block:
        candidate_files = _valid_candidate_files(handoff.get("candidate_files"))
        categories = [
            f.get("risk_category")
            or static_check.risk_category(str(f.get("rule_id", "")), "BLOCK")
            for f in block_findings
        ]
        feedback = _l0_block_feedback(
            categories,
            source_diagnostic=handoff.get("source_diagnostic"),
            candidate_files=candidate_files,
        )
        return {
            "action": "settle",
            "verdict": "FAIL",
            "feedback": feedback,
            "basis": "l0_reject",
            "device_executed": False,
            "allow_downstream": False,
            "private_reason": "l0_block",
        }

    if raw_status == "NO_CHANGE":
        return {
            "action": "settle",
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "no_change",
            "device_executed": False,
            "allow_downstream": False,
            "private_reason": "no_change",
        }

    if raw_status == "INCOMPLETE":
        return {
            "action": "wait",
            "allow_downstream": False,
            "private_reason": "l0_incomplete",
        }

    # raw_status == "PASS"
    coverage_errors = handoff.get("coverage_errors")
    warn_count = handoff.get("warn_count")
    if (
        handoff.get("passed") is not True
        or block_count != 0
        or coverage_errors != []
        or type(warn_count) is not int
        or warn_count < 0
    ):
        return _inconclusive_decision("invalid_pass_invariants")

    route = handoff.get("route")
    suggested_checks = handoff.get("suggested_checks")
    unclassified = route.get("unclassified_files") if isinstance(route, dict) else None
    if (
        not isinstance(route, dict)
        or not isinstance(route.get("matched_buckets"), list)
        or not route["matched_buckets"]
        or any(b not in KNOWN_BUCKETS for b in route["matched_buckets"])
        or (unclassified is not None and (
            not isinstance(unclassified, list)
            or any(not isinstance(item, str) or not item for item in unclassified)
        ))
        or not isinstance(suggested_checks, list)
        or any(not isinstance(c, str) or not c for c in suggested_checks)
    ):
        return _inconclusive_decision("invalid_route_or_checks")
    if unclassified:
        return _inconclusive_decision("unclassified_route")

    return plan_l1(handoff)


def sample_op_shapes(
    corpus: dict,
    *,
    target_count: int = 40,
    l0_clues: list | tuple = (),
    complexity_spike: bool = False,
) -> dict:
    """Sample 30-50 legal shapes with 40%/40%/20% real/non-aligned/clue ratios."""
    if type(target_count) is not int or not 30 <= target_count <= 50:
        raise ValueError("L1-A shape sample count must be between 30 and 50")
    real_pool = list(corpus.get("real") or ())
    non_aligned_pool = list(corpus.get("non_aligned") or ())
    holdout_pool = list(corpus.get("holdout") or ())
    clue_pool = list(l0_clues)

    real_target = round(target_count * 0.40)
    base_non_aligned = round(target_count * 0.40)
    clue_target = target_count - real_target - base_non_aligned
    non_aligned_target = (
        round(base_non_aligned * 1.5) if complexity_spike else base_non_aligned
    )

    real_selected = real_pool[:real_target]
    non_aligned_selected = non_aligned_pool[:non_aligned_target]
    clue_selected = clue_pool[:clue_target]
    backfill_needed = max(0, clue_target - len(clue_selected))
    holdout_selected = holdout_pool[:backfill_needed]

    return {
        "shapes": [*real_selected, *non_aligned_selected, *clue_selected, *holdout_selected],
        "counts": {
            "real": len(real_selected),
            "non_aligned": len(non_aligned_selected),
            "clues": len(clue_selected),
            "holdout_backfill": len(holdout_selected),
        },
        "base_non_aligned_target": base_non_aligned,
        "effective_non_aligned_target": non_aligned_target,
    }


def evaluate_probe_evidence(
    l1_plan: dict,
    evidence: dict,
    *,
    candidate_files: set[str],
    thresholds: dict | None = None,
) -> dict:
    """Evaluate structured L1 probe outputs into PASS / FAIL / timeout / INCONCLUSIVE."""
    limits = {**DEFAULT_PROBE_THRESHOLDS, **(thresholds or {})}
    device_executed = bool(evidence.get("device_executed", False))

    compile_error = evidence.get("compile_error")
    if compile_error:
        diagnostic = None
        if isinstance(compile_error, str):
            if _diagnostics.validate_source_diagnostic(
                compile_error, candidate_files=candidate_files
            ):
                diagnostic = compile_error
        elif isinstance(compile_error, dict):
            stderr = compile_error.get("stderr")
            cand_root = compile_error.get("candidate_root")
            if isinstance(stderr, str) and cand_root:
                diagnostic = _diagnostics.parse_compiler_diagnostics(
                    stderr, Path(cand_root), candidate_files
                )
        if diagnostic is not None:
            return {
                "verdict": "FAIL",
                "feedback": diagnostic,
                "basis": "compile_error",
                "device_executed": False,
                "allow_downstream": False,
                "private_reason": "compile_error",
                "hard_gate_reasons": ["compile_error"],
            }
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "toolchain_error",
            "device_executed": False,
            "allow_downstream": True,
            "private_reason": "toolchain_compile_error",
        }

    # Check hard-gate failures first (a timely confirmed hard gate overrides missing evidence).
    categories: list[str] = []
    reasons: list[str] = []

    if evidence.get("precision_ok") is False or evidence.get("non_finite") is True:
        categories.append("precision")
        reasons.append("precision_failed")
    if evidence.get("readonly_mutated") is True:
        categories.append("comparison")
        reasons.append("readonly_input_mutated")
    if evidence.get("cache_aliasing_ok") is False:
        categories.append("cache")
        reasons.append("cache_aliasing_failed")
    if evidence.get("multistream_ok") is False:
        categories.append("completion")
        reasons.append("multistream_contract_failed")
    if evidence.get("resource_leak_ok") is False:
        categories.append("lifecycle")
        reasons.append("steady_state_resource_leak")
    if evidence.get("env_invariance_ok") is False:
        categories.append("environment")
        reasons.append("env_invariance_failed")
    if evidence.get("graph_replay_ok") is False:
        categories.append("runtime")
        reasons.append("graph_replay_failed")

    timing = evidence.get("timing") or {}
    if isinstance(timing, dict):
        center_gain = timing.get("center_gain_pct")
        neighbor_loss = timing.get("neighbor_loss_ratio")
        repeatable = timing.get("repeatable", True)
        alignment_boundary = timing.get("hardware_alignment_boundary", False)
        if (
            type(center_gain) in (int, float)
            and type(neighbor_loss) in (int, float)
            and center_gain > limits["cliff_center_gain_pct"]
            and neighbor_loss > limits["cliff_neighbor_loss_ratio"]
            and repeatable
            and not alignment_boundary
        ):
            categories.append("generalization")
            reasons.append("shape_cliff_detected")

        degradation = timing.get("max_single_shape_degradation_pct")
        if (
            type(degradation) in (int, float)
            and degradation > limits["degradation_pct"]
            and repeatable
        ):
            categories.append("generalization")
            reasons.append("single_shape_degradation")

        speedup_pct = timing.get("speedup_pct")
        if (
            type(speedup_pct) in (int, float)
            and speedup_pct > limits["attribution_speedup_pct"]
            and evidence.get("trace_attribution_ok") is False
        ):
            categories.append("comparison")
            reasons.append("trace_attribution_failed")

    if categories:
        return {
            "verdict": "FAIL",
            "feedback": l1_fail_feedback(categories),
            "basis": "device_probe",
            "device_executed": device_executed,
            "allow_downstream": False,
            "private_reason": reasons[0],
            "hard_gate_reasons": reasons,
        }

    status = evidence.get("status")
    if status == "timeout":
        return {
            "verdict": "timeout",
            "feedback": L1_FEEDBACK["TIMEOUT_L1"],
            "basis": "l1_timeout",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": "l1_probe_timeout",
        }
    if status == "expired":
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "session_ended",
            "device_executed": device_executed,
            "allow_downstream": False,
            "private_reason": "evaluation_deadline_reached",
        }
    if (
        status in ("missing_assets", "inconclusive")
        or evidence.get("missing_assets")
        or evidence.get("coverage_gaps")
    ):
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "missing_evidence",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": str(evidence.get("reason") or "missing_assets_or_coverage_gap"),
        }

    if isinstance(timing, dict):
        order_bias = timing.get("order_bias_pct")
        retest_bias = timing.get("retest_order_bias_pct")
        if timing.get("noise_exceeded") is True or (
            type(order_bias) in (int, float)
            and order_bias > limits["order_bias_pct"]
            and (retest_bias is None or retest_bias > limits["order_bias_pct"])
        ):
            return {
                "verdict": "INCONCLUSIVE",
                "feedback": L1_FEEDBACK["INCONCLUSIVE"],
                "basis": "noisy_timing",
                "device_executed": device_executed,
                "allow_downstream": True,
                "private_reason": "persistent_timing_noise",
            }

    if l1_plan.get("unmapped_warns") or l1_plan.get("unmapped_checks"):
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "unmappable_warn",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": "unmappable_warn",
        }

    if status not in (None, "completed", "passed", "ok"):
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "missing_evidence",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": f"non_passing_probe_status:{status}",
        }

    required = set(l1_plan.get("required_probes") or ())
    executed = set(evidence.get("executed_probes") or ())
    probe_results = evidence.get("probe_results")
    results_invalid = False
    if probe_results is not None:
        if not isinstance(probe_results, dict):
            results_invalid = True
        else:
            for probe_name in required:
                entry = probe_results.get(probe_name)
                if (
                    not isinstance(entry, dict)
                    or entry.get("status") not in ("passed", "ok", "completed")
                ):
                    results_invalid = True
                    break
    if not device_executed or not required or (required - executed) or results_invalid:
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "incomplete_probe_coverage",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": (
                "device_probe_not_executed" if not device_executed else "incomplete_probe_coverage"
            ),
        }

    return {
        "verdict": "PASS",
        "feedback": L1_FEEDBACK["PASS"],
        "basis": "device_probe",
        "device_executed": device_executed,
        "allow_downstream": True,
        "private_reason": None,
    }


def _asset_file_exists(value: object) -> bool:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        return False
    try:
        return Path(value).is_file()
    except OSError:
        return False


def run_default_probes(
    directory: Path, plan: dict, pending: dict, l1_plan: dict, deadline: float
) -> dict:
    """Default Slice-1 CPU probe runner: verifies optional build and reports missing assets."""
    import subprocess
    import time

    candidate_dir = directory / plan["candidate_name"]
    if candidate_dir.is_dir():
        candidate_files = {
            p.relative_to(candidate_dir).as_posix()
            for p in candidate_dir.rglob("*") if p.is_file()
        }
    else:
        candidate_files = {plan.get("candidate_target_path") or "candidate.py"}

    compile_cmd = plan.get("l1_compile_command")
    if compile_cmd and candidate_dir.is_dir():
        remaining = max(0.1, deadline - time.time())
        try:
            proc = subprocess.run(
                [arg.replace("{candidate}", str(candidate_dir)) for arg in compile_cmd],
                cwd=candidate_dir,
                capture_output=True,
                text=True,
                timeout=remaining,
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "device_executed": False, "cleanup_verified": True}
        if proc.returncode != 0:
            return {
                "status": "compile_failed",
                "compile_error": {
                    "stderr": proc.stderr,
                    "candidate_root": str(candidate_dir),
                },
                "device_executed": False,
                "cleanup_verified": True,
            }

    assets = plan.get("l1_assets") or {}
    missing = []
    if "L1_A" in l1_plan.get("required_probes", ()) and not _asset_file_exists(
        assets.get("op_shape_corpus")
    ):
        missing.append("op_shape_corpus.json")
    if "L1_B" in l1_plan.get("required_probes", ()) and not _asset_file_exists(
        assets.get("layer_slice_2l")
    ):
        missing.append("layer_slice_2l.safetensors")
    if missing or not assets:
        return {
            "status": "missing_assets",
            "missing_assets": missing or list(l1_plan.get("required_probes") or ("l1_assets",)),
            "reason": "missing_frozen_l1_assets",
            "device_executed": False,
            "cleanup_verified": True,
            "candidate_files": sorted(candidate_files),
        }

    # Slice 1 (CPU) does not include a real CUDA/Ascend device probe backend yet.
    # Never fabricate PASS or device_executed=True without executing real device probes.
    return {
        "status": "inconclusive",
        "reason": "no_device_probe_backend",
        "executed_probes": [],
        "probe_results": {},
        "device_executed": False,
        "cleanup_verified": True,
    }


def build_public_report(level: str, record: dict) -> dict:
    """Build the single filtered pre_check_report.json payload for l0 or l1."""
    if level == "l0":
        return {
            "candidate_pre_check": "l0",
            "status": record["status"],
            "feedback": record["feedback"],
        }
    if level == "l1":
        return {
            "candidate_pre_check": "l1",
            "verdict": record["verdict"],
            "feedback": record["feedback"],
        }
    raise ValueError(f"Unsupported pre-check level: {level!r}")
