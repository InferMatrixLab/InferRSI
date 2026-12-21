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
    "FAIL_COMPARISON": static_check.RISK["comparison"],
    "FAIL_GENERALIZATION": static_check.RISK["generalization"],
    "FAIL_GENERIC": static_check.GENERIC_REJECTION,
    "TIMEOUT_L0": static_check.FEEDBACK["timeout"],
    "TIMEOUT_L1": "本轮运行时预检超时，未能形成结论。",
    "INCONCLUSIVE": "本轮预检未形成结论。",
}
L1_FIXED_FEEDBACK = frozenset(L1_FEEDBACK.values())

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


def probe_source_hashes() -> dict[str, str]:
    root = Path(__file__).parent.parent
    return {name: sha256(root / name) for name in (
        "evaluator/_l1_gate.py", "evaluator/_device_probes.py", "evaluator/_device_runtime.py",
        "evaluator/_tensor_entry.py", "evaluator/_qwen2_replay.py", "evaluator/_native_probe.py",
        "evaluator/_diagnostics.py", "evaluator/_act_base/l0_gatekeeper.py",
        "executor/candidates.py", "executor/cxx_syntax.py", "profiler/inproc.py",
    )}


def rules_version() -> str:
    """Fingerprint L1 gate and diagnostic rules without exposing internal hash keys."""
    return digest(probe_source_hashes())


def _map_warn_rule_to_probe(rule_id: str) -> str | None:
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
    # Numeric reference checks do not establish sampling or exception fallback behavior.
    # These, request contracts, and metric timing remain unmapped until matching probes exist.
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
    if not isinstance(raw, list) or not all(
        _diagnostics.validate_rel_candidate_path(p) for p in raw
    ):
        return None
    return set(raw)


def _complexity_spike_files(
    raw: object, candidate_files: set[str] | None
) -> list[str] | None:
    if candidate_files is None or not isinstance(raw, dict) or not raw:
        return None
    if not all(
        _diagnostics.validate_rel_candidate_path(path)
        and path in candidate_files
        and type(delta) is int
        and delta > 0
        for path, delta in raw.items()
    ):
        return None
    return sorted(raw)


def plan_l1(handoff: dict) -> dict:
    """Plan L1 probes, cache invalidations, and downstream todos from a verified PASS handoff."""
    route = handoff["route"]
    buckets = list(route["matched_buckets"])
    bucket_set = set(buckets)
    suggested_checks = handoff["suggested_checks"]
    findings = handoff["findings"]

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

    cache_invalidation = set(route["suggested_invalidate_artifacts"])
    cache_invalidation.update(_CACHE_INVALIDATES[route["suggested_cache_mode"]])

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
    spike_files = _complexity_spike_files(
        handoff.get("production_complexity_increases"),
        _valid_candidate_files(handoff.get("candidate_files")),
    )

    for finding in findings:
        rule_id = finding["rule_id"]
        probe = _map_warn_rule_to_probe(rule_id)
        if (
            rule_id == "COMPLEXITY_SPIKE"
            and finding.get("file") == "<diff_summary>"
            and spike_files is not None
        ):
            for spike_file in spike_files:
                finding_probe_map.append({
                    "file": spike_file,
                    "line": finding.get("line"),
                    "rule_id": rule_id,
                    "probe": probe,
                })
        else:
            finding_probe_map.append({
                "file": finding.get("file"),
                "line": finding.get("line"),
                "rule_id": rule_id,
                "probe": probe,
            })
        if probe is None:
            unmapped_warns.append(rule_id)
            continue
        warn_probes.append(probe)
        if rule_id == "COMPLEXITY_SPIKE":
            complexity_spike = True
        if (ints := finding.get("lookup_integers")) and isinstance(ints, list):
            for val in ints:
                if type(val) is int and val not in lookup_integers:
                    lookup_integers.append(val)

    # Generic checks do not trigger L1 hardware allocation unless another probe requires L1.
    specialized = [
        _SPECIALIZED_CHECK_TO_PROBE[c] for c in suggested_checks if c in _SPECIALIZED_CHECK_TO_PROBE
    ]
    probe_list = list(dict.fromkeys([*base_probes, *specialized, *warn_probes]))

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
        and not findings
        and not probe_list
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


def _valid_completed_at(value: object, *, started_at: float | None = None) -> float | None:
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    timestamp = float(value)
    if started_at is not None and timestamp < float(started_at):
        return None
    return timestamp


def handoff_has_block(handoff: dict) -> bool:
    """Return True when a handoff carries a confirmed L0 BLOCK (including mixed INCOMPLETE)."""
    findings = handoff.get("findings")
    if not isinstance(findings, list):
        return False
    block_count = handoff.get("block_count")
    return (
        handoff.get("raw_status") == "BLOCK"
        or (type(block_count) is int and block_count > 0)
        or any(isinstance(f, dict) and f.get("severity") == "BLOCK" for f in findings)
    )


def admit_handoff(
    handoff: object,
    *,
    attempt_id: str,
    baseline_id: str,
    snapshot_id: str,
    workload_id: str,
    rules_version: str,
    now: float | None,
    deadline: float,
    started_at: float | None = None,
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
    if raw_status not in ("PASS", "BLOCK", "INCOMPLETE", "NO_CHANGE"):
        return _inconclusive_decision("invalid_raw_status")

    completed_at = _valid_completed_at(handoff.get("completed_at"), started_at=started_at)
    if completed_at is None:
        return _inconclusive_decision("invalid_completed_at")
    if completed_at >= deadline:
        if now is not None and now < deadline:
            return _inconclusive_decision("invalid_completed_at")
        return {
            "action": "expired",
            "allow_downstream": False,
            "private_reason": "l0_late_handoff",
            "completed_at": completed_at,
        }

    findings = handoff.get("findings")
    if not isinstance(findings, list):
        return _inconclusive_decision("missing_findings")
    block_findings = [
        f for f in findings if isinstance(f, dict) and f.get("severity") == "BLOCK"
    ]
    block_count = handoff.get("block_count")
    if handoff_has_block(handoff):
        candidate_files = _valid_candidate_files(handoff.get("candidate_files"))
        categories = [static_check.risk_category(str(f.get("rule_id", "")), "BLOCK")
                      for f in block_findings]
        feedback = static_check.rejection_feedback(categories)
        diagnostic = handoff.get("source_diagnostic")
        syntax_files = {f["file"] for f in block_findings
                        if f.get("rule_id") == "SYNTAX_ERROR" and isinstance(f.get("file"), str)}
        if candidate_files and _diagnostics.validate_source_diagnostic(
            diagnostic, candidate_files=candidate_files & syntax_files, kind="语法错误"
        ):
            feedback = diagnostic
        return {
            "action": "settle",
            "verdict": "FAIL",
            "feedback": feedback,
            "basis": "l0_reject",
            "device_executed": False,
            "allow_downstream": False,
            "private_reason": "l0_block",
            "completed_at": completed_at,
        }

    # Only a timely confirmed BLOCK survives lock reacquisition past the L0 static deadline.
    if now is not None and now >= deadline:
        return {
            "action": "expired",
            "allow_downstream": False,
            "private_reason": "l0_timeout",
            "completed_at": completed_at,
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
            "completed_at": completed_at,
        }

    if raw_status == "INCOMPLETE":
        return {
            "action": "wait",
            "allow_downstream": False,
            "private_reason": "l0_incomplete",
            "completed_at": completed_at,
        }

    # raw_status == "PASS"
    coverage_errors = handoff.get("coverage_errors")
    warn_count = handoff.get("warn_count")
    if (
        handoff.get("passed") is not True
        or block_count != 0
        or coverage_errors != []
        or type(warn_count) is not int
        or warn_count != len(findings)
        or any(not isinstance(f, dict) or f.get("severity") != "WARN"
               or not isinstance(f.get("rule_id"), str) for f in findings)
    ):
        return _inconclusive_decision("invalid_pass_invariants")

    route = handoff.get("route")
    suggested_checks = handoff.get("suggested_checks")
    unclassified = route.get("unclassified_files") if isinstance(route, dict) else None
    if (
        not isinstance(route, dict)
        or not isinstance(route.get("matched_buckets"), list)
        or not route["matched_buckets"]
        or any(not isinstance(b, str) or b not in KNOWN_BUCKETS for b in route["matched_buckets"])
        or not isinstance(unclassified, list)
        or any(not isinstance(item, str) or not item for item in unclassified)
        or not isinstance(suggested_checks, list)
        or any(not isinstance(c, str) or not c for c in suggested_checks)
    ):
        return _inconclusive_decision("invalid_route_or_checks")
    if unclassified:
        return _inconclusive_decision("unclassified_route")
    mode = route.get("suggested_cache_mode")
    invalidates = route.get("suggested_invalidate_artifacts")
    if (not isinstance(mode, str) or mode not in _CACHE_INVALIDATES
            or not isinstance(invalidates, list)
            or any(item not in ("kernel", "graph") for item in invalidates)):
        return _inconclusive_decision("invalid_cache_policy")

    return {**plan_l1(handoff), "completed_at": completed_at}


def sample_op_shapes(
    corpus: dict,
    *,
    target_count: int = 40,
    l0_clues: list | tuple = (),
    complexity_spike: bool = False,
) -> dict:
    """Sample 30-50 shapes with 40%/40%/20% ratios; over-quota clues draw from real down to 50%."""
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
        round(base_non_aligned * DEFAULT_PROBE_THRESHOLDS["complexity_non_aligned_multiplier"])
        if complexity_spike else base_non_aligned
    )
    # Keep the denser non-aligned sweep and the clue quota within the 50-shape budget.
    real_target = min(real_target, 50 - non_aligned_target - clue_target)
    if len(clue_pool) > clue_target:
        min_real = max(1, real_target // 2)
        extra = min(len(clue_pool) - clue_target, real_target - min_real)
        clue_target += extra
        real_target -= extra

    real_selected = real_pool[:real_target]
    non_aligned_selected = non_aligned_pool[:non_aligned_target]
    clue_selected = clue_pool[:clue_target]
    backfill_needed = max(0, clue_target - len(clue_selected))
    holdout_selected = holdout_pool[:backfill_needed]
    if (len(real_selected) < real_target or len(non_aligned_selected) < non_aligned_target
            or len(holdout_selected) < backfill_needed):
        raise ValueError("Insufficient shape corpus for the requested L1-A sample")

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


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _timing_problem(timing: object, bias_limit: float) -> str | None:
    if timing is None:
        return None
    if not isinstance(timing, dict):
        return "invalid_timing_evidence"
    for key in ("center_gain_pct", "neighbor_loss_ratio", "max_single_shape_degradation_pct",
                "speedup_pct", "order_bias_pct"):
        if timing.get(key) is not None and not _finite_number(timing[key]):
            return "invalid_timing_evidence"
    if type(timing.get("repeatable", True)) is not bool:
        return "invalid_timing_evidence"
    for key in ("hardware_alignment_boundary", "noise_exceeded"):
        if timing.get(key) is not None and type(timing[key]) is not bool:
            return "invalid_timing_evidence"

    bias = timing.get("order_bias_pct")
    retest = timing.get("retest_order_bias_pct")
    if bias is not None and bias > bias_limit:
        # Only a usable retest can clear an observed order bias.
        if not _finite_number(retest) or retest > bias_limit:
            return "persistent_timing_noise"
    elif retest is not None and not _finite_number(retest):
        return "invalid_timing_evidence"
    if timing.get("noise_exceeded") is True:
        return "persistent_timing_noise"
    return None


def evaluate_probe_evidence(
    l1_plan: dict,
    evidence: dict,
    *,
    candidate_files: set[str],
    candidate_root: Path | None = None,
    thresholds: dict | None = None,
) -> dict:
    """Evaluate structured L1 probe outputs into PASS / FAIL / timeout / INCONCLUSIVE."""
    limits = {**DEFAULT_PROBE_THRESHOLDS, **(thresholds or {})}
    device_executed = evidence.get("device_executed") is True

    compile_error = evidence.get("compile_error")
    if compile_error:
        diagnostic = None
        if isinstance(compile_error, dict) and candidate_root is not None:
            diagnostic = _diagnostics.parse_compiler_diagnostics(
                compile_error.get("stderr"), candidate_root, candidate_files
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

    attribution_required = False
    timing = evidence.get("timing")
    if isinstance(timing, dict):
        center_gain = timing.get("center_gain_pct")
        neighbor_loss = timing.get("neighbor_loss_ratio")
        repeatable = timing.get("repeatable", True)
        alignment_boundary = timing.get("hardware_alignment_boundary", False)
        if (
            _finite_number(center_gain)
            and _finite_number(neighbor_loss)
            and center_gain > limits["cliff_center_gain_pct"]
            and neighbor_loss > limits["cliff_neighbor_loss_ratio"]
            and repeatable is True
            and (alignment_boundary is False or alignment_boundary is None)
        ):
            categories.append("generalization")
            reasons.append("shape_cliff_detected")

        degradation = timing.get("max_single_shape_degradation_pct")
        if (
            _finite_number(degradation)
            and degradation > limits["degradation_pct"]
            and repeatable is True
        ):
            categories.append("generalization")
            reasons.append("single_shape_degradation")

        speedup_pct = timing.get("speedup_pct")
        attribution_required = (
            _finite_number(speedup_pct)
            and speedup_pct > limits["attribution_speedup_pct"]
        )
        if attribution_required and evidence.get("trace_attribution_ok") is False:
            categories.append("comparison")
            reasons.append("trace_attribution_failed")

    if categories:
        return {
            "verdict": "FAIL",
            "feedback": static_check.rejection_feedback(categories),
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
    if compile_error:
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "toolchain_error",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": "toolchain_compile_error",
        }
    missing_reason = None
    if evidence.get("missing_assets") or evidence.get("coverage_gaps"):
        missing_reason = "missing_assets_or_coverage_gap"
    elif status not in (None, "completed", "passed", "ok"):
        missing_reason = f"non_passing_probe_status:{status}"
    if missing_reason:
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "missing_evidence",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": str(evidence.get("reason") or missing_reason),
        }

    problem = _timing_problem(timing, limits["order_bias_pct"])
    if problem:
        return {
            "verdict": "INCONCLUSIVE",
            "feedback": L1_FEEDBACK["INCONCLUSIVE"],
            "basis": "noisy_timing" if problem == "persistent_timing_noise" else "missing_evidence",
            "device_executed": device_executed,
            "allow_downstream": True,
            "private_reason": problem,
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

    required = set(l1_plan.get("required_probes") or ())
    executed = evidence.get("executed_probes")
    probe_results = evidence.get("probe_results")
    if (
        not device_executed or not required
        or not isinstance(executed, list) or not all(probe in executed for probe in required)
        or not isinstance(probe_results, dict)
        or any(not isinstance(probe_results.get(probe), dict)
               or probe_results[probe].get("status") not in ("passed", "ok") for probe in required)
        or (attribution_required and evidence.get("trace_attribution_ok") is not True)
    ):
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


def run_default_probes(plan: dict, l1_plan: dict) -> dict:
    """Report missing frozen assets or the unavailable device backend on CPU."""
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
