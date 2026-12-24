from ..executor.artifact_sandbox import read_regular
from ..executor.protocol_child import loads_strict
from ..records import service_io
from . import _l1_gate as gate

LEVEL = "multistage"


def _precision_probe_plan(config, handoff):
    """Keep runnable S2 probes when only the additional precision evidence is missing.

    The gate has already checked the attempt binding, deadline and absence of blocks.
    An incomplete handoff bypasses its normal route validation, so verify the probe
    inputs separately. The precision gap remains mandatory through settlement.
    """
    route = handoff["route"]
    if config.get("s2") != "device" or not (
        {"R1_kernel", "R3_model_graph"} & set(route["matched_buckets"])
    ):
        return None
    checks = handoff.get("suggested_checks")
    invalidates = route.get("suggested_invalidate_artifacts")
    mode = route.get("suggested_cache_mode")
    if (handoff.get("coverage_errors") != ["s0_precision_unresolved"]
            or handoff.get("passed") is not False or handoff.get("block_count") != 0
            or not isinstance(mode, str) or mode not in gate._CACHE_INVALIDATES
            or not isinstance(invalidates, list)
            or any(item not in ("kernel", "graph") for item in invalidates)
            or not isinstance(checks, list) or not all(isinstance(c, str) and c for c in checks)
            or not isinstance(route.get("file_buckets"), dict)):
        return None
    warnings = []
    for item in handoff["findings"]:
        if not isinstance(item, dict) or not isinstance(item.get("rule_id"), str):
            return None
        if item.get("severity") == "WARN":
            warnings.append(item)
        elif (item.get("severity") != "UNRESOLVED"
              or item["rule_id"] not in ("S0_PRECISION", "S0_WORKLOAD")):
            return None
    if len(warnings) != handoff.get("warn_count") or len(warnings) == len(handoff["findings"]):
        return None
    plan = gate.plan_l1({**handoff, "findings": warnings})["l1_plan"]
    return {**plan, "s0_precision_unresolved": True}


def admit(config, handoff, **bindings):
    if config.get("level") != LEVEL:
        return gate.admit_handoff(handoff, **bindings)

    route = handoff.get("route") if isinstance(handoff, dict) else None
    cold = (
        config.get("s2") == "cold_operator" and isinstance(route, dict)
        and handoff.get("candidate_files") == ["hotspot.cpp"]
        and route.get("unclassified_files") == ["hotspot.cpp"]
        and route.get("file_buckets") == {"hotspot.cpp": ["R3_model_graph"]}
        and route.get("matched_buckets") == ["R3_model_graph"]
        and route.get("suggested_cache_mode") == "invalidate_graph_keep_kernel"
        and route.get("escalated_by_reverse_dep") == []
    )
    if cold:
        handoff = {**handoff, "route": {
            **route, "unclassified_files": [], "matched_buckets": ["R1_kernel"],
            "file_buckets": {"hotspot.cpp": ["R1_kernel"]},
            "suggested_cache_mode": "clean_scoped_cache",
        }}
    decision = gate.admit_handoff(handoff, **bindings)
    if decision["action"] == "wait":
        gaps = handoff.get("coverage_errors")
        precision_gap = isinstance(gaps, list) and "s0_precision_unresolved" in gaps
        interrupted = handoff.get("status") == "scan_incomplete"
        scope = (isinstance(route, dict) and route.get("unclassified_files") == []
                 and isinstance(route.get("matched_buckets"), list)
                 and bool(route["matched_buckets"])
                 and all(isinstance(b, str) and b in gate.KNOWN_BUCKETS
                         for b in route["matched_buckets"])
                 and bool(gate._valid_candidate_files(handoff.get("candidate_files"))))
        if precision_gap:
            scope = (scope and handoff.get("status") is None
                     and handoff.get("cleanup_verified") is True)
            decision["private_reason"] = ("scan_incomplete" if interrupted
                                          else "s0_precision_unresolved")
            if scope:
                plan = _precision_probe_plan(config, handoff)
                if plan is not None:
                    decision["l1_plan"] = plan
        if "l1_plan" not in decision:
            return {
                **decision, "action": "settle", "verdict": "INCONCLUSIVE",
                "feedback": gate.L1_FEEDBACK["INCONCLUSIVE"], "device_executed": False,
                "basis": "s0_coverage", "allow_downstream": scope or (
                    interrupted and handoff.get("cleanup_verified") is True
                ),
            }
    if "l1_plan" not in decision:
        return decision

    plan = decision["l1_plan"]
    buckets = plan["matched_buckets"]
    base = [probe for bucket, probe in (("R1_kernel", "L1_A"), ("R3_model_graph", "L1_B"))
            if bucket in buckets]
    specific = [p for p in plan["required_probes"] if p not in plan["base_probes"]]
    plan.update(base_probes=base, required_probes=base + specific, stage="S2")
    if len(buckets) > 1:
        checks = [name for name in plan["downstream_todos"]
                  if name in ("L0_offline_sim", "cold_load_acceptance")]
        if len(checks) == 2:
            checks.append("cold_load_allocation_recovery")
        if checks:
            plan["task_checks"] = checks
    if base and config.get("s2") == "device":
        files = route.get("file_buckets") or {}
        if len(base) > 1:
            plan["entry_files"] = {
                probe: sorted(name for name, roles in files.items() if roles == [role])
                for role, probe in (("R1_kernel", "L1_A"), ("R3_model_graph", "L1_B"))
            }
        if len(buckets) > len(base):
            plan["task_files"] = sorted(
                name for name, roles in files.items()
                if roles and all(role in ("R2_scheduler", "R4_loader_infra") for role in roles)
            )
        return {**decision, "action": "run_probes"}
    missing = bool(plan["unmapped_warns"] or plan["unmapped_checks"] or specific)
    if base and not cold:
        missing = True
    if not missing and plan.get("task_checks"):
        return _pending_task(decision)
    return {
        **decision, "action": "settle", "verdict": "INCONCLUSIVE" if missing else "PASS",
        "feedback": gate.L1_FEEDBACK["INCONCLUSIVE" if missing else "PASS"],
        "basis": "missing_evidence" if missing else "static_only",
        "private_reason": "uncovered_s2_requirements" if missing else None,
        "allow_downstream": True, "device_executed": False,
    }


def _pending_task(decision):
    return {
        **decision, "action": "settle", "verdict": "INCONCLUSIVE",
        "feedback": gate.L1_FEEDBACK["INCONCLUSIVE"], "basis": "task_checks_pending",
        "private_reason": "missing_task_entry_evidence", "allow_downstream": True,
        "device_executed": decision.get("device_executed", False),
    }


def outstanding(record):
    check = record.get("pre_check") or {}
    return (check.get("candidate_pre_check") == LEVEL
            and check.get("verdict") in ("INCONCLUSIVE", "timeout"))


def incomplete(record, assessment, *, task_checks=()):
    if not outstanding(record):
        return False
    observed = assessment.get("screening_checks", {})
    if (task_checks and assessment.get("quality_passed") is True and isinstance(observed, dict)
            and all(observed.get(name) is True for name in task_checks)):
        return False
    if assessment.get("verdict") == "FAIL":
        return (assessment.get("quality_passed") is not False and assessment.get("reason") in (
            "performance_gate_not_met", "cumulative_regression_limit_exceeded", "s4_early_stop",
        ))
    return assessment.get("status") == "completed" or assessment.get("verdict") == "PASS"


def service_incomplete(root, record, task_checks=None):
    if not outstanding(record):
        return False
    assessment = record["assessment"]
    if assessment.get("quality_passed") is True:
        try:
            if task_checks is None:
                # Public observations omit the obligations retained in the private S2 decision.
                attempt = record["attempt_id"]
                path = service_io.safe_path(root, f".private/precheck-{attempt}.json")
                audit = loads_strict(read_regular(path, service_io.JSON_SIZE_LIMIT))
                if audit["attempt_id"] != attempt or audit["basis"] != "task_checks_pending":
                    return True
                task_checks = audit["l1_plan"]["task_checks"]
            if not task_checks:
                return incomplete(record, assessment)
            if not isinstance(task_checks, list):
                return True
            execution = record["execution"]
            directory = service_io.safe_path(root, record["path"])

            def receipt(name):
                step, = (s for s in execution["steps"] if s["id"] == name)
                path = service_io.safe_path(directory, f"execution/{name}/result.json")
                result = service_io.read(path)
                if (step["status"] != "completed" or result["status"] != "completed"
                        or result != step["result"] or result["binding"] != execution["binding"]
                        or result["binding"]["attempt_id"] != record["attempt_id"]):
                    raise ValueError("Unbound screening evidence")
                return result

            evidence = receipt("quality")
            if execution.get("s4_mode") == "matrix" and evidence.get("scorer") == "s4-v1":
                evidence = receipt("screening_checks")
            assessment = {**assessment, "screening_checks": evidence.get("screening_checks")}
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return True
    return incomplete(record, assessment, task_checks=task_checks)


def finalize(record, assessment, *, sequential=False, task_checks=()):
    if not incomplete(record, assessment, task_checks=task_checks):
        return assessment
    result = {"status": "inconclusive", "verdict": "INCONCLUSIVE", "score": None,
              "reason": "incomplete_screening"}
    if sequential:
        result.update(quality_passed=None, evidence_files=assessment.get("evidence_files", {}))
    else:
        result["eligible"] = False
    return result


def _trace_covered(plan, evidence):
    required = plan["required_probes"]
    explicit = "graph_and_trace_attribution" in required
    targeted = "shape_domain_sweep" in required or "lookup_neighbor_pair" in required
    if evidence.get("trace_attribution_ok") is False:
        return False
    try:
        for workload in plan["base_probes"]:
            controls = workload == "L1_A" and targeted
            if not (explicit or controls or workload in plan.get("trace_workloads", ())):
                continue
            cases = evidence["workloads"][workload]["cases"]
            if (not cases or not isinstance(cases, list)
                    or evidence.get("trace_attribution_ok") is not True):
                return False
            indices = set(range(len(cases))) if explicit else set()
            if workload in plan.get("trace_workloads", ()):
                indices.add(0)
            if controls:
                indices.update(i for check in evidence["token_checks"] for i in check["rows"])
            for i in indices:
                path = cases[i].get("trace_path")
                if path not in ("baseline", "qwen2_eager") and not (
                    workload == "L1_A" and path == "torch.nn.functional.rms_norm"
                ):
                    return False
    except (AttributeError, IndexError, KeyError, TypeError):
        return False
    return True


def evaluate(plan, evidence, **inputs):
    if plan.get("stage") != "S2":
        return gate.evaluate_probe_evidence(plan, evidence, **inputs)
    evidence = dict(evidence)
    evidence.pop("timing", None)
    gaps = evidence.get("coverage_gaps", [])
    if not isinstance(gaps, list) or not all(isinstance(gap, str) for gap in gaps):
        gaps = ["invalid_coverage_gaps"]
    gaps = list(dict.fromkeys(gaps))
    if plan.get("s0_precision_unresolved") and "s0_precision_unresolved" not in gaps:
        gaps.append("s0_precision_unresolved")
    if not _trace_covered(plan, evidence) and "unverified_execution_path" not in gaps:
        gaps.append("unverified_execution_path")
    if "L1_A" in plan["base_probes"]:
        from . import _token_check

        if not _token_check.covered(plan, evidence) and "missing_token_controls" not in gaps:
            gaps.append("missing_token_controls")
    evidence["coverage_gaps"] = gaps
    result = gate.evaluate_probe_evidence(plan, evidence, **inputs)
    if gaps:
        result["coverage_gaps"] = gaps
    if result["verdict"] != "FAIL" and evidence.get("isolation_unverified"):
        result.update(verdict="INCONCLUSIVE", feedback=gate.L1_FEEDBACK["INCONCLUSIVE"],
                      basis="isolation_unverified", private_reason="isolation_unverified",
                      allow_downstream=False)
    if result["verdict"] == "PASS" and plan.get("task_checks"):
        return _pending_task(result)
    return result
