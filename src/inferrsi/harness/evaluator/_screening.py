from . import _l1_gate as gate
from ._screening_evidence import LEVEL, incomplete

_WORKLOADS = {"R1_kernel": "L1_A", "R3_model_graph": "L1_B"}


def _unsupported(config):
    if config.get("model_type", "qwen2") != "qwen2":
        return "unsupported_model"
    if (config.get("quantization_config") or config.get("quantization") not in (None, "none")
            or str(config.get("precision", "")).lower().startswith(("w4a8", "w8a8"))):
        return "unsupported_quantization"
    parallel = config.get("parallelism")
    if not isinstance(parallel, dict):
        parallel = {}
    if ("prefill" in config or "decode" in config or config.get("devices", 1) != 1
            or any(config.get(f"{key}_parallel_size", 1) != 1
                   for key in ("tensor", "data", "pipeline"))
            or any(parallel.get(key, 1) != 1 for key in ("tp", "dp", "pp"))
            or config.get("enable_expert_parallel") or parallel.get("expert_parallel")):
        return "unsupported_topology"


def adapter_skips(adapter, probes):
    if not isinstance(adapter, dict):
        return {}
    workloads = _WORKLOADS.values()
    model = adapter.get("model")
    if isinstance(model, str) and model and model != "qwen2":
        return dict.fromkeys(workloads, "unsupported_model")
    if (model != "qwen2" or adapter.get("schema_version") != 1
            or type(adapter.get("graph_required")) is not bool):
        return {}
    for source in (adapter, adapter.get("config", {})):
        if isinstance(source, dict) and (reason := _unsupported(source)):
            return dict.fromkeys(workloads, reason)
    entries = adapter.get("entries", {})
    if not isinstance(entries, dict):
        return {}
    return {key: "no_adapter" for key in workloads if key not in probes or (
        key not in entries and not (key == "L1_B" and adapter.get("cross_layer_fusion"))
    )}


def device_policy(plan):
    skips = (plan.get("candidate_static_check") or {}).get("s2_device_skips")
    if skips is None:
        return {}
    if all(key in skips for key in _WORKLOADS.values()):
        return {"s2_device_skips": skips}
    settings = plan.get("evaluation_settings") or {}
    conditions = settings.get("conditions") or {}
    config = conditions.get("effective_config") or {}
    profile = config.get("hardware_profile") or {}
    box = settings.get("box_adapter") or {}
    native = box.get("native_serve") or {}
    for source in (conditions, config, profile, conditions.get("topology"),
                   native.get("engine_args")):
        if isinstance(source, dict) and (reason := _unsupported(source)):
            return {"s2_device_skips": dict.fromkeys(_WORKLOADS.values(), reason)}
    model = conditions.get("model")
    if (isinstance(model, str) and "model_type" not in config
            and not model.rsplit("/", 1)[-1].casefold().startswith("qwen2")):
        skips = dict.fromkeys(_WORKLOADS.values(), "unsupported_model")
    return {"s2_device_skips": skips}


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
    base = [probe for bucket, probe in _WORKLOADS.items() if bucket in buckets]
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
                for role, probe in _WORKLOADS.items()
            }
        if len(buckets) > len(base):
            plan["task_files"] = sorted(
                name for name, roles in files.items()
                if roles and all(role in ("R2_scheduler", "R4_loader_infra") for role in roles)
            )
    if "s2_device_skips" in config:
        files = route["file_buckets"]
        plan["host_files"] = sorted(set(files).intersection(handoff["candidate_files"]))
        skipped = plan["device_skips"] = {
            key: config["s2_device_skips"][key] for key in base
            if key in config["s2_device_skips"] and not cold
        }
        active = [key for key in base if key not in skipped and not cold]
        if active and skipped:
            excluded = {name for key in skipped for name in plan["entry_files"][key]}
            plan["task_files"] = sorted(excluded.union(plan.get("task_files", [])))
            findings = plan["finding_probe_map"]
            kept = [f for f in findings if f["file"] not in excluded]
            plan["finding_probe_map"] = kept
            dropped = {f["probe"] for f in findings} - {f["probe"] for f in kept}
            specific = [key for key in specific if key not in dropped]
        plan["base_probes"] = active
        plan["required_probes"] = active + specific if active else []
        return {"l1_plan": plan, "action": "run_probes", "completed_at": decision["completed_at"]}
    if base and config.get("s2") == "device":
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
    if ("host_files" in plan and evidence.get("host") == "failed"
            and evidence.get("status") == "failed"):
        return {"verdict": "FAIL", "feedback": gate.static_check.rejection_feedback(["syntax"]),
                "basis": "s2_host", "private_reason": "python_compile_error",
                "allow_downstream": False, "device_executed": False}
    gaps = evidence.get("coverage_gaps", [])
    if not isinstance(gaps, list) or not all(isinstance(gap, str) for gap in gaps):
        gaps = ["invalid_coverage_gaps"]
    gaps = list(dict.fromkeys(gaps))
    if "host_files" in plan and evidence.get("host") != "passed":
        gaps.append("missing_host_checks")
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
    elif ("host_files" in plan and not plan["required_probes"]
          and result["basis"] == "incomplete_probe_coverage"
          and evidence.get("status") == "completed" and evidence.get("device_executed") is False
          and evidence.get("device_skips") == plan["device_skips"]):
        result.update(verdict="PASS", feedback=gate.L1_FEEDBACK["PASS"],
                      basis="s2_host", private_reason=None)
    if result["verdict"] == "PASS" and plan.get("task_checks"):
        return _pending_task(result)
    return result
