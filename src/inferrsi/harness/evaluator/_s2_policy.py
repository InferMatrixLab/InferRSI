"""Freeze device coverage at session creation and match it to the S0 route."""

from ._diagnostics import validate_rel_candidate_path

# Admission semantics changed from dispatching an unbound specialized probe to
# refusing the attempt before measurement.  A new version keeps old frozen
# sessions replayable under their original contract.
VERSION = "s2-capability-v2"
LEGACY_VERSIONS = frozenset({"s2-capability-v1"})
WORKLOADS = {"R1_kernel": "L1_A", "R3_model_graph": "L1_B"}
WORKLOAD_PROBES = (
    "cache_content_aliasing", "env_invariance", "graph_and_trace_attribution",
    "lookup_neighbor_pair", "multistream_fork_join", "precision_reference", "scope_attribution",
    "shape_domain_sweep", "stream_resource_50x",
)
_UNKNOWN = "applicability_unknown"
GAPS = ("no_adapter", "unsupported_model", "unsupported_quantization", "unsupported_topology")


def _unsupported(config):
    if not isinstance(config, dict):
        return _UNKNOWN
    model = config.get("model_type", "qwen2")
    if not isinstance(model, str) or not model.strip():
        return _UNKNOWN
    quant = config.get("quantization")
    quant_config = config.get("quantization_config")
    if ((quant is not None and (not isinstance(quant, str) or not quant.strip()))
            or (quant_config is not None and not isinstance(quant_config, dict))):
        return _UNKNOWN
    parallel = config.get("parallelism", {})
    if not isinstance(parallel, dict):
        return _UNKNOWN
    sizes = [config.get("devices", 1),
             *(config.get(f"{key}_parallel_size", 1) for key in ("tensor", "data", "pipeline")),
             *(parallel.get(key, 1) for key in ("tp", "dp", "pp"))]
    experts = (config.get("enable_expert_parallel", False), parallel.get("expert_parallel", False))
    if (any(type(size) is not int or size < 1 for size in sizes)
            or any(type(flag) is not bool for flag in experts)):
        return _UNKNOWN
    if model != "qwen2":
        return "unsupported_model"
    if (quant_config or (quant and quant.casefold() != "none")
            or str(config.get("precision", "")).lower().startswith(("w4a8", "w8a8"))):
        return "unsupported_quantization"
    if "prefill" in config or "decode" in config or max(sizes) > 1 or any(experts):
        return "unsupported_topology"


def _deployment(settings, adapter):
    if not isinstance(adapter, dict):
        return _UNKNOWN
    model = adapter.get("model")
    native = adapter.get("cxx17_syntax_entry")
    entries = adapter.get("entries", {} if native else None)
    if (type(adapter.get("schema_version")) is not int or adapter["schema_version"] != 1
            or not isinstance(model, str) or not model.strip()
            or type(adapter.get("graph_required")) is not bool
            or type(adapter.get("cross_layer_fusion", False)) is not bool
            or (native is not None and not validate_rel_candidate_path(native))
            or not isinstance(entries, dict)
            or not all(validate_rel_candidate_path(path) for path in entries.values())):
        return _UNKNOWN
    conditions = settings.get("conditions", {})
    if not isinstance(conditions, dict):
        return _UNKNOWN
    config = conditions.get("effective_config", {})
    if not isinstance(config, dict):
        return _UNKNOWN
    topology = conditions.get("topology", {})
    box = (settings.get("box_adapter") or {}).get("native_serve") or {}
    sources = (adapter, adapter.get("config", {}), conditions, config,
               config.get("hardware_profile", {}), {} if isinstance(topology, str) else topology,
               box.get("engine_args", {}))
    # A malformed source takes precedence over any apparent capability gap.
    reasons = [_unsupported(source) for source in sources]
    if _UNKNOWN in reasons:
        return _UNKNOWN
    name = conditions.get("model")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        return _UNKNOWN
    if model != "qwen2" or (name and "model_type" not in config
                            and not name.rsplit("/", 1)[-1].casefold().startswith("qwen2")):
        return "unsupported_model"
    return next((reason for reason in reasons if reason), None)


def freeze(settings=None, adapter=None, probes=()):
    reason = "no_adapter" if settings is None else _deployment(settings, adapter)
    checks = {}
    for key in WORKLOADS.values():
        if reason:
            checks[key] = reason
        elif key not in probes or (key not in adapter.get("entries", {})
                                   and not (key == "L1_B" and adapter.get("cross_layer_fusion"))):
            checks[key] = "no_adapter"
        else:
            checks[key] = "required"
    return {"rule_version": VERSION, "checks": checks, "workload_probes": list(WORKLOAD_PROBES)}


def shared_gap(checks, roles):
    reasons = {checks.get(WORKLOADS.get(role)) for role in roles}
    reason = reasons.pop() if len(reasons) == 1 else None
    return reason if reason in GAPS else None


def for_attempt(policy, matched):
    if policy.get("rule_version") not in {VERSION, *LEGACY_VERSIONS}:
        raise ValueError("Unsupported S2 device policy")
    checks = {}
    for key in WORKLOADS.values():
        value = policy["checks"].get(key)
        if key not in matched:
            value = "not_applicable"
        elif value != "required" and value not in GAPS:
            value = _UNKNOWN
        checks[key] = value
    return {"rule_version": policy["rule_version"], "checks": checks}


def unperformed(policy, receipt):
    evidence = receipt["evidence"] if receipt else {}
    executed = evidence.get("executed_probes", [])
    records = []
    for key, reason in sorted(policy["checks"].items()):
        if reason == "required":
            if (evidence.get("device_executed") is True
                    and isinstance(executed, list) and key in executed):
                continue
            reason = "missing_required_evidence"
        records.append({"rule_version": policy["rule_version"], "check": key,
                        "status": "not_performed", "reason": reason})
    return records
