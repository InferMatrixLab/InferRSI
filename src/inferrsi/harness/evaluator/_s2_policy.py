"""Freeze device coverage at session creation and match it to the S0 route."""

VERSION = "s2-capability-v1"
WORKLOADS = {"R1_kernel": "L1_A", "R3_model_graph": "L1_B"}
_UNKNOWN = "applicability_unknown"
_GAPS = ("no_adapter", "unsupported_model", "unsupported_quantization", "unsupported_topology")


def _unsupported(config):
    if not isinstance(config, dict):
        return _UNKNOWN
    model = config.get("model_type", "qwen2")
    if model != "qwen2":
        return "unsupported_model" if isinstance(model, str) and model else _UNKNOWN
    quant = config.get("quantization")
    quant_config = config.get("quantization_config")
    if ((quant is not None and (not isinstance(quant, str) or not quant.strip()))
            or (quant_config is not None and not isinstance(quant_config, dict))):
        return _UNKNOWN
    if (quant_config or (quant and quant.casefold() != "none")
            or str(config.get("precision", "")).lower().startswith(("w4a8", "w8a8"))):
        return "unsupported_quantization"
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
    if "prefill" in config or "decode" in config or max(sizes) > 1 or any(experts):
        return "unsupported_topology"


def _deployment(settings, adapter):
    if not isinstance(adapter, dict):
        return _UNKNOWN
    model = adapter.get("model")
    if isinstance(model, str) and model and model != "qwen2":
        return "unsupported_model"
    if (model != "qwen2" or adapter.get("schema_version") != 1
            or type(adapter.get("graph_required")) is not bool
            or not isinstance(adapter.get("entries", {}), dict)):
        return _UNKNOWN
    conditions = settings.get("conditions", {})
    if not isinstance(conditions, dict):
        return _UNKNOWN
    config = conditions.get("effective_config", {})
    if not isinstance(config, dict):
        return _UNKNOWN
    topology = conditions.get("topology", {})
    native = (settings.get("box_adapter") or {}).get("native_serve") or {}
    for source in (adapter, adapter.get("config", {}), conditions, config,
                   config.get("hardware_profile", {}),
                   {} if isinstance(topology, str) else topology,
                   native.get("engine_args", {})):
        if reason := _unsupported(source):
            return reason
    model = conditions.get("model")
    if (isinstance(model, str) and model and "model_type" not in config
            and not model.rsplit("/", 1)[-1].casefold().startswith("qwen2")):
        return "unsupported_model"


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
    return {"rule_version": VERSION, "checks": checks}


def for_attempt(policy, matched):
    if policy.get("rule_version") != VERSION:
        raise ValueError("Unsupported S2 device policy")
    checks = {}
    for key in WORKLOADS.values():
        value = policy["checks"].get(key)
        if key not in matched:
            value = "not_applicable"
        elif value != "required" and value not in _GAPS:
            value = _UNKNOWN
        checks[key] = value
    return {"rule_version": VERSION, "checks": checks}


def unperformed(policy, receipt):
    evidence = receipt["evidence"] if receipt else {}
    executed = evidence.get("executed_probes", [])
    workloads = evidence.get("workloads", {})
    records = []
    for key, reason in policy["checks"].items():
        if reason == "required":
            if evidence.get("device_executed") is True and (
                (isinstance(executed, list) and key in executed)
                or (isinstance(workloads, dict) and key in workloads)
            ):
                continue
            reason = "missing_required_evidence"
        records.append({"rule_version": policy["rule_version"], "check": key,
                        "status": "not_performed", "reason": reason})
    return records
