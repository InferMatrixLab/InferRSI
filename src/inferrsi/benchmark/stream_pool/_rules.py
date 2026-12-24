"""Frozen synthetic replay rules. No protocol file or mutable default is consulted."""

import json
import math
from fractions import Fraction
from typing import TypeGuard


def canonical(value) -> str:
    """Compare nested JSON by content, distinguishing Boolean and numeric identities."""
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def validate_json(value) -> None:
    """Reject non-JSON values and forbidden service fingerprints before projection."""
    if isinstance(value, dict):
        for key, child in value.items():
            require(isinstance(key, str) and not any(
                part in key.lower() for part in ("sha256", "fingerprint", "digest")
            ), "invalid archive key")
            key.encode("utf-8")
            validate_json(child)
    elif isinstance(value, list):
        for child in value:
            validate_json(child)
    elif isinstance(value, str):
        value.encode("utf-8")
    else:
        require(value is None or type(value) is bool or number(value), "invalid JSON value")


def require(condition: bool, field: str) -> None:
    if not condition:
        raise ValueError(field)


def text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def integer(value: object, minimum: int = 0) -> TypeGuard[int]:
    return type(value) is int and value >= minimum


def number(value: object) -> TypeGuard[int | float]:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def names(value: object) -> TypeGuard[list[str]]:
    return (isinstance(value, list) and all(map(text, value))
            and len(set(value)) == len(value))


def _domain(domain: dict) -> None:
    require(isinstance(domain, dict), "domain")
    for field in ("task", "protocol_id", "protocol_path", "benchmark_reference"):
        require(text(domain.get(field)), f"domain.{field}")
    conditions = domain.get("conditions")
    if not isinstance(conditions, dict):
        raise ValueError("conditions")
    for field in ("id", "workload", "model", "hardware", "topology", "precision",
                  "runtime", "timing_scope"):
        require(text(conditions.get(field)), f"conditions.{field}")
    require(isinstance(conditions.get("effective_config"), dict), "conditions.effective_config")
    if "stage_id" in domain:
        require(text(domain["stage_id"]), "domain.stage_id")
    sampling = domain.get("sampling")
    require(isinstance(sampling, dict) and integer(sampling.get("repetitions"), 1)
            and integer(sampling.get("warmups")), "sampling")
    scenarios = domain.get("scenarios")
    if not isinstance(scenarios, dict) or not scenarios:
        raise ValueError("scenarios")
    canary = domain.get("canary")
    if not isinstance(canary, dict):
        raise ValueError("canary")
    require(text(canary.get("manifest_id")) and text(canary.get("mask_id"))
            and integer(canary.get("epoch")), "canary identity")
    positions = canary.get("positions")
    if not isinstance(positions, dict) or positions.keys() != scenarios.keys():
        raise ValueError("canary.positions")
    for name, spec in scenarios.items():
        require(text(name) and isinstance(spec, dict) and text(spec.get("workload"))
                and integer(spec.get("requests"), 1) and integer(spec.get("required_successes"), 1)
                and spec["required_successes"] <= spec["requests"], f"scenarios.{name}")
        indices = positions[name]
        require(isinstance(indices, list) and bool(indices)
                and all(integer(i) and i < spec["requests"] for i in indices)
                and len(indices) == len(set(indices)), f"canary.positions.{name}")


def _grid(grid: dict) -> None:
    require(isinstance(grid, dict) and grid.get("axes") == ["aspect", "workload", "resource"],
            "grid.axes")
    mechanisms = grid.get("mechanisms")
    if not isinstance(mechanisms, dict) or not mechanisms:
        raise ValueError("grid.mechanisms")
    require(all(text(k) and text(v) and "/" not in v for k, v in mechanisms.items()),
            "grid.mechanisms")
    aspects = set(mechanisms.values())
    low, high = grid.get("decode_max"), grid.get("prefill_min")
    require(number(low) and number(high) and 0 <= low < high <= 1, "grid.workload")
    limit = grid.get("compact_max")
    require(number(limit) and limit >= 0, "grid.compact_max")
    cells = grid.get("reachable")
    if not names(cells):
        raise ValueError("grid.reachable")
    for cell in cells:
        parts = cell.split("/")
        require(len(parts) == 3 and parts[0] in aspects
                and parts[1] in ("decode_heavy", "balanced", "prefill_heavy")
                and parts[2] in ("restart_required", "hotswap_compact", "hotswap_heavy"),
                "grid.reachable")


def _metrics(rule: dict) -> None:
    metrics, ranking = rule.get("metrics"), rule.get("ranking")
    if not isinstance(metrics, dict) or not metrics or not names(ranking):
        raise ValueError("ranking")
    require(bool(ranking) and set(ranking) <= metrics.keys(), "ranking")
    for name, metric in metrics.items():
        require(text(name) and isinstance(metric, dict), "metric")
        require(text(metric.get("scenario")) and metric["scenario"] in rule["domain"]["scenarios"],
                f"{name}.scenario")
        require(type(metric.get("gain")) is bool, f"{name}.gain")
        bounds = metric.get("domain")
        require(isinstance(bounds, dict) and number(bounds.get("min"))
                and number(bounds.get("max")) and number(metric.get("initial_value"))
                and bounds["min"] <= metric["initial_value"] <= bounds["max"], f"{name}.domain")
        require(text(metric.get("unit")), f"{name}.unit")
        require(metric.get("direction") in ("maximize", "minimize"), f"{name}.direction")
        require(metric.get("aggregate") in ("mean", "median"), f"{name}.aggregate")
        neutral = metric.get("neutral")
        require(number(neutral) and neutral >= 0, f"{name}.neutral")
        gate = metric.get("thresholds")
        require(isinstance(gate, dict) and gate.get("threshold_type") in (
            "absolute", "relative_percent", "percentage_point"), f"{name}.thresholds")
        if gate["threshold_type"] == "percentage_point":
            require(metric["unit"] == "%", f"{name}.unit")
        if gate["threshold_type"] == "relative_percent":
            require(bounds["min"] >= 0, f"{name}.domain")
        for key in ("gain_threshold", "parent_regression_limit", "cumulative_regression_limit"):
            require(number(gate.get(key)) and gate[key] >= 0, f"{name}.{key}")
    require(any(metric["gain"] for metric in metrics.values()), "gain objective")


def snapshots(rows: object) -> dict[str, dict]:
    """Bind each version to one complete definition before processing any events."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("rules")
    result: dict[str, dict] = {}
    owners: dict[str, str] = {}
    for row in rows:
        require(isinstance(row, dict) and row.get("schema") == "map-elites/1", "rule schema")
        version = row.get("version")
        require(text(version), "rule version")
        require(integer(row.get("initial_epoch")), "initial_epoch")
        _domain(row.get("domain"))
        _grid(row.get("grid"))
        _metrics(row)
        required, waived = row.get("required"), row.get("waivers")
        mandatory = {"assessment", "acceptance", "execution", "measurements",
                     "canary", "cleanup", "S0"}
        optional = {"S2", "precheck", "quality"}
        require(names(required) and mandatory <= set(required)
                and isinstance(waived, dict) and not waived.keys() & set(required)
                and set(required) | waived.keys() == mandatory | optional
                and all(map(text, waived.values())), "evidence requirements")
        if version in result:
            require(canonical(row) == canonical(result[version]), "conflicting rule version")
        # Epochs evolve within one stream. A second version for that same stream
        # would otherwise bypass refresh and withdrawal by assigning a new name.
        aggregation = {k: v["aggregate"] for k, v in row["metrics"].items()}
        key = canonical([row["domain"], aggregation])
        require(owners.setdefault(key, version) == version, "conflicting domain rules")
        result[version] = row
    return result


def coordinate(features: dict, grid: dict, static: dict) -> str:
    """Compute closed outer bins from ordinary traffic using exact boundary arithmetic."""
    require(isinstance(features, dict) and features.get("canary_isolated") is True,
            "features.canary_isolated")
    mechanism = static.get("mechanism")
    if not text(mechanism) or mechanism not in grid["mechanisms"]:
        raise ValueError("S0.mechanism")
    aspect = grid["mechanisms"][mechanism]
    require(static.get("aspect") == aspect, "S0.aspect")
    require(features.get("aspect") == aspect, "features.aspect")
    p, d = features.get("prefill_tokens"), features.get("decode_tokens")
    if not integer(p) or not integer(d) or p + d == 0:
        raise ValueError("features.tokens")
    ratio = Fraction(p, p + d)
    workload = "balanced"
    if ratio <= Fraction(str(grid["decode_max"])):
        workload = "decode_heavy"
    elif ratio >= Fraction(str(grid["prefill_min"])):
        workload = "prefill_heavy"
    mode = features.get("mode")
    require(mode in ("hot", "warm", "cold", "restart"), "features.mode")
    resource = "restart_required"
    if mode == "hot":
        baseline, peak = features.get("peak_baseline"), features.get("peak_candidate")
        if not integer(baseline, 1) or not integer(peak, 1):
            raise ValueError("features.peak")
        delta = Fraction(peak - baseline, baseline)
        compact = delta <= Fraction(str(grid["compact_max"]))
        resource = "hotswap_compact" if compact else "hotswap_heavy"
    key = f"{aspect}/{workload}/{resource}"
    require(key in grid["reachable"], "unreachable_cell")
    return key


def beats(left: dict, right: dict, rule: dict) -> bool:
    """Only exact equality advances to a secondary objective. A neutral change ties."""
    for name in rule["ranking"]:
        metric = rule["metrics"][name]
        delta = Fraction(str(left[name])) - Fraction(str(right[name]))
        if delta:
            if metric["direction"] == "minimize":
                delta = -delta
            return delta > Fraction(str(metric["neutral"]))
    return False
