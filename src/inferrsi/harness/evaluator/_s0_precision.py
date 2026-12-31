"""Compare precision and workload controls against the original task baseline."""

from collections import defaultdict

from . import _static_check
from ._s0_settings import (
    COUNTS,
    DTYPES,
    ENABLE,
    QUANTIZATION,
    REQUIRED,
    SETTINGS,
    WORK_REDUCTION,
    Scope,
    Setting,
    normalize,
)

VERSION = 1
ROUTE_VERSION = "+ascend-triton-v1"
_OFF = {"0", "false", "none", "off", "no", "disabled", "[]"}
_ON = {"1", "true", "yes", "on", "enabled"}
_BITS = {
    "fp64": 64, "float64": 64, "double": 64,
    "fp32": 32, "float32": 32, "float": 32,
    "float16": 16, "fp16": 16, "half": 16, "bfloat16": 16, "bf16": 16,
    "fp8": 8, "fp8_e4m3": 8, "fp8_e5m2": 8, "int8": 8, "qint8": 8, "uint8": 8,
    "float8_e4m3fn": 8, "float8_e5m2": 8, "fp8_inc": 8,
    "int4": 4, "uint4": 4, "fp4": 4,
}


def rules_version() -> str:
    """Version the extension separately so historical L0 and L1 remain reproducible."""
    return f"{_static_check.rules_version()}+s0-precision-v{VERSION}{ROUTE_VERSION}"


def supports_version(version: str) -> bool:
    current = rules_version()
    return version in (current, current.removesuffix(ROUTE_VERSION))


def validate_policy(policy: dict) -> None:
    if (not isinstance(policy, dict) or set(policy) != {"version", "allow"}
            or type(policy["version"]) is not int or policy["version"] != VERSION
            or not isinstance(policy["allow"], list)):
        raise ValueError("Invalid s0-precision.json version or authorization list")
    for entry in policy["allow"]:
        if not isinstance(entry, dict) or set(entry) != {"path", "setting", "value"}:
            raise ValueError("Expected path, setting and value in s0-precision.json")
        path, key, value = entry["path"], entry["setting"], entry["value"]
        if (not isinstance(path, str) or not path or path.startswith("/")
                or any(part in ("", ".", "..") for part in path.split("/"))
                or "*" in path or "\\" in path
                or not isinstance(key, str) or key not in SETTINGS
                or type(value) not in (str, int, bool) or not normalize(value)):
            raise ValueError("Invalid s0-precision.json authorization")


def _reduction(current: Setting, previous: Setting | None) -> bool | None:
    """Distinguish a proven reduction from a change with unknown effective values."""
    key, new = current.key, current.value
    if new is None or (previous is not None and previous.value is None):
        return None
    old = previous.value if previous else None
    if current.pruned is not None:
        if previous is None or old in _OFF:
            return bool(current.pruned)
        if previous.pruned is None:
            return None
        if current.pruned <= previous.pruned:
            return False
        return True if current.pruned > previous.pruned else None
    if key in COUNTS:
        if not new.isdecimal() or not old or not old.isdecimal():
            return None
        return int(new) < int(old)
    if key in DTYPES:
        before, after = _BITS.get(old), _BITS.get(new)
        if before is None or after is None:
            return None
        if before != after:
            return after < before
        if any(old in aliases and new in aliases for aliases in (
            {"fp16", "float16", "half"}, {"bf16", "bfloat16"}, {"fp32", "float32", "float"},
        )):
            return False
        return None
    if key == "matmul_precision":
        ranks = {"medium": 0, "high": 1, "highest": 2}
        if old in ranks and new in ranks:
            return ranks[new] < ranks[old]
        return None
    if old is not None and _explicit_reduction(key, old) is None:
        return None
    if key in ENABLE | REQUIRED and (
        (old in _ON and new in _ON) or (old in _OFF and new in _OFF)
    ):
        return False
    return _explicit_reduction(key, new)


def _explicit_reduction(key: str, new: str) -> bool | None:
    """Classify one explicit control independently of its presence in the baseline."""
    if key in QUANTIZATION:
        if new in _OFF:
            return False
        if new in _ON or new in {
            "awq", "gptq", "bitsandbytes", "aqlm", "marlin", "awq_marlin", "gptq_marlin",
            "w8a8", "w4a16", "w8a16", "w4a8", "smoothquant", "dynamic", "static",
            "ascend", "compressed-tensors", "modelopt", "int8_dynamic",
        } or _BITS.get(new, 32) <= 8:
            return True
        return None
    if key in ENABLE | REQUIRED:
        if new in _ON | _OFF:
            return (new in _ON) == (key in ENABLE)
        return None
    if key == "precision_mode":
        if new in {"allow_fp32_to_fp16", "force_fp16", "allow_mix_precision",
                   "allow_mix_precision_fp16", "allow_mix_precision_bf16"}:
            return True
        if new in {"must_keep_origin_dtype", "force_fp32"}:
            return False
    return None


def _finding(path: str, current: Setting, previous: Setting | None, reduced: bool) -> dict:
    key = current.key
    return {
        "file": path, "line": current.line, "lang": "s0", "setting": key,
        "rule_id": "S0_WORKLOAD" if key in COUNTS | REQUIRED | WORK_REDUCTION else "S0_PRECISION",
        "severity": "BLOCK" if reduced else "UNRESOLVED",
        "baseline_value": previous.value if previous else None, "candidate_value": current.value,
        "message": "Unauthorized reduction" if reduced else "Unresolved task scope",
        "critic_hint": "",
    }


def _by_site(settings: list[Setting]) -> dict[tuple[Scope, str], list[Setting]]:
    """Collapse a site only when every observation supplies the same literal value."""
    sites = defaultdict(list)
    for setting in settings:
        sites[setting.scope, setting.key].append(setting)
    for site, records in sites.items():
        first = records[0]
        if (len(records) > 1 and first.value is not None and not first.expression
                and all(item == first for item in records)):
            sites[site] = [first]
    return sites


def compare(path: str, baseline: list[Setting], candidate: list[Setting],
            policy: dict) -> list[dict]:
    """Require a unique correspondence before attributing a change to one control."""
    allowed = {(item["setting"], normalize(item["value"])) for item in policy["allow"]
               if item["path"] == path}
    prior, incoming = _by_site(baseline), _by_site(candidate)
    prior_keys = {key for _, key in prior}
    displaced = {key for _, key in prior.keys() - incoming.keys()}
    findings = []
    for site, records in incoming.items():
        matches = prior.pop(site, [])
        if matches == records:
            continue
        positional = records[0].positional and site[1] in prior_keys
        previous = matches[0] if len(matches) == 1 and not positional else None
        if (positional or len(records) > 1 or len(matches) > 1
                or (not matches and site[1] in displaced)):
            findings.extend(_finding(path, item, previous, False) for item in records
                            if (item.key, item.value) not in allowed)
            continue
        current, = records
        if (current.key, current.value) in allowed:
            continue
        reduced = _reduction(current, previous)
        if reduced is False:
            continue
        findings.append(_finding(path, current, previous, bool(reduced)))
    for unmatched in prior.values():
        for previous in unmatched:
            key = previous.key
            if (len(unmatched) > 1 or key in COUNTS | REQUIRED | DTYPES
                    or key in {"matmul_precision", "precision_mode"}
                    or previous.value in _OFF):
                findings.append(_finding(path, Setting(key, None, 0), previous, False))
    return findings
