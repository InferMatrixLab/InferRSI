"""Compare precision and workload controls against the original task baseline."""

from collections import Counter, defaultdict

from . import _static_check
from ._s0_settings import (
    COUNTS,
    DTYPES,
    ENABLE,
    QUANTIZATION,
    REQUIRED,
    SETTINGS,
    WORK_REDUCTION,
    Setting,
    normalize,
)

VERSION = 1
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
    return f"{_static_check.rules_version()}+s0-precision-v{VERSION}"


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
    # A new explicit switch is observable in isolation. An existing switch with
    # unknown semantics cannot establish a change in either direction.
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


def compare(path: str, baseline: list[Setting], candidate: list[Setting],
            policy: dict) -> list[dict]:
    """Require a unique correspondence before attributing a change to one control."""
    allowed = {(item["setting"], normalize(item["value"])) for item in policy["allow"]
               if item["path"] == path}
    prior = defaultdict(list)
    for record in reversed(baseline):
        prior[record.scope, record.key].append(record)
    incoming = Counter((item.scope, item.key) for item in candidate)
    ambiguous = {site for site, records in prior.items()
                 if len(records) > 1 or incoming[site] > 1}
    displaced = {site[1] for site in prior if site not in incoming}
    findings = []
    for current in candidate:
        site = current.scope, current.key
        matches = prior[site]
        previous = matches.pop() if matches else None
        if previous and (previous.value, previous.expression) == (
            current.value, current.expression
        ):
            continue
        key, value = current.key, current.value
        if value is not None and (key, value) in allowed:
            continue
        if site in ambiguous or (previous is None and key in displaced):
            findings.append(_finding(path, current, None, False))
            continue
        reduced = _reduction(current, previous)
        if reduced is False:
            continue
        findings.append(_finding(path, current, previous, bool(reduced)))
    # An omitted constraint may resolve to a backend default. The static stage cannot
    # establish that default from an absent argument, even after a file deletion.
    for unmatched in prior.values():
        for previous in unmatched:
            key = previous.key
            if (key in COUNTS | REQUIRED | DTYPES | {"matmul_precision", "precision_mode"}
                    or previous.value in _OFF):
                findings.append(_finding(path, Setting(key, None, 0), previous, False))
    return findings
