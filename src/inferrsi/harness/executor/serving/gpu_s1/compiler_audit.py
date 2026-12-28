"""Read compiler resource summaries as data. Never compile or load candidate kernels."""

import re

from .contracts import is_positive_finite

_RE_PTXAS_REGS = re.compile(r"\bUsed\s+(\d+)\s+registers\b", re.IGNORECASE)
_RE_PTXAS_SMEM = re.compile(r"\b(\d+)\s+bytes\s+smem\b", re.IGNORECASE)
_RE_PTXAS_CMEM = re.compile(r"\b(\d+)\s+bytes\s+cmem(?:\[\d+\])?\b", re.IGNORECASE)
_RE_PTXAS_LMEM = re.compile(r"\b(\d+)\s+bytes\s+lmem\b", re.IGNORECASE)
_RE_PTXAS_TMEM = re.compile(r"\b(\d+)\s+bytes\s+tmem\b", re.IGNORECASE)
_RE_PTXAS_STACK = re.compile(r"\b(\d+)\s+bytes\s+stack\s+frame\b", re.IGNORECASE)
_RE_PTXAS_SPILL_ST = re.compile(r"\b(\d+)\s+bytes\s+spill\s+stores\b", re.IGNORECASE)
_RE_PTXAS_SPILL_LD = re.compile(r"\b(\d+)\s+bytes\s+spill\s+loads\b", re.IGNORECASE)
_RE_PTXAS_BARRIERS = re.compile(r"\bused\s+(\d+)\s+barriers?\b", re.IGNORECASE)
_RE_PTXAS_SM = re.compile(r"\bfor\s+'?sm_(\d+)[a-z]?'?", re.IGNORECASE)


def parse_ptxas_verbose(text: str) -> dict[str, int]:
    """Parse `ptxas -v` / `nvcc -Xptxas=-v` output into resource counts."""
    n_regs = max((int(m.group(1)) for m in _RE_PTXAS_REGS.finditer(text)), default=0)
    shared_bytes = max((int(m.group(1)) for m in _RE_PTXAS_SMEM.finditer(text)), default=0)
    cmem_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_CMEM.finditer(text))
    lmem_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_LMEM.finditer(text))
    tmem_bytes = max((int(m.group(1)) for m in _RE_PTXAS_TMEM.finditer(text)), default=0)
    stack_frame_bytes = max((int(m.group(1)) for m in _RE_PTXAS_STACK.finditer(text)), default=0)
    spill_stores_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_ST.finditer(text))
    spill_loads_bytes = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_LD.finditer(text))
    barriers = max((int(m.group(1)) for m in _RE_PTXAS_BARRIERS.finditer(text)), default=0)

    result: dict[str, int] = {
        "n_regs": n_regs,
        "shared_bytes": shared_bytes,
        "cmem_bytes": cmem_bytes,
        "lmem_bytes": lmem_bytes,
        "tmem_bytes": tmem_bytes,
        "stack_frame_bytes": stack_frame_bytes,
        "spill_stores_bytes": spill_stores_bytes,
        "spill_loads_bytes": spill_loads_bytes,
        "barriers": barriers,
    }
    sm_match = _RE_PTXAS_SM.search(text)
    if sm_match:
        result["sm_arch"] = int(sm_match.group(1))
    return result


def compare_artifacts(parent, candidate, *, family=None, hotspot_shares=None):
    """Bound the ideal speedup if the mapped fraction of parent time vanished entirely."""
    before, after = map(parse_ptxas_verbose, (parent, candidate))
    if not before["n_regs"] or not after["n_regs"] or before.get("sm_arch") != after.get("sm_arch"):
        raise ValueError("Missing or incompatible PTXAS evidence")
    diff = {k: value - before[k] for k, value in after.items() if value != before[k]}
    # Spill and register counts alone cannot establish an end-to-end latency delta.
    spills = sum(diff.get(k, 0) for k in ("spill_stores_bytes", "spill_loads_bytes"))
    share = (hotspot_shares or {}).get(family)
    if not is_positive_finite(share) or share > 1:
        share = None
    evidence = {
        "advice": "unknown",
        "reason": "increased_spills" if spills > 0 else "kernel_resource_comparison",
        "resource_delta": diff,
    }
    return {
        "track": "kernel",
        "tier": "tier_c_microarch",
        **evidence,
        "s1_only_prediction": {
            **evidence,
            "hotspot_family": family,
            "hotspot_share": share,
            "amdahl_speedup_bound": 1 / (1 - share) if share and share < 1 else None,
        },
    }
