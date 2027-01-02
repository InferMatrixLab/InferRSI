"""Explicit v2 ranking cues. No filtering, inferred session scope or query expansion."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import NamedTuple


class Scope(NamedTuple):
    repo: str | None = None
    modality: str | None = None
    regime: str | None = None
    architecture: str | None = None


def _single(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


# Exact model names from https://developer.nvidia.com/cuda/gpus . Do not
# extrapolate from a family name, a bare number or an unrecognized model.
_GPU_FAMILIES = {
    "80": ("a100", "a30"),
    "86": ("a40", "a10", "rtx3090", "rtx3080", "rtx3070", "rtx3060", "rtx3050"),
    "89": ("l40", "l40s", "rtx4090", "rtx4080", "rtx4070", "rtx4060", "rtx4050"),
    "90": ("h100", "h200", "gh200"),
    "100": ("b200", "gb200"),
    "103": ("b300", "gb300"),
    "120": ("rtx5090", "rtx5080", "rtx5070", "rtx5060", "rtx5050"),
}
_COMPUTE_CAPABILITY = {name: cc for cc, names in _GPU_FAMILIES.items() for name in names}
_DEVICE = re.compile(
    r"(?<![a-z0-9])(?:sm[ _-]?[0-9]{2,3}a?|(?:g?[hb]|a|l)[0-9]{2,3}s?|"
    r"rtx[ -]?[0-9]{4})(?![a-z0-9])"
)


def _device(text: str) -> str | None:
    families = set()
    for token in _DEVICE.findall(text.casefold()):
        name = re.sub("[_ -]", "", token)
        cc = name[2:].removesuffix("a") if name.startswith("sm") else _COMPUTE_CAPABILITY.get(name)
        if cc not in _GPU_FAMILIES:
            return None
        families.add(cc)
    return _single(families)


def declared_architectures(applicability: str) -> frozenset[str]:
    """Read only the field covered by corpus_digest, never the mutable display metadata."""
    if not isinstance(applicability, str) or '"architectures"' not in applicability:
        return frozenset()
    try:
        data = json.loads(applicability)
    except (ValueError, RecursionError):
        return frozenset()
    items = data.get("architectures") if isinstance(data, dict) else None
    if not isinstance(items, list) or not all(
        isinstance(item, str) and re.fullmatch(r"sm[0-9]{2,3}a?", item) for item in items
    ):
        return frozenset()
    families = frozenset(item[2:].removesuffix("a") for item in items)
    return families if families <= _GPU_FAMILIES.keys() else frozenset()


# Consume compound names as a unit so TensorRT-LLM does not imply a workload.
_SCOPE_TOKEN = re.compile(
    r"(?:(?:vllm|sglang)[- _]omni|tensorrt[- _]llm|comfy[- _]?ui|"
    r"(?:llama|sd|stable[- _]diffusion)[._-]cpp)(?![a-z0-9])|[a-z0-9]+"
)
_ENGINES = {
    "vllm", "sglang", "vllmomni", "sglangomni", "tensorrtllm", "lmdeploy",
    "diffusers", "comfyui", "llamacpp", "sdcpp",
}


def cues(text: str, *, device: bool = False) -> Scope:
    """Conservative v2 cues. Never use alias expansion, bodies or ambient session state."""
    terms = set(_SCOPE_TOKEN.findall(text.casefold()))
    engines = {re.sub("[._ -]", "", term) for term in terms}
    if "stablediffusioncpp" in engines:
        engines.add("sdcpp")
    repo = _single(engines & _ENGINES)
    modality = _single(terms & {"llm", "diffusion", "audio", "vlm"})
    regimes = terms & {"training", "inference"}
    if "serving" in terms:
        regimes.add("inference")
    return Scope(repo, modality, _single(regimes), _device(text) if device else None)


def _mismatch(left: str | None, right: str | None) -> bool:
    return left is not None and right is not None and left != right


def multiplier(
    query: Scope, document: Scope, backend_mismatch: bool, architecture_mismatch: bool,
    weights: Mapping[str, float],
) -> float:
    # A conflict is soft, never a filter. Charge a scenario conflict at most once.
    penalty = 1.0
    if backend_mismatch:
        penalty *= 1 + weights["backend_mismatch_weight"]
    elif architecture_mismatch:
        penalty *= 1 + weights.get("architecture_mismatch_weight", 0.0)
    if _mismatch(query.repo, document.repo):
        penalty *= 1 + weights["repo_mismatch_weight"]
    if (_mismatch(query.modality, document.modality)
            or _mismatch(query.regime, document.regime)):
        penalty *= 1 + weights["scenario_mismatch_weight"]
    return 1 / penalty
