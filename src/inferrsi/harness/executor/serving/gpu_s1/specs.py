"""GPU hardware and model resolution via HF config, GenZ upstream, and compact supplement."""

from __future__ import annotations

import json
import re
from dataclasses import fields
from pathlib import Path
from statistics import median
from typing import Any

from ...artifact_sandbox import read_regular
from .contracts import HardwareSpec, ModelSpec
from .genz_adapter import GENZ_HARDWARE, resolve_genz_hardware, resolve_genz_model

# Compact supplement for GPUs missing from GenZ 0.0.16 Systems/system_configs
# (consumer RTX cards, L-series inference GPUs, PCIe variants) and pure-Python
# validation when the optional gpu-s1 extra is not installed.
HARDWARE_SPECS: dict[str, HardwareSpec] = {
    "L4": HardwareSpec(
        sku="L4",
        sm_arch=89,
        num_sms=58,
        vram_gb=24.0,
        hbm_bw_gb_s=300.0,
        l2_cache_mb=48.0,
        fp32_tflops=30.3,
        fp16_tflops=121.0,
        bf16_tflops=121.0,
        fp8_tflops=242.0,
        int8_tops=242.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.62,
        default_memory_eff=0.72,
        default_comm_eff=0.65,
    ),
    "L20": HardwareSpec(
        sku="L20",
        sm_arch=89,
        num_sms=92,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=59.8,
        fp16_tflops=119.5,
        bf16_tflops=119.5,
        fp8_tflops=239.0,
        int8_tops=239.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
    ),
    "L20X": HardwareSpec(
        sku="L20X",
        sm_arch=89,
        num_sms=92,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=59.8,
        fp16_tflops=119.5,
        bf16_tflops=119.5,
        fp8_tflops=239.0,
        int8_tops=239.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
    ),
    "L40S": HardwareSpec(
        sku="L40S",
        sm_arch=89,
        num_sms=142,
        vram_gb=48.0,
        hbm_bw_gb_s=864.0,
        l2_cache_mb=96.0,
        fp32_tflops=91.6,
        fp16_tflops=362.05,
        bf16_tflops=362.05,
        fp8_tflops=733.0,
        int8_tops=733.0,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=14.0,
        default_compute_eff=0.65,
        default_memory_eff=0.74,
        default_comm_eff=0.65,
    ),
    "RTX_4090": HardwareSpec(
        sku="RTX_4090",
        sm_arch=89,
        num_sms=128,
        vram_gb=24.0,
        hbm_bw_gb_s=1008.0,
        l2_cache_mb=72.0,
        fp32_tflops=82.6,
        fp16_tflops=165.2,
        bf16_tflops=165.2,
        fp8_tflops=330.3,
        int8_tops=330.3,
        interconnect_bw_gb_s=64.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.64,
        default_memory_eff=0.75,
        default_comm_eff=0.62,
    ),
    "RTX_4060": HardwareSpec(
        sku="RTX_4060",
        sm_arch=89,
        num_sms=24,
        vram_gb=8.0,
        hbm_bw_gb_s=272.0,
        l2_cache_mb=24.0,
        fp32_tflops=15.1,
        fp16_tflops=60.4,
        bf16_tflops=60.4,
        fp8_tflops=120.8,
        int8_tops=120.8,
        interconnect_bw_gb_s=32.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.62,
        default_memory_eff=0.72,
        default_comm_eff=0.60,
    ),
    "RTX_4060_Laptop": HardwareSpec(
        sku="RTX_4060_Laptop",
        sm_arch=89,
        num_sms=24,
        vram_gb=8.0,
        hbm_bw_gb_s=256.0,
        l2_cache_mb=32.0,
        fp32_tflops=11.6,
        fp16_tflops=46.4,
        bf16_tflops=46.4,
        fp8_tflops=92.8,
        int8_tops=92.8,
        interconnect_bw_gb_s=32.0,
        interconnect_latency_us=15.0,
        default_compute_eff=0.60,
        default_memory_eff=0.72,
        default_comm_eff=0.60,
    ),
    "A100_40G": HardwareSpec(
        sku="A100_40G",
        sm_arch=80,
        num_sms=108,
        vram_gb=40.0,
        hbm_bw_gb_s=1555.0,
        l2_cache_mb=40.0,
        fp32_tflops=19.5,
        fp16_tflops=312.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        interconnect_bw_gb_s=300.0,
        interconnect_latency_us=10.0,
    ),
    "A100_80G": HardwareSpec(
        sku="A100_80G",
        sm_arch=80,
        num_sms=108,
        vram_gb=80.0,
        hbm_bw_gb_s=2039.0,
        l2_cache_mb=40.0,
        fp32_tflops=19.5,
        fp16_tflops=312.0,
        bf16_tflops=312.0,
        fp8_tflops=0.0,
        int8_tops=624.0,
        interconnect_bw_gb_s=300.0,
        interconnect_latency_us=10.0,
    ),
    "H100_PCIE": HardwareSpec(
        sku="H100_PCIE",
        sm_arch=90,
        num_sms=114,
        vram_gb=80.0,
        hbm_bw_gb_s=2039.0,
        l2_cache_mb=50.0,
        fp32_tflops=51.0,
        fp16_tflops=756.0,
        bf16_tflops=756.0,
        fp8_tflops=1513.0,
        int8_tops=1513.0,
        interconnect_bw_gb_s=128.0,
        interconnect_latency_us=12.0,
    ),
    "H100_SXM": HardwareSpec(
        sku="H100_SXM",
        sm_arch=90,
        num_sms=132,
        vram_gb=80.0,
        hbm_bw_gb_s=3350.0,
        l2_cache_mb=50.0,
        fp32_tflops=67.0,
        fp16_tflops=989.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        interconnect_bw_gb_s=450.0,
        interconnect_latency_us=8.0,
    ),
    "H200_SXM": HardwareSpec(
        sku="H200_SXM",
        sm_arch=90,
        num_sms=132,
        vram_gb=141.0,
        hbm_bw_gb_s=4800.0,
        l2_cache_mb=50.0,
        fp32_tflops=67.0,
        fp16_tflops=989.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        int8_tops=1979.0,
        interconnect_bw_gb_s=450.0,
        interconnect_latency_us=8.0,
    ),
    "B200_SXM": HardwareSpec(
        sku="B200_SXM",
        sm_arch=100,
        num_sms=160,
        vram_gb=180.0,
        hbm_bw_gb_s=8000.0,
        l2_cache_mb=128.0,
        fp32_tflops=80.0,
        fp16_tflops=2250.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        int8_tops=4500.0,
        nvfp4_tflops=9000.0,
        interconnect_bw_gb_s=900.0,
        interconnect_latency_us=7.0,
    ),
}

_HARDWARE_ALIASES: dict[str, str] = {
    "L4": "L4",
    "L20": "L20",
    "L20X": "L20X",
    "L40S": "L40S",
    "RTX4090": "RTX_4090",
    "RTX_4090": "RTX_4090",
    "RTX4060": "RTX_4060",
    "RTX_4060": "RTX_4060",
    "RTX4060_LAPTOP": "RTX_4060_Laptop",
    "RTX_4060_LAPTOP": "RTX_4060_Laptop",
    "RTX_4060_LAPTOP_GPU": "RTX_4060_Laptop",
    "RTX_4060_MOBILE": "RTX_4060_Laptop",
    "A100": "A100_80G",
    "A100_40G": "A100_40G",
    "A100_40GB": "A100_40G",
    "A100_80G": "A100_80G",
    "A100_80GB": "A100_80G",
    "A100_SXM4_80GB": "A100_80G",
    "H100": "H100_SXM",
    "H100_SXM": "H100_SXM",
    "H100_SXM5": "H100_SXM",
    "H100_80G": "H100_SXM",
    "H100_80GB": "H100_SXM",
    "H100_PCIE": "H100_PCIE",
    "H200": "H200_SXM",
    "H200_SXM": "H200_SXM",
    "H200_141G": "H200_SXM",
    "B200": "B200_SXM",
    "B200_SXM": "B200_SXM",
    "B200_180G": "B200_SXM",
}

_VENDOR_PREFIXES = ("NVIDIA", "GEFORCE", "TESLA", "QUADRO", "HGX", "DGX")

# Minimal supplement for Qwen3 models not yet included in GenZ 0.0.16 MODEL_DICT,
# plus pure-Python fallback entries for core InferRSI fixtures when gpu-s1 extra is absent.
MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen2.5-1.5b": ModelSpec(
        name="qwen2.5-1.5b",
        num_hidden_layers=28,
        hidden_size=1536,
        intermediate_size=8960,
        num_attention_heads=12,
        num_key_value_heads=2,
        head_dim=128,
        vocab_size=151936,
    ),
    "qwen3-8b": ModelSpec(
        name="qwen3-8b",
        num_hidden_layers=36,
        hidden_size=4096,
        intermediate_size=12288,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
    ),
    "qwen3-32b": ModelSpec(
        name="qwen3-32b",
        num_hidden_layers=64,
        hidden_size=5120,
        intermediate_size=25600,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
    ),
    "qwen3-30b-a3b": ModelSpec(
        name="qwen3-30b-a3b",
        num_hidden_layers=48,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=151936,
        max_position_embeddings=40960,
        num_experts=128,
        num_experts_per_tok=8,
        moe_intermediate_size=768,
    ),
    "qwen4-35b-a3b": ModelSpec(
        name="qwen4-35b-a3b",
        num_hidden_layers=40,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=32,
        num_key_value_heads=4,
        head_dim=128,
        vocab_size=248320,
        max_position_embeddings=262144,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        num_shared_experts=1,
    ),
    "llama-3.1-8b": ModelSpec(
        name="llama-3.1-8b",
        num_hidden_layers=32,
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=128256,
        max_position_embeddings=131072,
    ),
    "deepseek-v3": ModelSpec(
        name="deepseek-v3",
        num_hidden_layers=61,
        hidden_size=7168,
        intermediate_size=18432,
        num_attention_heads=128,
        num_key_value_heads=128,
        head_dim=128,
        vocab_size=129280,
        max_position_embeddings=163840,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=2048,
        num_shared_experts=1,
        first_k_dense_replace=3,
        is_mla=True,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
    ),
}

_MODEL_ALIASES = {
    **{
        f"{prefix}-{size}": f"llama-3.1-{size}"
        for size in ("8b", "70b")
        for prefix in ("meta-llama-3.1", "llama3.1", "llama-3", "llama3")
    },
    "qwen3.5-35b-a3b": "qwen4-35b-a3b",
    "deepseek-r1": "deepseek-v3",
}

_STRIP_SUFFIXES = (
    "-instruct",
    "-chat",
    "-base",
    "-fp8",
    "-w8a8",
    "-w4a8",
    "-w4a16",
    "-awq",
    "-gptq",
    "-int8",
    "-int4",
    "-nvfp4",
    "-bf16",
    "-fp16",
)
_NON_GATED_MODEL_TYPES = {"gpt2", "gpt_neox", "opt", "bloom", "falcon", "bert", "roberta"}


def _normalize_sku_key(sku: str) -> str:
    if not isinstance(sku, str) or not sku.strip():
        raise ValueError(f"Hardware SKU must be a non-empty string, got {sku!r}")
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", sku.strip().upper()) if t]
    while len(tokens) > 1 and tokens[0] in _VENDOR_PREFIXES:
        tokens.pop(0)
    return "_".join(tokens)


def _custom_hardware(sku: str, path: Path) -> HardwareSpec:
    norm = _normalize_sku_key(sku)
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Custom hardware spec file not found: {p}")
    raw = json.loads(read_regular(p, 1 << 20))
    if not isinstance(raw, dict):
        raise ValueError(f"Custom hardware spec JSON must be an object: {p}")
    if "num_sms" in raw and "hbm_bw_gb_s" in raw:
        spec = HardwareSpec.from_dict(raw)
        if _normalize_sku_key(spec.sku) != norm:
            raise ValueError("Custom hardware SKU mismatch")
        return spec
    for k, v in raw.items():
        if isinstance(v, dict) and _normalize_sku_key(k) == norm:
            return HardwareSpec.from_dict({"sku": k, **v})
    raise ValueError("Missing SKU in custom hardware file")


def hardware_sku(sku: str, custom_path: Path | None = None) -> str:
    """Deployment identity must remain verifiable without importing optional cost tables."""
    if custom_path is not None:
        return _custom_hardware(sku, custom_path).sku
    norm = _normalize_sku_key(sku)
    if norm == "GENERIC":
        return "generic"
    canonical = _HARDWARE_ALIASES.get(norm, norm)
    if canonical in HARDWARE_SPECS or canonical in GENZ_HARDWARE:
        return canonical
    for alias in sorted(_HARDWARE_ALIASES, key=len, reverse=True):
        if norm.startswith(alias + "_"):
            return _HARDWARE_ALIASES[alias]
    raise ValueError(
        f"Unknown hardware SKU: {sku!r} (normalized: {norm!r}). "
        f"Provide custom_hw_path or use one of: {', '.join(sorted(HARDWARE_SPECS | GENZ_HARDWARE))}"
    )


def needs_genz_hardware(sku, custom_path):
    return custom_path is None and hardware_sku(sku) in GENZ_HARDWARE


def get_hardware_spec(sku: str, custom_path: Path | None = None) -> HardwareSpec:
    """Resolve performance parameters only when the physics model needs them."""
    if custom_path is not None:
        return _custom_hardware(sku, custom_path)
    canonical = hardware_sku(sku)
    if canonical == "generic":
        rates = {
            f.name: median(getattr(hw, f.name) for hw in HARDWARE_SPECS.values())
            for f in fields(HardwareSpec)
            if f.name != "sku"
        }
        return HardwareSpec(sku="generic", **rates)

    if canonical in HARDWARE_SPECS:
        return HARDWARE_SPECS[canonical]
    return resolve_genz_hardware(canonical)


def _normalize_model_name(name: str) -> str:
    raw = name.strip().rstrip("/\\")
    if "/" in raw or "\\" in raw:
        parts = [p for p in re.split(r"[/\\]+", raw) if p]
        raw = parts[-1] if parts else raw
    key = re.sub(r"-+", "-", raw.casefold().replace("_", "-").replace(" ", "-")).strip("-")
    changed = True
    while changed and key not in MODEL_PRESETS:
        changed = False
        for suffix in _STRIP_SUFFIXES:
            if key.endswith(suffix) and len(key) > len(suffix):
                key = key[: -len(suffix)].rstrip("-")
                changed = True
                break
        if not changed:
            m_date = re.search(r"-(?:20)?\d{4}$", key)
            if m_date and m_date.start() > 0:
                key = key[: m_date.start()].rstrip("-")
                changed = True
    return _MODEL_ALIASES.get(key, key)


def _parse_hf_config_dict(cfg: dict[str, Any], fallback_name: str) -> ModelSpec:
    text_cfg = cfg.get("text_config") or cfg.get("llm_config")
    src = (
        text_cfg
        if isinstance(text_cfg, dict)
        and ("hidden_size" in text_cfg or "num_hidden_layers" in text_cfg)
        else cfg
    )
    num_layers = src.get("num_hidden_layers") or src.get("n_layer") or src.get("num_layers")
    hidden_size = src.get("hidden_size") or src.get("n_embd") or src.get("d_model")
    num_heads = src.get("num_attention_heads") or src.get("n_head") or src.get("num_heads")
    if not num_layers or not hidden_size or not num_heads:
        raise ValueError(
            "HuggingFace config.json missing required fields "
            "(num_hidden_layers, hidden_size, num_attention_heads)"
        )
    nl, hs, nh = int(num_layers), int(hidden_size), int(num_heads)
    nkv = int(src.get("num_key_value_heads") or src.get("n_kv_head") or nh)
    hd = int(src.get("head_dim") or (hs // nh))
    inter = int(
        src.get("intermediate_size") or src.get("n_inner") or src.get("ffn_hidden_size") or 4 * hs
    )
    vocab = int(src.get("vocab_size") or cfg.get("vocab_size") or 152064)
    max_pos = int(src.get("max_position_embeddings") or src.get("n_positions") or 32768)
    model_type = str(src.get("model_type") or cfg.get("model_type") or "").casefold()
    is_gated = (
        bool(src["is_gated_mlp"])
        if "is_gated_mlp" in src
        else (model_type not in _NON_GATED_MODEL_TYPES)
    )

    n_exp = int(
        src.get("num_local_experts") or src.get("num_experts") or src.get("n_routed_experts") or 1
    )
    if n_exp > 1:
        top_k = int(
            src.get("num_experts_per_tok")
            or src.get("num_selected_experts")
            or src.get("top_k")
            or 2
        )
        moe_inter = int(src.get("moe_intermediate_size") or inter)
        shared = int(src.get("n_shared_experts") or src.get("num_shared_experts") or 0)
        if not shared and int(src.get("shared_expert_intermediate_size") or 0) > 0:
            shared = 1
        moe_freq = max(1, int(src.get("moe_layer_freq") or src.get("decoder_sparse_step") or 1))
    else:
        top_k, moe_inter, shared, moe_freq = 1, 0, 0, 1

    kv_lora = int(src.get("kv_lora_rank") or 0)
    raw_name = cfg.get("name") or cfg.get("_name_or_path") or fallback_name
    name = str(raw_name).strip() or fallback_name
    if "/" in name or "\\" in name:
        parts = [p for p in re.split(r"[/\\]+", name) if p]
        if parts:
            name = parts[-1]

    return ModelSpec(
        name=name,
        num_hidden_layers=nl,
        hidden_size=hs,
        intermediate_size=inter,
        num_attention_heads=nh,
        num_key_value_heads=nkv,
        head_dim=hd,
        vocab_size=vocab,
        max_position_embeddings=max_pos,
        is_gated_mlp=is_gated,
        num_experts=n_exp,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        num_shared_experts=shared,
        shared_expert_intermediate_size=int(src.get("shared_expert_intermediate_size") or 0),
        first_k_dense_replace=int(src.get("first_k_dense_replace") or 0),
        moe_layer_freq=moe_freq,
        is_mla=bool(src.get("is_mla", False)) or kv_lora > 0,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=int(src.get("qk_rope_head_dim") or 0),
        qk_nope_head_dim=int(src.get("qk_nope_head_dim") or 0),
        v_head_dim=int(src.get("v_head_dim") or 0),
    )


def needs_genz_model(name, hf_config_path):
    return hf_config_path is None and _normalize_model_name(name) not in MODEL_PRESETS


def get_model_spec(model_or_path: str | Path, hf_config_path: Path | None = None) -> ModelSpec:
    """Resolve local HF config.json, GenZ upstream MODEL_DICT (80+ models), or supplement."""
    if isinstance(model_or_path, Path) and hf_config_path is None:
        hf_config_path = model_or_path
    if hf_config_path is not None:
        p = Path(hf_config_path)
        resolved = (
            p if p.is_file() else (p / "config.json" if (p / "config.json").is_file() else None)
        )
        if resolved is None:
            raise FileNotFoundError(f"HuggingFace config.json not found at: {hf_config_path}")
        cfg = json.loads(read_regular(resolved, 1 << 20))
        if not isinstance(cfg, dict):
            raise ValueError(f"Expected JSON object in {resolved}")
        fallback = Path(model_or_path).name if str(model_or_path).strip() else resolved.parent.name
        return _parse_hf_config_dict(cfg, fallback_name=fallback)

    model_str = str(model_or_path)
    if not model_str.strip():
        raise ValueError("model_or_path must be non-empty")

    norm = _normalize_model_name(model_str)
    if norm in MODEL_PRESETS:
        return MODEL_PRESETS[norm]

    for query in (model_str, norm):
        genz_model = resolve_genz_model(query)
        if genz_model is not None:
            return genz_model

    raise ValueError(
        f"Unknown model {model_or_path!r} (normalized: {norm!r}) and no local config.json found."
    )
