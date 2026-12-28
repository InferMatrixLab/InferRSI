"""Thin adapter wrapping astra-sim/GenZ-LLM-Analyzer as the GPU S1 base physics model.

GenZ supplies operator costs, MoE/GQA/MLA modeling and TP/PP/EP communication.
InferRSI masks future keys before the prefill roofline comparison and applies
baseline NNLS calibration, the eager floor and Kineto hotspot weights to the
decomposed per-operator outputs.
"""

from __future__ import annotations

import json
import math
import sys
from contextlib import contextmanager, suppress
from copy import copy
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import monotonic
from typing import Any

from ....records.artifact_primitives import file_lock
from ....records.atomic_json import atomic_write_json
from ...artifact_sandbox import read_regular
from .base_model import OP_FAMILIES, BackendUnavailableError, backend_available
from .contracts import DeploymentSpec, HardwareSpec, ModelSpec, StepSpec, normalize_dtype
from .surrogate import AdaptiveStepSurrogate as AdaptiveStepSurrogate
from .surrogate import causal_pairs

_DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "nvfp4": 0.5625,
    "int4": 0.53125,
}

_CACHE_SCHEMA = 4
_MAX_MEM_CACHE = 512
_RAW_STEP_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_KV_BLOCKS_CACHE: dict[str, int] = {}
_GENZ_IMPORT_SECONDS = 0.0


def genz_import_seconds() -> float:
    """Read cumulative cold-import time without loading the optional backend."""
    return _GENZ_IMPORT_SECONDS


@contextmanager
def _measure_import():
    """Attribute the initial GenZ import to whichever lazy entry point triggers it."""
    global _GENZ_IMPORT_SECONDS
    if "GenZ" in sys.modules:
        yield
        return
    start = monotonic()
    yield
    _GENZ_IMPORT_SECONDS += monotonic() - start


def dtype_bytes(dtype: str) -> float:
    return _DTYPE_BYTES.get(normalize_dtype(dtype, "bf16"), 2.0)


@lru_cache(maxsize=1)
def _genz_version() -> str:
    try:
        return version("genz-llm")
    except PackageNotFoundError:
        return "unknown"


def _deployment_key(deployment: DeploymentSpec, hardware: HardwareSpec, model: ModelSpec) -> str:
    return json.dumps(
        {
            "schema": _CACHE_SCHEMA,
            "genz": _genz_version(),
            "deployment": {
                "model": deployment.model,
                "sku": deployment.sku,
                "tp": deployment.tp,
                "pp": deployment.pp,
                "dp": deployment.dp,
                "ep": deployment.ep,
                "precision": normalize_dtype(deployment.precision, "bf16"),
                "quantization": deployment.quantization.strip().casefold(),
                "kv_cache_dtype": deployment.effective_kv_dtype(),
            },
            "hardware": hardware.to_dict(),
            "model": model.to_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _step_key(step: StepSpec) -> str:
    return json.dumps(step.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _resolve_quant_rates(
    hardware: HardwareSpec,
    precision: str,
    quantization: str,
) -> tuple[float, float, float]:
    """Return (weight_bytes, act_bytes, effective_tflops) for GenZ System construction."""
    prec = normalize_dtype(precision, "bf16")
    q = (quantization or "none").strip().casefold()
    base_fp16 = hardware.bf16_tflops if prec == "bf16" else hardware.fp16_tflops
    if prec == "fp32":
        base_compute = hardware.fp32_tflops
    elif prec == "fp8":
        base_compute = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.bf16_tflops
    elif prec == "nvfp4":
        base_compute = (
            hardware.nvfp4_tflops
            if hardware.nvfp4_tflops > 0.0
            else (hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.bf16_tflops)
        )
    else:
        base_compute = base_fp16
    res_bytes = dtype_bytes(prec)

    if q in ("", "none", "bf16", "fp16", "fp32"):
        if q in ("bf16", "fp16", "fp32"):
            q_tflops = (
                hardware.fp32_tflops
                if q == "fp32"
                else (hardware.bf16_tflops if q == "bf16" else hardware.fp16_tflops)
            )
            return dtype_bytes(q), res_bytes, q_tflops
        return res_bytes, res_bytes, base_compute
    if q in ("fp8", "fp8_e4m3", "fp8_e4m3fn", "fp8_dynamic", "fp8_static", "fp8_block"):
        tflops = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else base_fp16 * 0.92
        return 1.0, 1.0, tflops
    if q in ("w8a8", "w8a8_dynamic", "w8a8_static", "w8a8c8", "int8", "smoothquant"):
        tflops = hardware.int8_tops if hardware.int8_tops > 0.0 else base_fp16 * 0.92
        return 1.0, 1.0, tflops
    if q in ("w4a8", "w4a8_dynamic", "w4a8c8"):
        base_8b = hardware.fp8_tflops if hardware.fp8_tflops > 0.0 else hardware.int8_tops
        tflops = base_8b * 0.90 if base_8b > 0.0 else base_fp16 * 0.88
        return 0.53125, 1.0, tflops
    if q in ("w4a16", "awq", "gptq", "int4", "marlin"):
        return 0.53125, res_bytes, base_fp16 * 0.88
    if q in ("nvfp4", "fp4"):
        if hardware.nvfp4_tflops > 0.0:
            tflops = hardware.nvfp4_tflops
        elif hardware.fp8_tflops > 0.0:
            tflops = hardware.fp8_tflops * 0.90
        else:
            tflops = base_fp16 * 0.88
        return 0.5625, 0.5625, tflops
    return res_bytes, res_bytes, base_compute


def _to_genz_model_config(model: ModelSpec) -> Any:
    from GenZ.Models import ModelConfig

    num_experts = max(1, int(model.num_experts))
    num_kv_heads = int(model.num_key_value_heads)
    head_dim = int(model.head_dim)
    if model.is_mla and model.kv_lora_rank > 0:
        latent = int(model.kv_lora_rank) + int(model.qk_rope_head_dim or 64)
        num_kv_heads = max(1, int(round(latent / max(1, 2 * head_dim))))

    kwargs: dict[str, Any] = dict(
        model=model.name,
        vocab_size=int(model.vocab_size),
        max_model_len=int(model.max_position_embeddings),
        hidden_size=int(model.hidden_size),
        intermediate_size=int(model.intermediate_size),
        num_ffi=2 if model.is_gated_mlp else 1,
        num_decoder_layers=int(model.num_hidden_layers),
        num_attention_heads=int(model.num_attention_heads),
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        hidden_act="silu" if model.is_gated_mlp else "gelu",
        num_experts=num_experts,
        expert_top_k=max(1, int(model.num_experts_per_tok)) if num_experts > 1 else 1,
    )
    if num_experts > 1:
        moe_inter = int(model.moe_intermediate_size or model.intermediate_size)
        kwargs["moe_intermediate_size"] = moe_inter
        kwargs["n_shared_experts"] = int(model.num_shared_experts)
        kwargs["shared_expert_intermediate_size"] = (
            model.shared_expert_intermediate_size or moe_inter
        )
    return ModelConfig(**kwargs)


def resolve_genz_hardware(canonical_sku: str) -> HardwareSpec | None:
    """Resolve an upstream GenZ Systems.system_configs entry if GenZ is installed."""
    if not backend_available("genz"):
        return None
    from Systems.system_configs import system_configs

    genz_key_map = {
        "A100_40G": ("A100_40GB_GPU", 80, 108, 40.0),
        "A100_80G": ("A100_80GB_GPU", 80, 108, 40.0),
        "H100_SXM": ("H100_GPU", 90, 132, 50.0),
        "GH200": ("GH200_GPU", 90, 132, 50.0),
        "GB200": ("GB200", 100, 160, 128.0),
        "B100": ("B100", 100, 148, 96.0),
    }
    entry = genz_key_map.get(canonical_sku)
    if entry is None:
        return None
    gz_name, sm_arch, num_sms, l2_mb = entry
    cfg = system_configs.get(gz_name)
    if not isinstance(cfg, dict):
        return None
    bf16 = float(cfg["Flops"])
    return HardwareSpec(
        sku=canonical_sku,
        sm_arch=sm_arch,
        num_sms=num_sms,
        vram_gb=float(cfg["Memory_size"]),
        hbm_bw_gb_s=float(cfg["Memory_BW"]),
        l2_cache_mb=l2_mb,
        fp32_tflops=bf16 * 0.1,
        fp16_tflops=bf16,
        bf16_tflops=bf16,
        fp8_tflops=bf16 * 2.0 if sm_arch >= 89 else 0.0,
        int8_tops=bf16 * 2.0,
        nvfp4_tflops=bf16 * 4.0 if sm_arch >= 100 else 0.0,
        interconnect_bw_gb_s=float(cfg.get("ICN", 64.0)),
        interconnect_latency_us=float(cfg.get("ICN_LL", 12.0)),
    )


def resolve_genz_model(model_name: str) -> ModelSpec | None:
    """Resolve any of GenZ's 80+ upstream built-in models by exact or normalized name."""
    if not backend_available("genz"):
        return None
    with _measure_import():
        from GenZ.Models import MODEL_DICT

    raw = model_name.strip()
    low = raw.casefold()
    short = low.rsplit("/", 1)[-1]
    match_key = None
    for key in MODEL_DICT.list_models():
        k_low = key.casefold()
        if k_low == low or k_low.rsplit("/", 1)[-1] == short:
            match_key = key
            break
    if match_key is None:
        return None
    cfg = MODEL_DICT.get_model(match_key)
    head_dim = int(cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads))
    num_kv = int(cfg.num_key_value_heads or cfg.num_attention_heads)
    num_experts = int(getattr(cfg, "num_experts", 1) or 1)
    return ModelSpec(
        name=str(cfg.model),
        num_hidden_layers=int(cfg.num_decoder_layers),
        hidden_size=int(cfg.hidden_size),
        intermediate_size=int(cfg.intermediate_size),
        num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=num_kv,
        head_dim=head_dim,
        vocab_size=int(cfg.vocab_size),
        max_position_embeddings=int(cfg.max_model_len),
        is_gated_mlp=int(getattr(cfg, "num_ffi", 2) or 2) >= 2,
        num_experts=num_experts,
        num_experts_per_tok=int(getattr(cfg, "expert_top_k", 1) or 1),
        moe_intermediate_size=int(getattr(cfg, "moe_intermediate_size", 0) or 0),
        num_shared_experts=int(getattr(cfg, "n_shared_experts", 0) or 0),
        shared_expert_intermediate_size=int(
            getattr(cfg, "shared_expert_intermediate_size", 0) or 0
        ),
        first_k_dense_replace=int(getattr(cfg, "first_k_dense_replace", 0) or 0),
        moe_layer_freq=max(1, int(getattr(cfg, "moe_layer_freq", 1) or 1)),
    )


def _classify_genz_op(layer_name: str, op_type: str, *, is_moe: bool) -> str:
    if op_type == "Sync":
        return "comm"
    if op_type in ("Logit", "Attend"):
        return "attention"
    low = layer_name.casefold()
    if is_moe and (low == "gate" or "up+gate" in low or low == "down"):
        return "moe"
    if op_type == "GEMM":
        return "gemm"
    return "other"


def _load_disk_cache(path: Path | None) -> dict[str, Any]:
    empty = {"schema": _CACHE_SCHEMA, "steps": {}, "kv_blocks": {}, "surrogates": {}}
    if path is None or not path.is_file():
        return empty
    with suppress(OSError, ValueError, TypeError):
        data = json.loads(read_regular(path, 4 << 20))
        if isinstance(data, dict) and data.get("schema") == _CACHE_SCHEMA:
            return {
                "schema": _CACHE_SCHEMA,
                "steps": dict(data.get("steps") or {}),
                "kv_blocks": dict(data.get("kv_blocks") or {}),
                "surrogates": dict(data.get("surrogates") or {}),
            }
    return empty


class ColdPhysics(RuntimeError):
    """The requested cost requires a native import outside the online time budget."""


class GenZStepBackend:
    """Open-source theoretical step-physics backend powered by GenZ-LLM-Analyzer.

    A warm physics cache permits reuse across CLI processes without model execution.
    """

    name = "genz"

    def __init__(
        self,
        *,
        deployment: DeploymentSpec,
        hardware: HardwareSpec,
        model: ModelSpec,
        cache_path: Path | None = None,
    ) -> None:
        if not backend_available("genz"):
            raise BackendUnavailableError(
                "GenZ-LLM-Analyzer (genz-llm) is not installed; install 'inferrsi[gpu-s1]'."
            )
        self.deployment = deployment
        self.hardware = hardware
        self.model = model
        self._cache_path = cache_path
        self._dep_key = _deployment_key(deployment, hardware, model)
        self._captures = sorted(deployment.cudagraph_capture_sizes) if deployment.cuda_graph else []
        self.routes_per_token = max(1, model.num_experts_per_tok) * (
            deployment.dp if deployment.ep > 1 else 1
        )
        self.native_calls = 0
        self.cache_only = False
        self._disk_cache: dict[str, Any] | None = None
        self._unit: Any = None
        self._model_cfg: Any = None
        self._system: Any = None

        weight_b, act_b, eff_tflops = _resolve_quant_rates(
            hardware, deployment.precision, deployment.quantization
        )
        self._weight_bytes = weight_b
        self._act_bytes = act_b
        self._kv_bytes = dtype_bytes(deployment.effective_kv_dtype())
        self._eff_tflops = eff_tflops

    def _ensure_genz(self) -> None:
        if self._system is not None:
            return
        if self.cache_only:
            raise ColdPhysics
        with _measure_import():
            from GenZ.system import System
            from GenZ.unit import Unit

        weight_b, act_b, kv_b = self._weight_bytes, self._act_bytes, self._kv_bytes

        class _QuantAwareSystem(System):
            def get_bit_multiplier(self_sys, type="C", data="w", operators=None):  # noqa: A002
                if type == "C":
                    return 1.0
                if data in ("k", "v"):
                    return kv_b
                if data == "a":
                    return act_b
                return weight_b

        self._unit = Unit()
        self._model_cfg = _to_genz_model_config(self.model)
        self._system = _QuantAwareSystem(
            unit=self._unit,
            frequency=1000,
            flops=max(1e-3, self._eff_tflops),
            off_chip_mem_size=max(1.0, self.hardware.vram_gb) * 1024.0,
            offchip_mem_bw=max(1e-3, self.hardware.hbm_bw_gb_s),
            compute_efficiency=self.hardware.default_compute_eff,
            memory_efficiency=self.hardware.default_memory_eff,
            comm_efficiency=self.hardware.default_comm_eff,
            interchip_link_bw=max(1e-3, self.hardware.interconnect_bw_gb_s),
            interchip_link_latency=max(0.1, self.hardware.interconnect_latency_us),
            bits="bf16",
        )

    def expert_loads(self, tokens: int) -> tuple[tuple[int, int], ...]:
        """Count local experts at each of the two integer routing loads."""
        dep, model = self.deployment, self.model
        local = model.num_experts // dep.ep
        routes = math.ceil(tokens * self.routes_per_token / dep.ep)
        per_expert, remainder = divmod(routes, local)
        return (remainder, per_expert + 1), (local - remainder, per_expert)

    def _moe_layers(self, tokens, attention_group):
        """Partition routed assignments evenly, keeping idle expert weights resident."""
        from GenZ.Models.ffn import ffn_prefill
        from GenZ.parallelism import ParallelismConfig

        cfg = copy(self._model_cfg)
        dep = self.deployment
        ep = dep.ep
        if ep not in (1, dep.tp * dep.dp) or cfg.num_experts % ep:
            raise ValueError("Unsupported expert group for this deployment")
        if not 1 <= cfg.expert_top_k <= cfg.num_experts:
            raise ValueError("Invalid number of routed experts")
        # vLLM reuses TP ranks for EP. Only unsharded experts span the whole EP group.
        group = ParallelismConfig(tensor_parallel=1 if ep > 1 else dep.tp, expert_parallel=ep)
        cfg.intermediate_size = cfg.moe_intermediate_size
        local = cfg.num_experts // ep
        loads = self.expert_loads(tokens)
        layers = []
        for row in ffn_prefill(cfg, group, tokens):
            if row[0] not in ("up+gate", "down"):
                layers.append(row)
                continue
            # GenZ truncates fractional tokens per expert. Split into the two adjacent loads.
            axis = 1 if row[0] == "up+gate" else 3
            for count, load in loads:
                if count:
                    part = row.copy()
                    part[axis] = row[axis] // local * count
                    part[2] = load
                    layers.append(part)
        if cfg.n_shared_experts:
            cfg.num_experts = 1
            cfg.intermediate_size = cfg.shared_expert_intermediate_size * cfg.n_shared_experts
            layers.extend(ffn_prefill(cfg, attention_group, tokens))
        return layers

    def _step_to_genz_workload(
        self, step: StepSpec
    ) -> tuple[list[tuple[int, int]], list[int], int]:
        step.validate()
        if step.phase == "prefill":
            if step.prefill_tokens:
                prefixes = step.prefill_prefixes or tuple(
                    max(0, L - c) for L, c in zip(step.lengths, step.prefill_tokens)
                )
                prefill_kv = [
                    (int(p), max(1, int(c))) for p, c in zip(prefixes, step.prefill_tokens)
                ]
            else:
                prefill_kv = [
                    (min(int(step.prefix), max(0, int(L) - 1)), max(1, int(L) - int(step.prefix)))
                    for L in step.lengths
                ]
            return prefill_kv, [], sum(c for _, c in prefill_kv)
        if step.phase == "decode":
            decode_kv = [max(1, int(L)) for L in step.lengths]
            return [], decode_kv, len(decode_kv)
        if step.prefill_tokens:
            prefixes = step.prefill_prefixes or (int(step.prefix),) * len(step.prefill_tokens)
            prefill_kv = [(int(p), max(1, int(c))) for p, c in zip(prefixes, step.prefill_tokens)]
        elif not step.decode_contexts and step.lengths:
            prefill_kv = [(int(step.prefix), max(1, int(L))) for L in step.lengths]
        else:
            prefill_kv = []
        decode_kv = [max(1, int(L)) for L in step.decode_contexts]
        active = sum(c for _, c in prefill_kv) + len(decode_kv)
        return prefill_kv, decode_kv, max(1, active)

    def capture_width(self, step: StepSpec) -> int:
        return step.capture_width(self._captures)

    def _run_genz_df(self, step: StepSpec) -> tuple[Any, int]:
        """Use GenZ's in-memory operator API for heterogeneous prefill and decode."""
        self.native_calls += 1
        self._ensure_genz()
        from GenZ.analyse_model import analysis_model
        from GenZ.Models.attention import mha_flash_attention_chunked
        from GenZ.Models.embedding import input_embedding, output_embedding
        from GenZ.Models.ffn import ffn_prefill
        from GenZ.Models.get_language_model import end_repeat_layers, repeat_layers
        from GenZ.Models.utils import CollectiveType, OpType
        from GenZ.parallelism import ParallelismConfig

        prefill, decode, active = self._step_to_genz_workload(step)
        # GenZ separates the dense QKV/projection width from the per-request
        # attention lengths. Padded rows must never introduce fictitious KV reads.
        tokens = self.capture_width(step) or active
        model, dep = self.model, self.deployment
        group = ParallelismConfig(tensor_parallel=dep.tp)
        cfg = self._model_cfg
        if (
            dep.pp > model.num_hidden_layers
            or model.moe_layer_freq < 1
            or not 0 <= model.first_k_dense_replace <= model.num_hidden_layers
        ):
            raise ValueError("Invalid layer partition")
        if max(1, math.ceil(cfg.num_attention_heads / dep.tp)) % math.ceil(
            cfg.num_key_value_heads / dep.tp
        ):
            raise ValueError("Unsupported attention head partition")
        attention = mha_flash_attention_chunked(cfg, group, tokens, prefill, decode)
        layers = input_embedding(cfg, group, active - len(decode))
        # Layer costs are additive, so one repeat per distinct FFN layout suffices.
        routed = 0
        if model.num_experts > 1:
            routed = (
                model.num_hidden_layers // model.moe_layer_freq
                - model.first_k_dense_replace // model.moe_layer_freq
            )
        for count, moe in ((model.num_hidden_layers - routed, False), (routed, True)):
            if count:
                dense = copy(cfg)
                dense.num_experts = 1
                ffn = self._moe_layers(tokens, group) if moe else ffn_prefill(dense, group, tokens)
                layers += repeat_layers(count) + attention + ffn + end_repeat_layers(count)
        if dep.pp > 1:
            transfer = [
                "Message Pass",
                tokens,
                cfg.hidden_size,
                1,
                1,
                1,
                CollectiveType.MessagePass,
                OpType.Sync,
            ]
            layers += repeat_layers(dep.pp - 1) + [transfer] + end_repeat_layers(dep.pp - 1)
        layers += output_embedding(cfg, group, tokens)
        # GenZ's CSV loader inserts a unit batch axis for chunked operator shapes.
        dims = [[name, 1, *shape] for name, *shape in layers]
        return analysis_model(dims, self._system, self._unit, intermediate_on_chip=True), active

    def _disk(self) -> dict[str, Any]:
        if self._disk_cache is None:
            self._disk_cache = _load_disk_cache(self._cache_path)
        return self._disk_cache

    def _store(self, section, key, value):
        path = self._cache_path
        if path is None:
            if section == "surrogates":
                self._disk()[section][key] = value
            return
        if key in self._disk()[section]:
            return
        # Parent, candidate and disaggregated roles may interleave writes to this scope.
        with suppress(OSError, ValueError):
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with file_lock(path.with_suffix(".lock")):
                doc = _load_disk_cache(path)
                doc[section][key] = value
                atomic_write_json(path, doc)
                self._disk_cache = doc

    def predict_raw_step(self, step: StepSpec, *, causal: bool = True) -> dict[str, Any]:
        """Price an uncalibrated step. Set causal=False for GenZ's rectangular reference."""
        skey = _step_key(step)
        width = self.capture_width(step)
        key = f"{self._dep_key}:capture_width={width}:causal={causal}"
        model = self.model
        if model.num_experts > 1 and (model.first_k_dense_replace or model.moe_layer_freq > 1):
            # Earlier raw rows charged the dense FFNs to MoE. Aggregate tables are unchanged.
            key += ":ffn=per_layer"
        mem_key = (key, skey)
        full_key = f"{key}:{skey}"
        cached = _RAW_STEP_CACHE.get(mem_key)
        if cached is not None:
            self._store("steps", full_key, cached)
            return cached

        if self._cache_path is not None:
            disk_entry = self._disk()["steps"].get(full_key)
            if isinstance(disk_entry, dict):
                if "eager_launches" not in disk_entry:
                    _, disk_entry["eager_launches"] = self.hardware.launch_cost(
                        disk_entry["total_kernels"], bool(width)
                    )
                if len(_RAW_STEP_CACHE) >= _MAX_MEM_CACHE:
                    _RAW_STEP_CACHE.clear()
                _RAW_STEP_CACHE[mem_key] = disk_entry
                return disk_entry

        df, active_tokens = self._run_genz_df(step)
        result = self._aggregate(df, active_tokens, width, causal=causal)
        if len(_RAW_STEP_CACHE) >= _MAX_MEM_CACHE:
            _RAW_STEP_CACHE.clear()
        _RAW_STEP_CACHE[mem_key] = result
        self._store("steps", full_key, result)
        return result

    def _aggregate(
        self, df: Any, active_tokens: int, width: int, *, causal: bool = True
    ) -> dict[str, Any]:
        cuda_graph_hit = bool(width)
        is_moe = False
        op_c = {fam: 0.0 for fam in OP_FAMILIES}
        op_m = {fam: 0.0 for fam in OP_FAMILIES}
        comm_ms = 0.0
        total_flops = 0.0
        total_bytes = 0.0
        weight_mb = 0.0
        kv_mb = 0.0
        mult = 1
        op_kernels = 0
        seen_attn_in_repeat = False

        # Single-pass iteration over column arrays avoids slow pandas .loc indexing.
        rows = zip(
            df["Op Type"].tolist(),
            df["Layer Name"].tolist(),
            df["Dimension"].tolist(),
            df["Num ops (MFLOP)"].tolist(),
            df["Compute time (msec)"].tolist(),
            df["Memory time (msec)"].tolist(),
            df["Communication time (msec)"].tolist(),
            df["Input_w (MB)"].tolist(),
            df["Total Data (MB)"].tolist(),
        )
        for (
            op_type_raw,
            name_raw,
            dim,
            mflops_raw,
            ct_raw,
            mt_raw,
            kt_raw,
            in_w_raw,
            tot_mb,
        ) in rows:
            op_type = str(op_type_raw)
            layer_name = str(name_raw)
            if op_type == "Repeat":
                mult *= int(dim)
                seen_attn_in_repeat = False
                continue
            if op_type == "EndRepeat":
                mult //= max(1, int(dim))
                is_moe = False
                continue

            # Only a router marks the following projections, including shared experts, as MoE.
            if layer_name == "Gate":
                is_moe = True
            in_w = float(in_w_raw) * mult
            if op_type in ("Logit", "Attend"):
                kv_mb += in_w
            elif "GEMM" in op_type:
                weight_mb += in_w

            if op_type == "Sync":
                k_t = float(kt_raw) * mult
                if math.isfinite(k_t) and k_t > 0.0:
                    comm_ms += k_t
                    op_kernels += mult
                continue

            # Skip GenZ's full-vocab embedding GEMM artifact and zero-FLOP unused expert rows.
            mflops = float(mflops_raw)
            if layer_name == "embeddings" or not math.isfinite(mflops) or mflops <= 0.0:
                continue

            ct = max(0.0, float(ct_raw) * mult)
            mt = max(0.0, float(mt_raw) * mult)
            data_bytes = float(tot_mb) * (1024.0 * 1024.0) * mult
            if causal and layer_name in ("Logit Pre", "Attend Pre"):
                # Only the on-chip score tensor is triangular. All K/V rows are still read.
                batch, heads, q, kv = dim[2 if op_type == "Logit" else 0]
                pairs = causal_pairs(q, kv)
                fraction = pairs / (q * kv)
                ct *= fraction
                mflops *= fraction
                masked = (q * kv - pairs) * batch * heads * self._act_bytes * mult
                data_bytes -= masked
                mt -= 1e3 * masked / (self._system.onchip_mem_bw * self._system.memory_efficiency)
            fam = _classify_genz_op(layer_name, op_type, is_moe=is_moe)
            if ct >= mt:
                op_c[fam] += ct
            else:
                op_m[fam] += mt

            # The roofline table already counts both floating-point operations of each MAC.
            total_flops += mflops * 1e6 * mult
            total_bytes += data_bytes

            # FlashAttention executes all requests in the batch within one fused kernel per layer.
            if op_type in ("Logit", "Attend"):
                if not seen_attn_in_repeat:
                    op_kernels += mult
                    seen_attn_in_repeat = True
            else:
                op_kernels += mult

        total_kernels = op_kernels + 4 * self.model.num_hidden_layers
        overhead_ms, eager_launches = self.hardware.launch_cost(total_kernels, cuda_graph_hit)

        pp = float(self.deployment.pp)
        weight_memory_gb = (weight_mb / pp) / 1024.0
        kv_memory_gb = (kv_mb / pp) / 1024.0

        compute_ms = sum(op_c.values())
        memory_ms = sum(op_m.values())
        op_breakdown_ms = {fam: op_c[fam] + op_m[fam] for fam in OP_FAMILIES}
        op_breakdown_ms["comm"] = comm_ms

        eff_hbm_bytes_ms = max(
            1e-9, self.hardware.hbm_bw_gb_s * self.hardware.default_memory_eff * 1e6
        )
        eff_gemm_flops_ms = max(1e-9, self._eff_tflops * self.hardware.default_compute_eff * 1e9)

        return {
            "compute_ms": compute_ms,
            "memory_ms": memory_ms,
            "comm_ms": comm_ms,
            "overhead_ms": overhead_ms,
            "eager_launches": eager_launches,
            "total_flops": total_flops,
            "total_bytes": total_bytes,
            "kv_memory_gb": kv_memory_gb,
            "weight_memory_gb": weight_memory_gb,
            "op_breakdown_ms": op_breakdown_ms,
            "op_compute_ms": op_c,
            "op_memory_ms": op_m,
            "cuda_graph_hit": cuda_graph_hit,
            "active_tokens": active_tokens,
            "padded_tokens": width - active_tokens if width else 0,
            "total_kernels": total_kernels,
            "eff_hbm_bytes_ms": eff_hbm_bytes_ms,
            "eff_gemm_flops_ms": eff_gemm_flops_ms,
        }

    def kv_capacity_blocks(self) -> int:
        dep = self.deployment
        key = f"{self._dep_key}:block_size={dep.block_size}:util={dep.gpu_memory_utilization}"
        cached = _KV_BLOCKS_CACHE.get(key)
        if cached is not None:
            self._store("kv_blocks", key, cached)
            return cached
        if self._cache_path is not None:
            disk_val = self._disk()["kv_blocks"].get(key)
            if isinstance(disk_val, int):
                if len(_KV_BLOCKS_CACHE) >= _MAX_MEM_CACHE:
                    _KV_BLOCKS_CACHE.clear()
                _KV_BLOCKS_CACHE[key] = disk_val
                return disk_val

        probe = self.predict_raw_step(StepSpec("decode", (16,)))
        usable_gb = self.hardware.vram_gb * self.deployment.gpu_memory_utilization
        headroom_gb = max(0.25, 0.05 * usable_gb)
        avail_gb = usable_gb - probe["weight_memory_gb"] - headroom_gb
        if avail_gb <= 0.0:
            blocks = 0
        else:
            kv_bytes_per_token = (probe["kv_memory_gb"] * (1024.0**3)) / 16.0
            if kv_bytes_per_token <= 0.0:
                blocks = 0
            else:
                block_bytes = kv_bytes_per_token * float(self.deployment.block_size)
                blocks = int((avail_gb * (1024.0**3)) // block_bytes)

        if len(_KV_BLOCKS_CACHE) >= _MAX_MEM_CACHE:
            _KV_BLOCKS_CACHE.clear()
        _KV_BLOCKS_CACHE[key] = blocks
        self._store("kv_blocks", key, blocks)
        return blocks
