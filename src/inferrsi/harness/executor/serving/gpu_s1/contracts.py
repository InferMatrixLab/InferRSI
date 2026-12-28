"""GPU deployment, step cost and calibration records for CPU screening."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Literal, TypedDict

SCHEMA_VERSION = 3

Advice = Literal["improvement", "regression", "unknown"]
Status = Literal["completed", "inconclusive", "skipped"]
Tier = Literal["tier_a_cliff", "tier_a_risk", "tier_b_coarse", "tier_c_microarch", "unclassified"]
Phase = Literal["prefill", "decode", "mix"]
MutationTrack = Literal["config", "scheduler", "graph", "kernel", "hybrid"]
CalibrationStatus = Literal["uncalibrated_roofline", "baseline_anchored", "silicon_db", "hybrid"]


class ProbeTiming(TypedDict):
    device_ms: float
    host_ms: float


class ProbeStep(TypedDict):
    step: dict[str, Any]
    capture_width: int
    samples: list[ProbeTiming]


class MicroProbeGrid(TypedDict):
    """Paired Round-0 timings for the execution modes of one frozen deployment."""

    deployment: dict[str, Any]
    device: str
    measurements: list[ProbeStep]
    elapsed_seconds: float


class PairwisePosterior(TypedDict):
    """Independent retest and conditional settlement moments in log latency units."""

    mean_log: float
    variance: float
    epistemic_variance: float
    training_pairs: int
    observed_mean_log: float
    observed_variance: float
    observed_noise_floor: float


def is_positive_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0.0
    )


def is_nonnegative_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0.0
    )


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def normalize_dtype(value: str | None, default: str = "bf16") -> str:
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError("Expected a string dtype")
    key = value.strip().casefold()
    aliases = {
        "float32": "fp32",
        "float16": "fp16",
        "bfloat16": "bf16",
        "float8": "fp8",
        "fp8_e4m3": "fp8",
        "fp8_e4m3fn": "fp8",
        "fp8_e5m2": "fp8",
        "fp4": "nvfp4",
        "int8": "int8",
        "int4": "int4",
        "auto": default,
        "none": default,
    }
    return aliases.get(key, key)


def classify_advice(relative_change: float | None, noise: float = 0.03) -> Advice:
    """Negative relative_change means lower latency (faster -> improvement)."""
    if relative_change is None or not is_finite_number(relative_change):
        return "unknown"
    if not is_nonnegative_finite(noise):
        raise ValueError(f"Invalid noise threshold: {noise!r}")
    if abs(relative_change) <= noise:
        return "unknown"
    return "regression" if relative_change > 0.0 else "improvement"


def objective_change(relative_change: float | None, direction: str) -> float | None:
    """Convert a latency ratio minus one to signed improvement in objective percent."""
    if not is_finite_number(relative_change) or relative_change <= -1:
        return None
    if direction == "maximize":
        return -100 * relative_change / (1 + relative_change)
    return -100 * relative_change


def objective_direction(gain_pct, gain_threshold, regression_limit):
    """Preserve inclusive objective boundaries after the reciprocal conversion."""
    if gain_pct is None:
        return None
    if gain_pct > 0 and (
        gain_pct >= gain_threshold or math.isclose(gain_pct, gain_threshold, rel_tol=1e-12)
    ):
        return "improvement"
    if gain_pct < 0 and (
        -gain_pct >= regression_limit or math.isclose(-gain_pct, regression_limit, rel_tol=1e-12)
    ):
        return "regression"
    return "flat"


@dataclass(frozen=True)
class HardwareSpec:
    """Throughput, bandwidth and latency parameters for one GPU."""

    sku: str
    sm_arch: int  # e.g. 80 (A100), 89 (L4/L20/L20X/L40S/4090), 90 (H100/H200), 100 (B200)
    num_sms: int
    vram_gb: float
    hbm_bw_gb_s: float
    l2_cache_mb: float
    fp32_tflops: float
    fp16_tflops: float
    bf16_tflops: float
    fp8_tflops: float
    int8_tops: float
    nvfp4_tflops: float = 0.0
    interconnect_bw_gb_s: float = 64.0  # bidirectional per-GPU (PCIe4/5 or NVLink)
    interconnect_latency_us: float = 12.0
    default_compute_eff: float = 0.65
    default_memory_eff: float = 0.72
    default_comm_eff: float = 0.70
    launch_overhead_eager_us: float = 8.0
    launch_overhead_cudagraph_us: float = 1.5
    host_sync_penalty_us: float = 35.0
    graph_break_penalty_us: float = 120.0

    def launch_cost(self, kernels: int, graph: bool) -> tuple[float, float]:
        """Return the hardware prior in ms and the equivalent number of eager launches."""
        us = self.launch_overhead_cudagraph_us if graph else self.launch_overhead_eager_us
        units = kernels * us / max(0.1, self.launch_overhead_eager_us) if graph else kernels
        return kernels * us / 1000, units

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HardwareSpec:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class ModelSpec:
    """Model dimensions from a Hugging Face configuration or a built-in preset."""

    name: str
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int = 152064
    max_position_embeddings: int = 32768
    is_gated_mlp: bool = True  # SwiGLU/GeGLU (3 GEMMs vs 2)
    # MoE fields
    num_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int = 0
    num_shared_experts: int = 0
    moe_layer_freq: int = 1  # 1 = every layer is MoE when num_experts > 1
    # MLA (DeepSeek-V2/V3 style) optional fields
    is_mla: bool = False
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    shared_expert_intermediate_size: int = 0
    first_k_dense_replace: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSpec:
        return cls(**data)


@dataclass(frozen=True)
class SchedulerSpec:
    """Engine admission and token limits are independent of client concurrency."""

    max_num_seqs: int = 256
    max_num_batched_tokens: int = 4096
    max_seq_prefill_tokens: int = 0
    enable_chunked_prefill: bool = True
    enable_prefix_caching: bool = True
    async_scheduling: bool = False

    def __post_init__(self):
        for n in (self.max_num_seqs, self.max_num_batched_tokens):
            if type(n) is not int or n < 1:
                raise ValueError("Expected a positive integer scheduler limit")
        if type(self.max_seq_prefill_tokens) is not int or self.max_seq_prefill_tokens < 0:
            raise ValueError("Expected a nonnegative per-sequence prefill limit")
        flags = self.enable_chunked_prefill, self.enable_prefix_caching, self.async_scheduling
        if any(type(v) is not bool for v in flags):
            raise ValueError("Expected boolean scheduler switches")


@dataclass(frozen=True)
class DeploymentSpec:
    """Serving deployment configuration (vLLM-version-agnostic)."""

    model: str
    sku: str
    tp: int = 1
    pp: int = 1
    dp: int = 1
    ep: int = 1
    precision: str = "bf16"  # residual / activation dtype
    quantization: str = "none"  # none | fp8 | w8a8 | w4a8 | w4a16 | nvfp4
    kv_cache_dtype: str = "auto"  # auto | bf16 | fp16 | fp8 | int8
    cuda_graph: bool = True
    cudagraph_capture_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    block_size: int = 16
    gpu_memory_utilization: float = 0.90
    runtime: str = "vllm_cuda"
    framework_version: str = "any"
    scheduler: SchedulerSpec = field(default_factory=SchedulerSpec)

    def effective_kv_dtype(self) -> str:
        res = normalize_dtype(self.precision, "bf16")
        if self.kv_cache_dtype in ("", "auto", None):
            q = self.quantization.strip().casefold()
            if q in ("w4a8c8", "w8a8c8"):
                return "int8"
            return res
        return normalize_dtype(self.kv_cache_dtype, res)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cudagraph_capture_sizes"] = list(self.cudagraph_capture_sizes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeploymentSpec:
        copied = dict(data)
        if "scheduler" in copied:
            copied["scheduler"] = SchedulerSpec(**copied["scheduler"])
        if "cudagraph_capture_sizes" in copied and copied["cudagraph_capture_sizes"] is not None:
            copied["cudagraph_capture_sizes"] = tuple(copied["cudagraph_capture_sizes"])
        return cls(**copied)


@dataclass(frozen=True)
class StepSpec:
    """Single heterogeneous inference step shape (compatible with InferRSI PR #1886 `steps`)."""

    phase: Phase
    lengths: tuple[int, ...] = ()
    prefix: int = 0
    # Extended fields for chunked prefill / mixed batches
    prefill_tokens: tuple[int, ...] = ()
    prefill_prefixes: tuple[int, ...] = ()
    decode_contexts: tuple[int, ...] = ()

    def with_explicit_lengths(self) -> StepSpec:
        """Give mixed requests the same key in measurements, predictions and cached tables."""
        if self.phase == "mix" and not self.lengths:
            return replace(self, lengths=self.prefill_tokens + self.decode_contexts)
        return self

    def capture_width(self, sizes) -> int:
        """Return the smallest sorted capture bucket covering this decode batch."""
        if self.phase == "decode":
            i = bisect_left(sizes, len(self.lengths))
            if i < len(sizes):
                return sizes[i]
        return 0

    def validate(self) -> None:
        if self.phase not in ("prefill", "decode", "mix"):
            raise ValueError(f"Unsupported phase: {self.phase!r}")
        if type(self.prefix) is not int or self.prefix < 0:
            raise ValueError(f"prefix must be >= 0, got {self.prefix}")
        if self.prefill_prefixes and (
            len(self.prefill_prefixes) != len(self.prefill_tokens)
            or any(type(x) is not int or x < 0 for x in self.prefill_prefixes)
        ):
            raise ValueError("prefill_prefixes must contain one non-negative integer per chunk")
        if self.phase != "mix" and self.decode_contexts:
            raise ValueError("decode_contexts requires a mixed step")
        if self.prefill_tokens and self.phase != "mix":
            if self.phase != "prefill" or len(self.prefill_tokens) != len(self.lengths):
                raise ValueError("Expected one prefill chunk per request")
            if any(type(x) is not int or x <= 0 for x in self.prefill_tokens):
                raise ValueError("Prefill chunks must be positive integers")
        if self.phase in ("prefill", "decode"):
            if not self.lengths or any(type(x) is not int or x <= 0 for x in self.lengths):
                raise ValueError(f"lengths must be non-empty positive ints: {self.lengths!r}")
        else:
            if not (self.prefill_tokens or self.decode_contexts or self.lengths):
                raise ValueError("mix step requires prefill_tokens, decode_contexts, or lengths")
            if any(
                type(x) is not int or x <= 0
                for x in (*self.prefill_tokens, *self.decode_contexts, *self.lengths)
            ):
                raise ValueError("All token counts in mix step must be positive ints")

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "phase": self.phase,
            "lengths": list(self.lengths),
            "prefix": self.prefix,
        }
        if self.prefill_tokens:
            data["prefill_tokens"] = list(self.prefill_tokens)
        if self.prefill_prefixes:
            data["prefill_prefixes"] = list(self.prefill_prefixes)
        if self.decode_contexts:
            data["decode_contexts"] = list(self.decode_contexts)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepSpec:
        step = cls(
            phase=data["phase"],
            lengths=tuple(data.get("lengths", ())),
            prefix=data.get("prefix", 0),
            prefill_tokens=tuple(data.get("prefill_tokens", ())),
            prefill_prefixes=tuple(data.get("prefill_prefixes", ())),
            decode_contexts=tuple(data.get("decode_contexts", ())),
        )
        step.validate()
        return step


def edit_scale(key: str, num_layers: int) -> float:
    """Convert a measured edit in microseconds to milliseconds for the full step."""
    return (1 if key == "graph_break" else num_layers) / 1000.0


def graph_cliffs(syncs, breaks, reasons=()):
    counts = {"added_host_syncs": syncs, "added_graph_breaks": breaks}
    return tuple(k for k in dict.fromkeys((*reasons, *counts)) if counts.get(k, 1) > 0)


@dataclass(frozen=True)
class OpDeltaOverlay:
    """Structured per-round code-mutation delta emitted by S1-C (graph) and S1-D (compiler).

    Injected into StepOracle so S1 differentiates round-by-round RSI code edits even when
    DeploymentSpec (model, GPU, TP, quant, batch shape) stays identical.
    """

    source: str = "none"  # "graph_diff" | "compiler_audit" | "merged" | "none"
    delta_bytes_per_layer: float = 0.0  # negative = HBM traffic saved (e.g. fusion, removed copy)
    delta_flops_per_layer: float = 0.0
    delta_kernel_launches_per_layer: int = 0  # negative = fewer kernels launched
    delta_host_syncs_per_step: int = 0  # positive = added .item()/.cpu()/synchronize()
    delta_graph_breaks_per_step: int = 0  # positive = new dynamo/graph break
    # Device-time ratio for each modeled operator family, including communication.
    op_runtime_multipliers: dict[str, float] = field(default_factory=dict)
    # A hotspot share is diagnostic metadata and must never rescale a device-time ratio.
    hotspot_family: str | None = None
    hotspot_share: float | None = None
    # Hard cliff alerts (Tier A) that warrant high-confidence regression advice
    cliff_reasons: tuple[str, ...] = ()
    # Numeric feature vector for online residual calibration
    features: dict[str, float] = field(default_factory=dict)

    # Affine costs retain the sampled value for diagnostics and the slope for replay.
    reference_tokens: int = 0
    delta_bytes_per_token: float = 0.0
    delta_flops_per_token: float = 0.0
    # Signed per-block counts. Empty means the full operation change was not identified.
    layer_edits: dict[str, int] = field(default_factory=dict)

    def measured_edits(self) -> dict[str, int]:
        if self.op_runtime_multipliers:
            return {}
        if self.layer_edits:
            return self.layer_edits
        if (
            self.source != "graph_diff"
            and self.delta_kernel_launches_per_layer
            and not any(
                (
                    self.delta_host_syncs_per_step,
                    self.delta_graph_breaks_per_step,
                    self.delta_bytes_per_layer,
                    self.delta_flops_per_layer,
                    self.delta_bytes_per_token,
                    self.delta_flops_per_token,
                )
            )
        ):
            return {"launch": self.delta_kernel_launches_per_layer}
        return {}

    def layer_cost(self, active_tokens: int) -> tuple[float, float]:
        delta = active_tokens - self.reference_tokens
        return (
            self.delta_bytes_per_layer + delta * self.delta_bytes_per_token,
            self.delta_flops_per_layer + delta * self.delta_flops_per_token,
        )

    def merge(self, other: OpDeltaOverlay) -> OpDeltaOverlay:
        mults = dict(self.op_runtime_multipliers)
        for k, v in other.op_runtime_multipliers.items():
            mults[k] = mults.get(k, 1.0) * v
        feats = dict(self.features)
        for key, value in other.features.items():
            feats[key] = feats.get(key, 0.0) + value
        reference = max(self.reference_tokens, other.reference_tokens)
        left_bytes, left_flops = self.layer_cost(reference)
        right_bytes, right_flops = other.layer_cost(reference)
        left, right = self.measured_edits(), other.measured_edits()

        def complete(delta, edits):
            return edits or not any(
                (
                    delta.delta_bytes_per_layer,
                    delta.delta_bytes_per_token,
                    delta.delta_flops_per_layer,
                    delta.delta_flops_per_token,
                    delta.delta_kernel_launches_per_layer,
                    delta.delta_host_syncs_per_step,
                    delta.delta_graph_breaks_per_step,
                    delta.op_runtime_multipliers,
                )
            )

        # An unchanged second file must not erase measured edits in the first.
        edits = {}
        if complete(self, left) and complete(other, right):
            edits = {k: left.get(k, 0) + right.get(k, 0) for k in left.keys() | right.keys()}
        sources = {self.source, other.source} - {"none"}
        syncs = self.delta_host_syncs_per_step + other.delta_host_syncs_per_step
        breaks = self.delta_graph_breaks_per_step + other.delta_graph_breaks_per_step
        return OpDeltaOverlay(
            source=next(iter(sources)) if len(sources) == 1 else "merged",
            layer_edits={k: v for k, v in edits.items() if v},
            reference_tokens=reference,
            delta_bytes_per_token=self.delta_bytes_per_token + other.delta_bytes_per_token,
            delta_flops_per_token=self.delta_flops_per_token + other.delta_flops_per_token,
            delta_bytes_per_layer=left_bytes + right_bytes,
            delta_flops_per_layer=left_flops + right_flops,
            delta_kernel_launches_per_layer=(
                self.delta_kernel_launches_per_layer + other.delta_kernel_launches_per_layer
            ),
            delta_host_syncs_per_step=syncs,
            delta_graph_breaks_per_step=breaks,
            op_runtime_multipliers=mults,
            hotspot_family=other.hotspot_family or self.hotspot_family,
            hotspot_share=other.hotspot_share
            if other.hotspot_share is not None
            else self.hotspot_share,
            cliff_reasons=graph_cliffs(syncs, breaks, self.cliff_reasons + other.cliff_reasons),
            features=feats,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cliff_reasons"] = list(self.cliff_reasons)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpDeltaOverlay:
        copied = dict(data)
        copied["cliff_reasons"] = tuple(copied.get("cliff_reasons", ()))
        copied["op_runtime_multipliers"] = dict(copied.get("op_runtime_multipliers", {}))
        copied["features"] = dict(copied.get("features", {}))
        return cls(**copied)


@dataclass(frozen=True)
class CalibrationProfile:
    """Round-0 InferaSim-style empirical anchor calibration parameters."""

    alpha_host_ms: float = 0.0
    beta_compute: float = 1.0
    beta_memory: float = 1.0
    beta_comm: float = 1.0
    launch_overhead_us: float | None = None
    status: CalibrationStatus = "uncalibrated_roofline"
    anchor_count: int = 0
    loo_mape: float | None = None
    fit_mape: float | None = None
    # Optional Kineto-extracted hotspot shares: {"attention": 0.42, "gemm": 0.38, ...}
    hotspot_shares: dict[str, float] = field(default_factory=dict)
    # Measured minimum baseline step time for this model and eager execution environment.
    eager_baseline_floor_ms: float = 0.0
    # Separate shape curves for prefill, uncaptured decode, and captured decode.
    incremental_costs_us: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    incremental_target: dict[str, Any] = field(default_factory=dict)
    alpha_eager_floor_ms: float = 0.0
    alpha_eager_launch_ms: float | None = None
    alpha_graph_ms: float | None = None
    alpha_req_start_ms: float = 0.0
    alpha_req_tail_ms: float = 0.0
    step_host_ms: float = 0.0
    frozen_parameters: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        offsets = (
            self.alpha_eager_floor_ms,
            self.alpha_req_start_ms,
            self.alpha_req_tail_ms,
            self.step_host_ms,
        )
        if not all(is_nonnegative_finite(v) for v in offsets) or any(
            v is not None and not is_nonnegative_finite(v)
            for v in (self.alpha_eager_launch_ms, self.alpha_graph_ms)
        ):
            raise ValueError("Invalid mode or request latency")
        if not is_nonnegative_finite(self.eager_baseline_floor_ms):
            raise ValueError("eager_baseline_floor_ms must be finite and nonnegative")
        for rows in self.incremental_costs_us.values():
            previous = 0
            for row in rows:
                if (
                    not all(is_nonnegative_finite(v) for v in row.values())
                    or row.get("tokens", 0) <= previous
                ):
                    raise ValueError(
                        "Expected increasing token counts and finite nonnegative times"
                    )
                previous = row["tokens"]

    def kernel_overhead_ms(self, prior_ms: float, eager_launches: float | None) -> float:
        if self.launch_overhead_us is None or eager_launches is None:
            return prior_ms
        return max(0.0, self.launch_overhead_us) * eager_launches / 1000

    def iteration_ms(self, device_ms: float, overhead_ms: float, graph: bool) -> float:
        """A fitted launch time replaces the hardware prior, never the scheduling cost."""
        launch = self.alpha_graph_ms if graph else self.alpha_eager_launch_ms
        elapsed = device_ms + (overhead_ms + self.alpha_host_ms if launch is None else launch)
        return (
            elapsed
            if graph
            else max(self.alpha_eager_floor_ms, self.eager_baseline_floor_ms, elapsed)
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["frozen_parameters"] = list(self.frozen_parameters)
        if not self.incremental_costs_us:
            data.pop("incremental_costs_us")
            data.pop("incremental_target")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationProfile:
        copied = dict(data)
        copied.pop("anchors_digest", None)
        copied["frozen_parameters"] = tuple(copied.get("frozen_parameters", ()))
        copied["hotspot_shares"] = dict(copied.get("hotspot_shares", {}))
        return cls(**copied)


@dataclass(frozen=True, slots=True)
class StepCost:
    """Uncalibrated device components for one scheduled iteration, in milliseconds."""

    compute_ms: float
    memory_ms: float
    comm_ms: float
    overhead_ms: float
    cuda_graph_hit: bool
    padded_tokens: int = 0
    eager_launches: float | None = None

    @classmethod
    def from_raw(cls, row) -> StepCost:
        return cls(
            row["compute_ms"],
            row["memory_ms"],
            row["comm_ms"],
            row["overhead_ms"],
            row["cuda_graph_hit"],
            row["padded_tokens"],
            row.get("eager_launches"),
        )

    def launch_ms(self, cal: CalibrationProfile) -> float:
        return cal.kernel_overhead_ms(self.overhead_ms, self.eager_launches)

    def duration(self, cal: CalibrationProfile) -> float:
        device = (
            self.compute_ms * cal.beta_compute
            + self.memory_ms * cal.beta_memory
            + self.comm_ms * cal.beta_comm
        )
        return cal.iteration_ms(device, self.launch_ms(cal), self.cuda_graph_hit)


@dataclass(frozen=True)
class AnchorSample:
    """One real GPU measurement point (from S4/S3/Kineto) used for Round-0 calibration."""

    step: StepSpec
    observed_ms: float
    weight: float = 1.0
    source: str = "measured"
    capture_width: int | None = None

    def to_dict(self) -> dict[str, Any]:
        row = {
            "step": self.step.to_dict(),
            "observed_ms": self.observed_ms,
            "weight": self.weight,
            "source": self.source,
        }
        if self.capture_width is not None:
            row["capture_width"] = self.capture_width
        return row

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnchorSample:
        obs = data["observed_ms"]
        if not is_positive_finite(obs):
            raise ValueError(f"Anchor observed_ms must be positive finite, got {obs}")
        weight = data.get("weight", 1.0)
        if not is_positive_finite(weight):
            raise ValueError("Invalid step anchor weight")
        width = data.get("capture_width")
        if "capture_width" in data and (type(width) is not int or width < 0):
            raise ValueError("Invalid step anchor capture width")
        return cls(
            step=StepSpec.from_dict(data["step"]),
            observed_ms=float(obs),
            weight=float(weight),
            source=str(data.get("source", "measured")),
            capture_width=width,
        )


@dataclass(frozen=True)
class StepCostRow:
    """Step costs with optional chunk metadata for heterogeneous GPU batches."""

    phase: Phase
    lengths: tuple[int, ...]
    prefix: int
    ms: float
    bottleneck: (
        str  # "compute" | "memory_bandwidth" | "communication" | "launch_overhead" | "mixed"
    )
    calibration: CalibrationStatus
    # Detailed breakdown for standalone analysis & residual calibration
    compute_ms: float = 0.0
    memory_ms: float = 0.0
    comm_ms: float = 0.0
    overhead_ms: float = 0.0
    total_flops: float = 0.0
    total_bytes: float = 0.0
    kv_memory_gb: float = 0.0
    weight_memory_gb: float = 0.0
    op_breakdown_ms: dict[str, float] = field(default_factory=dict)
    cuda_graph_hit: bool = False
    prefill_tokens: tuple[int, ...] = ()
    prefill_prefixes: tuple[int, ...] = ()
    decode_contexts: tuple[int, ...] = ()
    measured_edits_ms: dict[str, float] | None = None

    def to_inferrsi_row(self) -> dict[str, Any]:
        """Retain the six baseline fields and preserve explicit mixed shapes."""
        shape = StepSpec(
            self.phase,
            self.lengths,
            self.prefix,
            self.prefill_tokens,
            self.prefill_prefixes,
            self.decode_contexts,
        )
        return {
            **shape.to_dict(),
            "ms": self.ms,
            "bottleneck": self.bottleneck,
            "calibration": self.calibration,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("lengths", "prefill_tokens", "prefill_prefixes", "decode_contexts"):
            data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class S1Report:
    """Unified S1 estimation report for a candidate vs parent round."""

    schema_version: int = SCHEMA_VERSION
    status: Status = "completed"
    advice: Advice = "unknown"
    tier: Tier = "unclassified"
    track: MutationTrack = "config"
    reason: str = "ok"
    parent_ms: float | None = None
    candidate_ms: float | None = None
    relative_change: float | None = None
    uncertainty: float | None = None
    noise: float = 0.03
    cpu_seconds: float = 0.0
    calibration_status: CalibrationStatus = "uncalibrated_roofline"
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
