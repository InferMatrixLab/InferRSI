"""Calibrated step cost oracle backed by a pluggable open-source theoretical engine (GenZ).

InferRSI owns ONLY empirical calibration (baseline NNLS, eager floor, Kineto hotspots,
incremental micro-costs) and code-mutation overlays (AST graph diff, compiler audit).
All base hardware/model/operator Roofline physics are delegated to ``StepPhysicsBackend``.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Sequence

from .base_model import DEFAULT_BACKEND, OP_FAMILIES, StepPhysicsBackend, create_backend
from .contracts import (
    CalibrationProfile,
    DeploymentSpec,
    HardwareSpec,
    ModelSpec,
    OpDeltaOverlay,
    S1Report,
    StepCostRow,
    StepSpec,
    classify_advice,
    edit_scale,
    is_positive_finite,
)
from .genz_adapter import dtype_bytes
from .specs import get_hardware_spec, get_model_spec
from .workload import matrix_latency


class StepCostOracle:
    """Calibration + code-overlay wrapper around an open-source base step-physics backend."""

    def __init__(
        self,
        deployment: DeploymentSpec,
        *,
        hardware: HardwareSpec | None = None,
        model: ModelSpec | None = None,
        calibration: CalibrationProfile | None = None,
        custom_hw_path: Path | None = None,
        hf_config_path: Path | None = None,
        backend: StepPhysicsBackend | str | None = None,
        cache_path: Path | None = None,
    ) -> None:
        if deployment.tp < 1 or deployment.pp < 1 or deployment.dp < 1 or deployment.ep < 1:
            raise ValueError(
                f"Parallelism degrees must be >= 1: tp={deployment.tp}, pp={deployment.pp}, "
                f"dp={deployment.dp}, ep={deployment.ep}"
            )
        if deployment.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {deployment.block_size}")
        if not (0.0 < deployment.gpu_memory_utilization <= 1.0):
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {deployment.gpu_memory_utilization}"
            )

        self.decode_oracle: StepCostOracle | None = None
        self.deployment = deployment
        self.hardware = (
            hardware
            if hardware is not None
            else get_hardware_spec(deployment.sku, custom_path=custom_hw_path)
        )
        self.model = (
            model
            if model is not None
            else get_model_spec(deployment.model, hf_config_path=hf_config_path)
        )
        self.calibration = calibration if calibration is not None else CalibrationProfile()
        self.activation_bytes = dtype_bytes(deployment.precision)

        if backend is None or isinstance(backend, str):
            self.backend = create_backend(
                self.deployment,
                self.hardware,
                self.model,
                backend=backend or DEFAULT_BACKEND,
                cache_path=cache_path,
            )
        else:
            self.backend = backend

    def kv_capacity_blocks(self) -> int:
        return self.backend.kv_capacity_blocks()

    def predict_step_components(self, step: StepSpec) -> dict[str, Any]:
        """Return raw uncalibrated physics breakdown from the open-source base backend."""
        if step.phase == "decode" and self.decode_oracle is not None:
            return self.decode_oracle.predict_step_components(step)
        raw = self.backend.predict_raw_step(step)
        return {
            "compute_ms": raw["compute_ms"],
            "memory_ms": raw["memory_ms"],
            "comm_ms": raw["comm_ms"],
            "overhead_ms": raw["overhead_ms"],
            "total_flops": raw["total_flops"],
            "total_bytes": raw["total_bytes"],
            "kv_memory_gb": raw["kv_memory_gb"],
            "weight_memory_gb": raw["weight_memory_gb"],
            "op_breakdown_ms": dict(raw["op_breakdown_ms"]),
            "cuda_graph_hit": raw["cuda_graph_hit"],
            "active_tokens": raw["active_tokens"],
        }

    def incremental_target(self) -> dict[str, Any]:
        """Identify the layer geometry and deployment used for marginal measurements."""
        dep, model = self.deployment, self.model
        return dict(
            sku=self.hardware.sku,
            hidden=model.hidden_size,
            intermediate=model.intermediate_size,
            layers=model.num_hidden_layers,
            heads=model.num_attention_heads,
            kv_heads=model.num_key_value_heads,
            experts=model.num_experts,
            precision=dep.precision,
            quantization=dep.quantization,
            kv_dtype=dep.effective_kv_dtype(),
            tp=dep.tp,
            pp=dep.pp,
            dp=dep.dp,
            ep=dep.ep,
            runtime=dep.runtime,
        )

    def _measured_edits(
        self,
        step: StepSpec,
        raw: dict[str, Any],
        overlay: OpDeltaOverlay,
    ) -> dict[str, float] | None:
        """Interpolate measured net milliseconds per edit across active token counts."""
        cal = self.calibration
        if (
            not cal.incremental_costs_us
            or step.phase == "mix"
            or step.prefix
            or step.prefill_tokens
        ):
            return None
        if cal.incremental_target != self.incremental_target():
            return None
        mode = (
            "prefill"
            if step.phase == "prefill"
            else ("graph_decode" if raw["cuda_graph_hit"] else "eager_decode")
        )
        rows = cal.incremental_costs_us.get(mode)
        edits = overlay.measured_edits()
        tokens = raw["active_tokens"]
        if not edits or not rows or tokens > rows[-1]["tokens"]:
            return None
        left = rows[0]
        for right in rows:
            if right["tokens"] >= tokens:
                break
            left = right
        if not edits.keys() <= (left.keys() & right.keys()):
            return None
        distance = right["tokens"] - left["tokens"]
        fraction = (tokens - left["tokens"]) / distance if distance else 0.0
        return {
            key: count
            * edit_scale(key, self.model.num_hidden_layers)
            * (left[key] + fraction * (right[key] - left[key]))
            for key, count in edits.items()
        }

    def predict_step(self, step: StepSpec, *, overlay: OpDeltaOverlay | None = None) -> StepCostRow:
        """Predict calibrated step latency with optional code-mutation deltas."""
        return self._predict_step(step, overlay, "delta")

    def _predict_step(
        self, step: StepSpec, overlay: OpDeltaOverlay | None, side: str
    ) -> StepCostRow:
        raw = self.backend.predict_raw_step(step)
        cal = self.calibration
        hw = self.hardware
        layers = float(self.model.num_hidden_layers)

        op_c_share: dict[str, float] = raw["op_compute_ms"]
        op_m_share: dict[str, float] = raw["op_memory_ms"]

        multipliers = overlay.op_runtime_multipliers if overlay and side != "parent" else {}
        if any(f not in OP_FAMILIES or not is_positive_finite(m) for f, m in multipliers.items()):
            raise ValueError("Invalid operator runtime multiplier")
        cal_compute_ms = cal_memory_ms = 0.0
        cal_ops: dict[str, float] = {}
        for fam in ("gemm", "attention", "norm", "rope", "moe", "kv_cache", "other"):
            factor = multipliers.get(fam, 1.0)
            compute = cal.beta_compute * op_c_share.get(fam, 0.0) * factor
            memory = cal.beta_memory * op_m_share.get(fam, 0.0) * factor
            cal_compute_ms += compute
            cal_memory_ms += memory
            cal_ops[fam] = compute + memory
        cal_ops["comm"] = cal.beta_comm * raw["comm_ms"] * multipliers.get("comm", 1.0)
        cal_comm_ms = cal_ops["comm"]
        cuda_graph_hit = bool(raw["cuda_graph_hit"])
        per_launch_ms = cal.kernel_overhead_ms(*hw.launch_cost(1, cuda_graph_hit))
        launch_ms = raw["total_kernels"] * per_launch_ms
        device_ms = cal_compute_ms + cal_memory_ms + cal_comm_ms
        cal_overhead_ms = cal.iteration_ms(device_ms, launch_ms, cuda_graph_hit) - device_ms
        total_flops = raw["total_flops"]
        total_bytes = raw["total_bytes"]

        measured = self._measured_edits(step, raw, overlay) if overlay else None
        if measured is not None:
            assert overlay is not None
            if side == "parent":
                measured = {k: -v for k, v in measured.items() if v < 0}
            elif side == "candidate":
                measured = {k: v for k, v in measured.items() if v > 0}
            counts = overlay.measured_edits()
            elements = sum(
                (abs(counts[k]) if side != "delta" else counts[k])
                * (self.model.intermediate_size if k == "split_silu" else self.model.hidden_size)
                for k in measured
                if k in ("clone", "copy_into", "split_silu", "split_norm")
            )
            total_bytes = max(
                0.0,
                total_bytes + 2 * raw["active_tokens"] * elements * self.activation_bytes * layers,
            )
            cal_overhead_ms = max(0.0, cal_overhead_ms + sum(measured.values()))
            overlay = None
        elif side == "parent":
            overlay = None

        if overlay is not None:
            layer_bytes, layer_flops = overlay.layer_cost(raw["active_tokens"])
            if layer_bytes != 0.0:
                delta_total_bytes = layer_bytes * layers
                delta_mem_ms = cal.beta_memory * (delta_total_bytes / raw["eff_hbm_bytes_ms"])
                cal_memory_ms = max(0.0, cal_memory_ms + delta_mem_ms)
                total_bytes = max(0.0, total_bytes + delta_total_bytes)
                target_fam = (
                    overlay.hotspot_family if overlay.hotspot_family in OP_FAMILIES else "other"
                )
                cal_ops[target_fam] = max(0.0, cal_ops[target_fam] + delta_mem_ms)

            if layer_flops != 0.0:
                delta_total_flops = layer_flops * layers
                delta_comp_ms = cal.beta_compute * (delta_total_flops / raw["eff_gemm_flops_ms"])
                cal_compute_ms = max(0.0, cal_compute_ms + delta_comp_ms)
                total_flops = max(0.0, total_flops + delta_total_flops)
                target_fam = (
                    overlay.hotspot_family if overlay.hotspot_family in OP_FAMILIES else "other"
                )
                cal_ops[target_fam] = max(0.0, cal_ops[target_fam] + delta_comp_ms)

            if overlay.delta_kernel_launches_per_layer != 0:
                delta_launch_ms = overlay.delta_kernel_launches_per_layer * layers * per_launch_ms
                cal_overhead_ms = max(0.0, cal_overhead_ms + delta_launch_ms)

            if overlay.delta_host_syncs_per_step != 0:
                syncs = overlay.delta_host_syncs_per_step
                if overlay.source == "graph_diff":
                    syncs *= layers
                sync_ms = syncs * hw.host_sync_penalty_us / 1000.0
                cal_overhead_ms = max(0.0, cal_overhead_ms + sync_ms)

            if overlay.delta_graph_breaks_per_step != 0:
                delta_gb_ms = (
                    float(overlay.delta_graph_breaks_per_step) * hw.graph_break_penalty_us
                ) / 1000.0
                cal_overhead_ms = max(0.0, cal_overhead_ms + delta_gb_ms)
                if overlay.delta_graph_breaks_per_step > 0 and cuda_graph_hit:
                    cuda_graph_hit = False

        total_overhead_ms = cal_overhead_ms
        total_ms = max(1e-4, cal_compute_ms + cal_memory_ms + cal_comm_ms + total_overhead_ms)
        parts = (
            ("compute", cal_compute_ms),
            ("memory_bandwidth", cal_memory_ms),
            ("communication", cal_comm_ms),
            ("launch_overhead", total_overhead_ms),
        )
        bottleneck = max(parts, key=lambda kv: kv[1])[0]

        return StepCostRow(
            phase=step.phase,
            lengths=step.with_explicit_lengths().lengths,
            prefix=step.prefix,
            prefill_tokens=step.prefill_tokens,
            prefill_prefixes=step.prefill_prefixes,
            decode_contexts=step.decode_contexts,
            ms=total_ms,
            bottleneck=bottleneck,
            calibration=cal.status,
            compute_ms=cal_compute_ms,
            memory_ms=cal_memory_ms,
            comm_ms=cal_comm_ms,
            overhead_ms=total_overhead_ms,
            total_flops=total_flops,
            total_bytes=total_bytes,
            kv_memory_gb=raw["kv_memory_gb"],
            weight_memory_gb=raw["weight_memory_gb"],
            op_breakdown_ms=cal_ops,
            cuda_graph_hit=cuda_graph_hit,
            measured_edits_ms=measured,
        )

    def predict_table(
        self,
        steps: Sequence[StepSpec],
        *,
        overlay: OpDeltaOverlay | None = None,
    ) -> list[StepCostRow]:
        return [self.predict_step(step, overlay=overlay) for step in steps]


def capacity_failure(
    parent: StepCostOracle, candidate: StepCostOracle, noise: float
) -> S1Report | None:
    """Check physical VRAM feasibility before assigning latency to a deployment pair."""
    if parent.hardware.sku == "generic" or candidate.hardware.sku == "generic":
        return None
    blocks = {
        "parent_kv_blocks": parent.kv_capacity_blocks(),
        "candidate_kv_blocks": candidate.kv_capacity_blocks(),
    }
    if blocks["parent_kv_blocks"] <= 0:
        return S1Report(
            status="inconclusive",
            reason="parent_vram_oom",
            noise=noise,
            calibration_status=parent.calibration.status,
            details=blocks,
        )
    if blocks["candidate_kv_blocks"] <= 0:
        return S1Report(
            advice="regression",
            tier="tier_a_cliff",
            reason="vram_oom_cliff",
            noise=noise,
            calibration_status=parent.calibration.status,
            details=blocks,
        )
    return None


def compare_deployments(
    parent: DeploymentSpec,
    candidate: DeploymentSpec,
    steps: Sequence[StepSpec],
    *,
    weights: Sequence[float] | None = None,
    calibration: CalibrationProfile | None = None,
    overlay: OpDeltaOverlay | None = None,
    noise: float = 0.03,
    custom_hw_path: Path | None = None,
    hf_config_path: Path | None = None,
) -> S1Report:
    """Compare parent vs candidate deployments across a weighted suite of inference steps."""
    parent_oracle = StepCostOracle(
        parent,
        calibration=calibration,
        custom_hw_path=custom_hw_path,
        hf_config_path=hf_config_path,
    )
    cand_oracle = StepCostOracle(
        candidate,
        calibration=calibration,
        custom_hw_path=custom_hw_path,
        hf_config_path=hf_config_path,
    )
    failure = capacity_failure(parent_oracle, cand_oracle, noise)
    if failure is not None:
        return failure
    return compare_oracle_steps(
        parent_oracle, cand_oracle, steps, weights=weights, overlay=overlay, noise=noise
    )


def compare_oracle_steps(
    parent_oracle: StepCostOracle,
    cand_oracle: StepCostOracle,
    steps: Sequence[StepSpec],
    *,
    weights: Sequence[float] | None,
    overlay: OpDeltaOverlay | None,
    noise: float,
    decode_pair=None,
    workload=None,
    deadline: float | None = None,
) -> S1Report:
    """Compare two capacity-checked oracles on the same weighted workload."""
    parent = parent_oracle.deployment
    candidate = cand_oracle.deployment
    t0 = time.perf_counter()
    if not steps:
        raise ValueError("steps must be non-empty")
    if weights is not None:
        if len(weights) != len(steps):
            raise ValueError(
                f"weights length ({len(weights)}) must match steps length ({len(steps)})"
            )
        if any(not math.isfinite(w) or w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("weights must be finite non-negative numbers with positive sum")
        step_weights = [float(w) for w in weights]
    else:
        step_weights = [1.0] * len(steps)

    def check_budget():
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError

    parent_rows, cand_rows = [], []
    for step in steps:
        check_budget()
        before, after = (
            decode_pair if decode_pair and step.phase == "decode" else (parent_oracle, cand_oracle)
        )
        incremental = (
            overlay
            and before.deployment == after.deployment
            and before.calibration.incremental_costs_us
        )
        parent_rows.append(
            before._predict_step(step, overlay, "parent")
            if incremental
            else before.predict_step(step)
        )
        check_budget()
        cand_rows.append(
            after._predict_step(step, overlay, "candidate")
            if incremental
            else after.predict_step(step, overlay=overlay)
        )
    check_budget()

    parent_kv_blocks = None if parent.sku == "generic" else parent_oracle.kv_capacity_blocks()
    cand_kv_blocks = None if candidate.sku == "generic" else cand_oracle.kv_capacity_blocks()

    total_weight = sum(step_weights)
    parent_ms = sum(w * r.ms for w, r in zip(step_weights, parent_rows)) / total_weight
    cand_ms = sum(w * r.ms for w, r in zip(step_weights, cand_rows)) / total_weight
    if workload:
        parent_ms = matrix_latency(workload, {s: r.ms for s, r in zip(steps, parent_rows)})
        cand_ms = matrix_latency(workload, {s: r.ms for s, r in zip(steps, cand_rows)})
    rel_change = (cand_ms - parent_ms) / parent_ms if parent_ms > 0.0 else None
    per_step_rel = [
        (c.ms - p.ms) / p.ms if p.ms > 0.0 else 0.0 for p, c in zip(parent_rows, cand_rows)
    ]

    cal = parent_oracle.calibration
    if cal.loo_mape is not None:
        uncertainty = max(noise, cal.loo_mape)
    elif cal.fit_mape is not None:
        uncertainty = max(noise, cal.fit_mape)
    else:
        uncertainty = 0.15

    has_config_diff = parent != candidate or (
        decode_pair and decode_pair[0].deployment != decode_pair[1].deployment
    )
    has_overlay = overlay is not None and overlay.source != "none"
    if has_config_diff and has_overlay:
        track = "hybrid"
    elif has_overlay:
        if overlay.source == "graph_diff":  # type: ignore[union-attr]
            track = "graph"
        elif overlay.source in ("compiler_audit", "kernel_launch"):  # type: ignore[union-attr]
            track = "kernel"
        else:
            track = "hybrid"
    else:
        track = "config"

    overlay_cliffs = overlay.cliff_reasons if overlay is not None else ()
    if overlay_cliffs:
        advice = "regression"
        tier = "tier_a_cliff"
        reason = f"tier_a_cliff:{','.join(overlay_cliffs)}"
    else:
        advice = classify_advice(rel_change, noise=noise)
        if advice != "unknown":
            tier = "tier_b_coarse"
            reason = "ok"
        else:
            tier = "tier_c_microarch" if has_overlay else "unclassified"
            reason = "within_noise_band"

    return S1Report(
        status="completed",
        advice=advice,
        tier=tier,
        track=track,
        reason=reason,
        parent_ms=parent_ms,
        candidate_ms=cand_ms,
        relative_change=rel_change,
        uncertainty=uncertainty,
        noise=noise,
        cpu_seconds=time.perf_counter() - t0,
        calibration_status=cal.status,
        details={
            "parent_table": [r.to_dict() for r in parent_rows],
            "candidate_table": [r.to_dict() for r in cand_rows],
            "per_step_relative_change": per_step_rel,
            "parent_kv_blocks": parent_kv_blocks,
            "candidate_kv_blocks": cand_kv_blocks,
            "parent_deployment": parent.to_dict(),
            "candidate_deployment": candidate.to_dict(),
            "overlay": overlay.to_dict() if overlay is not None else None,
        },
    )
