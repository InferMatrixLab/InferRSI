"""Round-0 empirical anchor calibrator and Kineto hotspot extractor.

Pure Python standard library only (zero numpy/scipy/torch dependencies).
Uses an exact active-set bounded NNLS solver with ridge regularization around the
physics prior (alpha_host_ms=0.0, beta_compute=1.0, beta_memory=1.0, beta_comm=1.0).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from ....records.profile_evidence import DecoderVersion
from .contracts import (
    AnchorSample,
    CalibrationProfile,
    StepSpec,
    is_nonnegative_finite,
    is_positive_finite,
)
from .step_oracle import OP_FAMILIES, StepCostOracle

_LOWER_BOUNDS: tuple[float, float, float, float] = (0.0, 0.1, 0.1, 0.1)
_PRIOR: tuple[float, float, float, float] = (0.0, 1.0, 1.0, 1.0)


def _solve_linear_system(mat: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Solve a small linear system using partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(mat[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val) < 1e-18:
            return None
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        inv_pivot = 1.0 / aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] *= inv_pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= factor * row_c[j]
    return [aug[i][n] for i in range(n)]


def _quad_objective(a: list[list[float]], b: list[float], theta: Sequence[float]) -> float:
    val = 0.0
    for p in range(4):
        row_sum = 0.0
        for q in range(4):
            row_sum += a[p][q] * theta[q]
        val += 0.5 * theta[p] * row_sum - b[p] * theta[p]
    return val


def _solve_bounded_ridge_nnls(
    rows: Sequence[tuple[float, float, float, float, float, float]],
    *,
    ridge: float,
) -> tuple[float, float, float, float]:
    """Fit (alpha_host_ms, beta_compute, beta_memory, beta_comm) via exact active-set NNLS.

    Each element of `rows` is `(c_ms, m_ms, k_ms, overhead_ms, observed_ms, weight)`.
    Minimizes relative-error weighted squared loss plus ridge penalty toward `_PRIOR`:
        sum_i w_norm_i * ((alpha + bc*c_i + bm*m_i + bk*k_i + o_i - obs_i) / obs_i)^2
        + lambda_0 * alpha^2 + ridge * ((bc - 1)^2 + (bm - 1)^2 + (bk - 1)^2)
    subject to alpha >= 0.0 and bc, bm, bk >= 0.1.

    Since there are 4 parameters and A is symmetric positive definite, enumerating all
    2^4 = 16 active-bound subsets solves the constrained QP to exact global optimality.
    """
    n = len(rows)
    w_total = sum(r[5] for r in rows)
    min_obs = min(r[4] for r in rows)

    # Scale alpha ridge inversely with min_obs^2 so regularization stays scale-invariant;
    # for single-anchor calibration, prefer multiplicative beta adjustment over additive alpha.
    alpha_ridge_mult = 10.0 if n == 1 else 1.0
    lambdas = (
        (alpha_ridge_mult * ridge) / max(1e-6, min_obs * min_obs),
        ridge,
        ridge,
        ridge,
    )

    # Build 4x4 normal equations A * theta = b
    a = [[0.0] * 4 for _ in range(4)]
    b = [0.0] * 4

    for c_ms, m_ms, k_ms, o_ms, obs_ms, weight in rows:
        w_rel = (weight / w_total) / (obs_ms * obs_ms)
        feats = (1.0, c_ms, m_ms, k_ms)
        target = obs_ms - o_ms
        for p in range(4):
            fp = feats[p]
            b[p] += w_rel * fp * target
            for q in range(4):
                a[p][q] += w_rel * fp * feats[q]

    for p in range(4):
        lam = max(1e-12, lambdas[p])
        a[p][p] += lam
        b[p] += lam * _PRIOR[p]

    best_theta: tuple[float, float, float, float] | None = None
    best_obj = math.inf

    for mask in range(16):
        active = [p for p in range(4) if (mask >> p) & 1]
        free = [p for p in range(4) if not ((mask >> p) & 1)]

        cand = [0.0] * 4
        for p in active:
            cand[p] = _LOWER_BOUNDS[p]

        if free:
            sub_a = [[a[p][q] for q in free] for p in free]
            sub_b = [b[p] - sum(a[p][q] * _LOWER_BOUNDS[q] for q in active) for p in free]
            sol = _solve_linear_system(sub_a, sub_b)
            if sol is None:
                continue
            feasible = True
            for idx, p in enumerate(free):
                val = sol[idx]
                if not math.isfinite(val) or val < _LOWER_BOUNDS[p] - 1e-11:
                    feasible = False
                    break
                cand[p] = max(_LOWER_BOUNDS[p], val)
            if not feasible:
                continue

        obj = _quad_objective(a, b, cand)
        if obj < best_obj:
            best_obj = obj
            best_theta = (cand[0], cand[1], cand[2], cand[3])

    if best_theta is None:
        return _PRIOR
    return best_theta


def _normalize_hotspot_shares(shares: dict[str, float] | None) -> dict[str, float]:
    if not shares:
        return {}
    cleaned: dict[str, float] = {}
    total = 0.0
    for fam in OP_FAMILIES:
        val = float(shares.get(fam, 0.0))
        if math.isfinite(val) and val > 0.0:
            cleaned[fam] = val
            total += val
        else:
            cleaned[fam] = 0.0
    if total <= 0.0:
        return {fam: 0.0 for fam in OP_FAMILIES}
    return {fam: cleaned[fam] / total for fam in OP_FAMILIES}


def _predict_with_floor(
    theta: tuple[float, float, float, float],
    row: tuple[float, float, float, float, float, float],
    *,
    cuda_graph_hit: bool,
    eager_floor_ms: float,
) -> float:
    alpha, bc, bm, bk = theta
    c_ms, m_ms, k_ms, o_ms, _, _ = row
    device_ms = bc * c_ms + bm * m_ms + bk * k_ms
    overhead_ms = o_ms
    if not cuda_graph_hit and eager_floor_ms > 0.0:
        overhead_ms = max(overhead_ms, eager_floor_ms - alpha - device_ms)
    return max(1e-4, alpha + device_ms + overhead_ms)


def _weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    pairs = sorted(zip(values, weights), key=lambda kv: kv[0])
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return pairs[len(pairs) // 2][0]
    acc = 0.0
    half = 0.5 * total
    for val, w in pairs:
        acc += w
        if acc >= half:
            return val
    return pairs[-1][0]


def fit_calibration(
    oracle: StepCostOracle,
    anchors: Sequence[AnchorSample],
    *,
    components: Sequence[dict[str, Any]] | None = None,
    launch_overhead_us: float | None = None,
    ridge: float = 1e-4,
    hotspot_shares: dict[str, float] | None = None,
    auto_eager_floor: bool = True,
    eager_floor_max_tokens: int = 512,
    incremental_costs_us: dict[str, list[dict[str, float]]] | None = None,
    incremental_target: dict[str, Any] | None = None,
) -> CalibrationProfile:
    """Fit empirical calibration parameters from measured GPU anchor points.

    When ``auto_eager_floor`` is enabled and anchors span both a short-prefill
    host-dispatch plateau (<= ``eager_floor_max_tokens``) and longer device-bound
    shapes, automatically compares a linear fit against an eager-floor + NNLS fit
    using leave-one-out MAPE and keeps the better-generalizing profile.
    """
    if not anchors:
        raise ValueError("At least one AnchorSample is required for calibration")
    if components is not None and len(components) != len(anchors):
        raise ValueError("Every measured anchor needs matching deployment components")
    if not is_nonnegative_finite(ridge):
        raise ValueError(f"ridge must be finite and >= 0, got {ridge!r}")

    # Extract raw uncalibrated components via an uncalibrated view of the oracle's physics
    rows: list[tuple[float, float, float, float, float, float]] = []
    meta: list[tuple[bool, bool]] = []  # (is_short_eager_prefill, cuda_graph_hit)
    for idx, anchor in enumerate(anchors):
        if not is_positive_finite(anchor.observed_ms):
            raise ValueError(
                f"Anchor[{idx}].observed_ms must be positive finite, got {anchor.observed_ms!r}"
            )
        if not is_positive_finite(anchor.weight):
            raise ValueError(f"Anchor[{idx}].weight must be positive finite, got {anchor.weight!r}")
        comp = (
            components[idx]
            if components is not None
            else oracle.predict_step_components(anchor.step)
        )
        overhead = float(comp["overhead_ms"])
        if launch_overhead_us is not None:
            eager_us = oracle.hardware.launch_overhead_eager_us
            overhead *= launch_overhead_us / max(0.1, eager_us)
        rows.append(
            (
                float(comp["compute_ms"]),
                float(comp["memory_ms"]),
                float(comp["comm_ms"]),
                overhead,
                float(anchor.observed_ms),
                float(anchor.weight),
            )
        )
        cg_hit = bool(comp["cuda_graph_hit"])
        is_short_prefill = (
            anchor.step.phase == "prefill"
            and not cg_hit
            and int(comp["active_tokens"]) <= eager_floor_max_tokens
        )
        meta.append((is_short_prefill, cg_hit))

    theta = _solve_bounded_ridge_nnls(rows, ridge=float(ridge))

    # Hold out an entire shape, including repeats from previous rounds.
    groups: dict[StepSpec, list[int]] = {}
    for i, anchor in enumerate(anchors):
        groups.setdefault(anchor.step, []).append(i)
    total_weight = sum(row[5] for row in rows)

    def fit(indices, floor):
        short = [i for i in indices if meta[i][0]] if floor else []
        rest = [i for i in indices if not (floor and meta[i][0])]
        plateau = (
            _weighted_median([rows[i][4] for i in short], [rows[i][5] for i in short])
            if short
            else 0.0
        )
        return _solve_bounded_ridge_nnls([rows[i] for i in rest], ridge=float(ridge)), plateau

    def error(params, indices):
        coefs, plateau = params
        return (
            sum(
                rows[i][5]
                * abs(
                    _predict_with_floor(
                        coefs, rows[i], cuda_graph_hit=meta[i][1], eager_floor_ms=plateau
                    )
                    - rows[i][4]
                )
                / rows[i][4]
                for i in indices
            )
            / total_weight
        )

    def cross_validate(floor):
        return sum(
            error(fit([j for j in range(len(rows)) if j not in held], floor), held)
            for held in groups.values()
        )

    eager_floor_ms = 0.0
    loo_mape = cross_validate(False) if len(groups) >= 3 else None
    short_count = sum(meta[indices[0]][0] for indices in groups.values())
    if auto_eager_floor and short_count >= 2 and len(groups) - short_count >= 2:
        floor_error = cross_validate(True)
        if floor_error < loo_mape * 0.95:
            theta, eager_floor_ms = fit(range(len(rows)), True)
            loo_mape = floor_error
    fit_mape = error((theta, eager_floor_ms), range(len(rows)))

    norm_hotspots = _normalize_hotspot_shares(hotspot_shares)

    return CalibrationProfile(
        alpha_host_ms=theta[0],
        beta_compute=theta[1],
        beta_memory=theta[2],
        beta_comm=theta[3],
        launch_overhead_us=launch_overhead_us,
        status="baseline_anchored",
        anchor_count=len(anchors),
        loo_mape=loo_mape,
        fit_mape=fit_mape,
        hotspot_shares=norm_hotspots,
        eager_baseline_floor_ms=eager_floor_ms,
        incremental_costs_us=dict(incremental_costs_us or {}),
        incremental_target=dict(incremental_target or {}),
    )


def reanchor_calibration(
    oracle: StepCostOracle,
    anchors: Sequence[AnchorSample],
    *,
    components: Sequence[dict[str, Any]] | None = None,
    prior_profile: CalibrationProfile | None = None,
    ridge: float = 1e-4,
    hotspot_shares: dict[str, float] | None = None,
    hotspot_blend: float = 0.65,
    auto_eager_floor: bool = True,
) -> CalibrationProfile:
    """Re-fit calibration profile online from weighted anchors, preserving compatible metadata."""
    merged_hotspots: dict[str, float] | None = None
    if hotspot_shares and prior_profile and prior_profile.hotspot_shares:
        norm_new = _normalize_hotspot_shares(hotspot_shares)
        norm_old = _normalize_hotspot_shares(prior_profile.hotspot_shares)
        alpha = max(0.0, min(1.0, float(hotspot_blend)))
        merged_hotspots = {
            fam: alpha * norm_new.get(fam, 0.0) + (1.0 - alpha) * norm_old.get(fam, 0.0)
            for fam in OP_FAMILIES
        }
    elif hotspot_shares:
        merged_hotspots = hotspot_shares
    elif prior_profile is not None and prior_profile.hotspot_shares:
        merged_hotspots = dict(prior_profile.hotspot_shares)

    inc_costs = (
        dict(prior_profile.incremental_costs_us)
        if prior_profile is not None and prior_profile.incremental_costs_us
        else None
    )
    inc_target = (
        dict(prior_profile.incremental_target)
        if prior_profile is not None and prior_profile.incremental_target
        else None
    )
    return fit_calibration(
        oracle,
        anchors,
        components=components,
        launch_overhead_us=prior_profile.launch_overhead_us if prior_profile else None,
        ridge=ridge,
        hotspot_shares=merged_hotspots,
        auto_eager_floor=auto_eager_floor,
        incremental_costs_us=inc_costs,
        incremental_target=inc_target,
    )


_OP_FAMILY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "comm",
        (
            "nccl",
            "hccl",
            "allreduce",
            "all_reduce",
            "allgather",
            "all_gather",
            "reducescatter",
            "reduce_scatter",
            "alltoall",
            "all_to_all",
            "custom_ar",
            "cross_device_reduce",
            "c10d",
            "sendrecv",
            "p2p",
        ),
    ),
    (
        "moe",
        (
            "fused_moe",
            "moe_align",
            "moe_sum",
            "moe_kernel",
            "topk_softmax",
            "grouped_gemm",
            "grouped_mm",
            "expert",
            "moe",
        ),
    ),
    (
        "kv_cache",
        (
            "reshape_and_cache",
            "concat_and_cache",
            "kv_cache",
            "paged_cache",
            "copy_blocks",
            "swap_blocks",
            "cache_ops",
            "store_kv",
        ),
    ),
    (
        "attention",
        (
            "flash_attn",
            "flashattn",
            "flash_fwd",
            "flashinfer",
            "paged_attention",
            "fmha",
            "sdpa",
            "scaled_dot_product",
            "attention",
            "xformers",
            "mla_decode",
            "triton_attn",
        ),
    ),
    (
        "rope",
        (
            "rotary",
            "rope",
            "pos_emb",
        ),
    ),
    (
        "norm",
        (
            "rms_norm",
            "rmsnorm",
            "fused_add_rms",
            "layer_norm",
            "layernorm",
            "group_norm",
        ),
    ),
    (
        "gemm",
        (
            "gemm",
            "cublas",
            "cutlass",
            "nvjet",
            "xmma",
            "wgmma",
            "hmma",
            "gmma",
            "marlin",
            "awq",
            "gptq",
            "scaled_mm",
            "int8_mm",
            "fp8_mm",
            "aten::mm",
            "aten::addmm",
            "aten::bmm",
            "aten::matmul",
            "aten::linear",
            "matmul",
            "sgemm",
            "hgemm",
            "splitk",
            "linear",
        ),
    ),
)

_TIME_KEYS: tuple[str, ...] = (
    "self_us",
    "self_device_time_total",
    "self_cuda_time_total",
    "self_device_time_us",
    "self_cuda_time_us",
    "device_time_us",
    "cuda_time_us",
    "self_device_time_ms",
    "self_cuda_time_ms",
    "device_time_ms",
    "cuda_time_ms",
    "duration_us",
    "total_us",
    "dur",
    "time_us",
    "time_ms",
    "ms",
    "share",
    "ratio",
    "pct",
    "percent",
)


def _classify_op_name(name: str) -> str:
    low = name.casefold()
    for family, keywords in _OP_FAMILY_PATTERNS:
        for kw in keywords:
            if kw in low:
                return family
    return "other"


def _extract_entry_weight(entry: dict[str, Any]) -> float:
    for key in _TIME_KEYS:
        val = entry.get(key)
        if (
            isinstance(val, (int, float))
            and not isinstance(val, bool)
            and math.isfinite(val)
            and val > 0.0
        ):
            return float(val)
    return 0.0


def decode_kineto_hotspots(raw: bytes | dict[str, Any], version: str) -> dict[str, float] | None:
    """Pool exclusive device time across all workers and normalize once per capture."""
    from ....profiler.decoders.archive import kineto_device_times

    times = kineto_device_times(raw, version, _classify_op_name)
    return _normalize_hotspot_shares(times) if any(times.values()) else None


def extract_kineto_hotspots(kineto_summary: dict[str, Any]) -> dict[str, float]:
    """Read a raw Kineto trace, a complete device summary, or explicit family weights."""
    buckets: dict[str, float] = {fam: 0.0 for fam in OP_FAMILIES}
    if not isinstance(kineto_summary, dict):
        return buckets

    # Unwrap optional nesting (e.g. {"summary": {...}} or {"kineto": {...}})
    root = kineto_summary
    for wrapper_key in ("summary", "kineto", "profile"):
        nested = root.get(wrapper_key)
        if isinstance(nested, dict) and any(
            k in nested
            for k in (
                "traceEvents",
                "traces",
                "top_operators",
                "device_operators",
                "device_activity",
                "operators",
                "kernels",
            )
        ):
            root = nested
            break

    if "traceEvents" in root:
        try:
            return decode_kineto_hotspots(root, DecoderVersion.KINETO_SUMMARY) or buckets
        except (TypeError, ValueError):
            return buckets

    # A truncated report cannot identify the family composition of the missing tail.
    if "traces" in root or "coverage" in root or "decoder_version" in root:
        operators = []
        for trace in root.get("traces", [{"summary": root}]):
            summary = trace.get("summary", {})
            coverage = summary.get("coverage", {})
            if (
                coverage.get("operator_lanes_complete") is not True
                or coverage.get("omitted_operator_groups") != 0
            ):
                return buckets
            rows = summary.get("operators", [])
            operators.extend(op for op in rows if op.get("kind") == "device")
        root = {"operators": operators}

    entries: list[dict[str, Any]] = []
    for list_key in (
        "top_operators",
        "device_operators",
        "device_activity",
        "top_kernels",
        "kernels",
        "operators",
        "events",
    ):
        cand = root.get(list_key)
        if isinstance(cand, list) and cand:
            entries = [e for e in cand if isinstance(e, dict)]
            break

    if entries:
        for entry in entries:
            if entry.get("kind", "device") != "device":
                continue
            cat = str(entry.get("cat", "")).casefold()
            if cat and cat not in ("kernel", "communication"):
                continue
            name = str(
                entry.get("name")
                or entry.get("op_name")
                or entry.get("op")
                or entry.get("kernel_name")
                or entry.get("kernel")
                or ""
            ).strip()
            if not name:
                continue
            weight = _extract_entry_weight(entry)
            if weight <= 0.0:
                continue
            fam = _classify_op_name(name)
            buckets[fam] += weight
    else:
        # Fallback: direct dict mapping operator/family names -> numeric durations or shares
        for key, val in root.items():
            if (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and val > 0.0
            ):
                key_low = str(key).casefold()
                fam = key_low if key_low in buckets else _classify_op_name(key_low)
                buckets[fam] += float(val)

    return _normalize_hotspot_shares(buckets)
