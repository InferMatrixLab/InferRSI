import ctypes
import hashlib
import math
import pickle
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from ..artifacts import sha256


class _TensorTooLargeError(ValueError):
    pass


_LOAD_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    KeyError,
    TypeError,
    RuntimeError,
    pickle.PickleError,
    zipfile.BadZipFile,
)

METRICS = ("max_abs", "eta_fro", "p999_abs", "signed_bias", "norm_ratio")
METRICS_VERSION = "inferrsi-numerical-ruler-v1"
NAN_POLICIES = ("forbid", "propagate")
SUPPORTED_DTYPES = (
    "float64",
    "float32",
    "bfloat16",
    "float16",
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
)
_INF_CAPABLE_DTYPES = frozenset({
    "float64",
    "float32",
    "bfloat16",
    "float16",
    "float8_e5m2",
})
_FP8_SATURATE_DTYPES = frozenset({
    "float8_e4m3fn",
    "float8_e5m2",
    "float8_e4m3fnuz",
    "float8_e5m2fnuz",
})
_ROUND_GRIDS: dict[str, tuple] = {}
_MANTISSA_BITS = {
    "float64": 52,
    "float32": 23,
    "float16": 10,
    "bfloat16": 7,
    "float8_e4m3fn": 3,
    "float8_e4m3fnuz": 3,
    "float8_e5m2": 2,
    "float8_e5m2fnuz": 2,
}
_QUANTILE_SUBSAMPLE_LIMIT = 1 << 22
MAX_TENSOR_BYTES = 64 << 20
_TINY = 1e-300

DEFINITIONS = {
    "ruler": "high-precision strict evaluation of the target operator on identical inputs",
    "precision_ref": "trusted reference implementation operating at the contracted precision class",
    "writeback_floor": (
        "error of the ruler rounded once to the declared output dtype; signed_bias and "
        "norm_ratio include bias_sigma standard deviations of independent rounding noise"
    ),
    "bar": "per metric, multipliers[m] * metric(precision_ref, ruler) + writeback_floor[m]",
    "budget_ratio": (
        "candidate error divided by bar on active finite positions; a value above 1.0 "
        "exceeds the frozen per-sample bar"
    ),
    "max_abs": "maximum absolute error |candidate - ruler| over active finite elements",
    "eta_fro": (
        "scale-normalized Frobenius error ||candidate - ruler||_2 / max(||scale||_2, 1e-300)"
    ),
    "p999_abs": (
        "99.9th percentile of |candidate - ruler| over active finite elements (exact up to "
        "2^22 elements; rank-uniform subsample of 2^22 sorted magnitudes above that)"
    ),
    "signed_bias": "magnitude of the mean signed error |sum(candidate - ruler)| / N",
    "norm_ratio": "relative L2 norm collapse or inflation |1 - ||candidate||_2 / ||ruler||_2|",
    "aggregate": "median of each metric's budget_ratio over the complete measured sample set",
}
SCOPE = (
    "active elements of matched tensor triples (ruler, precision_ref, candidate) and optional "
    "power-of-two metamorphic pairs; does not establish kernel timing, stream synchronization, "
    "or end-to-end serving quality"
)


def _real(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _positive_real(value) -> bool:
    return _real(value) and float(value) > 0.0


def _is_power_of_two(value) -> bool:
    if not _positive_real(value):
        return False
    mantissa, _ = math.frexp(float(value))
    return mantissa == 0.5


def _frozen_multipliers(multipliers) -> Mapping:
    if not isinstance(multipliers, Mapping) or set(multipliers) != set(METRICS):
        raise ValueError(f"multipliers must give factors for exactly {', '.join(METRICS)}")
    for metric, factor in multipliers.items():
        if not _positive_real(factor):
            raise ValueError(f"multipliers[{metric}] must be a finite positive number")
    return MappingProxyType({metric: float(multipliers[metric]) for metric in METRICS})


def _check_control(control, owner) -> None:
    if not isinstance(control, Mapping) or any(
        not isinstance(key, str)
        or not (value is None or isinstance(value, (str, bool)) or _real(value))
        for key, value in control.items()
    ):
        raise ValueError(
            f"{owner} needs a mapping of string, boolean, null or finite number control values"
        )


def _canonical_dtype_name(dtype_obj) -> str | None:
    text = str(dtype_obj).removeprefix("torch.")
    return text if text in SUPPORTED_DTYPES else None


def _torch_dtype(torch, name: str):
    dt = getattr(torch, name, None)
    if dt is None:
        raise ValueError(f"Installed PyTorch build does not support dtype {name!r}")
    return dt


@dataclass(frozen=True)
class TensorContract:
    dtype: str
    shape: tuple[int, ...] | None = None
    ndim: int | None = None
    nan_policy: str = "forbid"

    def __post_init__(self):
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"dtype must be one of {', '.join(SUPPORTED_DTYPES)}")
        if self.nan_policy not in NAN_POLICIES:
            raise ValueError(f"nan_policy must be one of {', '.join(NAN_POLICIES)}")
        if self.shape is None and self.ndim is None:
            raise ValueError("TensorContract requires shape, ndim, or both")
        if self.shape is not None:
            if not isinstance(self.shape, (tuple, list)) or not self.shape:
                raise ValueError("shape must be a nonempty sequence of positive integers")
            if any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in self.shape):
                raise ValueError("shape dimensions must be positive integers")
            object.__setattr__(self, "shape", tuple(self.shape))
        if self.ndim is not None:
            if isinstance(self.ndim, bool) or not isinstance(self.ndim, int) or self.ndim <= 0:
                raise ValueError("ndim must be a positive integer")
            if self.shape is not None and len(self.shape) != self.ndim:
                raise ValueError("shape length must match ndim")
        elif self.shape is not None:
            object.__setattr__(self, "ndim", len(self.shape))

    def record(self) -> dict:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape) if self.shape is not None else None,
            "ndim": self.ndim,
            "nan_policy": self.nan_policy,
        }


@dataclass(frozen=True)
class MetamorphicRule:
    name: str
    output_factor: float
    max_ulps: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MetamorphicRule requires a nonempty name")
        if not _is_power_of_two(self.output_factor):
            raise ValueError(
                "output_factor must be a positive power of two for exact exponent shift"
            )
        if (
            isinstance(self.max_ulps, bool)
            or not isinstance(self.max_ulps, int)
            or self.max_ulps < 0
        ):
            raise ValueError("max_ulps must be a nonnegative integer")
        object.__setattr__(self, "output_factor", float(self.output_factor))

    def record(self) -> dict:
        return {
            "name": self.name,
            "output_factor": self.output_factor,
            "max_ulps": self.max_ulps,
        }


@dataclass(frozen=True)
class NumericalRulerGate:
    matched_controls: tuple
    multipliers: Mapping
    bias_sigma: float
    aggregate_budget_limit: float
    metamorphic_rules: tuple = ()

    def __post_init__(self):
        fields = self.matched_controls
        if (
            not isinstance(fields, tuple)
            or not fields
            or any(not isinstance(f, str) or not f.strip() for f in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("matched_controls must be a nonempty tuple of distinct field names")
        object.__setattr__(self, "multipliers", _frozen_multipliers(self.multipliers))
        if not _positive_real(self.bias_sigma):
            raise ValueError("bias_sigma must be a finite positive number")
        if not _positive_real(self.aggregate_budget_limit):
            raise ValueError("aggregate_budget_limit must be a finite positive number")
        object.__setattr__(self, "bias_sigma", float(self.bias_sigma))
        object.__setattr__(self, "aggregate_budget_limit", float(self.aggregate_budget_limit))
        if not isinstance(self.metamorphic_rules, (tuple, list)) or any(
            not isinstance(r, MetamorphicRule) for r in self.metamorphic_rules
        ):
            raise ValueError("metamorphic_rules must be a sequence of MetamorphicRule instances")
        rules = tuple(self.metamorphic_rules)
        if len({r.name for r in rules}) != len(rules):
            raise ValueError("metamorphic_rules names must be distinct")
        object.__setattr__(self, "metamorphic_rules", rules)

    def record(self) -> dict:
        return {
            "matched_controls": list(self.matched_controls),
            "multipliers": dict(self.multipliers),
            "bias_sigma": self.bias_sigma,
            "aggregate_budget_limit": self.aggregate_budget_limit,
            "metamorphic_rules": [rule.record() for rule in self.metamorphic_rules],
        }


def _check_step_rel_path(rel_name: object, owner: str) -> str:
    if (
        not isinstance(rel_name, str)
        or not rel_name
        or "\x00" in rel_name
        or "\\" in rel_name
        or rel_name.startswith("/")
    ):
        raise ValueError(f"Invalid step-relative evidence path in {owner}: {rel_name!r}")
    parts = PurePosixPath(rel_name).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid step-relative evidence path in {owner}: {rel_name!r}")
    return rel_name


@dataclass(frozen=True, eq=False)
class TensorArtifact:
    tensor: object
    control: Mapping
    sha256: str | None = None
    valid_tokens: int | None = None
    padding_dim: int = 0
    retained_path: str | None = None
    key: str | None = None

    def __post_init__(self):
        dtype_name = _canonical_dtype_name(getattr(self.tensor, "dtype", None))
        shape = getattr(self.tensor, "shape", None)
        if dtype_name is None or shape is None or len(shape) == 0:
            raise ValueError(
                "TensorArtifact requires a non-scalar tensor with a supported floating-point dtype"
            )
        if any(int(dim) <= 0 for dim in shape):
            raise ValueError("TensorArtifact dimensions must be positive")
        if isinstance(self.padding_dim, bool) or not isinstance(self.padding_dim, int):
            raise ValueError("padding_dim must be an integer")
        if not 0 <= self.padding_dim < len(shape):
            raise ValueError("padding_dim is out of range for tensor rank")
        if self.valid_tokens is not None:
            if (
                isinstance(self.valid_tokens, bool)
                or not isinstance(self.valid_tokens, int)
                or not 0 <= self.valid_tokens <= int(shape[self.padding_dim])
            ):
                raise ValueError("valid_tokens must be an integer within shape[padding_dim]")
        if self.retained_path is not None:
            _check_step_rel_path(self.retained_path, "TensorArtifact.retained_path")
        if self.key is not None and (not isinstance(self.key, str) or not self.key):
            raise ValueError("TensorArtifact key must be None or a nonempty string")
        if self.sha256 is None:
            cpu_t = self.tensor.detach().cpu().contiguous()
            raw = ctypes.string_at(cpu_t.data_ptr(), int(cpu_t.numel()) * int(cpu_t.element_size()))
            header = f"{dtype_name}:{tuple(int(d) for d in shape)}:".encode("utf-8")
            object.__setattr__(self, "sha256", hashlib.sha256(header + raw).hexdigest())
        else:
            _check_digest(self.sha256, "TensorArtifact", required=True)
        _check_control(self.control, "TensorArtifact")
        object.__setattr__(self, "control", MappingProxyType(dict(self.control)))

    @property
    def dtype_name(self) -> str:
        name = _canonical_dtype_name(self.tensor.dtype)
        assert name is not None
        return name

    @property
    def shape_tuple(self) -> tuple[int, ...]:
        return tuple(int(dim) for dim in self.tensor.shape)


def load_tensor(
    path,
    control: dict,
    *,
    key: str | None = None,
    valid_tokens: int | None = None,
    padding_dim: int = 0,
    retained_path: str | None = None,
    max_bytes: int = MAX_TENSOR_BYTES,
) -> TensorArtifact:
    import torch

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Tensor path must not be a symbolic link")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError("Tensor artifact is empty")
    if size > max_bytes:
        raise _TensorTooLargeError(
            f"Tensor artifact size {size} exceeds max_bytes ({max_bytes})"
        )
    digest = sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if key is not None:
        if not isinstance(payload, Mapping) or key not in payload:
            raise KeyError(f"Tensor archive lacks requested key {key!r}")
        payload = payload[key]
    if not isinstance(payload, torch.Tensor):
        raise ValueError("Loaded object is not a torch.Tensor")
    return TensorArtifact(
        payload.detach().cpu(),
        control,
        sha256=digest,
        valid_tokens=valid_tokens,
        padding_dim=padding_dim,
        retained_path=retained_path,
        key=key,
    )


def _artifact_meta(artifact: TensorArtifact) -> dict:
    return {
        "sha256": artifact.sha256,
        "dtype": artifact.dtype_name,
        "shape": list(artifact.shape_tuple),
        "valid_tokens": artifact.valid_tokens,
        "padding_dim": artifact.padding_dim if artifact.valid_tokens is not None else None,
        "retained_path": artifact.retained_path,
        "key": artifact.key,
    }


def _candidate_contract_errors(artifact: TensorArtifact, contract: TensorContract) -> list[str]:
    errors = []
    if artifact.dtype_name != contract.dtype:
        errors.append(f"dtype {artifact.dtype_name} != {contract.dtype}")
    if contract.shape is not None and artifact.shape_tuple != contract.shape:
        errors.append(f"shape {list(artifact.shape_tuple)} != {list(contract.shape)}")
    elif contract.ndim is not None and len(artifact.shape_tuple) != contract.ndim:
        errors.append(f"ndim {len(artifact.shape_tuple)} != {contract.ndim}")
    return errors


def _reference_contract_errors(
    artifact: TensorArtifact,
    role: str,
    candidate_shape: tuple[int, ...],
    contract: TensorContract,
    candidate_slice: tuple[int | None, int],
) -> list[str]:
    errors = []
    if artifact.shape_tuple != candidate_shape:
        errors.append(f"{role}_shape {list(artifact.shape_tuple)} != {list(candidate_shape)}")
    if role == "precision_ref" and artifact.dtype_name != contract.dtype:
        errors.append(f"precision_ref_dtype {artifact.dtype_name} != {contract.dtype}")
    if role == "ruler" and _MANTISSA_BITS[artifact.dtype_name] < _MANTISSA_BITS[contract.dtype]:
        errors.append(
            f"ruler_dtype {artifact.dtype_name} is narrower than contract {contract.dtype}"
        )
    ref_slice = (
        artifact.valid_tokens,
        artifact.padding_dim if artifact.valid_tokens is not None else 0,
    )
    if ref_slice != candidate_slice:
        errors.append(f"{role}_active_slice_mismatch")
    return errors


def _active_flat64(torch, artifact: TensorArtifact):
    tensor = artifact.tensor.detach().cpu()
    if artifact.valid_tokens is not None:
        tensor = tensor.narrow(artifact.padding_dim, 0, artifact.valid_tokens)
    return tensor.to(dtype=torch.float64).reshape(-1)


def _round_grid(torch, dtype_name: str):
    cached = _ROUND_GRIDS.get(dtype_name)
    if cached is not None:
        return cached
    dt = _torch_dtype(torch, dtype_name)
    if dt.itemsize == 1:
        codes = torch.arange(256, dtype=torch.uint8)
        vals = codes.view(dt).to(torch.float64)
        codes_i = codes.to(torch.int32)
    else:
        codes = torch.arange(-32768, 32768, dtype=torch.int16)
        vals = codes.view(dt).to(torch.float64)
        codes_i = codes.to(torch.int32) & 0xFFFF
    keep = torch.isfinite(vals) & ((vals != 0.0) | (codes_i == 0))
    vals_f = vals[keep]
    even_f = (codes_i[keep] & 1) == 0
    order = torch.argsort(vals_f)
    grid = vals_f[order].contiguous()
    even = even_f[order].contiguous()
    overflow = float(grid[-1]) + 0.5 * (float(grid[-1]) - float(grid[-2]))
    entry = (grid, even, overflow)
    _ROUND_GRIDS[dtype_name] = entry
    return entry


def _round_to_dtype(torch, values64, dtype_name: str):
    if dtype_name == "float64":
        return values64.to(torch.float64)
    if dtype_name == "float32":
        return values64.to(torch.float32).to(torch.float64)
    grid, even, overflow = _round_grid(torch, dtype_name)
    max_val = float(grid[-1])
    clipped = values64.clamp(-max_val, max_val)
    hi = torch.searchsorted(grid, clipped).clamp(0, grid.numel() - 1)
    lo = (hi - 1).clamp_min(0)
    a, b = grid[lo], grid[hi]
    mid = 0.5 * (a + b)
    tie_pick = torch.where(even[hi], b, a)
    out = torch.where(clipped < mid, a, torch.where(clipped > mid, b, tie_pick))
    if dtype_name not in _FP8_SATURATE_DTYPES:
        out = torch.where(values64 >= overflow, float("inf"), out)
        out = torch.where(values64 <= -overflow, float("-inf"), out)
    return torch.where(torch.isnan(values64), values64, out)


def _quantile_abs(torch, errors64, q: float) -> float:
    magnitudes = errors64.abs().reshape(-1)
    if magnitudes.numel() == 0:
        return 0.0
    if magnitudes.numel() > _QUANTILE_SUBSAMPLE_LIMIT:
        last = magnitudes.numel() - 1
        steps = _QUANTILE_SUBSAMPLE_LIMIT - 1
        idx = (torch.arange(_QUANTILE_SUBSAMPLE_LIMIT, dtype=torch.int64) * last) // steps
        magnitudes = magnitudes.sort().values[idx]
    return float(torch.quantile(magnitudes, q))


def _eta_fro(torch, err64, scale64) -> float:
    if err64.numel() == 0:
        return 0.0
    e_peak = float(err64.abs().max())
    if e_peak == 0.0:
        return 0.0
    if not math.isfinite(e_peak):
        return float("inf")
    s_peak = float(scale64.abs().max()) if scale64.numel() else 0.0
    if not math.isfinite(s_peak):
        return float("inf")
    u_e = float(torch.linalg.vector_norm(err64 / e_peak))
    if s_peak == 0.0:
        return (e_peak / _TINY) * u_e if e_peak >= _TINY else (e_peak * u_e) / _TINY
    u_s = float(torch.linalg.vector_norm(scale64 / s_peak))
    if s_peak <= _TINY and s_peak * u_s <= _TINY:
        return (e_peak / _TINY) * u_e if e_peak >= _TINY else (e_peak * u_e) / _TINY
    q = u_e / u_s
    if q <= 1.0:
        return (e_peak * q) / s_peak
    ratio_peaks = e_peak / s_peak
    return ratio_peaks * q if math.isfinite(ratio_peaks) else e_peak * (q / s_peak)


def _fsum_tensor(vec64) -> float:
    count = int(vec64.numel())
    if count == 0:
        return 0.0
    contig = vec64.contiguous()
    buf = (ctypes.c_double * count).from_address(contig.data_ptr())
    return math.fsum(buf)


def _abs_mean(err64) -> float:
    n = int(err64.numel())
    if n == 0:
        return 0.0
    peak = float(err64.abs().max())
    if peak == 0.0 or not math.isfinite(peak):
        return peak
    _, exp = math.frexp(peak)
    if exp <= 960:
        return abs(_fsum_tensor(err64)) / n
    split = math.ldexp(1.0, 500)
    big_mask = err64.abs() >= split
    big_scaled = err64[big_mask] * math.ldexp(1.0, -512)
    sum_big_scaled = _fsum_tensor(big_scaled)
    sum_small = _fsum_tensor(err64[~big_mask])
    if sum_big_scaled == 0.0:
        return abs(sum_small) / n
    mean_big = math.ldexp(sum_big_scaled / n, 512)
    return abs(mean_big + sum_small / n)


def _norm_ratio(torch, y64, ruler64) -> float:
    if ruler64.numel() == 0:
        return 0.0
    peak = max(float(ruler64.abs().max()), float(y64.abs().max()))
    if peak == 0.0:
        return 0.0
    if not math.isfinite(peak):
        return float("inf")
    r_norm = float(torch.linalg.vector_norm(ruler64 / peak))
    y_norm = float(torch.linalg.vector_norm(y64 / peak))
    if r_norm == 0.0:
        return 0.0 if y_norm == 0.0 else float("inf")
    return abs(1.0 - y_norm / r_norm)


def _error_metrics(torch, y64, ruler64, scale64) -> dict[str, float]:
    err = y64 - ruler64
    return {
        "max_abs": float(err.abs().max()) if err.numel() else 0.0,
        "eta_fro": _eta_fro(torch, err, scale64),
        "p999_abs": _quantile_abs(torch, err, 0.999),
        "signed_bias": _abs_mean(err),
        "norm_ratio": _norm_ratio(torch, y64, ruler64),
    }


def _floor_metrics(torch, ruler64, out_dtype: str, scale64, bias_sigma: float) -> dict[str, float]:
    rounded64 = _round_to_dtype(torch, ruler64, out_dtype)
    floor = _error_metrics(torch, rounded64, ruler64, scale64)
    err = rounded64 - ruler64
    n = max(int(err.numel()), 1)
    e_peak = float(err.abs().max()) if err.numel() else 0.0
    if err.numel() > 1 and e_peak > 0.0 and math.isfinite(e_peak):
        unit_std = float((err / e_peak).std(unbiased=False))
        sem = e_peak * (unit_std / math.sqrt(n))
    else:
        sem = 0.0
    floor["signed_bias"] = floor["signed_bias"] + bias_sigma * sem if err.numel() else 0.0
    r_peak = float(ruler64.abs().max()) if ruler64.numel() else 0.0
    if r_peak > 0.0 and e_peak > 0.0 and math.isfinite(r_peak) and math.isfinite(e_peak):
        rn = ruler64 / r_peak
        en = err / e_peak
        rr_unit = float((rn * rn).sum())
        if rr_unit > 0.0:
            weighted_unit = float(torch.sqrt((rn * rn * en * en).sum()))
            ratio_er = (e_peak / r_peak) * (weighted_unit / rr_unit)
            floor["norm_ratio"] = floor["norm_ratio"] + bias_sigma * ratio_er
    return floor


def _ulp_distance(torch, actual64, expected64, dtype_name: str):
    dt = _torch_dtype(torch, dtype_name)
    finfo = torch.finfo(dt)
    mant_bits = _MANTISSA_BITS[dtype_name]
    clamped = expected64.abs().clamp_min(float(finfo.tiny))
    exp = (torch.frexp(clamped).exponent - 1).to(torch.float64)
    ulp = torch.pow(2.0, exp - mant_bits)
    return (actual64 - expected64).abs() / ulp


def _check_controls_equal(
    gate: NumericalRulerGate,
    reference_control: Mapping,
    other_control: Mapping,
    prefix: str,
) -> list[str]:
    reasons = []
    for field in gate.matched_controls:
        left, right = reference_control.get(field), other_control.get(field)
        if left is None or right is None:
            reasons.append(f"{prefix}control_missing: {field}")
        elif type(left) is not type(right) or left != right:
            reasons.append(f"{prefix}control_mismatch: {field}")
    return reasons


def _check_metamorphic(
    torch,
    candidate: TensorArtifact,
    cand_active64,
    metamorphic: Mapping | None,
    contract: TensorContract,
    gate: NumericalRulerGate,
    missing_reasons: Mapping | None = None,
) -> tuple[list[str], list[str], dict]:
    """Return (fail_reasons, inconclusive_reasons, diagnostics)."""
    if not gate.metamorphic_rules:
        return [], [], {}
    provided = metamorphic if isinstance(metamorphic, Mapping) else {}
    reason_overrides = missing_reasons if isinstance(missing_reasons, Mapping) else {}
    fail_reasons, inc_reasons, details = [], [], {}
    dt = _torch_dtype(torch, contract.dtype)
    dtype_max = float(torch.finfo(dt).max)
    cand_slice = (
        candidate.valid_tokens,
        candidate.padding_dim if candidate.valid_tokens is not None else 0,
    )

    for rule in gate.metamorphic_rules:
        scaled = provided.get(rule.name)
        if not isinstance(scaled, TensorArtifact):
            inc_reasons.append(
                reason_overrides.get(rule.name, f"metamorphic_missing: {rule.name}")
            )
            continue
        defects = _candidate_contract_errors(scaled, contract)
        if defects or scaled.shape_tuple != candidate.shape_tuple:
            msg = "; ".join(defects) if defects else "scaled shape differs from candidate"
            fail_reasons.append(f"metamorphic_contract[{rule.name}]: {msg}")
            continue
        scaled_slice = (
            scaled.valid_tokens,
            scaled.padding_dim if scaled.valid_tokens is not None else 0,
        )
        if scaled_slice != cand_slice:
            inc_reasons.append(f"metamorphic_active_slice_mismatch: {rule.name}")
            continue
        ctrl_issues = _check_controls_equal(
            gate, candidate.control, scaled.control, f"metamorphic[{rule.name}]_"
        )
        if ctrl_issues:
            inc_reasons.extend(ctrl_issues)
            continue

        scaled_active64 = _active_flat64(torch, scaled)
        expected_unrounded = cand_active64 * rule.output_factor
        in_range = torch.isfinite(cand_active64) & (expected_unrounded.abs() <= dtype_max)
        checked_count = int(in_range.sum().item())
        if checked_count == 0:
            inc_reasons.append(f"metamorphic_out_of_range: {rule.name}")
            continue
        actual_sub = scaled_active64[in_range]
        if not bool(torch.isfinite(actual_sub).all()):
            nonfin = int((~torch.isfinite(actual_sub)).sum().item())
            fail_reasons.append(
                f"metamorphic_nonfinite[{rule.name}]: {nonfin} scaled elements became non-finite"
            )
            continue
        expected_sub = _round_to_dtype(torch, expected_unrounded[in_range], contract.dtype)
        ulps = _ulp_distance(torch, actual_sub, expected_sub, contract.dtype)
        if rule.max_ulps == 0:
            bad_mask = actual_sub != expected_sub
        else:
            bad_mask = ulps > rule.max_ulps
        bad_count = int(bad_mask.sum().item())
        worst_ulp = float(ulps.max().item()) if ulps.numel() else 0.0
        details[rule.name] = {
            "checked_elements": checked_count,
            "violating_elements": bad_count,
            "worst_ulp": worst_ulp,
            "max_ulps": rule.max_ulps,
        }
        if bad_count > 0:
            fail_reasons.append(
                f"metamorphic_violation[{rule.name}]: {bad_count}/{checked_count} elements "
                f"exceeded {rule.max_ulps} ULP (worst {worst_ulp:.6g} ULP)"
            )
    return fail_reasons, inc_reasons, details


def _candidate_value_failures(
    torch,
    candidate: TensorArtifact,
    cand64,
    ruler: TensorArtifact | None,
    contract: TensorContract,
    gate: NumericalRulerGate,
) -> list[str]:
    cand_fin = torch.isfinite(cand64)
    if contract.nan_policy == "forbid":
        if not bool(cand_fin.all()):
            bad = int((~cand_fin).sum().item())
            return [f"candidate_nonfinite: {bad} non-finite active elements"]
        return []
    if ruler is None:
        return []
    cand_slice = (
        candidate.valid_tokens,
        candidate.padding_dim if candidate.valid_tokens is not None else 0,
    )
    if _reference_contract_errors(ruler, "ruler", candidate.shape_tuple, contract, cand_slice):
        return []
    if _check_controls_equal(gate, ruler.control, candidate.control, ""):
        return []
    ruler64 = _active_flat64(torch, ruler)
    if ruler64.numel() == 0:
        return []
    ruler_fin = torch.isfinite(ruler64)
    failures = []
    extra_nonfin = int((ruler_fin & ~cand_fin).sum().item())
    if extra_nonfin:
        failures.append(
            f"candidate_nan_contamination: {extra_nonfin} finite active elements became NaN/Inf"
        )
    ruler_nan = torch.isnan(ruler64)
    cand_nan = torch.isnan(cand64)
    swallowed = int((ruler_nan & ~cand_nan).sum().item())
    if swallowed:
        failures.append(
            f"candidate_nan_swallowed: {swallowed} expected NaN active elements were swallowed"
        )
    if contract.dtype in _INF_CAPABLE_DTYPES:
        ruler_pos_inf = ruler64 == float("inf")
        ruler_neg_inf = ruler64 == float("-inf")
        inf_mismatch = int(
            ((ruler_pos_inf & (cand64 != float("inf")))
             | (ruler_neg_inf & (cand64 != float("-inf")))).sum().item()
        )
        if inf_mismatch:
            failures.append(
                f"candidate_inf_mismatch: {inf_mismatch} signed infinity elements differed"
            )
    return failures


def measure_sample(
    sample_id: str,
    ruler: TensorArtifact,
    precision_ref: TensorArtifact,
    candidate: TensorArtifact,
    contract: TensorContract,
    gate: NumericalRulerGate,
    *,
    scale: TensorArtifact | None = None,
    metamorphic: Mapping | None = None,
    metamorphic_reasons: Mapping | None = None,
) -> dict:
    import torch

    artifacts_meta = {
        "ruler": _artifact_meta(ruler),
        "precision_ref": _artifact_meta(precision_ref),
        "candidate": _artifact_meta(candidate),
    }
    if scale is not None:
        artifacts_meta["scale"] = _artifact_meta(scale)
    if metamorphic:
        artifacts_meta["metamorphic"] = {
            name: _artifact_meta(art)
            for name, art in metamorphic.items()
            if isinstance(art, TensorArtifact)
        }
    record = {"id": sample_id, "artifacts": artifacts_meta}

    cand_defects = _candidate_contract_errors(candidate, contract)
    if cand_defects:
        return {
            **record,
            "status": "FAIL",
            "reasons": ["candidate_tensor_contract: " + d for d in cand_defects],
        }

    cand_slice = (
        candidate.valid_tokens,
        candidate.padding_dim if candidate.valid_tokens is not None else 0,
    )
    inc_reasons = []
    for role, ref_art in (("ruler", ruler), ("precision_ref", precision_ref)):
        inc_reasons.extend(
            _reference_contract_errors(ref_art, role, candidate.shape_tuple, contract, cand_slice)
        )
    if scale is not None:
        scale_slice = (
            scale.valid_tokens,
            scale.padding_dim if scale.valid_tokens is not None else 0,
        )
        if scale.shape_tuple != candidate.shape_tuple or scale_slice != cand_slice:
            inc_reasons.append("scale_shape_or_slice_mismatch")

    ctrl_reasons = []
    for prefix, other in (
        ("", precision_ref.control),
        ("", candidate.control),
        *(("scale_", scale.control) for _ in (1,) if scale is not None),
    ):
        for item in _check_controls_equal(gate, ruler.control, other, prefix):
            if item not in ctrl_reasons:
                ctrl_reasons.append(item)
    inc_reasons.extend(ctrl_reasons)

    cand64 = _active_flat64(torch, candidate)
    fail_reasons = _candidate_value_failures(torch, candidate, cand64, ruler, contract, gate)
    meta_fails, meta_incs, meta_diag = _check_metamorphic(
        torch, candidate, cand64, metamorphic, contract, gate, metamorphic_reasons
    )
    fail_reasons.extend(meta_fails)
    if fail_reasons:
        return {**record, "status": "FAIL", "reasons": fail_reasons}
    if inc_reasons:
        return {**record, "status": "INCONCLUSIVE", "reasons": [*inc_reasons, *meta_incs]}

    ruler64 = _active_flat64(torch, ruler)
    ref64 = _active_flat64(torch, precision_ref)
    if ruler64.numel() == 0:
        return {
            **record,
            "status": "INCONCLUSIVE",
            "reasons": ["empty_active_region", *meta_incs],
        }

    ruler_fin = torch.isfinite(ruler64)
    ref_fin = torch.isfinite(ref64)

    if contract.nan_policy == "forbid":
        if not bool(ruler_fin.all()):
            inc_reasons.append("nonfinite_ruler")
        if not bool(ref_fin.all()):
            inc_reasons.append("nonfinite_precision_ref")
    elif not bool(ref_fin[ruler_fin].all()):
        inc_reasons.append("nonfinite_precision_ref_on_finite_ruler")

    finite_count = int(ruler_fin.sum().item())
    if finite_count == 0:
        inc_reasons.append("no_finite_active_elements")

    scale64 = None
    if scale is not None and not inc_reasons:
        scale_raw = _active_flat64(torch, scale)
        if not bool(torch.isfinite(scale_raw[ruler_fin]).all()):
            inc_reasons.append("nonfinite_scale_on_finite_ruler")
        else:
            scale64 = scale_raw[ruler_fin].abs()

    if inc_reasons:
        return {**record, "status": "INCONCLUSIVE", "reasons": [*inc_reasons, *meta_incs]}

    r_fin = ruler64[ruler_fin]
    p_fin = ref64[ruler_fin]
    c_fin = cand64[ruler_fin]
    s_fin = scale64 if scale64 is not None else r_fin.abs()

    ref_m = _error_metrics(torch, p_fin, r_fin, s_fin)
    floor_m = _floor_metrics(torch, r_fin, contract.dtype, s_fin, gate.bias_sigma)
    bar_m = {name: gate.multipliers[name] * ref_m[name] + floor_m[name] for name in METRICS}
    overflow_bars = [
        f"nonfinite_tolerance_bar: {name}"
        for name in METRICS
        if not (
            math.isfinite(ref_m[name])
            and math.isfinite(floor_m[name])
            and math.isfinite(bar_m[name])
        )
    ]
    if overflow_bars:
        return {**record, "status": "INCONCLUSIVE", "reasons": [*overflow_bars, *meta_incs]}

    cand_m = _error_metrics(torch, c_fin, r_fin, s_fin)
    ratio_violations = []
    ratios = {}
    for name in METRICS:
        b_val, c_val = bar_m[name], cand_m[name]
        if not math.isfinite(c_val):
            ratio_violations.append(f"{name} candidate error overflow against bar {b_val:.6g}")
        elif b_val <= 0.0:
            if c_val <= 0.0:
                ratios[name] = 0.0
            else:
                ratio_violations.append(
                    f"{name} {c_val:.6g} > exact zero bar 0"
                )
        else:
            ratio = c_val / b_val
            if not math.isfinite(ratio):
                ratio_violations.append(f"{name} ratio overflow against bar {b_val:.6g}")
            else:
                ratios[name] = ratio

    diagnostics = {
        "active_elements": int(ruler64.numel()),
        "finite_elements": finite_count,
        "candidate_error": {
            name: (val if math.isfinite(val) else None) for name, val in cand_m.items()
        },
        "precision_ref_error": ref_m,
        "writeback_floor": floor_m,
        "bar": bar_m,
    }
    if meta_diag:
        diagnostics["metamorphic"] = meta_diag

    controls = {field: ruler.control[field] for field in gate.matched_controls}
    if ratio_violations:
        return {
            **record,
            "status": "FAIL",
            "reasons": ratio_violations,
            "controls": controls,
            "diagnostics": diagnostics,
        }

    if meta_incs:
        bar_fails = _bar_violations(ratios)
        return {
            **record,
            "status": "FAIL" if bar_fails else "INCONCLUSIVE",
            "reasons": bar_fails if bar_fails else meta_incs,
            "controls": controls,
            "metrics": ratios,
            "diagnostics": diagnostics,
        }

    return {
        **record,
        "status": "MEASURED",
        "reasons": [],
        "controls": controls,
        "metrics": ratios,
        "diagnostics": diagnostics,
    }


def _bar_violations(metrics: Mapping) -> list[str]:
    return [
        f"{name} budget_ratio {metrics[name]:.6g} > 1.0"
        for name in METRICS
        if metrics[name] > 1.0
    ]


def _safe_median(values) -> float:
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    lo, hi = ordered[mid - 1], ordered[mid]
    total = lo + hi
    return 0.5 * total if math.isfinite(total) else 0.5 * lo + 0.5 * hi


def _aggregate_violations(median_metrics: Mapping, limit: float) -> list[str]:
    return [
        f"{name} median budget_ratio {median_metrics[name]:.6g} > {limit:g}"
        for name in METRICS
        if median_metrics[name] > limit
    ]


def _validate_sample_artifacts(
    sample: Mapping,
) -> tuple[set[str], list[tuple[str | None, str]]]:
    artifacts = sample.get("artifacts")
    required_roles = {"ruler", "precision_ref", "candidate"}
    if sample.get("status") == "MEASURED" or "metrics" in sample:
        if not isinstance(artifacts, Mapping) or not required_roles <= set(artifacts):
            raise ValueError(
                f"measured sample {sample['id']} requires ruler, precision_ref, and candidate"
            )
    if artifacts is None:
        return set(), []
    if not isinstance(artifacts, Mapping):
        raise ValueError("sample artifacts must be a mapping")
    digests: set[str] = set()
    bindings: list[tuple[str | None, str]] = []
    seen_locators: set[tuple[str, str | None]] = set()
    for role, meta in artifacts.items():
        if role == "metamorphic":
            if not isinstance(meta, Mapping):
                raise ValueError("sample metamorphic artifacts must be a mapping")
            entries = [(f"metamorphic[{k}]", v) for k, v in meta.items()]
        else:
            entries = [(role, meta)]
        for role_label, item in entries:
            if not isinstance(item, Mapping) or item.get("dtype") not in SUPPORTED_DTYPES:
                raise ValueError(
                    f"sample {sample['id']} artifact {role_label} requires a valid dtype"
                )
            _check_digest(item.get("sha256"), f"sample[{sample['id']}].{role_label}", required=True)
            ret_path = item.get("retained_path")
            item_key = item.get("key")
            if item_key is not None and (not isinstance(item_key, str) or not item_key):
                raise ValueError(
                    f"sample {sample['id']} artifact {role_label} key must be None or nonempty str"
                )
            if ret_path is not None:
                _check_step_rel_path(ret_path, f"sample[{sample['id']}].{role_label}.retained_path")
                locator = (ret_path, item_key)
                if locator in seen_locators:
                    raise ValueError(
                        f"sample {sample['id']} roles must use distinct (retained_path, key) "
                        f"locators, duplicate {locator!r}"
                    )
                seen_locators.add(locator)
            digests.add(item["sha256"])
            bindings.append((ret_path, item["sha256"]))
    return digests, bindings


def _validate_retained_evidence(
    retained_evidence: Mapping | None,
    recorded_digests: set[str],
) -> dict[str, str]:
    if retained_evidence is None:
        return {}
    if not isinstance(retained_evidence, Mapping):
        raise ValueError("retained_evidence must be a mapping of step-relative paths to sha256")
    checked: dict[str, str] = {}
    for rel_name, digest in retained_evidence.items():
        _check_step_rel_path(rel_name, "retained_evidence")
        _check_digest(digest, f"retained_evidence[{rel_name}]", required=True)
        if digest not in recorded_digests:
            raise ValueError(
                f"retained_evidence[{rel_name}] digest does not match any sample artifact"
            )
        checked[rel_name] = digest
    return checked


def summarize(
    records: list,
    contract: TensorContract,
    gate: NumericalRulerGate,
    *,
    dataset: str,
    retained_evidence: Mapping | None = None,
) -> dict:
    """Aggregate sample records in memory; only compare_tensors(..., step_dir=...) reads disk."""
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("A frozen dataset identity is required")
    if not isinstance(records, list) or not records:
        raise ValueError("At least one sample is required")
    if any(
        not isinstance(r, Mapping) or not isinstance(r.get("id"), str) or not r["id"]
        for r in records
    ):
        raise ValueError("Each sample record requires a nonempty string id")
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Sample ids must be distinct")

    samples = []
    recorded_digests: set[str] = set()
    all_bindings: list[tuple[str | None, str]] = []
    for record in records:
        digests, bindings = _validate_sample_artifacts(record)
        recorded_digests.update(digests)
        all_bindings.extend(bindings)
        status = record.get("status")
        if status == "MEASURED" or "metrics" in record:
            metrics = record.get("metrics")
            if (
                not isinstance(metrics, Mapping)
                or set(metrics) != set(METRICS)
                or not all(_real(v) and float(v) >= 0.0 for v in metrics.values())
            ):
                raise ValueError(
                    "A measured sample needs finite nonnegative values for every metric"
                )
        if status == "MEASURED":
            violations = _bar_violations(record["metrics"])
            record = {
                **record,
                "status": "FAIL" if violations else "PASS",
                "reasons": violations,
            }
        elif status not in ("FAIL", "INCONCLUSIVE") or not record.get("reasons"):
            raise ValueError("An unmeasured sample needs FAIL or INCONCLUSIVE with reasons")
        elif status == "INCONCLUSIVE" and "metrics" in record:
            violations = _bar_violations(record["metrics"])
            if violations:
                record = {
                    **record,
                    "status": "FAIL",
                    "reasons": violations,
                }
        samples.append(dict(record))

    checked_retained = _validate_retained_evidence(retained_evidence, recorded_digests)

    aggregate = None
    measured = [sample for sample in samples if "metrics" in sample]
    if measured:
        med = {
            name: _safe_median(s["metrics"][name] for s in measured)
            for name in METRICS
        }
        aggregate = {
            "median": med,
            "limit": gate.aggregate_budget_limit,
            "violations": _aggregate_violations(med, gate.aggregate_budget_limit),
        }

    reasons = [
        f"{s['id']}: {reason}"
        for s in samples
        if s["status"] != "PASS"
        for reason in s["reasons"]
    ]
    if aggregate:
        reasons += ["aggregate: " + violation for violation in aggregate["violations"]]

    statuses = {sample["status"] for sample in samples}
    if "FAIL" in statuses or (aggregate and aggregate["violations"]):
        verdict = "FAIL"
    elif "INCONCLUSIVE" in statuses:
        verdict = "INCONCLUSIVE"
    elif (
        not checked_retained
        or not all_bindings
        or any(
            ret_path is None or checked_retained.get(ret_path) != digest
            for ret_path, digest in all_bindings
        )
    ):
        verdict = "INCONCLUSIVE"
        reasons.append("missing_or_incomplete_retained_evidence")
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "passed": {"PASS": True, "FAIL": False}.get(verdict),
        "dataset": dataset,
        "retained_evidence": checked_retained,
        "reasons": reasons,
        "metrics_version": METRICS_VERSION,
        "definitions": DEFINITIONS,
        "scope": SCOPE,
        "contract": contract.record(),
        "gate": gate.record(),
        "samples": samples,
        "aggregate": aggregate,
    }


def _check_digest(digest, role: str, *, required: bool) -> None:
    if digest is None:
        if required:
            raise ValueError(f"A frozen {role} entry requires its sha256")
        return
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or set(digest) - set("0123456789abcdef")
    ):
        raise ValueError(f"{role} sha256 must be a lowercase hexadecimal digest")


def _check_tensor_entry(entry, role: str, *, require_sha256: bool) -> None:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("path"), (str, Path)):
        raise ValueError(f"{role} needs a path")
    _check_control(entry.get("control"), role)
    _check_digest(entry.get("sha256"), role, required=require_sha256)
    key = entry.get("key")
    if key is not None and (not isinstance(key, str) or not key):
        raise ValueError(f"{role} key must be None or a nonempty string")
    valid_tokens = entry.get("valid_tokens")
    if valid_tokens is not None and (
        isinstance(valid_tokens, bool) or not isinstance(valid_tokens, int) or valid_tokens < 0
    ):
        raise ValueError(f"{role} valid_tokens must be None or a nonnegative integer")
    padding_dim = entry.get("padding_dim", 0)
    if isinstance(padding_dim, bool) or not isinstance(padding_dim, int) or padding_dim < 0:
        raise ValueError(f"{role} padding_dim must be a nonnegative integer")


def _step_relative_key(file_path: Path, step_resolved: Path) -> str:
    if file_path.is_symlink():
        raise ValueError("Retained step evidence must not be a symbolic link")
    resolved = file_path.resolve()
    if not resolved.is_relative_to(step_resolved) or resolved == step_resolved:
        raise ValueError("Retained step evidence must resolve inside step_dir")
    return resolved.relative_to(step_resolved).as_posix()


def compare_tensors(
    samples: list,
    contract: TensorContract,
    gate: NumericalRulerGate,
    *,
    dataset: str,
    step_dir: Path | None = None,
    max_bytes: int = MAX_TENSOR_BYTES,
) -> dict:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if not isinstance(samples, list) or not samples:
        raise ValueError("At least one sample is required")
    step_resolved = None
    if step_dir is not None:
        step_root = Path(step_dir)
        if step_root.is_symlink() or not step_root.is_dir():
            raise ValueError("step_dir must be an existing non-symlink directory")
        step_resolved = step_root.resolve()
    for sample in samples:
        if (
            not isinstance(sample, Mapping)
            or not isinstance(sample.get("id"), str)
            or not sample["id"]
        ):
            raise ValueError("Each sample needs a nonempty id")
        for role, pinned in (("ruler", True), ("precision_ref", True), ("candidate", False)):
            _check_tensor_entry(sample.get(role), role, require_sha256=pinned)
        if sample.get("scale") is not None:
            _check_tensor_entry(sample["scale"], "scale", require_sha256=True)
        meta_entries = sample.get("metamorphic")
        if meta_entries is not None:
            if not isinstance(meta_entries, Mapping):
                raise ValueError("sample metamorphic entries must be a mapping")
            for rule_name, entry in meta_entries.items():
                if not isinstance(rule_name, str) or not rule_name:
                    raise ValueError("metamorphic rule key must be a nonempty string")
                _check_tensor_entry(
                    entry, f"metamorphic[{rule_name}]", require_sha256=False
                )
    if len({sample["id"] for sample in samples}) != len(samples):
        raise ValueError("Sample ids must be distinct")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("A frozen dataset identity is required")

    records = []
    retained: dict[str, str] = {}
    for sample in samples:
        loaded = {}
        primary_reasons = []
        sample_locators: set[tuple[str, str | None]] = set()
        roles = [("ruler", sample["ruler"]), ("precision_ref", sample["precision_ref"]),
                 ("candidate", sample["candidate"])]
        if sample.get("scale") is not None:
            roles.append(("scale", sample["scale"]))

        for role, entry in roles:
            file_path = Path(entry["path"])
            rel_key = _step_relative_key(file_path, step_resolved) if step_resolved else None
            if rel_key is not None:
                locator = (rel_key, entry.get("key"))
                if locator in sample_locators:
                    primary_reasons.append(f"duplicate_role_locator: {role}")
                    continue
                sample_locators.add(locator)
            if not file_path.is_file():
                primary_reasons.append(f"{role}_missing")
                continue
            try:
                artifact = load_tensor(
                    file_path,
                    entry["control"],
                    key=entry.get("key"),
                    valid_tokens=entry.get("valid_tokens"),
                    padding_dim=entry.get("padding_dim", 0),
                    retained_path=rel_key,
                    max_bytes=max_bytes,
                )
            except _TensorTooLargeError:
                primary_reasons.append(f"{role}_too_large")
                continue
            except _LOAD_ERRORS as error:
                primary_reasons.append(f"{role}_undecodable: {type(error).__name__}")
                continue
            if entry.get("sha256") not in (None, artifact.sha256):
                primary_reasons.append(f"{role}_hash_mismatch")
                continue
            loaded[role] = artifact
            if rel_key is not None:
                assert artifact.sha256 is not None
                retained[rel_key] = artifact.sha256

        loaded_meta = {}
        meta_reasons: dict[str, str] = {}
        meta_entries = sample.get("metamorphic") or {}
        for rule in gate.metamorphic_rules:
            if rule.name not in meta_entries:
                meta_reasons[rule.name] = f"metamorphic_missing: {rule.name}"
                continue
            entry = meta_entries[rule.name]
            file_path = Path(entry["path"])
            rel_key = _step_relative_key(file_path, step_resolved) if step_resolved else None
            if rel_key is not None:
                locator = (rel_key, entry.get("key"))
                if locator in sample_locators:
                    meta_reasons[rule.name] = f"duplicate_role_locator: metamorphic[{rule.name}]"
                    continue
                sample_locators.add(locator)
            if not file_path.is_file():
                meta_reasons[rule.name] = f"metamorphic[{rule.name}]_missing"
                continue
            try:
                artifact = load_tensor(
                    file_path,
                    entry["control"],
                    key=entry.get("key"),
                    valid_tokens=entry.get("valid_tokens"),
                    padding_dim=entry.get("padding_dim", 0),
                    retained_path=rel_key,
                    max_bytes=max_bytes,
                )
            except _TensorTooLargeError:
                meta_reasons[rule.name] = f"metamorphic[{rule.name}]_too_large"
                continue
            except _LOAD_ERRORS as error:
                meta_reasons[rule.name] = (
                    f"metamorphic[{rule.name}]_undecodable: {type(error).__name__}"
                )
                continue
            if entry.get("sha256") not in (None, artifact.sha256):
                meta_reasons[rule.name] = f"metamorphic[{rule.name}]_hash_mismatch"
                continue
            loaded_meta[rule.name] = artifact
            if rel_key is not None:
                assert artifact.sha256 is not None
                retained[rel_key] = artifact.sha256

        if not primary_reasons:
            records.append(
                measure_sample(
                    sample["id"],
                    loaded["ruler"],
                    loaded["precision_ref"],
                    loaded["candidate"],
                    contract,
                    gate,
                    scale=loaded.get("scale"),
                    metamorphic=loaded_meta,
                    metamorphic_reasons=meta_reasons,
                )
            )
            continue

        reasons = [*primary_reasons, *meta_reasons.values()]

        artifacts_record = {role: _artifact_meta(art) for role, art in loaded.items()}
        if loaded_meta:
            artifacts_record["metamorphic"] = {
                name: _artifact_meta(art) for name, art in loaded_meta.items()
            }
        record = {
            "id": sample["id"],
            "artifacts": artifacts_record,
        }
        cand_fails = []
        if "candidate" in loaded:
            defects = _candidate_contract_errors(loaded["candidate"], contract)
            if defects:
                cand_fails = ["candidate_tensor_contract: " + d for d in defects]
            else:
                import torch

                cand64 = _active_flat64(torch, loaded["candidate"])
                cand_fails.extend(
                    _candidate_value_failures(
                        torch,
                        loaded["candidate"],
                        cand64,
                        loaded.get("ruler"),
                        contract,
                        gate,
                    )
                )
                meta_fails, _, _ = _check_metamorphic(
                    torch, loaded["candidate"], cand64, loaded_meta, contract, gate
                )
                cand_fails.extend(meta_fails)
        if cand_fails:
            records.append({
                **record,
                "status": "FAIL",
                "reasons": cand_fails,
            })
        else:
            records.append({"status": "INCONCLUSIVE", **record, "reasons": reasons})

    return summarize(
        records,
        contract,
        gate,
        dataset=dataset,
        retained_evidence=retained if step_resolved is not None else None,
    )
