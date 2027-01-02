"""Pure-CPU offline first-divergence localization over retained numerical traces.

This module imports no accelerator or tensor library and starts no subprocesses.
All tolerances come explicitly from :class:`NumericalDivergencePolicy`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..profiler.numerical_trace_schema import MAX_TRACE_BYTES, TRACE_SCHEMA, sample_digest
from ..records.optimization_log import read_regular

MAX_MANIFEST_BYTES = 1 << 20
_REQUIRED_FORMAL_EVIDENCE = ["formal_quality_gate", "formal_performance_samples"]
_FINITE_SUMMARY_FIELDS = ("abs_max", "max", "min", "mean", "std")
_NONFINITE_TOKENS = frozenset({"NaN", "Inf", "-Inf"})
_HEX64 = frozenset("0123456789abcdef")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX64


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("Duplicate key in numerical trace JSON")
    return out


def _nonneg_real(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and float(value) >= 0.0
    )


def _strict_int(value: object, minimum: int = 0) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= minimum


@dataclass(frozen=True)
class NumericalDivergencePolicy:
    """Explicit tolerances for offline numerical fingerprint comparison."""

    atol: float
    rtol: float
    l2_rel_tol: float
    zero_ratio_tol: float | None = None

    def __post_init__(self) -> None:
        for field_name in ("atol", "rtol", "l2_rel_tol"):
            val = getattr(self, field_name)
            if not _nonneg_real(val):
                raise ValueError(f"{field_name} must be a finite nonnegative number")
            object.__setattr__(self, field_name, float(val))
        if self.zero_ratio_tol is not None:
            if not _nonneg_real(self.zero_ratio_tol) or float(self.zero_ratio_tol) > 1.0:
                raise ValueError("zero_ratio_tol must be None or a finite number in [0.0, 1.0]")
            object.__setattr__(self, "zero_ratio_tol", float(self.zero_ratio_tol))

    def record(self) -> dict:
        return {
            "atol": self.atol,
            "rtol": self.rtol,
            "l2_rel_tol": self.l2_rel_tol,
            "zero_ratio_tol": self.zero_ratio_tol,
        }


def _validate_sample_list(values: object, label: str) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{label} must be a list")
    for item in values:
        if isinstance(item, str):
            if item not in _NONFINITE_TOKENS:
                raise ValueError(f"invalid non-finite sample token in {label}: {item!r}")
        elif (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
        ):
            raise ValueError(f"invalid numeric sample value in {label}")


def _validate_fingerprint(fp: object, label: str) -> None:
    if not isinstance(fp, Mapping):
        raise ValueError(f"{label} must be a fingerprint mapping")
    required = {
        "shape",
        "dtype",
        "device",
        "numel",
        "valid_numel",
        "finite_numel",
        "nan_count",
        "inf_count",
        "zero_ratio",
        "max",
        "min",
        "mean",
        "std",
        "abs_max",
        "l2_norm",
        "first_values",
        "last_values",
        "sample_sha256",
    }
    if not required <= set(fp):
        missing = sorted(required - set(fp))
        raise ValueError(f"{label} missing required fields: {', '.join(missing)}")
    if not isinstance(fp["shape"], list) or any(not _strict_int(d, 0) for d in fp["shape"]):
        raise ValueError(f"{label}.shape must be a list of nonnegative integers")
    if not isinstance(fp["dtype"], str) or not fp["dtype"]:
        raise ValueError(f"{label}.dtype must be a nonempty string")
    for count_field in ("numel", "valid_numel", "finite_numel", "nan_count", "inf_count"):
        if not _strict_int(fp[count_field], 0):
            raise ValueError(f"{label}.{count_field} must be a nonnegative integer")
    if fp["finite_numel"] + fp["nan_count"] + fp["inf_count"] > fp["valid_numel"]:
        raise ValueError(f"{label} element counts exceed valid_numel")
    if not _nonneg_real(fp["zero_ratio"]) or float(fp["zero_ratio"]) > 1.0:
        raise ValueError(f"{label}.zero_ratio must be in [0.0, 1.0]")

    for stat_field in (*_FINITE_SUMMARY_FIELDS, "l2_norm"):
        val = fp[stat_field]
        if fp["finite_numel"] == 0:
            if val is not None:
                raise ValueError(f"{label}.{stat_field} must be None when finite_numel == 0")
        elif isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"{label}.{stat_field} must be finite when finite_numel > 0")
    _validate_sample_list(fp["first_values"], f"{label}.first_values")
    _validate_sample_list(fp["last_values"], f"{label}.last_values")
    if not _is_sha256(fp["sample_sha256"]) or fp["sample_sha256"] != sample_digest(
        fp["first_values"], fp["last_values"]
    ):
        raise ValueError(f"{label}.sample_sha256 does not match boundary samples")


def validate_numerical_trace(doc: Mapping) -> dict:
    """Validate an ``inferrsi-numerical-trace-v1`` document in memory."""
    if not isinstance(doc, Mapping) or doc.get("schema") != TRACE_SCHEMA:
        raise ValueError(f"Unsupported or missing trace schema (expected {TRACE_SCHEMA!r})")
    for str_field in ("attempt_id", "capture_id", "workload", "revision"):
        val = doc.get(str_field)
        if not isinstance(val, str) or not val.strip() or len(val) > 256:
            raise ValueError(f"Trace {str_field} must be a nonempty string <= 256 chars")
    if not _strict_int(doc.get("rank"), 0) or not _strict_int(doc.get("world_size"), 1):
        raise ValueError("Trace rank and world_size must be valid integers")
    if doc["rank"] >= doc["world_size"]:
        raise ValueError("Trace rank must be < world_size")
    if not isinstance(doc.get("truncated"), bool):
        raise ValueError("Trace truncated must be a boolean")
    records = doc.get("records")
    if not isinstance(records, list):
        raise ValueError("Trace records must be a list")
    if doc.get("recorded_ops") != len(records):
        raise ValueError("Trace recorded_ops does not match len(records)")

    for expected_seq, rec in enumerate(records):
        if not isinstance(rec, Mapping) or rec.get("seq") != expected_seq:
            raise ValueError(f"Trace record {expected_seq} has invalid seq ordering")
        for key in ("stage", "op"):
            if not isinstance(rec.get(key), str) or not rec[key].strip():
                raise ValueError(f"Trace record {expected_seq} lacks {key}")
        if not _strict_int(rec.get("call_index"), 0):
            raise ValueError(f"Trace record {expected_seq} has invalid call_index")
        for group in ("inputs", "outputs"):
            tensors = rec.get(group)
            if not isinstance(tensors, Mapping):
                raise ValueError(f"Trace record {expected_seq} {group} must be a mapping")
            for t_name, fp in tensors.items():
                _validate_fingerprint(fp, f"records[{expected_seq}].{group}[{t_name}]")
    return dict(doc)


def load_numerical_trace(path: Path, *, expected_sha256: str | None = None) -> tuple[dict, str]:
    """Read, hash-verify, and schema-validate a retained numerical trace JSON file."""
    if expected_sha256 is not None and not _is_sha256(expected_sha256):
        raise ValueError("expected_sha256 must be a 64-character lowercase hex digest")
    raw = read_regular(Path(path), MAX_TRACE_BYTES)
    if not raw or len(raw) > MAX_TRACE_BYTES:
        raise ValueError("Numerical trace file is empty or exceeds MAX_TRACE_BYTES")
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Numerical trace SHA-256 does not match expected_sha256")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    return validate_numerical_trace(doc), digest


def _scalar_close(cand: float, base: float, atol: float, rtol: float) -> bool:
    return abs(cand - base) <= atol + rtol * abs(base)


def _samples_diff(base_vals: list, cand_vals: list, atol: float, rtol: float) -> dict | None:
    if len(base_vals) != len(cand_vals):
        return {
            "reason": "sample_length_mismatch",
            "baseline": len(base_vals),
            "candidate": len(cand_vals),
        }
    for idx, (b_val, c_val) in enumerate(zip(base_vals, cand_vals)):
        if isinstance(b_val, str) or isinstance(c_val, str):
            if b_val != c_val:
                return {"index": idx, "baseline": b_val, "candidate": c_val}
        elif not _scalar_close(float(c_val), float(b_val), atol, rtol):
            return {"index": idx, "baseline": b_val, "candidate": c_val}
    return None


def _padded_compatible(base_fp: Mapping, cand_fp: Mapping) -> bool:
    b_shape, c_shape = base_fp["shape"], cand_fp["shape"]
    if b_shape == c_shape:
        return True
    if not b_shape or not c_shape or len(b_shape) != len(c_shape) or b_shape[1:] != c_shape[1:]:
        return False
    return base_fp["valid_numel"] == cand_fp["valid_numel"] and (
        base_fp["numel"] != base_fp["valid_numel"] or cand_fp["numel"] != cand_fp["valid_numel"]
    )


def _compare_fingerprint_pair(
    base_fp: Mapping,
    cand_fp: Mapping,
    policy: NumericalDivergencePolicy,
) -> dict | None:
    if base_fp["dtype"] != cand_fp["dtype"]:
        return {
            "category": "tensor_contract_mismatch",
            "field": "dtype",
            "baseline": base_fp["dtype"],
            "candidate": cand_fp["dtype"],
        }
    if base_fp.get("global_shape") != cand_fp.get("global_shape") or base_fp.get(
        "placements"
    ) != cand_fp.get("placements"):
        return {
            "category": "tensor_contract_mismatch",
            "field": "distributed_placement",
            "baseline": base_fp.get("placements"),
            "candidate": cand_fp.get("placements"),
        }
    if base_fp["valid_numel"] != cand_fp["valid_numel"] or not _padded_compatible(base_fp, cand_fp):
        return {
            "category": "tensor_contract_mismatch",
            "field": "shape_or_valid_numel",
            "baseline": {"shape": base_fp["shape"], "valid_numel": base_fp["valid_numel"]},
            "candidate": {"shape": cand_fp["shape"], "valid_numel": cand_fp["valid_numel"]},
        }

    if base_fp["nan_count"] != cand_fp["nan_count"]:
        sub = "nan_introduced" if cand_fp["nan_count"] > base_fp["nan_count"] else "nan_swallowed"
        return {
            "category": "nan_or_inf_divergence",
            "subtype": sub,
            "field": "nan_count",
            "baseline": base_fp["nan_count"],
            "candidate": cand_fp["nan_count"],
        }
    if base_fp["inf_count"] != cand_fp["inf_count"]:
        sub = "inf_introduced" if cand_fp["inf_count"] > base_fp["inf_count"] else "inf_swallowed"
        return {
            "category": "nan_or_inf_divergence",
            "subtype": sub,
            "field": "inf_count",
            "baseline": base_fp["inf_count"],
            "candidate": cand_fp["inf_count"],
        }

    if policy.zero_ratio_tol is not None and (
        abs(float(cand_fp["zero_ratio"]) - float(base_fp["zero_ratio"]))
        > policy.zero_ratio_tol
    ):
        return {
            "category": "numerical_drift",
            "field": "zero_ratio",
            "baseline": base_fp["zero_ratio"],
            "candidate": cand_fp["zero_ratio"],
        }

    if base_fp["finite_numel"] > 0 and cand_fp["finite_numel"] > 0:
        b_l2 = float(base_fp["l2_norm"])
        c_l2 = float(cand_fp["l2_norm"])
        if abs(c_l2 - b_l2) > policy.atol + policy.l2_rel_tol * abs(b_l2):
            return {
                "category": "numerical_drift",
                "field": "l2_norm",
                "baseline": b_l2,
                "candidate": c_l2,
            }
        for field in _FINITE_SUMMARY_FIELDS:
            b_val, c_val = float(base_fp[field]), float(cand_fp[field])
            if not _scalar_close(c_val, b_val, policy.atol, policy.rtol):
                return {
                    "category": "numerical_drift",
                    "field": field,
                    "baseline": b_val,
                    "candidate": c_val,
                }

    for sample_field in ("first_values", "last_values"):
        diff = _samples_diff(
            base_fp[sample_field], cand_fp[sample_field], policy.atol, policy.rtol
        )
        if diff is not None:
            return {
                "category": "numerical_drift",
                "field": sample_field,
                "detail": diff,
                "baseline": base_fp[sample_field],
                "candidate": cand_fp[sample_field],
            }
    return None


def _compare_tensor_map(
    base_map: Mapping,
    cand_map: Mapping,
    policy: NumericalDivergencePolicy,
) -> dict | None:
    keys = list(dict.fromkeys((*base_map.keys(), *cand_map.keys())))
    for key in keys:
        if key not in base_map or key not in cand_map:
            return {
                "tensor": key,
                "category": "tensor_contract_mismatch",
                "field": "missing_tensor",
                "baseline_present": key in base_map,
                "candidate_present": key in cand_map,
            }
        diff = _compare_fingerprint_pair(base_map[key], cand_map[key], policy)
        if diff is not None:
            return {"tensor": key, **diff}
    return None


def compare_numerical_traces(
    baseline: Mapping,
    candidate: Mapping,
    policy: NumericalDivergencePolicy,
    *,
    allow_same_revision: bool = False,
) -> dict:
    """Locate the first numerical or structural divergence between two single-rank traces."""
    if not isinstance(policy, NumericalDivergencePolicy):
        raise ValueError("policy must be a NumericalDivergencePolicy")
    if not isinstance(allow_same_revision, bool):
        raise ValueError("allow_same_revision must be a boolean")

    try:
        base_doc = validate_numerical_trace(baseline)
        cand_doc = validate_numerical_trace(candidate)
    except ValueError as exc:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": str(exc),
            "coverage_gaps": [str(exc)],
            "first_divergence": None,
        }

    gaps = []
    if base_doc["workload"] != cand_doc["workload"]:
        gaps.append(f"workload_mismatch: {base_doc['workload']} != {cand_doc['workload']}")
    if base_doc["rank"] != cand_doc["rank"] or base_doc["world_size"] != cand_doc["world_size"]:
        gaps.append("rank_topology_mismatch")
    if (base_doc["attempt_id"], base_doc["capture_id"]) == (
        cand_doc["attempt_id"],
        cand_doc["capture_id"],
    ):
        gaps.append("duplicate_capture_identity")
    if not allow_same_revision and base_doc["revision"] == cand_doc["revision"]:
        gaps.append("revisions_must_be_distinct")
    if not base_doc["records"] or not cand_doc["records"]:
        gaps.append("empty_numerical_trace")
    if base_doc["include_views"] != cand_doc["include_views"] or base_doc.get(
        "op_filter"
    ) != cand_doc.get("op_filter"):
        gaps.append("capture_filter_mismatch")

    conditions = {
        "workload": base_doc["workload"],
        "baseline_revision": base_doc["revision"],
        "candidate_revision": cand_doc["revision"],
        "baseline_attempt_id": base_doc["attempt_id"],
        "baseline_capture_id": base_doc["capture_id"],
        "candidate_attempt_id": cand_doc["attempt_id"],
        "candidate_capture_id": cand_doc["capture_id"],
        "rank": base_doc["rank"],
        "world_size": base_doc["world_size"],
        "policy": policy.record(),
    }

    if gaps:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "conditions": conditions,
            "reason": gaps[0],
            "coverage_gaps": gaps,
            "compared_ops": 0,
            "first_divergence": None,
        }

    base_recs = base_doc["records"]
    cand_recs = cand_doc["records"]
    paired_len = min(len(base_recs), len(cand_recs))

    for idx in range(paired_len):
        b_rec, c_rec = base_recs[idx], cand_recs[idx]
        b_sig = (b_rec["stage"], b_rec["op"], b_rec["call_index"])
        c_sig = (c_rec["stage"], c_rec["op"], c_rec["call_index"])
        if b_sig != c_sig:
            return {
                "schema_version": 1,
                "source": "retained_numerical_trace_replay",
                "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
                "status": "diverged",
                "conditions": conditions,
                "coverage_gaps": [],
                "compared_ops": idx + 1,
                "first_divergence": {
                    "seq": idx,
                    "category": "operator_sequence_mismatch",
                    "attribution": "dispatch_or_control_flow",
                    "baseline_call": {
                        "stage": b_rec["stage"],
                        "op": b_rec["op"],
                        "call_index": b_rec["call_index"],
                    },
                    "candidate_call": {
                        "stage": c_rec["stage"],
                        "op": c_rec["op"],
                        "call_index": c_rec["call_index"],
                    },
                },
            }

        out_diff = _compare_tensor_map(b_rec["outputs"], c_rec["outputs"], policy)
        if out_diff is None:
            continue

        in_diff = _compare_tensor_map(b_rec["inputs"], c_rec["inputs"], policy)
        if not b_rec["inputs"] and not c_rec["inputs"]:
            attribution = "source_operator"
        elif in_diff is None:
            attribution = "local_operator"
        else:
            attribution = "untracked_upstream_or_state"

        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "diverged",
            "conditions": conditions,
            "coverage_gaps": [],
            "compared_ops": idx + 1,
            "first_divergence": {
                "seq": idx,
                "stage": c_rec["stage"],
                "op": c_rec["op"],
                "call_index": c_rec["call_index"],
                "execution_mode": c_rec.get("execution_mode", "eager"),
                "graph_id": c_rec.get("graph_id"),
                "category": out_diff["category"],
                "attribution": attribution,
                "output_mismatch": out_diff,
                "input_mismatch": in_diff,
            },
        }

    if len(base_recs) != len(cand_recs) and not (base_doc["truncated"] or cand_doc["truncated"]):
        extra_arm = "candidate" if len(cand_recs) > len(base_recs) else "baseline"
        extra_rec = cand_recs[paired_len] if extra_arm == "candidate" else base_recs[paired_len]
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "diverged",
            "conditions": conditions,
            "coverage_gaps": [],
            "compared_ops": paired_len,
            "first_divergence": {
                "seq": paired_len,
                "category": "operator_count_mismatch",
                "attribution": "dispatch_or_control_flow",
                "baseline_ops": len(base_recs),
                "candidate_ops": len(cand_recs),
                "first_unmatched_arm": extra_arm,
                "first_unmatched_call": {
                    "stage": extra_rec["stage"],
                    "op": extra_rec["op"],
                    "call_index": extra_rec["call_index"],
                },
            },
        }

    if base_doc["truncated"] or cand_doc["truncated"]:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "inconclusive",
            "conditions": conditions,
            "reason": "trace_truncated_before_completion",
            "coverage_gaps": ["trace_truncated_before_completion"],
            "compared_ops": paired_len,
            "first_divergence": None,
        }

    return {
        "schema_version": 1,
        "source": "retained_numerical_trace_replay",
        "formal_evidence": False,
        "status": "aligned",
        "conditions": conditions,
        "coverage_gaps": [],
        "compared_ops": paired_len,
        "first_divergence": None,
    }


def compare_multi_rank_traces(
    baseline_by_rank: Mapping[int, Mapping],
    candidate_by_rank: Mapping[int, Mapping],
    policy: NumericalDivergencePolicy,
    *,
    allow_same_revision: bool = False,
) -> dict:
    """Compare retained numerical traces across all participating ranks offline."""
    if not isinstance(policy, NumericalDivergencePolicy):
        raise ValueError("policy must be a NumericalDivergencePolicy")
    if (
        not isinstance(baseline_by_rank, Mapping)
        or not isinstance(candidate_by_rank, Mapping)
        or not baseline_by_rank
    ):
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": "empty_rank_trace_collection",
            "coverage_gaps": ["empty_rank_trace_collection"],
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": {},
        }

    ranks = sorted(set(baseline_by_rank) | set(candidate_by_rank))
    if any(not _strict_int(r, 0) for r in ranks):
        raise ValueError("Rank keys must be nonnegative integers")

    missing = [
        f"missing_rank_{side}:{r}"
        for r in ranks
        for side, table in (("baseline", baseline_by_rank), ("candidate", candidate_by_rank))
        if r not in table
    ]
    if missing:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": missing[0],
            "coverage_gaps": missing,
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": {},
        }

    per_rank = {}
    world_sizes = set()
    workloads = set()
    base_revs = set()
    cand_revs = set()
    base_attempts = set()
    cand_attempts = set()
    seen_captures: set[tuple[str, str]] = set()
    duplicate_captures = []
    for r in ranks:
        rep = compare_numerical_traces(
            baseline_by_rank[r],
            candidate_by_rank[r],
            policy,
            allow_same_revision=allow_same_revision,
        )
        per_rank[r] = rep
        cond = rep.get("conditions")
        if cond:
            if cond["rank"] != r:
                return {
                    "schema_version": 1,
                    "source": "retained_numerical_trace_replay",
                    "formal_evidence": False,
                    "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
                    "status": "unavailable",
                    "reason": f"rank_key_mismatch:{r}",
                    "coverage_gaps": [f"rank_key_mismatch:{r}"],
                    "earliest_divergent_rank": None,
                    "earliest_divergence": None,
                    "per_rank": dict(per_rank),
                }
            world_sizes.add(cond["world_size"])
            workloads.add(cond["workload"])
            base_revs.add(cond["baseline_revision"])
            cand_revs.add(cond["candidate_revision"])
            base_attempts.add(cond["baseline_attempt_id"])
            cand_attempts.add(cond["candidate_attempt_id"])
            for pair in (
                (cond["baseline_attempt_id"], cond["baseline_capture_id"]),
                (cond["candidate_attempt_id"], cond["candidate_capture_id"]),
            ):
                if pair in seen_captures:
                    duplicate_captures.append(f"duplicate_cross_rank_capture:{pair[0]}:{pair[1]}")
                seen_captures.add(pair)

    unavailable = [r for r, rep in per_rank.items() if rep["status"] == "unavailable"]
    if unavailable:
        gaps = [g for r in unavailable for g in per_rank[r]["coverage_gaps"]]
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": gaps[0] if gaps else "rank_trace_unavailable",
            "coverage_gaps": gaps,
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    if duplicate_captures:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": duplicate_captures[0],
            "coverage_gaps": duplicate_captures,
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    if len(world_sizes) != 1 or len(workloads) != 1 or len(base_revs) != 1 or len(cand_revs) != 1:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": "cross_rank_workload_revision_or_world_size_mismatch",
            "coverage_gaps": ["cross_rank_workload_revision_or_world_size_mismatch"],
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    if (
        len(base_attempts) != 1
        or len(cand_attempts) != 1
        or base_attempts == cand_attempts
    ):
        attempt_reason = (
            "shared_baseline_and_candidate_attempt_id"
            if len(base_attempts) == 1 and base_attempts == cand_attempts
            else "cross_rank_attempt_id_mismatch"
        )
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": attempt_reason,
            "coverage_gaps": [attempt_reason],
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    expected_world = next(iter(world_sizes))
    missing_world_ranks = [
        f"incomplete_world_ranks:missing_{r}"
        for r in range(expected_world)
        if r not in per_rank
    ]
    if missing_world_ranks:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "unavailable",
            "reason": missing_world_ranks[0],
            "coverage_gaps": missing_world_ranks,
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    diverged = [
        (per_rank[r]["first_divergence"]["seq"], r, per_rank[r]["first_divergence"])
        for r in ranks
        if per_rank[r]["status"] == "diverged"
    ]
    if diverged:
        diverged.sort(key=lambda item: (item[0], item[1]))
        first_seq, first_rank, first_div = diverged[0]
        preceding_gaps = [
            f"rank_{r}:trace_truncated_at_seq_{per_rank[r]['compared_ops']}"
            f"_before_observed_seq_{first_seq}"
            for r in ranks
            if per_rank[r]["status"] == "inconclusive"
            and per_rank[r]["compared_ops"] <= first_seq
        ]
        order_certain = not preceding_gaps
        result = {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "diverged",
            "global_order_certain": order_certain,
            "coverage_gaps": preceding_gaps,
            "divergent_ranks": [item[1] for item in diverged],
            "earliest_divergent_rank": first_rank if order_certain else None,
            "observed_earliest_divergent_rank": first_rank,
            "earliest_divergence": {
                "rank": first_rank,
                "global_order_certain": order_certain,
                **first_div,
            },
            "per_rank": per_rank,
        }
        if not order_certain:
            result["reason"] = "global_order_uncertain_due_to_truncated_rank"
        return result

    inconclusive = [r for r, rep in per_rank.items() if rep["status"] == "inconclusive"]
    if inconclusive:
        return {
            "schema_version": 1,
            "source": "retained_numerical_trace_replay",
            "formal_evidence": False,
            "required_formal_evidence": list(_REQUIRED_FORMAL_EVIDENCE),
            "status": "inconclusive",
            "reason": "trace_truncated_before_completion",
            "coverage_gaps": [f"rank_{r}:trace_truncated_before_completion" for r in inconclusive],
            "earliest_divergent_rank": None,
            "earliest_divergence": None,
            "per_rank": per_rank,
        }

    return {
        "schema_version": 1,
        "source": "retained_numerical_trace_replay",
        "formal_evidence": False,
        "status": "aligned",
        "coverage_gaps": [],
        "divergent_ranks": [],
        "earliest_divergent_rank": None,
        "earliest_divergence": None,
        "per_rank": per_rank,
    }


def _manifest_unavailable(reason: str) -> dict:
    return {
        "schema_version": 1,
        "source": "retained_numerical_trace_replay",
        "formal_evidence": False,
        "status": "unavailable",
        "reason": reason,
        "coverage_gaps": [reason],
        "evidence_references": [],
        "first_divergence": None,
    }


def compare_manifest_traces(
    root: Path,
    *,
    manifest: Path,
    manifest_sha256: str,
    workload: str,
    baseline_revision: str,
    candidate_revision: str,
    policy: NumericalDivergencePolicy,
) -> dict:
    """Verify a frozen trace manifest and compare bound baseline vs candidate traces offline."""
    if not isinstance(policy, NumericalDivergencePolicy):
        raise ValueError("policy must be a NumericalDivergencePolicy")
    if not _is_sha256(manifest_sha256):
        return _manifest_unavailable("invalid_manifest_sha256")
    if baseline_revision == candidate_revision:
        return _manifest_unavailable("revisions_must_be_distinct")

    root_path = Path(root)
    try:
        if root_path.is_symlink() or not root_path.is_dir():
            return _manifest_unavailable("invalid_trace_root")
        root_resolved = root_path.resolve()
        raw_manifest = read_regular(Path(manifest), MAX_MANIFEST_BYTES)
        if not raw_manifest or len(raw_manifest) > MAX_MANIFEST_BYTES:
            return _manifest_unavailable("manifest_empty_or_oversize")
        if hashlib.sha256(raw_manifest).hexdigest() != manifest_sha256:
            return _manifest_unavailable("manifest_sha256_mismatch")
        table = json.loads(
            raw_manifest.decode("utf-8"), object_pairs_hook=_unique_object_pairs
        )
    except (OSError, UnicodeDecodeError, ValueError):
        return _manifest_unavailable("manifest_unreadable_or_invalid_json")

    if not isinstance(table, Mapping) or not table:
        return _manifest_unavailable("empty_trace_manifest")

    arms: dict[str, dict[int, dict]] = {"baseline": {}, "candidate": {}}
    side_attempts: dict[str, str] = {}
    references = []
    for capture_id, entry in table.items():
        if (
            not isinstance(capture_id, str)
            or not capture_id.strip()
            or not isinstance(entry, Mapping)
        ):
            return _manifest_unavailable("invalid_manifest_entry")
        if entry.get("workload") != workload:
            continue
        rev = entry.get("revision")
        if rev == baseline_revision:
            side = "baseline"
        elif rev == candidate_revision:
            side = "candidate"
        else:
            continue

        rank = entry.get("rank")
        world_size = entry.get("world_size")
        attempt_id = entry.get("attempt_id")
        rel_path = entry.get("trace_path")
        trace_sha = entry.get("trace_sha256")
        if (
            not isinstance(attempt_id, str)
            or not attempt_id.strip()
            or not _strict_int(rank, 0)
            or not _strict_int(world_size, 1)
            or rank >= world_size
            or not isinstance(rel_path, str)
            or not rel_path
            or not _is_sha256(trace_sha)
        ):
            return _manifest_unavailable(f"invalid_manifest_binding:{capture_id}")
        if rank in arms[side]:
            return _manifest_unavailable(f"duplicate_rank_binding:{side}:{rank}")
        if side in side_attempts and side_attempts[side] != attempt_id:
            return _manifest_unavailable(f"mixed_parent_attempt_id:{side}")
        side_attempts[side] = attempt_id

        trace_file = root_path / rel_path
        try:
            if trace_file.is_symlink() or not trace_file.resolve().is_relative_to(root_resolved):
                return _manifest_unavailable(f"trace_path_outside_root:{capture_id}")
            doc, digest = load_numerical_trace(trace_file, expected_sha256=trace_sha)
        except (OSError, UnicodeDecodeError, ValueError):
            return _manifest_unavailable(f"trace_verification_failed:{capture_id}")

        if (
            doc["attempt_id"] != attempt_id
            or doc["capture_id"] != capture_id
            or doc["workload"] != workload
            or doc["revision"] != rev
            or doc["rank"] != rank
            or doc["world_size"] != world_size
        ):
            return _manifest_unavailable(f"trace_header_binding_mismatch:{capture_id}")

        arms[side][rank] = doc
        references.append({
            "side": side,
            "attempt_id": attempt_id,
            "capture_id": capture_id,
            "revision": rev,
            "rank": rank,
            "world_size": world_size,
            "trace_sha256": digest,
        })

    if not arms["baseline"] or not arms["candidate"]:
        return _manifest_unavailable("missing_baseline_or_candidate_bindings")
    if side_attempts.get("baseline") == side_attempts.get("candidate"):
        return _manifest_unavailable("shared_baseline_and_candidate_attempt_id")

    references.sort(key=lambda item: (item["side"], item["rank"], item["capture_id"]))
    world_sizes = {doc["world_size"] for side_map in arms.values() for doc in side_map.values()}
    if world_sizes == {1} and set(arms["baseline"]) == {0} and set(arms["candidate"]) == {0}:
        report = compare_numerical_traces(arms["baseline"][0], arms["candidate"][0], policy)
    else:
        report = compare_multi_rank_traces(arms["baseline"], arms["candidate"], policy)
    return {
        **report,
        "manifest_sha256": manifest_sha256,
        "evidence_references": references,
    }
