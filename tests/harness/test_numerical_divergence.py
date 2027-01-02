"""Tests for operator numerical trace capture and offline divergence replay."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import inferrsi.harness.profiler.numerical_trace as numerical_trace_mod
from inferrsi.harness.analyzer.numerical_divergence import (
    NumericalDivergencePolicy,
    compare_manifest_traces,
    compare_multi_rank_traces,
    compare_numerical_traces,
    load_numerical_trace,
    validate_numerical_trace,
)
from inferrsi.harness.profiler.numerical_trace import (
    NumericalTraceCapture,
    fingerprint_tensor,
    suspend_numerical_capture,
)
from inferrsi.harness.profiler.numerical_trace_schema import TRACE_SCHEMA, sample_digest


def _policy(
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    l2_rel_tol: float = 1e-4,
    zero_ratio_tol: float | None = None,
) -> NumericalDivergencePolicy:
    return NumericalDivergencePolicy(
        atol=atol,
        rtol=rtol,
        l2_rel_tol=l2_rel_tol,
        zero_ratio_tol=zero_ratio_tol,
    )


def _synthetic_fp(
    *,
    shape: list[int] | None = None,
    dtype: str = "float32",
    valid_numel: int = 4,
    finite_numel: int = 4,
    nan_count: int = 0,
    inf_count: int = 0,
    zero_ratio: float = 0.0,
    mean: float | None = 1.0,
    l2_norm: float | None = 2.0,
    first_values: list | None = None,
    last_values: list | None = None,
    placements: list[str] | None = None,
    global_shape: list[int] | None = None,
) -> dict:
    shape = shape or [2, 2]
    first = [1.0, 1.0] if first_values is None else list(first_values)
    last = [1.0, 1.0] if last_values is None else list(last_values)
    if finite_numel == 0:
        high = low = mean_v = std = abs_max = l2_v = None
    else:
        mean_v = 1.0 if mean is None else mean
        l2_v = 2.0 if l2_norm is None else l2_norm
        high = mean_v + 0.5
        low = mean_v - 0.5
        std = 0.25
        abs_max = max(abs(high), abs(low))
    fp = {
        "shape": shape,
        "dtype": dtype,
        "device": "cpu",
        "numel": valid_numel,
        "valid_numel": valid_numel,
        "finite_numel": finite_numel,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_ratio": zero_ratio,
        "max": high,
        "min": low,
        "mean": mean_v,
        "std": std,
        "abs_max": abs_max,
        "l2_norm": l2_v,
        "first_values": first,
        "last_values": last,
        "sample_sha256": sample_digest(first, last),
    }
    if placements is not None and global_shape is not None:
        fp["global_shape"] = global_shape
        fp["placements"] = placements
    return fp


def _synthetic_trace(
    *,
    attempt_id: str,
    capture_id: str,
    revision: str,
    records: list[dict],
    workload: str = "three-stage-mlp",
    rank: int = 0,
    world_size: int = 1,
    truncated: bool = False,
) -> dict:
    return {
        "schema": TRACE_SCHEMA,
        "attempt_id": attempt_id,
        "capture_id": capture_id,
        "workload": workload,
        "revision": revision,
        "rank": rank,
        "world_size": world_size,
        "sample_values": 2,
        "max_ops": 64,
        "include_views": False,
        "op_filter": None,
        "truncated": truncated,
        "recorded_ops": len(records),
        "health": {"ops_with_nan_outputs": 0, "ops_with_inf_outputs": 0},
        "graphs": {},
        "records": records,
    }


def test_importing_trace_and_analyzer_modules_does_not_load_torch() -> None:
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    code = (
        "import sys; "
        "import inferrsi.harness.analyzer.numerical_divergence; "
        "assert 'inferrsi.harness.profiler.numerical_trace' not in sys.modules; "
        "import inferrsi.harness.profiler; "
        "import inferrsi.harness.profiler.numerical_trace; "
        "assert 'torch' not in sys.modules; "
        "assert 'numpy' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_unknown_schema_and_invalid_contracts_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="atol"):
        NumericalDivergencePolicy(atol=True, rtol=1e-4, l2_rel_tol=1e-4)
    with pytest.raises(ValueError, match="rtol"):
        NumericalDivergencePolicy(atol=1e-5, rtol=-1e-4, l2_rel_tol=1e-4)
    with pytest.raises(ValueError, match="zero_ratio_tol"):
        NumericalDivergencePolicy(atol=1e-5, rtol=1e-4, l2_rel_tol=1e-4, zero_ratio_tol=1.5)
    with pytest.raises(ValueError, match="world_size"):
        NumericalTraceCapture(
            attempt_id="a0",
            capture_id="c0",
            workload="w",
            revision="r0",
            rank=2,
            world_size=2,
        )

    valid_rec = {
        "seq": 0,
        "stage": "s",
        "op": "aten.relu.default",
        "call_index": 0,
        "inputs": {"in[0]": _synthetic_fp()},
        "outputs": {"out": _synthetic_fp()},
    }
    unknown_ver = _synthetic_trace(
        attempt_id="a0", capture_id="c0", revision="r0", records=[valid_rec]
    )
    unknown_ver["schema"] = "inferrsi-numerical-trace-v2"
    with pytest.raises(ValueError, match="Unsupported or missing trace schema"):
        validate_numerical_trace(unknown_ver)

    rep_unknown = compare_numerical_traces(
        unknown_ver,
        _synthetic_trace(attempt_id="a1", capture_id="c1", revision="r1", records=[valid_rec]),
        _policy(),
    )
    assert rep_unknown["status"] == "unavailable"

    tampered_fp = _synthetic_fp()
    tampered_fp["sample_sha256"] = "0" * 64
    bad_sample_doc = _synthetic_trace(
        attempt_id="a0",
        capture_id="c0",
        revision="r0",
        records=[{**valid_rec, "outputs": {"out": tampered_fp}}],
    )
    with pytest.raises(ValueError, match="sample_sha256"):
        validate_numerical_trace(bad_sample_doc)

    bad_nonfin = _synthetic_fp(finite_numel=0, nan_count=4, first_values=["NaN"], last_values=[])
    bad_nonfin["max"] = 0.0
    bad_nonfin_doc = _synthetic_trace(
        attempt_id="a0",
        capture_id="c0",
        revision="r0",
        records=[{**valid_rec, "outputs": {"out": bad_nonfin}}],
    )
    with pytest.raises(ValueError, match="must be None when finite_numel == 0"):
        validate_numerical_trace(bad_nonfin_doc)

    cap = NumericalTraceCapture(
        attempt_id="a0", capture_id="c0", workload="w", revision="r0"
    )
    monkeypatch.setattr(numerical_trace_mod, "MAX_TRACE_BYTES", 64)
    oversize_out = tmp_path / "oversize_trace.json"
    with pytest.raises(ValueError, match="MAX_TRACE_BYTES"):
        cap.write_json(oversize_out)
    assert not oversize_out.exists()


def test_offline_analyzer_local_vs_upstream_attribution_without_torch() -> None:
    clean_fp = _synthetic_fp(mean=1.0, l2_norm=2.0)
    drifted_fp = _synthetic_fp(mean=1.02, l2_norm=2.05)
    amplified_fp = _synthetic_fp(mean=1.25, l2_norm=2.60)

    base_records = [
        {
            "seq": 0,
            "stage": "stage1",
            "op": "aten.mm.default",
            "call_index": 0,
            "inputs": {"in[0]": clean_fp},
            "outputs": {"out": clean_fp},
        },
        {
            "seq": 1,
            "stage": "stage2",
            "op": "aten.mm.default",
            "call_index": 0,
            "inputs": {"in[0]": clean_fp},
            "outputs": {"out": clean_fp},
        },
        {
            "seq": 2,
            "stage": "stage3",
            "op": "aten.mm.default",
            "call_index": 0,
            "inputs": {"in[0]": clean_fp},
            "outputs": {"out": clean_fp},
        },
    ]
    base_doc = _synthetic_trace(
        attempt_id="att-base", capture_id="cap-base", revision="rev-base", records=base_records
    )

    local_records = [
        base_records[0],
        {**base_records[1], "outputs": {"out": drifted_fp}},
        {**base_records[2], "inputs": {"in[0]": drifted_fp}, "outputs": {"out": amplified_fp}},
    ]
    local_doc = _synthetic_trace(
        attempt_id="att-cand", capture_id="cap-local", revision="rev-local", records=local_records
    )
    rep_local = compare_numerical_traces(base_doc, local_doc, _policy())
    assert rep_local["status"] == "diverged"
    assert rep_local["formal_evidence"] is False
    assert rep_local["first_divergence"]["seq"] == 1
    assert rep_local["first_divergence"]["stage"] == "stage2"
    assert rep_local["first_divergence"]["attribution"] == "local_operator"
    assert rep_local["first_divergence"]["input_mismatch"] is None

    upstream_records = [
        base_records[0],
        {**base_records[1], "inputs": {"in[0]": drifted_fp}, "outputs": {"out": drifted_fp}},
        base_records[2],
    ]
    upstream_doc = _synthetic_trace(
        attempt_id="att-cand",
        capture_id="cap-upstream",
        revision="rev-upstream",
        records=upstream_records,
    )
    rep_up = compare_numerical_traces(base_doc, upstream_doc, _policy())
    assert rep_up["status"] == "diverged"
    assert rep_up["first_divergence"]["seq"] == 1
    assert rep_up["first_divergence"]["attribution"] == "untracked_upstream_or_state"
    assert rep_up["first_divergence"]["input_mismatch"] is not None

    dup_id = compare_numerical_traces(
        base_doc,
        {**local_doc, "attempt_id": "att-base", "capture_id": "cap-base"},
        _policy(),
    )
    assert dup_id["status"] == "unavailable"
    assert "duplicate_capture_identity" in dup_id["coverage_gaps"]


def test_offline_analyzer_nan_modes_truncation_and_contract_diffs_without_torch() -> None:
    clean_fp = _synthetic_fp(zero_ratio=0.5)
    nan_fp = _synthetic_fp(
        finite_numel=3,
        nan_count=1,
        first_values=[1.0, "NaN"],
        last_values=[1.0, 1.0],
    )
    base_rec = {
        "seq": 0,
        "stage": "decode",
        "op": "aten.add.Tensor",
        "call_index": 0,
        "inputs": {"in[0]": clean_fp},
        "outputs": {"out": clean_fp},
    }
    nan_rec = {**base_rec, "outputs": {"out": nan_fp}}
    base_doc = _synthetic_trace(
        attempt_id="a0", capture_id="c0", revision="r0", records=[base_rec]
    )
    nan_doc = _synthetic_trace(
        attempt_id="a1", capture_id="c1", revision="r1", records=[nan_rec]
    )

    intro = compare_numerical_traces(base_doc, nan_doc, _policy())
    assert intro["status"] == "diverged"
    assert intro["first_divergence"]["output_mismatch"]["subtype"] == "nan_introduced"
    json.dumps(intro, allow_nan=False)

    swallow = compare_numerical_traces(nan_doc, base_doc, _policy())
    assert swallow["status"] == "diverged"
    assert swallow["first_divergence"]["output_mismatch"]["subtype"] == "nan_swallowed"

    trunc_doc = _synthetic_trace(
        attempt_id="a2", capture_id="c2", revision="r2", records=[base_rec], truncated=True
    )
    inc = compare_numerical_traces(base_doc, trunc_doc, _policy())
    assert inc["status"] == "inconclusive"
    assert inc["reason"] == "trace_truncated_before_completion"

    extra_doc = _synthetic_trace(
        attempt_id="a3",
        capture_id="c3",
        revision="r3",
        records=[base_rec, {**base_rec, "seq": 1, "call_index": 1}],
    )
    cnt = compare_numerical_traces(base_doc, extra_doc, _policy())
    assert cnt["status"] == "diverged"
    assert cnt["first_divergence"]["category"] == "operator_count_mismatch"

    shard_a = _synthetic_fp(placements=["Shard(1)"], global_shape=[2, 4])
    shard_b = _synthetic_fp(placements=["Replicate()"], global_shape=[2, 4])
    rep_place = compare_numerical_traces(
        _synthetic_trace(
            attempt_id="a4",
            capture_id="c4",
            revision="r4",
            records=[{**base_rec, "inputs": {}, "outputs": {"out": shard_a}}],
        ),
        _synthetic_trace(
            attempt_id="a5",
            capture_id="c5",
            revision="r5",
            records=[{**base_rec, "inputs": {}, "outputs": {"out": shard_b}}],
        ),
        _policy(),
    )
    assert rep_place["first_divergence"]["output_mismatch"]["field"] == "distributed_placement"
    assert rep_place["first_divergence"]["attribution"] == "source_operator"

    less_sparse = _synthetic_fp(zero_ratio=0.25)
    rep_zero = compare_numerical_traces(
        base_doc,
        _synthetic_trace(
            attempt_id="a6",
            capture_id="c6",
            revision="r6",
            records=[{**base_rec, "outputs": {"out": less_sparse}}],
        ),
        _policy(atol=1e-2, rtol=1e-2, l2_rel_tol=1e-2, zero_ratio_tol=0.1),
    )
    assert rep_zero["first_divergence"]["output_mismatch"]["field"] == "zero_ratio"


def test_manifest_binding_and_multi_rank_identity_rules_without_torch(tmp_path: Path) -> None:
    clean_fp = _synthetic_fp(mean=1.0, l2_norm=2.0)
    drift_fp = _synthetic_fp(mean=1.3, l2_norm=2.8)

    def make_rank_doc(att: str, cap: str, rev: str, rank: int, out_fp: dict) -> dict:
        rec = {
            "seq": 0,
            "stage": "tp_block",
            "op": "aten.mm.default",
            "call_index": 0,
            "inputs": {"in[0]": clean_fp},
            "outputs": {"out": out_fp},
        }
        return _synthetic_trace(
            attempt_id=att,
            capture_id=cap,
            revision=rev,
            workload="tp-allreduce",
            rank=rank,
            world_size=2,
            records=[rec],
        )

    root = tmp_path / "retained"
    root.mkdir()
    entries = {
        "cap-b0": ("att-b", "rev-base", 0, clean_fp),
        "cap-b1": ("att-b", "rev-base", 1, clean_fp),
        "cap-c0": ("att-c", "rev-cand", 0, clean_fp),
        "cap-c1": ("att-c", "rev-cand", 1, drift_fp),
    }
    manifest_obj = {}
    docs_by_cap = {}
    for cap_id, (att_id, rev, rank, fp) in entries.items():
        doc = make_rank_doc(att_id, cap_id, rev, rank, fp)
        docs_by_cap[cap_id] = doc
        rel = f"{cap_id}.json"
        raw_bytes = json.dumps(doc, indent=2, allow_nan=False).encode("utf-8")
        (root / rel).write_bytes(raw_bytes)
        manifest_obj[cap_id] = {
            "attempt_id": att_id,
            "revision": rev,
            "workload": "tp-allreduce",
            "rank": rank,
            "world_size": 2,
            "trace_path": rel,
            "trace_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        }

    manifest_path = tmp_path / "trace_manifest.json"
    manifest_bytes = json.dumps(manifest_obj, indent=2, allow_nan=False).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    report = compare_manifest_traces(
        root,
        manifest=manifest_path,
        manifest_sha256=manifest_sha,
        workload="tp-allreduce",
        baseline_revision="rev-base",
        candidate_revision="rev-cand",
        policy=_policy(),
    )
    assert report["status"] == "diverged"
    assert report["earliest_divergent_rank"] == 1
    assert report["divergent_ranks"] == [1]
    assert len(report["evidence_references"]) == 4

    bad_sha = compare_manifest_traces(
        root,
        manifest=manifest_path,
        manifest_sha256="0" * 64,
        workload="tp-allreduce",
        baseline_revision="rev-base",
        candidate_revision="rev-cand",
        policy=_policy(),
    )
    assert bad_sha["status"] == "unavailable"
    assert bad_sha["reason"] == "manifest_sha256_mismatch"

    incomplete = compare_multi_rank_traces(
        {0: docs_by_cap["cap-b0"]},
        {0: docs_by_cap["cap-c0"]},
        _policy(),
    )
    assert incomplete["status"] == "unavailable"
    assert "incomplete_world_ranks:missing_1" in incomplete["coverage_gaps"]

    outside = tmp_path / "outside.json"
    outside.write_bytes((root / "cap-c1.json").read_bytes())
    sym = root / "sym_c1.json"
    sym.symlink_to(outside)
    tampered_manifest = {
        **manifest_obj,
        "cap-c1": {**manifest_obj["cap-c1"], "trace_path": "sym_c1.json"},
    }
    tm_bytes = json.dumps(tampered_manifest, allow_nan=False).encode("utf-8")
    tm_path = tmp_path / "tampered_manifest.json"
    tm_path.write_bytes(tm_bytes)
    rep_sym = compare_manifest_traces(
        root,
        manifest=tm_path,
        manifest_sha256=hashlib.sha256(tm_bytes).hexdigest(),
        workload="tp-allreduce",
        baseline_revision="rev-base",
        candidate_revision="rev-cand",
        policy=_policy(),
    )
    assert rep_sym["status"] == "unavailable"
    assert "trace_path_outside_root" in rep_sym["reason"]

    mixed_cand1 = make_rank_doc("att-c-other", "cap-c1-other", "rev-cand", 1, clean_fp)
    mixed_bytes = json.dumps(mixed_cand1, indent=2, allow_nan=False).encode("utf-8")
    (root / "cap-c1-other.json").write_bytes(mixed_bytes)
    mixed_manifest = {
        "cap-b0": manifest_obj["cap-b0"],
        "cap-b1": manifest_obj["cap-b1"],
        "cap-c0": manifest_obj["cap-c0"],
        "cap-c1-other": {
            "attempt_id": "att-c-other",
            "revision": "rev-cand",
            "workload": "tp-allreduce",
            "rank": 1,
            "world_size": 2,
            "trace_path": "cap-c1-other.json",
            "trace_sha256": hashlib.sha256(mixed_bytes).hexdigest(),
        },
    }
    mm_bytes = json.dumps(mixed_manifest, allow_nan=False).encode("utf-8")
    mm_path = tmp_path / "mixed_attempt_manifest.json"
    mm_path.write_bytes(mm_bytes)
    rep_mixed = compare_manifest_traces(
        root,
        manifest=mm_path,
        manifest_sha256=hashlib.sha256(mm_bytes).hexdigest(),
        workload="tp-allreduce",
        baseline_revision="rev-base",
        candidate_revision="rev-cand",
        policy=_policy(),
    )
    assert rep_mixed["status"] == "unavailable"
    assert rep_mixed["reason"] == "mixed_parent_attempt_id:candidate"

    rep_mixed_mem = compare_multi_rank_traces(
        {0: docs_by_cap["cap-b0"], 1: docs_by_cap["cap-b1"]},
        {0: docs_by_cap["cap-c0"], 1: mixed_cand1},
        _policy(),
    )
    assert rep_mixed_mem["status"] == "unavailable"
    assert rep_mixed_mem["reason"] == "cross_rank_attempt_id_mismatch"


def test_multi_rank_truncated_prefix_marks_global_order_uncertain_without_torch() -> None:
    clean_fp = _synthetic_fp(mean=1.0, l2_norm=2.0)
    drift_fp = _synthetic_fp(mean=2.0, l2_norm=4.0)

    def make_seq_doc(
        att: str,
        cap: str,
        rev: str,
        rank: int,
        ops_out: list[dict],
        *,
        truncated: bool = False,
    ) -> dict:
        recs = [
            {
                "seq": idx,
                "stage": "s",
                "op": "aten.add.Tensor",
                "call_index": idx,
                "inputs": {"in[0]": clean_fp},
                "outputs": {"out": out_fp},
            }
            for idx, out_fp in enumerate(ops_out)
        ]
        return _synthetic_trace(
            attempt_id=att,
            capture_id=cap,
            revision=rev,
            workload="two-rank-three-adds",
            rank=rank,
            world_size=2,
            records=recs,
            truncated=truncated,
        )

    zero_pol = _policy(atol=0.0, rtol=0.0, l2_rel_tol=0.0)
    base_full = {
        0: make_seq_doc("att-b", "b0", "rev-b", 0, [clean_fp, clean_fp, clean_fp]),
        1: make_seq_doc("att-b", "b1", "rev-b", 1, [clean_fp, clean_fp, clean_fp]),
    }
    cand_r1_only = {
        0: make_seq_doc("att-c1", "c1-0", "rev-c1", 0, [clean_fp, clean_fp, clean_fp]),
        1: make_seq_doc("att-c1", "c1-1", "rev-c1", 1, [clean_fp, clean_fp, drift_fp]),
    }
    full_r1 = compare_multi_rank_traces(base_full, cand_r1_only, zero_pol)
    assert full_r1["status"] == "diverged"
    assert full_r1["global_order_certain"] is True
    assert full_r1["coverage_gaps"] == []
    assert full_r1["earliest_divergent_rank"] == 1
    assert full_r1["earliest_divergence"]["rank"] == 1
    assert full_r1["earliest_divergence"]["seq"] == 2

    cand_r0_earlier = {
        0: make_seq_doc("att-c2", "c2-0", "rev-c2", 0, [clean_fp, drift_fp, clean_fp]),
        1: make_seq_doc("att-c2", "c2-1", "rev-c2", 1, [clean_fp, clean_fp, drift_fp]),
    }
    full_r0 = compare_multi_rank_traces(base_full, cand_r0_earlier, zero_pol)
    assert full_r0["status"] == "diverged"
    assert full_r0["global_order_certain"] is True
    assert full_r0["earliest_divergent_rank"] == 0
    assert full_r0["earliest_divergence"]["rank"] == 0
    assert full_r0["earliest_divergence"]["seq"] == 1

    base_asym_cap = {
        0: make_seq_doc("att-ba", "ba0", "rev-b", 0, [clean_fp], truncated=True),
        1: make_seq_doc("att-ba", "ba1", "rev-b", 1, [clean_fp, clean_fp, clean_fp]),
    }
    cand_asym_cap = {
        0: make_seq_doc("att-ca", "ca0", "rev-c", 0, [clean_fp], truncated=True),
        1: make_seq_doc("att-ca", "ca1", "rev-c", 1, [clean_fp, clean_fp, drift_fp]),
    }
    asym_rep = compare_multi_rank_traces(base_asym_cap, cand_asym_cap, zero_pol)
    assert asym_rep["status"] == "diverged"
    assert asym_rep["global_order_certain"] is False
    assert asym_rep["earliest_divergent_rank"] is None
    assert asym_rep["observed_earliest_divergent_rank"] == 1
    assert asym_rep["earliest_divergence"]["rank"] == 1
    assert asym_rep["earliest_divergence"]["seq"] == 2
    assert asym_rep["earliest_divergence"]["global_order_certain"] is False
    assert asym_rep["coverage_gaps"] == [
        "rank_0:trace_truncated_at_seq_1_before_observed_seq_2"
    ]

    base_uniform_cap2 = {
        0: make_seq_doc("att-bu", "bu0", "rev-b", 0, [clean_fp, clean_fp], truncated=True),
        1: make_seq_doc("att-bu", "bu1", "rev-b", 1, [clean_fp, clean_fp], truncated=True),
    }
    cand_uniform_cap2 = {
        0: make_seq_doc("att-cu", "cu0", "rev-c", 0, [clean_fp, drift_fp], truncated=True),
        1: make_seq_doc("att-cu", "cu1", "rev-c", 1, [clean_fp, clean_fp], truncated=True),
    }
    uniform_rep = compare_multi_rank_traces(base_uniform_cap2, cand_uniform_cap2, zero_pol)
    assert uniform_rep["status"] == "diverged"
    assert uniform_rep["global_order_certain"] is True
    assert uniform_rep["coverage_gaps"] == []
    assert uniform_rep["earliest_divergent_rank"] == 0
    assert uniform_rep["earliest_divergence"]["rank"] == 0
    assert uniform_rep["earliest_divergence"]["seq"] == 1


def test_torch_dispatch_capture_skips_empty_and_roundtrips_json(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    x = torch.linspace(0.5, 2.0, steps=8, dtype=torch.float32).reshape(2, 4)

    with NumericalTraceCapture(
        attempt_id="att-0",
        capture_id="cap-0",
        workload="nan-audit",
        revision="rev-base",
    ) as base_cap:
        with base_cap.stage("decode_step"):
            scratch = torch.empty((2, 4), dtype=torch.float32)
            with suspend_numerical_capture():
                scratch.fill_(float("nan"))
            _ = x * 2.0 + 1.0

    nan_bias = torch.tensor(
        [[1.0, 1.0, float("nan"), 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32
    )
    with NumericalTraceCapture(
        attempt_id="att-1",
        capture_id="cap-1",
        workload="nan-audit",
        revision="rev-nan",
    ) as nan_cap:
        with nan_cap.stage("decode_step"):
            _ = x * 2.0 + nan_bias

    base_path = tmp_path / "base_trace.json"
    base_sha = base_cap.write_json(base_path)
    loaded_base, verified_sha = load_numerical_trace(base_path, expected_sha256=base_sha)
    assert verified_sha == base_sha
    assert all("empty" not in rec["op"] for rec in loaded_base["records"])

    nan_doc = nan_cap.to_dict()
    json.dumps(nan_doc, allow_nan=False)
    rep = compare_numerical_traces(loaded_base, nan_doc, _policy())
    assert rep["status"] == "diverged"
    assert rep["first_divergence"]["output_mismatch"]["subtype"] == "nan_introduced"

    all_nan_fp = fingerprint_tensor(torch.full((3,), float("nan"), dtype=torch.float32))
    assert all_nan_fp["finite_numel"] == 0
    assert all_nan_fp["mean"] is None
    json.dumps(all_nan_fp, allow_nan=False)


def test_graph_tap_buffer_matches_unpadded_eager_and_supports_dynamic_token_replay() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    w = torch.randn(6, 4, dtype=torch.float32)
    full_tokens = torch.randn(5, 6, dtype=torch.float32)

    with NumericalTraceCapture(
        attempt_id="att-eager",
        capture_id="cap-eager",
        workload="decode-graph",
        revision="rev-eager",
    ) as eager_cap:
        with eager_cap.stage("decode"):
            _ = torch.relu(full_tokens[:3] @ w)
            _ = torch.relu(full_tokens[:5] @ w)

    static_x = torch.full((8, 6), float("nan"), dtype=torch.float32)
    static_x[:3].copy_(full_tokens[:3])

    with NumericalTraceCapture(
        attempt_id="att-graph",
        capture_id="cap-graph",
        workload="decode-graph",
        revision="rev-graph",
    ) as graph_cap:
        with graph_cap.stage("decode"):
            with graph_cap.graph_region(
                "decode_bucket8",
                device="cpu",
                max_slots=16,
                valid_tokens=3,
                padded_tokens=8,
            ) as g_handle:
                static_mid = static_x @ w
                static_out = torch.relu(static_mid)

            g_handle.materialize_replay()

            g_handle.set_valid_tokens(5)
            with suspend_numerical_capture():
                static_x.fill_(float("nan"))
                static_x[:5].copy_(full_tokens[:5])
                static_mid.copy_(static_x @ w)
                static_out.copy_(torch.relu(static_mid))
            g_handle.tap._slot_metas.clear()
            g_handle.tap.record_tensor(static_x, apply_padding_trim=True)
            g_handle.tap.record_tensor(w, apply_padding_trim=True)
            g_handle.tap.record_tensor(static_mid, apply_padding_trim=True)
            g_handle.tap.record_tensor(static_mid, apply_padding_trim=True)
            g_handle.tap.record_tensor(static_out, apply_padding_trim=True)
            g_handle.materialize_replay()

    rep = compare_numerical_traces(eager_cap.to_dict(), graph_cap.to_dict(), _policy())
    assert rep["status"] == "aligned", rep
    assert rep["compared_ops"] == 4
