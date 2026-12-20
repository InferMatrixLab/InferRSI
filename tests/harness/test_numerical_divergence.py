"""Tests for operator numerical trace capture and offline divergence replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from inferrsi.harness.analyzer.numerical_divergence import (
    NumericalDivergencePolicy,
    compare_multi_rank_traces,
    compare_numerical_traces,
    load_numerical_trace,
    validate_numerical_trace,
)
from inferrsi.harness.profiler.numerical_trace import (
    TRACE_SCHEMA,
    NumericalTraceCapture,
    fingerprint_tensor,
    suspend_numerical_capture,
)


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


def test_importing_trace_and_analyzer_modules_does_not_load_torch() -> None:
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    code = (
        "import sys; "
        "import inferrsi.harness.profiler.numerical_trace; "
        "import inferrsi.harness.analyzer.numerical_divergence; "
        "assert 'torch' not in sys.modules, 'torch leaked on import'; "
        "assert 'numpy' not in sys.modules, 'numpy leaked on import'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_policy_and_trace_schema_validation_reject_invalid_contracts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="atol"):
        NumericalDivergencePolicy(atol=True, rtol=1e-4, l2_rel_tol=1e-4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rtol"):
        NumericalDivergencePolicy(atol=1e-5, rtol=-1e-4, l2_rel_tol=1e-4)
    with pytest.raises(ValueError, match="zero_ratio_tol"):
        NumericalDivergencePolicy(atol=1e-5, rtol=1e-4, l2_rel_tol=1e-4, zero_ratio_tol=1.5)

    with pytest.raises(ValueError, match="world_size"):
        NumericalTraceCapture(workload="qwen-decode", revision="rev-a", rank=2, world_size=2)
    with pytest.raises(ValueError, match="snapshot_dir is required"):
        NumericalTraceCapture(
            workload="qwen-decode",
            revision="rev-a",
            snapshot_ops=("aten.mm",),
        )

    real_dir = tmp_path / "real_snaps"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_snaps"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symbolic link"):
        NumericalTraceCapture(
            workload="qwen-decode",
            revision="rev-a",
            snapshot_dir=sym_dir,
        )

    bad_fp = {
        "shape": [2, 2],
        "dtype": "float32",
        "device": "cpu",
        "numel": 4,
        "valid_numel": 4,
        "finite_numel": 0,
        "nan_count": 4,
        "inf_count": 0,
        "zero_ratio": 0.0,
        "max": 0.0,  # invalid when finite_numel == 0
        "min": None,
        "mean": None,
        "std": None,
        "abs_max": None,
        "l2_norm": None,
        "first_values": ["NaN", "NaN"],
        "last_values": ["NaN", "NaN"],
        "sample_sha256": "0" * 64,
    }
    bad_doc = {
        "schema": TRACE_SCHEMA,
        "workload": "w",
        "revision": "r0",
        "rank": 0,
        "world_size": 1,
        "truncated": False,
        "recorded_ops": 1,
        "include_views": False,
        "op_filter": None,
        "records": [
            {
                "seq": 0,
                "stage": "s",
                "op": "aten.relu.default",
                "call_index": 0,
                "inputs": {"in[0]": bad_fp},
                "outputs": {"out": bad_fp},
            }
        ],
    }
    with pytest.raises(ValueError, match="must be None when finite_numel == 0"):
        validate_numerical_trace(bad_doc)


def test_first_divergence_pinpoints_originating_stage_despite_downstream_amplification() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    x = torch.randn(4, 8, dtype=torch.float32)
    w1 = torch.randn(8, 8, dtype=torch.float32)
    w2 = torch.randn(8, 8, dtype=torch.float32)
    w3 = torch.randn(8, 8, dtype=torch.float32) * 12.0

    def run_clean_graph(revision: str, untracked_offset: float | None) -> dict:
        with NumericalTraceCapture(workload="three-stage-mlp", revision=revision) as cap:
            with cap.stage("stage1_norm"):
                h1 = torch.tanh(x @ w1)
            with cap.stage("stage2_proj"):
                h2_linear = h1 @ w2
                if untracked_offset is not None:
                    with suspend_numerical_capture():
                        h2_linear.add_(untracked_offset)
                h2 = torch.relu(h2_linear)
            with cap.stage("stage3_amplify"):
                _ = h2 @ w3
        return cap.to_dict()

    base_doc = run_clean_graph("rev-baseline", None)
    untracked_doc = run_clean_graph("rev-untracked", 0.02)
    rep_untracked = compare_numerical_traces(base_doc, untracked_doc, _policy())
    assert rep_untracked["status"] == "diverged"
    div_u = rep_untracked["first_divergence"]
    assert div_u["stage"] == "stage2_proj"
    assert "relu" in div_u["op"]
    assert div_u["attribution"] == "untracked_upstream_or_state"
    assert div_u["input_mismatch"] is not None
    assert div_u["output_mismatch"] is not None

    local_cand = json.loads(json.dumps(base_doc))
    local_cand["revision"] = "rev-local-bug"
    # Inject +5e-3 drift at seq 2 (stage2_proj mm) and larger downstream drift at seq 4.
    local_cand["records"][2]["outputs"]["out"]["mean"] += 5e-3
    local_cand["records"][2]["outputs"]["out"]["l2_norm"] += 2e-2
    local_cand["records"][3]["inputs"]["in[0]"]["mean"] += 5e-3
    local_cand["records"][3]["outputs"]["out"]["mean"] += 5e-3
    local_cand["records"][4]["inputs"]["in[0]"]["mean"] += 5e-3
    local_cand["records"][4]["outputs"]["out"]["l2_norm"] += 0.25

    rep_local = compare_numerical_traces(base_doc, local_cand, _policy())
    assert rep_local["status"] == "diverged"
    div_l = rep_local["first_divergence"]
    assert div_l["seq"] == 2
    assert div_l["stage"] == "stage2_proj"
    assert div_l["attribution"] == "local_operator"
    assert div_l["input_mismatch"] is None
    assert div_l["output_mismatch"]["category"] == "numerical_drift"
    json.dumps(rep_local, allow_nan=False)


def test_uninitialized_empty_skipped_and_nan_leak_or_swallow_stays_strict_json() -> None:
    torch = pytest.importorskip("torch")
    x = torch.linspace(0.5, 2.0, steps=8, dtype=torch.float32).reshape(2, 4)

    with NumericalTraceCapture(workload="nan-audit", revision="rev-base") as base_cap:
        with base_cap.stage("decode_step"):
            scratch = torch.empty((2, 4), dtype=torch.float32)
            with suspend_numerical_capture():
                scratch.fill_(float("nan"))
            # Overwrite scratch without reading its uninitialized NaNs via an op output
            y_base = x * 2.0 + 1.0

    with NumericalTraceCapture(workload="nan-audit", revision="rev-clean") as clean_cap:
        with clean_cap.stage("decode_step"):
            _ = torch.empty_like(x)
            y_clean = x * 2.0 + 1.0

    assert torch.equal(y_base, y_clean)
    base_doc = base_cap.to_dict()
    clean_doc = clean_cap.to_dict()
    assert all("empty" not in rec["op"] for rec in base_doc["records"])
    aligned = compare_numerical_traces(base_doc, clean_doc, _policy())
    assert aligned["status"] == "aligned"

    # Candidate leaks NaN in the second op (+ 0/0)
    nan_bias = torch.tensor(
        [[1.0, 1.0, float("nan"), 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32
    )
    with NumericalTraceCapture(workload="nan-audit", revision="rev-nan") as nan_cap:
        with nan_cap.stage("decode_step"):
            _ = x * 2.0 + nan_bias

    nan_doc = nan_cap.to_dict()
    encoded = json.dumps(nan_doc, allow_nan=False)
    assert "NaN" in encoded
    assert nan_doc["health"]["ops_with_nan_outputs"] == 1

    rep_intro = compare_numerical_traces(base_doc, nan_doc, _policy())
    assert rep_intro["status"] == "diverged"
    assert rep_intro["first_divergence"]["category"] == "nan_or_inf_divergence"
    assert rep_intro["first_divergence"]["output_mismatch"]["subtype"] == "nan_introduced"

    rep_swallow = compare_numerical_traces(nan_doc, base_doc, _policy())
    assert rep_swallow["status"] == "diverged"
    assert rep_swallow["first_divergence"]["output_mismatch"]["subtype"] == "nan_swallowed"

    all_nan_fp = fingerprint_tensor(torch.full((3,), float("nan"), dtype=torch.float32))
    assert all_nan_fp["finite_numel"] == 0
    assert all_nan_fp["nan_count"] == 3
    assert all_nan_fp["mean"] is None
    assert all_nan_fp["l2_norm"] is None
    json.dumps(all_nan_fp, allow_nan=False)


def test_graph_tap_buffer_matches_unpadded_eager_and_supports_dynamic_token_replay() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    w = torch.randn(6, 4, dtype=torch.float32)
    full_tokens = torch.randn(5, 6, dtype=torch.float32)

    with NumericalTraceCapture(workload="decode-graph", revision="rev-eager") as eager_cap:
        with eager_cap.stage("decode"):
            _ = torch.relu(full_tokens[:3] @ w)
            _ = torch.relu(full_tokens[:5] @ w)

    static_x = torch.full((8, 6), float("nan"), dtype=torch.float32)
    static_x[:3].copy_(full_tokens[:3])

    with NumericalTraceCapture(workload="decode-graph", revision="rev-graph") as graph_cap:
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

    eager_doc = eager_cap.to_dict()
    graph_doc = graph_cap.to_dict()
    rep = compare_numerical_traces(eager_doc, graph_doc, _policy())
    assert rep["status"] == "aligned", rep
    assert rep["compared_ops"] == 4
    assert graph_doc["records"][2]["call_index"] == 1
    assert graph_doc["records"][2]["inputs"]["in[0]"]["valid_numel"] == 5 * 6
    assert graph_doc["records"][2]["inputs"]["in[0]"]["nan_count"] == 0
    assert graph_doc["records"][2]["inputs"]["in[1]"]["valid_numel"] == 6 * 4

    # Simulate a graph replay divergence on replay 1 output
    drifted_graph = json.loads(json.dumps(graph_doc))
    drifted_graph["revision"] = "rev-graph-drifted"
    drifted_graph["records"][3]["outputs"]["out"]["l2_norm"] += 0.5
    rep_drift = compare_numerical_traces(eager_doc, drifted_graph, _policy())
    assert rep_drift["status"] == "diverged"
    assert rep_drift["first_divergence"]["seq"] == 3
    assert rep_drift["first_divergence"]["execution_mode"] == "graph_replay"
    assert rep_drift["first_divergence"]["graph_id"] == "decode_bucket8"
    assert rep_drift["first_divergence"]["attribution"] == "local_operator"


def test_truncation_inconclusive_and_multi_rank_plus_snapshot_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    x = torch.ones((2, 3), dtype=torch.float32)
    w = torch.full((3, 2), 0.5, dtype=torch.float32)

    snap_dir = tmp_path / "snapshots"
    with NumericalTraceCapture(
        workload="tp-mlp",
        revision="rev-a",
        rank=0,
        world_size=2,
        max_ops=2,
        snapshot_dir=snap_dir,
        snapshot_ops=("aten.mm",),
        max_snapshots=1,
    ) as trunc_a:
        h = torch.relu(x @ w)
        _ = h @ w.T

    with NumericalTraceCapture(
        workload="tp-mlp",
        revision="rev-b",
        rank=0,
        world_size=2,
        max_ops=2,
    ) as trunc_b:
        h = torch.relu(x @ w)
        _ = h @ (w.T * 3.0)

    assert trunc_a.truncated is True
    rep_trunc = compare_numerical_traces(trunc_a.to_dict(), trunc_b.to_dict(), _policy())
    assert rep_trunc["status"] == "inconclusive"
    assert rep_trunc["reason"] == "trace_truncated_before_completion"

    # Snapshot verification & strict JSON file round-trip
    saved_files = list(snap_dir.glob("*.pt"))
    assert len(saved_files) == 1
    snap_payload = torch.load(saved_files[0], map_location="cpu", weights_only=True)
    assert snap_payload["schema"] == TRACE_SCHEMA
    assert "in[0]" in snap_payload["inputs"]

    trace_path = tmp_path / "rank0_trace.json"
    sha = trunc_a.write_json(trace_path)
    loaded_doc, loaded_sha = load_numerical_trace(trace_path, expected_sha256=sha)
    assert loaded_sha == sha
    assert loaded_doc["recorded_ops"] == 2
    with pytest.raises(ValueError, match="SHA-256"):
        load_numerical_trace(trace_path, expected_sha256="0" * 64)

    # Multi-rank localization: Rank 0 aligned, Rank 1 diverges at seq 1
    def rank_trace(revision: str, rank: int, scale: float) -> dict:
        with NumericalTraceCapture(
            workload="tp-allreduce",
            revision=revision,
            rank=rank,
            world_size=2,
        ) as cap:
            with cap.stage("tp_block"):
                y = x @ w
                _ = torch.relu(y * scale)
        return cap.to_dict()

    base_ranks = {0: rank_trace("rev-base", 0, 1.0), 1: rank_trace("rev-base", 1, 1.0)}
    cand_ranks = {0: rank_trace("rev-cand", 0, 1.0), 1: rank_trace("rev-cand", 1, 1.25)}
    multi = compare_multi_rank_traces(base_ranks, cand_ranks, _policy())
    assert multi["status"] == "diverged"
    assert multi["earliest_divergent_rank"] == 1
    assert multi["divergent_ranks"] == [1]
    assert multi["per_rank"][0]["status"] == "aligned"
    assert multi["per_rank"][1]["status"] == "diverged"

    missing = compare_multi_rank_traces(base_ranks, {0: cand_ranks[0]}, _policy())
    assert missing["status"] == "unavailable"
    assert "missing_rank_candidate:1" in missing["coverage_gaps"]


def test_dtensor_placement_metadata_and_sequence_or_sparsity_divergences() -> None:
    torch = pytest.importorskip("torch")

    class _FakeDTensor:
        def __init__(self, local, global_shape: tuple[int, ...], placements: tuple[str, ...]):
            self._local = local
            self.shape = global_shape
            self.placements = placements

        def to_local(self):
            return self._local

    shard_a = _FakeDTensor(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), (2, 4), ("Shard(1)",))
    shard_b = _FakeDTensor(torch.tensor([[1.0, 0.0], [2.0, 0.0]]), (2, 4), ("Replicate()",))
    fp_a = fingerprint_tensor(shard_a)
    fp_b = fingerprint_tensor(shard_b)
    assert fp_a["global_shape"] == [2, 4]
    assert fp_a["placements"] == ["Shard(1)"]

    def wrap_doc(rev: str, out_fp: dict, extra_op: bool = False) -> dict:
        recs = [
            {
                "seq": 0,
                "stage": "tp_out",
                "op": "aten.mm.default",
                "call_index": 0,
                "inputs": {},
                "outputs": {"out": out_fp},
            }
        ]
        if extra_op:
            recs.append({
                "seq": 1,
                "stage": "tp_out",
                "op": "aten.relu.default",
                "call_index": 0,
                "inputs": {"in[0]": out_fp},
                "outputs": {"out": out_fp},
            })
        return {
            "schema": TRACE_SCHEMA,
            "workload": "dtensor-check",
            "revision": rev,
            "rank": 0,
            "world_size": 1,
            "truncated": False,
            "recorded_ops": len(recs),
            "include_views": False,
            "op_filter": None,
            "records": recs,
        }

    rep_place = compare_numerical_traces(wrap_doc("r0", fp_a), wrap_doc("r1", fp_b), _policy())
    assert rep_place["status"] == "diverged"
    assert rep_place["first_divergence"]["category"] == "tensor_contract_mismatch"
    assert rep_place["first_divergence"]["output_mismatch"]["field"] == "distributed_placement"
    assert rep_place["first_divergence"]["attribution"] == "source_operator"

    rep_count = compare_numerical_traces(
        wrap_doc("r0", fp_a), wrap_doc("r1", fp_a, extra_op=True), _policy()
    )
    assert rep_count["status"] == "diverged"
    assert rep_count["first_divergence"]["category"] == "operator_count_mismatch"

    fp_sparse = fingerprint_tensor(torch.tensor([[1.0, 0.0], [2.0, 0.0]]))
    fp_less_sparse = fingerprint_tensor(torch.tensor([[1.0, 1e-7], [2.0, 0.0]]))
    rep_zero = compare_numerical_traces(
        wrap_doc("r0", fp_sparse),
        wrap_doc("r1", fp_less_sparse),
        _policy(atol=1e-3, rtol=1e-3, l2_rel_tol=1e-3, zero_ratio_tol=0.1),
    )
    assert rep_zero["status"] == "diverged"
    assert rep_zero["first_divergence"]["output_mismatch"]["field"] == "zero_ratio"

