"""CPU tests for binding and reduction at the single-device L1 evaluator boundary."""

import json
import time
from types import SimpleNamespace

import pytest

from inferrsi.harness.evaluator import _device_probes as probe
from inferrsi.harness.evaluator._l1_gate import DEFAULT_PROBE_THRESHOLDS
from inferrsi.harness.evaluator._qwen2_replay import select_shapes
from inferrsi.harness.executor.candidates import identity
from tests.fixtures.optional_modules import optional_module


def test_attribution_requires_a_complete_calibrated_path(monkeypatch):
    baseline = ["cast", "reduce_kernel", "scale"]
    fused = ["fused_bf16_norm"]
    eager = object()
    monkeypatch.setattr(probe, "_trace", lambda torch, backend, api, run, x:
                        baseline if run is eager else fused)

    def attribute(candidate, *, measured=baseline, speedup=True):
        return probe._attribute_kernels(
            None, "cuda", None, None, "L1_A", eager, [measured, candidate], ["reduce_kernel"],
            speedup)

    assert attribute(fused) == "torch.nn.functional.rms_norm"
    assert attribute(baseline, speedup=False) == "baseline"
    with pytest.raises(probe.GateFailure, match="trace_attribution_ok"):
        attribute(baseline)
    with pytest.raises(probe.CoverageGap, match="uncalibrated_baseline_trace"):
        attribute(fused, measured=["other"])
    for unverified in (["reduce_kernel", "other"], fused * 2):
        with pytest.raises(probe.CoverageGap, match="unrecognized_candidate_trace"):
            attribute(unverified)


@pytest.mark.parametrize(("first", "second", "verdict", "confirmed"), [
    ("fused", "fused", "PASS", True),
    ("fused", "unchanged", "FAIL", False),
    ("fused", "unknown", "INCONCLUSIVE", None),
    ("unknown", "fused", "INCONCLUSIVE", None),
    ("fused", "unavailable", "INCONCLUSIVE", None),
])
def test_attribution_across_shapes(monkeypatch, tmp_path, first, second, verdict, confirmed):
    import sys
    from contextlib import nullcontext

    from inferrsi.harness.evaluator._l1_gate import evaluate_probe_evidence

    source = tmp_path / "op.py"
    source.write_text("def forward(op, x):\n    return op(x)\n")
    adapter = tmp_path / "adapter"
    adapter.write_text(json.dumps({
        "schema_version": 1, "model": "qwen2", "entries": {"L1_A": "op.py"},
        "expected_kernels": {"L1_A": ["reduce"]}, "graph_required": False,
        "l2_flush_bytes": 1, "tolerances": {"L1_A": {"float16": {}}},
    }))
    corpus = tmp_path / "corpus"
    corpus.write_text("{}")
    manifest = {"backend": "cuda", "device_model": "fixture", "probes": ["L1_A"],
                "assets": {"adapter": adapter, "layer_slice_2l": corpus, "op_shape_corpus": corpus}}
    api = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda n: "fixture",
        set_device=lambda n: None, get_device_properties=lambda n: SimpleNamespace(L2_cache_size=1),
        synchronize=lambda: None,
    )
    cuda_backend = SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))
    torch = SimpleNamespace(
        cuda=api, backends=SimpleNamespace(cuda=cuda_backend), empty=lambda *a, **kw: None,
        uint8=None, inference_mode=nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen2", SimpleNamespace(modeling_qwen2=0))
    archive = SimpleNamespace(SafetensorError=ValueError, safe_open=lambda *a, **kw: nullcontext())
    monkeypatch.setitem(sys.modules, "safetensors", archive)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES", raising=False)
    for name in ("_fingerprints", "_numeric", "_stream_check"):
        monkeypatch.setattr(probe, name, lambda *args: None)
    cases = (({"shape": [1, n, 8], "dtype": "float16"}, n, (None, None), None) for n in (4, 8))
    monkeypatch.setattr(probe, "_op_cases", lambda *args: cases)
    monkeypatch.setattr(probe, "_measure_abba", lambda *args: {"gain_pct": 25, "order_bias_pct": 0})
    traces = {
        "fused": ["reduce", "fused", "fused"],
        "unchanged": ["reduce", "reduce"],
        "unknown": ["reduce", "unknown", "fused", "reduce"],
        "unavailable": [None],
    }
    events = iter(traces[first] + traces[second])

    def profile(*args):
        event = next(events)
        if event is None:
            raise probe.CoverageGap("device_trace_unavailable")
        return [event]

    monkeypatch.setattr(probe, "_trace", profile)
    plan = {"required_probes": ["L1_A"]}
    evidence = probe.run_device_probes(manifest, plan, source, source, time.time() + 10)
    assert len(evidence["workloads"]["L1_A"]["cases"]) == 2
    assert evidence.get("trace_attribution_ok") is confirmed
    decision = evaluate_probe_evidence(plan, evidence, candidate_files={"op.py"})
    assert decision["verdict"] == verdict
    if verdict == "FAIL":
        assert decision["private_reason"] == "trace_attribution_failed"
        assert decision["allow_downstream"] is False


def test_straight_line_entry_executes_candidate_arithmetic():
    torch = optional_module("torch")
    api = SimpleNamespace(Stream=None)
    text = b"""import torch
def forward(op, x):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 0.001)
    return op(normalized.to(x.dtype)) * 0.5
"""
    entry = probe._load_entry(text, "cuda", "L1_A")
    x = torch.tensor([[0.4, -0.5, 0.6]], device="cpu")
    op = torch.sigmoid
    actual = entry.bind(torch, api, op)(x)
    expected = torch.sigmoid(x / torch.sqrt(x.square().mean(-1, keepdim=True) + 0.001)) * 0.5
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "body",
    [
        "return torch.sigmoid(x)",  # Missing import.
        "return op(missing)",
        "return x.unregistered_method()",
        "return x.shape",
        "op = x\n    return op(x)",
    ],
)
def test_unbound_or_unsupported_source_is_a_coverage_gap(body):
    source = f"def forward(op, x):\n    {body}\n".encode()
    with pytest.raises(probe.CoverageGap):
        probe._load_entry(source, "cuda", "L1_A")


def test_async_entry_returns_event_without_an_implicit_device_drain():
    from contextlib import nullcontext

    operations = []

    class Stream:
        def wait_stream(self, caller):
            operations.append("fork")

        def record_event(self):
            operations.append("event")
            return "ready"

    api = SimpleNamespace(Stream=Stream, current_stream=Stream, stream=lambda s: nullcontext())
    source = b"""import torch
def forward(op, x):
    producer = torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        output = op(x) + 5
    completion = producer.record_event()
    return output, completion
"""
    fn = probe._load_entry(source, "cuda", "L1_A").bind(None, api, lambda x: x * 2)
    assert fn(3) == (11, "ready")
    assert operations == ["fork", "event"]


@pytest.mark.parametrize("change", ["content", "mode", "extra", "deleted"])
def test_loading_binds_contents_modes_and_members_to_admitted_id(tmp_path, change):
    roots = [tmp_path / "base", tmp_path / "candidate"]
    for root in roots:
        root.mkdir()
        (root / "op.py").write_text("def forward(op, x):\n    return op(x)\n")
        (root / "data.txt").write_text("constant")
    ids = tuple(identity(r) for r in roots)
    descriptor = {"L1_A": "op.py"}
    snapshots = [probe._snapshot_source(r, {"op.py"}, sid) for r, sid in zip(roots, ids)]
    assert probe._entries(snapshots, descriptor, ["L1_A"], "cuda")[0]["L1_A"]
    if change == "content":
        (roots[1] / "op.py").write_text("def forward(op, x):\n    return x\n")
    elif change == "mode":
        (roots[1] / "data.txt").chmod(0o755)
    elif change == "extra":
        (roots[1] / "extra.cfg").touch()
    else:
        (roots[1] / "op.py").unlink()
    with pytest.raises(probe.SnapshotChanged):
        probe._snapshot_source(roots[1], {"op.py"}, ids[1])


def test_excluded_change_cannot_be_covered_by_an_unchanged_operator(tmp_path):
    base, candidate = tmp_path / "base", tmp_path / "candidate"
    for root in (base, candidate):
        root.mkdir()
        (root / "op.py").write_text("def forward(op, x):\n    return op(x)\n")
    (candidate / "model.py").write_text("change = 1")
    with pytest.raises(probe.CoverageGap, match="outside_replayed"):
        probe._entries(
            [probe._snapshot_source(r, {"op.py"}, identity(r)) for r in (base, candidate)],
            {"L1_A": "op.py"}, ["L1_A"], "cuda",
        )


def test_invalid_adapter_preserves_snapshot_drift_and_internal_errors(tmp_path, monkeypatch):
    entry = tmp_path / "op.py"
    entry.write_bytes(b"def forward(op, x):\n    return op(x)\n")
    original = identity(entry)
    adapter = tmp_path / "adapter"
    assets = {"adapter": adapter, "op_shape_corpus": adapter, "layer_slice_2l": adapter}
    manifest = {"backend": "cuda", "probes": ["L1_A"], "assets": assets}
    args = (manifest, {"required_probes": ["L1_A"]}, entry, entry, time.time() + 10)
    adapter.write_text("{}")
    entry.write_bytes(entry.read_bytes() + b"\n")
    assert probe.run_device_probes(*args, snapshot_ids=(original, original))["status"] == (
        "input_changed"
    )
    adapter.write_text(json.dumps({"schema_version": 1, "model": "qwen2", "graph_required": False,
                                   "entries": {"L1_A": "op.py"}}))

    def broken_backend(_):
        raise KeyError("implementation fault")

    monkeypatch.setattr(probe, "_allocation", broken_backend)
    with pytest.raises(KeyError, match="implementation fault"):
        probe.run_device_probes(*args)


def test_missing_readelf_fingerprints_the_loaded_library_bytes(tmp_path, monkeypatch):
    import hashlib

    from inferrsi.harness.evaluator import _device_runtime

    library = tmp_path / "libtorch_cuda.so"
    library.write_bytes(b"native fixture")
    torch = SimpleNamespace(__version__="fixture", _C=SimpleNamespace(__file__=library))
    monkeypatch.setattr(_device_runtime, "_mapped_paths", lambda: {library})
    monkeypatch.setattr(_device_runtime.shutil, "which", lambda _: None)
    expected = hashlib.sha256(library.read_bytes()).hexdigest()
    assert _device_runtime.fingerprints(torch, probe, "cuda")["native_build_ids"] == {
        library.name: expected
    }


def test_single_file_identity_without_posix_open_flags(tmp_path, monkeypatch):
    import os

    source = tmp_path / "candidate.py"
    data = b"value = 17\r\n"
    source.write_bytes(data)
    original = identity(source)
    for flag in ("O_NOFOLLOW", "O_NONBLOCK"):
        monkeypatch.delattr(os, flag, raising=False)
    logical = "kernels/op.py"
    records, contents = probe._snapshot_source(source, {logical}, original)
    assert records[logical]["sha256"] == original
    assert contents == {logical: data}


def test_timing_requires_repeated_degradation_and_distinguishes_alignment_and_noise():
    def row(seq, gain, second, bias=0):
        return {
            "shape": [1, seq, 64],
            "stride": [seq * 64, 64, 1],
            "dtype": "float16",
            "first": {"gain_pct": gain, "order_bias_pct": bias},
            "second": {"gain_pct": second, "order_bias_pct": bias},
        }

    rows = [row(63, 21, 20), row(64, 1, 1), row(95, -12, -8), row(113, -32, 10, 8)]
    timing = probe._timing_summary(rows, DEFAULT_PROBE_THRESHOLDS, 8)
    assert timing["max_single_shape_degradation_pct"] == 8
    assert timing["center_gain_pct"] == 20
    assert timing["noise_exceeded"] and timing["speedup_pct"] == 20
    for alignment in (None, 16, 7):
        assert probe._timing_summary(rows, DEFAULT_PROBE_THRESHOLDS, alignment)["center_gain_pct"]
    rows[0]["calibrated_alignment_neighbors"] = [64]
    for order in (rows, rows[::-1]):
        assert probe._timing_summary(order, DEFAULT_PROBE_THRESHOLDS, 16)["center_gain_pct"] == 0
    assert probe._timing_summary(rows[:2], DEFAULT_PROBE_THRESHOLDS, 5)["center_gain_pct"] == 20
    other = [row(48, 30, 31), row(49, 0, 0)]
    for order in (rows + other, other + rows):
        cliff = probe._timing_summary(order, DEFAULT_PROBE_THRESHOLDS, 16)
        assert cliff["center_gain_pct"] == 30 and cliff["neighbor_loss_ratio"] == 1
    rows[1]["stride"] = [64 * 64, 1, 64]
    assert not probe._neighbors(*rows[:2])
    assert probe._timing_summary(rows[:2], DEFAULT_PROBE_THRESHOLDS, 5)["center_gain_pct"] == 0


@pytest.mark.parametrize("block", [0, 2, 4, 5])
def test_unmeasurable_pilot_or_timed_block_is_a_coverage_gap(monkeypatch, block):
    clock = iter(t for i in range(6) for t in (float(i), i + (0.0 if i == block else 0.1)))
    monkeypatch.setattr(probe.time, "perf_counter", lambda: next(clock))
    api = SimpleNamespace(synchronize=lambda: None)
    flush = SimpleNamespace(zero_=lambda: None)
    runs = (lambda x: x, lambda x: x)
    with pytest.raises(probe.CoverageGap, match="invalid_timing_sample"):
        probe._measure_abba(api, runs, 1, flush, time.time() + 5)


def test_order_bias_and_retest_noise_are_invariant_to_random_start_order(monkeypatch):
    api = SimpleNamespace(synchronize=lambda: None)
    flush = SimpleNamespace(zero_=lambda: None)
    runs = (lambda x: x, lambda x: x)

    def measure(reverse, timed_durations):
        # Two 4-iteration pilots (0.03s each -> repeats=4) plus four timed blocks.
        durations = [0.12, 0.12, *timed_durations]
        ticks = []
        cursor = 0.0
        for dt in durations:
            ticks.extend((cursor, cursor + dt))
            cursor += dt + 1.0
        clock = iter(ticks)
        monkeypatch.setattr(probe.time, "perf_counter", lambda: next(clock))
        monkeypatch.setattr(probe.secrets, "randbelow", lambda _: reverse)
        return probe._measure_abba(api, runs, 1, flush, time.time() + 5)

    # Identical order effect: A-first has B/A=1.051, B-first has B/A=1.000.
    abba = measure(0, [1.0, 1.051, 1.0, 1.0])
    baab = measure(1, [1.0, 1.0, 1.0, 1.051])
    assert abba["order"] == "ABBA" and baab["order"] == "BAAB"
    assert abba["gain_pct"] == pytest.approx(-2.55)
    assert baab["gain_pct"] == pytest.approx(abba["gain_pct"])
    assert abba["order_bias_pct"] == pytest.approx(5.1)
    assert baab["order_bias_pct"] == pytest.approx(abba["order_bias_pct"])

    summaries = [
        probe._timing_summary(
            [{"shape": [1, 63, 64], "dtype": "bfloat16", "first": trial, "second": dict(trial)}],
            DEFAULT_PROBE_THRESHOLDS,
            None,
        )
        for trial in (abba, baab)
    ]
    assert summaries[0] == summaries[1]
    assert summaries[0]["noise_exceeded"] is True


@pytest.mark.parametrize("spike", [False, True])
def test_lookup_pairs_use_all_shape_pools_without_duplicate_samples(spike):
    def rows(lengths):
        return [
            {
                "shape": [1, n, 64],
                "stride": [n * 64, 64, 1],
                "dtype": "float16",
                "quantization": "none",
                "tp_local_width": 64,
                "baseline_time_share": 0.05,
            }
            for n in lengths
        ]

    corpus = {
        "schema_version": 1,
        "real": rows(range(30, 50)),
        "non_aligned": rows(range(51, 81)),
        "holdout": rows([50, *range(81, 90)]),
    }
    sample = select_shapes(corpus, [49, 51, 49], 64, DEFAULT_PROBE_THRESHOLDS, spike)
    lengths = [row["shape"][1] for row in sample["shapes"]]
    assert {49, 50, 51} <= set(lengths)
    assert len(lengths) == len(set(lengths))
    assert sample["counts"] == {
        "real": 16, "non_aligned": 24 if spike else 16, "clues": 3, "holdout_backfill": 5,
    }


@pytest.mark.parametrize("stale_on", [None, 1, 2])
def test_graph_replays_reject_previous_rmsnorm_output_even_with_loose_tolerance(stale_on):
    from contextlib import contextmanager, nullcontext

    torch = optional_module("torch")
    x = torch.tensor([[-2.0, -1.0, 0.5, 1.0]])
    tolerance = {"atol": 2, "rtol": 0, "cosine_min": 0.1}
    active = None

    def rms(tensor):
        return torch.nn.functional.rms_norm(tensor, (4,))

    class Graph:
        replays = 0

        def replay(self):
            self.replays += 1
            if not self.candidate or self.replays != stale_on:
                self.output.copy_(rms(self.static))

    @contextmanager
    def capture(graph):
        nonlocal active
        active = graph
        try:
            yield
        finally:
            active = None

    def bound(candidate):
        def run(tensor):
            output = rms(tensor)
            if active is not None:
                active.output, active.static, active.candidate = output, tensor, candidate
            return output

        return run

    api = SimpleNamespace(
        Stream=lambda: SimpleNamespace(wait_stream=lambda stream: None),
        current_stream=lambda: None,
        stream=lambda stream: nullcontext(),
        synchronize=lambda: None,
        CUDAGraph=Graph,
        graph=capture,
        reset_peak_memory_stats=lambda: None,
        memory_allocated=lambda: 0,
        max_memory_allocated=lambda: 3,
    )
    assert probe._close(torch, rms(x), rms(x * 1.125 + 1 / 7), tolerance)
    args = (torch, api, [bound(False), bound(True)], x, rms, tolerance, "cuda")
    if stale_on is None:
        assert probe._graph_check(*args) == [3, 3]
    else:
        with pytest.raises(probe.GateFailure, match="graph_replay_ok"):
            probe._graph_check(*args)


def test_device_qualification_and_missing_assets_precede_torch(monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(probe.CoverageGap, match="single_cuda"):
        probe._allocation("cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "1")
    with pytest.raises(probe.CoverageGap, match="single_ascend"):
        probe._allocation("npu")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    probe._allocation("npu")
    monkeypatch.delenv("ASCEND_RT_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(probe.CoverageGap, match="single_ascend"):
        probe._allocation("npu")
    manifest = {"backend": "npu", "assets": {}, "probes": ["L1_A"]}
    result = probe.run_device_probes(
        manifest, {"required_probes": ["L1_A"]}, tmp_path, tmp_path, time.time() + 10
    )
    assert result["status"] == "inconclusive" and result["device_executed"] is False
    assert set(result["missing_assets"]) == {"adapter", "layer_slice_2l", "op_shape_corpus"}


def test_delayed_join_enters_side_stream_before_an_inline_tensor_operation():
    from contextlib import contextmanager

    calls = []

    @contextmanager
    def scope(s):
        calls.append("side")
        yield
        calls.append("caller")

    api = SimpleNamespace(Stream=object, stream=scope)
    torch = SimpleNamespace(sigmoid=lambda x: calls.append("inline") or x)
    source = b"""import torch
def forward(op, x):
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        y = torch.sigmoid(x)
    return y
"""
    fn = probe._load_entry(source, "cuda", "L1_A").bind(
        torch, api, None, on_stream_enter=lambda: calls.append("delay")
    )
    assert fn(2) == 2
    assert calls == ["side", "delay", "inline", "caller"]


@pytest.mark.parametrize(
    ("logical", "operator_path", "compile_path"),
    [("models/source.py", "different.py", None),
     ("models/source.cpp", "models/source.cpp", "different.cpp")],
)
def test_single_file_entry_matches_frozen_logical_name_before_build(
    tmp_path,
    monkeypatch,
    logical,
    operator_path,
    compile_path,
):
    from inferrsi.harness.evaluator import _native_probe

    monkeypatch.setattr(
        _native_probe, "inspect_build", lambda *a: pytest.fail("mismatched entry reached compiler")
    )
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def forward(op, x):\n    return op(x)\n")
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "model": "qwen2",
                "graph_required": False,
                "cxx17_syntax_entry": compile_path,
                "entries": {"L1_A": operator_path},
            }
        )
    )
    manifest = {
        "backend": "cuda",
        "probes": ["L1_A"],
        "assets": {"adapter": adapter, "op_shape_corpus": "unused", "layer_slice_2l": "unused"},
    }
    result = probe.run_device_probes(
        manifest,
        {"required_probes": ["L1_A"]},
        candidate,
        candidate,
        time.time() + 30,
        single_file_entry=logical,
    )
    assert result["coverage_gaps"] == ["single_file_entry_mismatch"]
    assert result["device_executed"] is False


def test_shape_specialization_requires_evidence_for_the_actual_finding_entry():
    paths = {"L1_A": "kernels/norm.py", "L1_B": "models/decoder.py"}
    required = ["L1_B", "shape_domain_sweep", "lookup_neighbor_pair"]
    findings = [{"file": paths["L1_B"], "probe": name} for name in required[1:]]
    observed = {"L1_B": {"L1_B", "precision_reference"}}
    assert set(probe._covered_probes(required, findings, paths, observed)) == {"L1_B"}
    observed["L1_A"] = set(required[1:])
    assert set(probe._covered_probes(required, findings, paths, observed)) == {"L1_B"}
    bound = [{**f, "file": paths["L1_A"]} for f in findings]
    assert set(probe._covered_probes(required, bound, paths, observed)) == set(required)


def test_one_clean_sample_is_inconclusive_until_a_retest_confirms_degradation():
    row = {
        "shape": [1, 63, 64],
        "dtype": "float16",
        "first": {"gain_pct": -21, "order_bias_pct": 8},
        "second": {"gain_pct": -20, "order_bias_pct": 1},
    }
    evidence = {}
    assert not probe._record_timing(row, [], evidence, DEFAULT_PROBE_THRESHOLDS, None)
    assert evidence["timing"]["noise_exceeded"]
    row["retest"] = {"gain_pct": -17, "order_bias_pct": 2}
    assert probe._record_timing(row, [], evidence, DEFAULT_PROBE_THRESHOLDS, None)
    assert evidence["status"] == "failed"
    assert evidence["timing"]["max_single_shape_degradation_pct"] == 17


def test_cache_failure_needs_an_independent_same_content_control():
    torch = optional_module("torch")
    original = torch.tensor([-0.5, 0.5], device="cpu")
    api = SimpleNamespace(synchronize=lambda: None)
    limits = {"atol": 0.000001, "rtol": 0.000001, "cosine_min": 0.9999}
    cached = {}

    def keep(x):
        return x.clone()

    def by_address(x):
        return cached.setdefault(x.data_ptr(), x.clone())

    for candidate, failure in (
        (lambda x: x if torch.equal(x, original) else -x, "precision_ok"),
        (by_address, "cache_aliasing_ok"),
    ):
        evidence = {}
        with pytest.raises(probe.GateFailure, match=failure):
            probe._numeric(torch, api, [keep, candidate], original, keep, limits, evidence)
        assert evidence["device_executed"]
        if failure == "cache_aliasing_ok":
            assert evidence["numeric_failure"]["same_content_new_address_ok"]
