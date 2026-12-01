"""Graph identity, selective replay, and multi-rank rollback contracts."""

from types import SimpleNamespace

import pytest
from native_fixture import Captured, FakeCudaBackend, FakeDescriptor, FakeGraphEngine
from test_native_serve import MODULE, TARGET, _assert_ok, _launch, _patch, _status

from inferrsi.box.kernel.witness import WitnessWindow, capture_scope, record_hit
from inferrsi.box.repos.vllm_common.graph_guard import GraphReplayGuard, StaleGraphReplayError
from inferrsi.box.repos.vllm_common.recapture import Recapture


def test_graph_guard_distinguishes_replay_and_capture_without_epoch_reuse():
    guard = GraphReplayGuard()
    desc = FakeDescriptor("FULL", 1, 1)
    original, candidate = object(), object()
    guard.stamp("FULL", desc, original, (TARGET,))
    baseline = guard.snapshot()
    window = WitnessWindow((TARGET,), track_graphs=True)
    with capture_scope():
        record_hit(TARGET)
        guard.replay("FULL", desc, original, lambda: None)
    record_hit(TARGET)
    guard.replay("FULL", desc, original, lambda: "observed")
    assert window.finish()[1][TARGET] == {
        "calls": 2,
        "hit": True,
        "eager_calls": 1,
        "replay_calls": 1,
        "capture_calls": 1,
    }
    assert guard.replay_buckets == {"1": 1}
    guard.advance({"FULL"})
    prior_epoch = guard.code_epoch
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, original)
    guard.stamp("FULL", desc, candidate)
    guard.restore(baseline)
    assert guard.check_before_replay("FULL", desc, original) == (TARGET,)
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, candidate)
    guard.advance({"FULL"})
    assert guard.code_epoch > prior_epoch


def test_recapture_restores_owned_handles_and_releases_candidate():
    from time import monotonic

    worker = SimpleNamespace(synchronize_device=lambda: None)
    engine = FakeGraphEngine(FakeCudaBackend(), worker)
    graphs = Recapture(engine)
    baseline = graphs.snapshot()
    original_entries = engine.graphs
    original_pool = engine.manager.pool
    original_events = engine.params.events[1]
    original_workspaces = engine.params.workspaces[1]
    original_handles = engine.params.handles[1]
    original_decode_table = engine.manager._decode_descs

    selected = graphs.plan([1])
    assert graphs.rebuild(selected, (TARGET,), monotonic() + 3)["eager_sizes"] == [2]
    assert engine.params.events[1] is not original_events
    candidate = graphs.snapshot()
    assert engine.manager.dispatch(2, 2).cg_mode == "NONE"
    assert candidate.entries[0].released is False
    graphs.restore(baseline)
    assert engine.graphs is original_entries
    assert engine.manager._decode_descs is original_decode_table
    assert engine.manager.pool is original_pool
    assert engine.params.events[1] is original_events
    assert engine.params.workspaces[1] is original_workspaces
    assert engine.params.handles[1] is original_handles
    graphs.release((candidate,), (baseline,))
    assert all(graph.released for graph in candidate.entries)
    assert all(not graph.released for graph in baseline.entries)
    key = selected[0]
    engine.graphs[key] = Captured(1)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(key)


def _generate(box, prompt):
    return _assert_ok(
        box.check(
            "generate",
            {
                "prompt": prompt,
                "sampling_params": {"max_tokens": 2},
            },
        )
    )


def test_graph_change_switches_buckets_and_undo_resumes_original_replay(tmp_path):
    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=True)
    try:
        base = _generate(box, "graph-narrow")
        assert base["output"]["token_ids"] == [1, 2]
        assert base["participants"]["workers/rank0"]["replay_buckets"] == {"1": 2}
        patch = _patch(box, "graph-edit")
        assert box.install(patch)["code"] == "restart_required"
        assert box.install(patch, rebuild=["recapture"], sizes=[3])["code"] == "invalid_request"
        installed = _assert_ok(box.install(patch, rebuild=["recapture"], sizes=[1]))
        for rank in range(4):
            proof = installed["participants"][f"workers/rank{rank}"]["graphs"]
            assert proof["captured_sizes"] == [1]
            assert proof["eager_sizes"] == [2]
            assert proof["capture_calls"][TARGET] == 1
        narrow = _generate(box, "graph-narrow")
        assert narrow["output"]["token_ids"] == [6, 7]
        assert narrow["witnesses"][TARGET]["replay_calls"] == 8
        assert narrow["witnesses"][TARGET]["eager_calls"] == 0
        assert narrow["witnesses"][TARGET]["capture_calls"] == 0
        wide = _generate(box, "graph-wide")
        assert wide["output"]["token_ids"] == [6, 7]
        assert wide["witnesses"][TARGET]["replay_calls"] == 0
        assert wide["witnesses"][TARGET]["eager_calls"] == 8
        undone = _assert_ok(box.uninstall())
        assert undone["participants"]["workers/rank0"]["graphs"]["captured_sizes"] == [1, 2]
        restored = _generate(box, "graph-wide")
        assert restored["output"]["token_ids"] == [1, 2]
        assert restored["participants"]["workers/rank3"]["replay_buckets"] == {"2": 2}
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]


def test_one_rank_graph_failure_reverses_and_timeout_quarantines(tmp_path):
    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=True)
    try:
        fault = box.install(_patch(box, "graph-fault"), rebuild=["recapture"], sizes=[1])
        assert fault["code"] == "rolled_back", fault
        assert fault["details"]["commit_errors"] == {"workers/rank2": "rebuild_failed"}
        assert all(
            fault["details"]["participants"][f"workers/rank{rank}"]["graphs"]["captured_sizes"]
            == [1, 2]
            for rank in range(4)
        )
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]
        timeout = box.install(_patch(box, "graph-timeout"), rebuild=["recapture"], sizes=[1])
        assert timeout["code"] == "in_doubt"
        assert box.source(MODULE)["code"] == "in_doubt"
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _assert_ok(box.reset("respawn"))["old_domain_empty"]
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]
    finally:
        assert box.close()


@pytest.mark.parametrize("graphs", [False, True])
def test_native_jit_witness_and_graph_recapture(tmp_path, graphs):
    from inferrsi.box.patch import PatchSpec

    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=graphs, use_jit=True)
    try:
        target = f"{MODULE}:render_kernel"
        original = _generate(box, "warm-parent")
        assert original["witnesses"][target]["triton_launches"] == 8
        source = _assert_ok(box.source(MODULE))
        assert source["bindings"]["render_kernel"]["kind"] == "triton_jit"
        patch = PatchSpec(
            patch_id="jit-native",
            module=MODULE,
            instance_id=box.identity.instance_id,
            generation=box.identity.generation,
            base_hash=source["source_hash"],
            targets=("render_kernel", "render_token"),
            source=source["source"]
            .replace("return 1 + value", "return 9 + value")
            .replace(
                "return value + 1",
                "return value + 6",
            ),
        )
        options = {"rebuild": ["recapture"], "sizes": [1]} if graphs else {}
        installed = _assert_ok(box.install(patch, **options))
        for rank in range(4):
            worker = installed["participants"][f"workers/rank{rank}"]
            assert worker["triton"][target]["compiled_cache_entries"] == int(graphs)
            if graphs:
                assert worker["graphs"]["triton"][target]["triton_launches"] == 1

        output = _generate(box, "graph-narrow")
        assert output["output"]["token_ids"] == [9, 10]
        proof = output["witnesses"][target]
        assert proof["compiled_cache_entries"] == 4
        assert proof["triton_launches"] == (0 if graphs else 8)
        if graphs:
            assert proof["replay_calls"] == 8
            assert proof["capture_calls"] == 0
            fallback = _generate(box, "graph-wide")
            assert fallback["output"]["token_ids"] == [9, 10]
            assert fallback["witnesses"][target]["triton_launches"] == 8

        undone = _assert_ok(box.uninstall())
        for rank in range(4):
            worker = undone["participants"][f"workers/rank{rank}"]
            assert worker["triton"][target]["compiled_cache_entries"] == 1
        assert _generate(box, "warm-parent")["output"]["token_ids"] == [1, 2]
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]
