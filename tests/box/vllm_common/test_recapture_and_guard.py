"""Graph identity, selective replay, and multi-rank rollback contracts."""

import weakref
from types import SimpleNamespace

import pytest
from native_fixture import Captured, FakeCudaBackend, FakeDescriptor, FakeGraphEngine
from test_native_serve import MODULE, TARGET, _assert_ok, _launch, _patch, _status

from inferrsi.box.kernel.witness import WitnessWindow, capture_scope, record_hit
from inferrsi.box.patch import PatchSpec
from inferrsi.box.protocol import Command, Identity, decode, source_hash
from inferrsi.box.repos.vllm_common.config import VllmConfig
from inferrsi.box.repos.vllm_common.graph_guard import GraphReplayGuard, StaleGraphReplayError
from inferrsi.box.repos.vllm_common.recapture import Recapture
from inferrsi.box.repos.vllm_common.worker_base import WorkerService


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


def test_group_finalize_drops_retired_references_before_empty_cache(tmp_path, monkeypatch):
    import importlib
    import sys
    from time import monotonic

    class Sentinel:
        pass

    reset_observations: list[dict[str, bool]] = []

    class UpdatableCaptured(Captured):
        def __init__(self, offset, payload):
            super().__init__(offset)
            self.tasks = [payload, self]
            self.provider_sizes = {payload: offset}
            self.capture_resources = {"payload": payload, "self": self}

        def reset(self):
            assert self.tasks == []
            assert self.provider_sizes == {}
            assert self.capture_resources == {}
            reset_observations.append(
                {
                    "tasks_empty": not self.tasks,
                    "provider_sizes_empty": not self.provider_sizes,
                    "capture_resources_empty": not self.capture_resources,
                }
            )
            super().reset()

    mod_name = "box_finalize_release_target"
    mod_path = tmp_path / f"{mod_name}.py"
    base_source = "def step(value):\n    return value + 1\n"
    mod_path.write_text(base_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(mod_name)
    try:
        tracked: dict[str, weakref.ref] = {}
        empty_cache_snapshots: list[dict[str, bool]] = []

        def record_empty_cache():
            empty_cache_snapshots.append({name: ref() is not None for name, ref in tracked.items()})

        class TrackingBackend(FakeCudaBackend):
            @property
            def npu(self):
                return SimpleNamespace(
                    graph_pool_handle=Sentinel,
                    empty_cache=record_empty_cache,
                )

        class TrackingGraphEngine(FakeGraphEngine):
            def __init__(self, backend, worker):
                super().__init__(backend, worker)
                self.manager.pool = Sentinel()
                self.pool = self.manager.pool
                self.manager.hidden_states = Sentinel()
                self.params.workspaces = {1: Sentinel(), 2: Sentinel()}
                self.fail_after_first = False
                self.last_payload = None

            def capture(self, desc):
                payload = Sentinel()
                graph = UpdatableCaptured(desc.num_tokens, payload)
                self.manager.graphs[desc] = graph
                self.manager.hidden_states = Sentinel()
                self.params.workspaces[desc.num_tokens] = Sentinel()
                self.params.events[desc.num_tokens].append(Sentinel())
                self.manager._graphs_captured = True
                self.last_payload = payload
                if self.fail_after_first:
                    raise RuntimeError("injected capture failure")

        worker = SimpleNamespace(
            rank=0,
            device=SimpleNamespace(type="cuda", index=0),
            model_runner=SimpleNamespace(execute_model_state=None),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
            synchronize_device=lambda: None,
        )
        backend = TrackingBackend()
        engine = TrackingGraphEngine(backend, worker)
        graphs = Recapture(engine)
        identity = Identity("inst-release", "lease-0", "workers/rank0", 0, "act-0")
        config = VllmConfig(
            model="fixture",
            allowed_modules=(mod_name,),
            allowed_targets=(f"{mod_name}:step",),
            source_roots={mod_name: str(tmp_path)},
        )
        service = WorkerService(
            worker,
            backend,
            config,
            identity,
            native_http=True,
            graphs=graphs,
            prefix_cache_enabled=False,
        )

        baseline_desc, baseline_graph = next(iter(engine.graphs.items()))
        baseline_pool = engine.manager.pool
        baseline_hidden = engine.manager.hidden_states
        tracked["baseline_graph"] = weakref.ref(baseline_graph)
        tracked["baseline_pool"] = weakref.ref(baseline_pool)
        tracked["baseline_hidden"] = weakref.ref(baseline_hidden)
        del baseline_graph, baseline_pool, baseline_hidden

        def make_command(op, op_id, payload, expected):
            return Command(op, op_id, f"txn-{op_id}", monotonic() + 5, expected, payload)

        patch_payload = {
            **PatchSpec(
                patch_id="p1",
                module=mod_name,
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 2"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        install_cmd = make_command("install", "op-install", patch_payload, identity)
        assert "authorized" in service.prepare(install_cmd, grouped=True)
        install_reply = decode(service.group_commit(install_cmd, False))
        assert install_reply["code"] == "ok"
        assert service.group_finalize(install_cmd) is True
        assert empty_cache_snapshots == []

        cand_graph = next(iter(engine.graphs.values()))
        tracked["cand_graph"] = weakref.ref(cand_graph)
        tracked["cand_payload"] = weakref.ref(engine.last_payload)
        tracked["cand_pool"] = weakref.ref(engine.manager.pool)
        tracked["cand_hidden"] = weakref.ref(engine.manager.hidden_states)
        tracked["cand_workspace"] = weakref.ref(engine.params.workspaces[1])
        engine.last_payload = None
        del cand_graph

        installed_id = Identity.parse(install_reply["identity"])
        uninstall_cmd = make_command("uninstall", "op-uninstall", {"patch_id": None}, installed_id)
        assert "authorized" in service.prepare(uninstall_cmd, grouped=True)
        uninstall_reply = decode(service.group_commit(uninstall_cmd, False))
        assert uninstall_reply["code"] == "ok"
        assert service.group_finalize(uninstall_cmd) is True

        assert len(empty_cache_snapshots) == 1
        assert reset_observations == [
            {
                "tasks_empty": True,
                "provider_sizes_empty": True,
                "capture_resources_empty": True,
            }
        ]
        assert empty_cache_snapshots[0] == {
            "baseline_graph": True,
            "baseline_pool": True,
            "baseline_hidden": True,
            "cand_graph": False,
            "cand_payload": False,
            "cand_pool": False,
            "cand_hidden": False,
            "cand_workspace": False,
        }
        assert engine.manager.run_fullgraph(baseline_desc) == 1

        # A no-graph mutation (reset_state) must not spuriously invoke empty_cache.
        empty_cache_snapshots.clear()
        restored_id = Identity.parse(uninstall_reply["identity"])
        reset_cmd = make_command("reset_state", "op-reset", {}, restored_id)
        assert "authorized" in service.prepare(reset_cmd, grouped=True)
        reset_reply = decode(service.group_commit(reset_cmd, False))
        assert reset_reply["code"] == "ok"
        assert service.group_finalize(reset_cmd) is True
        assert empty_cache_snapshots == []

        # Rollback after a failed capture must free partial graphs & state before empty_cache.
        empty_cache_snapshots.clear()
        restored_id = Identity.parse(reset_reply["identity"])
        fail_payload = {
            **PatchSpec(
                patch_id="p2",
                module=mod_name,
                instance_id=restored_id.instance_id,
                generation=restored_id.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 3"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        fail_cmd = make_command("install", "op-fail", fail_payload, restored_id)
        assert "authorized" in service.prepare(fail_cmd, grouped=True)
        engine.fail_after_first = True
        with pytest.raises(Exception):
            service.group_commit(fail_cmd, False)
        engine.fail_after_first = False

        failed_graph = next(iter(engine.graphs.values()))
        tracked["failed_graph"] = weakref.ref(failed_graph)
        tracked["failed_payload"] = weakref.ref(engine.last_payload)
        tracked["failed_pool"] = weakref.ref(engine.manager.pool)
        tracked["failed_hidden"] = weakref.ref(engine.manager.hidden_states)
        tracked["failed_workspace"] = weakref.ref(engine.params.workspaces[1])
        engine.last_payload = None
        del failed_graph

        rollback_reply = decode(service.group_rollback(fail_cmd))
        assert rollback_reply["code"] == "rolled_back"
        assert len(empty_cache_snapshots) == 1
        assert reset_observations == [
            {
                "tasks_empty": True,
                "provider_sizes_empty": True,
                "capture_resources_empty": True,
            },
            {
                "tasks_empty": True,
                "provider_sizes_empty": True,
                "capture_resources_empty": True,
            },
        ]
        assert empty_cache_snapshots[0] == {
            "baseline_graph": True,
            "baseline_pool": True,
            "baseline_hidden": True,
            "cand_graph": False,
            "cand_payload": False,
            "cand_pool": False,
            "cand_hidden": False,
            "cand_workspace": False,
            "failed_graph": False,
            "failed_payload": False,
            "failed_pool": False,
            "failed_hidden": False,
            "failed_workspace": False,
        }
        assert engine.manager.run_fullgraph(baseline_desc) == 1
    finally:
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
