"""Graph identity, selective replay, and multi-rank rollback contracts."""

import weakref
from types import SimpleNamespace

import pytest
from native_fixture import Captured, FakeCudaBackend, FakeDescriptor, FakeGraphEngine
from test_native_http_lab import MODULE, TARGET, _patch, _status
from test_native_http_lab import _launch_http as _launch
from test_native_http_lab import _ok as _assert_ok

from inferrsi.box.endpoint import Endpoint
from inferrsi.box.kernel.witness import WitnessWindow, capture_scope, record_hit
from inferrsi.box.patch import PatchSpec, install_rebuild, uninstall_rebuild
from inferrsi.box.protocol import BoxError, Command, Identity, decode, fields, source_hash
from inferrsi.box.repos.vllm_common.config import VllmConfig
from inferrsi.box.repos.vllm_common.graph_guard import GraphReplayGuard, StaleGraphReplayError
from inferrsi.box.repos.vllm_common.recapture import ExtendState, Recapture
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


def test_graph_guard_dual_key_namespace_isolation_and_global_monotonic_serial():
    guard = GraphReplayGuard()
    desc = FakeDescriptor("FULL", 1, 1)
    target_g0, target_g1 = object(), object()
    spec_g0, spec_g1 = object(), object()
    spec_target = f"{MODULE}:spec_step"

    guard.stamp("FULL", desc, target_g0, (TARGET,), manager_id="target")
    guard.stamp("FULL", desc, spec_g0, (spec_target,), manager_id="speculator")
    snap0 = guard.snapshot()
    assert len(snap0) == 3

    # Wrong-manager graph identity must fail closed even on the exact same descriptor.
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, target_g0, manager_id="speculator")
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, spec_g0, manager_id="target")
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, target_g0, manager_id="unknown")

    # Non-target replays must never pollute target replay_buckets or target witness records.
    spec_window = WitnessWindow((TARGET, spec_target), track_graphs=True)
    assert (
        guard.replay("FULL", desc, spec_g0, lambda: "spec-ok", manager_id="speculator")
        == "spec-ok"
    )
    spec_witness = spec_window.finish()[1]
    assert guard.replay_buckets == {}
    assert guard.manager_replay_buckets == {"speculator": {"1": 1}}
    assert spec_witness[TARGET]["replay_calls"] == 0
    assert spec_witness[spec_target]["replay_calls"] == 1

    # Target replay updates both legacy target replay_buckets and manager_replay_buckets["target"].
    target_window = WitnessWindow((TARGET, spec_target), track_graphs=True)
    assert guard.replay("FULL", desc, target_g0, lambda: "target-ok") == "target-ok"
    target_witness = target_window.finish()[1]
    assert guard.replay_buckets == {"1": 1}
    assert guard.manager_replay_buckets == {"speculator": {"1": 1}, "target": {"1": 1}}
    assert target_witness[TARGET]["replay_calls"] == 1
    assert target_witness[spec_target]["replay_calls"] == 0

    # Advancing target invalidates only target; speculator stays live and replayable.
    guard.advance({"FULL"}, manager_id="target")
    target_e1 = guard.code_epoch
    assert target_e1 == 1
    assert guard.code_epochs["target"] == 1
    assert guard.code_epochs.get("speculator", 0) == 0
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, target_g0, manager_id="target")
    assert guard.check_before_replay("FULL", desc, spec_g0, manager_id="speculator") == (
        spec_target,
    )
    assert (
        guard.replay("FULL", desc, spec_g0, lambda: "spec-still-live", manager_id="speculator")
        == "spec-still-live"
    )
    assert guard.replay_buckets == {"1": 1}
    assert guard.manager_replay_buckets["speculator"] == {"1": 2}

    guard.stamp("FULL", desc, target_g1, (TARGET,), manager_id="target")
    assert guard.check_before_replay("FULL", desc, target_g1) == (TARGET,)

    # Advancing speculator uses the single global monotonic serial and leaves target live.
    guard.advance({"FULL"}, manager_id="speculator")
    spec_e2 = guard.code_epochs["speculator"]
    assert spec_e2 > target_e1
    assert guard.code_epoch == target_e1
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, spec_g0, manager_id="speculator")
    assert guard.check_before_replay("FULL", desc, target_g1, manager_id="target") == (TARGET,)
    guard.stamp("FULL", desc, spec_g1, (spec_target,), manager_id="speculator")
    assert guard.check_before_replay("FULL", desc, spec_g1, manager_id="speculator") == (
        spec_target,
    )

    # Restore reverts active stamps/epochs for both managers, never rolling back _serial.
    guard.restore(snap0)
    assert guard.check_before_replay("FULL", desc, target_g0, manager_id="target") == (TARGET,)
    assert guard.check_before_replay("FULL", desc, spec_g0, manager_id="speculator") == (
        spec_target,
    )
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, target_g1, manager_id="target")
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, spec_g1, manager_id="speculator")

    guard.advance({"FULL"}, manager_id="target")
    target_e3 = guard.code_epochs["target"]
    assert target_e3 > spec_e2
    guard.advance({"FULL"}, manager_id="speculator")
    spec_e4 = guard.code_epochs["speculator"]
    assert spec_e4 > target_e3

    # Targeted drop removes only the specified manager's stamp on a shared descriptor.
    guard.stamp("FULL", desc, target_g1, (TARGET,), manager_id="target")
    guard.stamp("FULL", desc, spec_g1, (spec_target,), manager_id="speculator")
    guard.drop((desc,), manager_id="target")
    with pytest.raises(StaleGraphReplayError):
        guard.check_before_replay("FULL", desc, target_g1, manager_id="target")
    assert guard.check_before_replay("FULL", desc, spec_g1, manager_id="speculator") == (
        spec_target,
    )

    for bad_id in ("", None, 123):
        with pytest.raises(ValueError, match="manager_id"):
            guard.advance({"FULL"}, manager_id=bad_id)
        with pytest.raises(ValueError, match="manager_id"):
            guard.stamp("FULL", desc, target_g0, manager_id=bad_id)
        with pytest.raises(ValueError, match="manager_id"):
            guard.drop((desc,), manager_id=bad_id)
        with pytest.raises(ValueError, match="manager_id"):
            guard.check_before_replay("FULL", desc, target_g0, manager_id=bad_id)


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


def test_release_old_and_uninstall_rebuild_wire_and_compat_contracts(tmp_path):
    assert install_rebuild({}) == (False, None, False)
    assert install_rebuild({"rebuild": ["recapture"], "sizes": [1], "release_old": True}) == (
        True,
        (1,),
        True,
    )
    with pytest.raises(BoxError, match="release_old requires rebuild") as exc:
        install_rebuild({"release_old": True})
    assert exc.value.code == "invalid_request"
    for bad in (1, 0, "true", None):
        with pytest.raises(BoxError, match="release_old must be a boolean") as exc:
            install_rebuild({"rebuild": ["recapture"], "release_old": bad})
        assert exc.value.code == "invalid_request"

    assert uninstall_rebuild({"patch_id": None}) == (False, None)
    assert uninstall_rebuild({"patch_id": "p1", "rebuild": ["recapture"], "sizes": [1, 2]}) == (
        True,
        (1, 2),
    )
    for bad_payload in (
        {"patch_id": None, "release_old": True},
        {"patch_id": None, "extra": 1},
        {"patch_id": None, "sizes": [1]},
        {"patch_id": None, "rebuild": ["recapture"], "sizes": [1, 1]},
        {"patch_id": None, "rebuild": ["recapture"], "sizes": [0]},
    ):
        with pytest.raises(BoxError) as exc:
            uninstall_rebuild(bad_payload)
        assert exc.value.code == "invalid_request"

    # Mixed controller/old-worker fail-closed contract:
    # - default release_old=False omits "release_old" and default uninstall omits rebuild/sizes;
    # - an old worker (stripping only rebuild/sizes) rejects "release_old" via PatchSpec.parse,
    #   and rejects uninstall rebuild/sizes via fields(payload, {"patch_id"}).
    sample_patch = PatchSpec(
        patch_id="p-compat",
        module="demo.mod",
        instance_id="inst-1",
        generation=0,
        base_hash=source_hash("x = 1\n"),
        targets=("f",),
        source="def f():\n    return 2\n",
    )
    with pytest.raises(BoxError, match="unexpected object fields") as exc:
        PatchSpec.parse({**sample_patch.payload(), "release_old": True})
    assert exc.value.code == "invalid_request"
    with pytest.raises(BoxError, match="unexpected object fields") as exc:
        fields({"patch_id": None, "rebuild": ["recapture"]}, {"patch_id"})
    assert exc.value.code == "invalid_request"

    # Non-native Endpoint (role=None) rejects install release_old and uninstall rebuild.
    from time import monotonic

    class _DummyState:
        reset_items = ("requests",)

        def snapshot(self):
            return self.reset_items

        def reset(self):
            return self.reset_items

        def restore(self, snapshot):
            assert snapshot == self.reset_items

    dummy_id = Identity("inst-1", "lease-1", "worker", 0, "act-0")
    endpoint = Endpoint(
        dummy_id,
        {},
        {"generate": lambda _x: None},
        _DummyState(),
        module_resolver=lambda _name: pytest.fail("should reject before module lookup"),
    )
    raw_install = Command(
        "install",
        "op-1",
        "tx-1",
        monotonic() + 5,
        dummy_id,
        {**sample_patch.payload(), "rebuild": ["recapture"], "release_old": True},
    ).wire()
    assert decode(endpoint.handle(raw_install))["code"] == "restart_required"
    raw_uninstall = Command(
        "uninstall",
        "op-2",
        "tx-2",
        monotonic() + 5,
        dummy_id,
        {"patch_id": None, "rebuild": ["recapture"]},
    ).wire()
    assert decode(endpoint.handle(raw_uninstall))["code"] == "restart_required"

    # Verify Box wire omission defaults & non-graph native worker fail-closed rejections.
    lab, box = _launch(tmp_path, "Cuda", ranks=2, graphs=False)
    try:
        patch = _patch(box, "eager-edit")
        assert (
            box.install(patch, rebuild=["recapture"], release_old=True)["code"]
            == "restart_required"
        )
        assert not box.isolated
        assert box.install(patch, release_old=True)["code"] == "invalid_request"
        assert box.install(patch, rebuild=["recapture"], release_old=1)["code"] == "invalid_request"
        assert not box.isolated
        # Default install without release_old succeeds cleanly on eager workers.
        _assert_ok(box.install(patch))
        assert box.uninstall(rebuild=["recapture"])["code"] == "restart_required"
        assert not box.isolated
        _assert_ok(box.uninstall())
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]


def test_release_old_tears_down_active_and_stacked_graphs_before_capture(tmp_path, monkeypatch):
    import importlib
    import sys
    from itertools import count
    from time import monotonic

    sentinel_tokens = count(1)

    class Sentinel:
        def __init__(self):
            self.token = next(sentinel_tokens)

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

    mod_name = "box_release_old_teardown_target"
    mod_path = tmp_path / f"{mod_name}.py"
    base_source = "def step(value):\n    return value + 1\n"
    mod_path.write_text(base_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(mod_name)
    try:
        tracked: dict[str, weakref.ref] = {}
        events: list[tuple[str, dict[str, bool]]] = []

        def record_empty_cache():
            events.append(
                ("empty_cache", {name: ref() is not None for name, ref in tracked.items()})
            )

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
                self.last_payload = None

            def capture(self, desc):
                events.append(("capture", {"size": desc.num_tokens}))
                payload = Sentinel()
                graph = UpdatableCaptured(desc.num_tokens, payload)
                self.manager.graphs[desc] = graph
                self.manager.hidden_states = Sentinel()
                self.params.workspaces[desc.num_tokens] = Sentinel()
                self.params.events[desc.num_tokens].append(Sentinel())
                self.manager._graphs_captured = True
                self.last_payload = payload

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
        identity = Identity("inst-ro", "lease-0", "workers/rank0", 0, "act-0")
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

        # Restoring a released sentinel must fail closed.
        with pytest.raises(BoxError, match="cannot restore a released graph snapshot") as exc:
            graphs.restore(graphs.released_state())
        assert exc.value.code == "in_doubt"

        baseline_descs = list(engine.graphs)
        for idx, graph in enumerate(engine.graphs.values()):
            tracked[f"base_graph_{idx}"] = weakref.ref(graph)
        tracked["base_pool"] = weakref.ref(engine.manager.pool)
        tracked["base_hidden"] = weakref.ref(engine.manager.hidden_states)
        tracked["base_workspace_1"] = weakref.ref(engine.params.workspaces[1])
        base_pool_token = engine.manager.pool.token
        del graph

        def make_command(op, op_id, payload, expected):
            return Command(op, op_id, f"txn-{op_id}", monotonic() + 5, expected, payload)

        # Layer 1 (release_old=False): retains baseline snapshot in stack and captures p1.
        p1_source = base_source.replace("+ 1", "+ 2")
        p1_payload = {
            **PatchSpec(
                patch_id="p1",
                module=mod_name,
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=p1_source,
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        cmd1 = make_command("install", "op-1", p1_payload, identity)
        assert "authorized" in service.prepare(cmd1, grouped=True)
        r1 = decode(service.group_commit(cmd1, False))
        assert r1["code"] == "ok"
        assert service.group_finalize(cmd1) is True

        p1_graph = next(iter(engine.graphs.values()))
        tracked["p1_graph"] = weakref.ref(p1_graph)
        tracked["p1_payload"] = weakref.ref(engine.last_payload)
        tracked["p1_pool"] = weakref.ref(engine.manager.pool)
        tracked["p1_hidden"] = weakref.ref(engine.manager.hidden_states)
        tracked["p1_workspace"] = weakref.ref(engine.params.workspaces[1])
        p1_pool_token = engine.manager.pool.token
        engine.last_payload = None
        del p1_graph
        events.clear()

        # Layer 2 (release_old=True): tears down BOTH p1 AND stacked baseline before capture.
        id1 = Identity.parse(r1["identity"])
        p2_source = base_source.replace("+ 1", "+ 3")
        p2_payload = {
            **PatchSpec(
                patch_id="p2",
                module=mod_name,
                instance_id=id1.instance_id,
                generation=id1.generation,
                base_hash=source_hash(p1_source),
                targets=("step",),
                source=p2_source,
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        cmd2 = make_command("install", "op-2", p2_payload, id1)
        prep2 = service.prepare(cmd2, grouped=True)
        assert prep2["release_old"] is True
        r2 = decode(service.group_commit(cmd2, False))
        assert r2["code"] == "ok"
        assert service.group_finalize(cmd2) is True

        # Verify empty_cache happened ONCE and strictly BEFORE p2 capture started.
        assert [kind for kind, _ in events] == ["empty_cache", "capture"]
        teardown_snap = events[0][1]
        assert teardown_snap == {
            "base_graph_0": False,
            "base_graph_1": False,
            "base_pool": False,
            "base_hidden": False,
            "base_workspace_1": False,
            "p1_graph": False,
            "p1_payload": False,
            "p1_pool": False,
            "p1_hidden": False,
            "p1_workspace": False,
        }
        assert reset_observations == [
            {
                "tasks_empty": True,
                "provider_sizes_empty": True,
                "capture_resources_empty": True,
            }
        ]
        g2 = r2["details"]["graphs"]
        assert g2["release_old"] is True
        assert "pool_reused" not in g2
        assert g2["freed_graphs_count"] == 3
        assert g2["teardown_memory_before"] == {"allocated": 1}
        assert g2["teardown_memory_after"] == {"allocated": 0}
        assert engine.manager.pool.token not in {base_pool_token, p1_pool_token}

        # Track p2 objects, then uninstall p1 (pops both p1 and p2 -> released=True -> eager).
        p2_graph = next(iter(engine.graphs.values()))
        tracked["p2_graph"] = weakref.ref(p2_graph)
        tracked["p2_payload"] = weakref.ref(engine.last_payload)
        tracked["p2_pool"] = weakref.ref(engine.manager.pool)
        tracked["p2_hidden"] = weakref.ref(engine.manager.hidden_states)
        p2_pool_token = engine.manager.pool.token
        engine.last_payload = None
        del p2_graph
        events.clear()

        id2 = Identity.parse(r2["identity"])
        cmd_undo = make_command("uninstall", "op-undo", {"patch_id": "p1"}, id2)
        assert "authorized" in service.prepare(cmd_undo, grouped=True)
        r_undo = decode(service.group_commit(cmd_undo, False))
        assert r_undo["code"] == "ok"
        assert service.group_finalize(cmd_undo) is True

        assert [kind for kind, _ in events] == ["empty_cache"]
        assert events[0][1]["p2_graph"] is False
        assert events[0][1]["p2_payload"] is False
        assert events[0][1]["p2_pool"] is False
        assert events[0][1]["p2_hidden"] is False
        g_undo = r_undo["details"]["graphs"]
        assert g_undo["captured_sizes"] == []
        assert g_undo["eager_sizes"] == [1, 2]
        assert g_undo["graphs_released"] is True
        assert "pool_reused" not in g_undo
        assert g_undo["freed_graphs_count"] == 1
        assert engine.pool is None and engine.manager.pool is None
        assert engine.manager._graphs_captured is False
        assert engine.manager.dispatch(1, 1).cg_mode == "NONE"

        # Stale graph replay must raise StaleGraphReplayError even if re-inserted.
        stale_desc = baseline_descs[0]
        engine.manager.graphs[stale_desc] = Captured(1)
        with pytest.raises(StaleGraphReplayError):
            engine.manager.run_fullgraph(stale_desc)
        engine.manager.graphs.clear()

        # Verify explicit uninstall(..., rebuild=["recapture"]) on a release_old=False patch
        # also tears down candidate and allocates a fresh pool (Option A / #870).
        id3 = Identity.parse(r_undo["identity"])
        p3_payload = {
            **PatchSpec(
                patch_id="p3",
                module=mod_name,
                instance_id=id3.instance_id,
                generation=id3.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 4"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        cmd3 = make_command("install", "op-3", p3_payload, id3)
        assert "authorized" in service.prepare(cmd3, grouped=True)
        r3 = decode(service.group_commit(cmd3, False))
        assert r3["code"] == "ok"
        assert service.group_finalize(cmd3) is True
        p3_pool_token = engine.manager.pool.token
        p3_pool_ref = weakref.ref(engine.manager.pool)
        assert p3_pool_token not in {base_pool_token, p1_pool_token, p2_pool_token}

        id4 = Identity.parse(r3["identity"])
        cmd_undo_recap = make_command(
            "uninstall",
            "op-undo-recap",
            {"patch_id": "p3", "rebuild": ["recapture"], "sizes": [1]},
            id4,
        )
        assert "authorized" in service.prepare(cmd_undo_recap, grouped=True)
        r_undo_recap = decode(service.group_commit(cmd_undo_recap, False))
        assert r_undo_recap["code"] == "ok"
        assert service.group_finalize(cmd_undo_recap) is True
        assert r_undo_recap["details"]["graphs"]["captured_sizes"] == [1]
        assert "pool_reused" not in r_undo_recap["details"]["graphs"]
        assert p3_pool_ref() is None
        assert engine.manager.pool.token not in {
            base_pool_token,
            p1_pool_token,
            p2_pool_token,
            p3_pool_token,
        }
        assert engine.manager.run_fullgraph(stale_desc) == 1
    finally:
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()


def test_release_old_uninstall_eager_explicit_recapture_and_mixed_stack(tmp_path):
    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=True)
    try:
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]

        # 1. Install p1 with release_old=True -> tears down baseline graphs before capture.
        p1 = _patch(box, "ro-p1")
        installed_p1 = _assert_ok(
            box.install(p1, rebuild=["recapture"], sizes=[1], release_old=True)
        )
        for rank in range(4):
            g = installed_p1["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["release_old"] is True
            assert "pool_reused" not in g
            assert g["freed_graphs_count"] == 2
            assert g["captured_sizes"] == [1]
            assert g["eager_sizes"] == [2]
        narrow_p1 = _generate(box, "graph-narrow")
        assert narrow_p1["output"]["token_ids"] == [6, 7]
        assert narrow_p1["witnesses"][TARGET]["replay_calls"] == 8
        assert narrow_p1["witnesses"][TARGET]["eager_calls"] == 0

        # 2. Mixed stack: install p2 on top of p1 with release_old=False.
        src_p1 = _assert_ok(box.source(MODULE))
        p2 = PatchSpec(
            patch_id="ro-p2",
            module=MODULE,
            instance_id=box.identity.instance_id,
            generation=box.identity.generation,
            base_hash=src_p1["source_hash"],
            targets=("render_token",),
            source=src_p1["source"].replace("return value + 6", "return value + 11"),
        )
        _assert_ok(box.install(p2, rebuild=["recapture"], sizes=[1]))
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [11, 12]

        # Uninstalling p2 (no rebuild) zero-recapture restores p1's live graphs.
        undone_p2 = _assert_ok(box.uninstall("ro-p2"))
        for rank in range(4):
            g = undone_p2["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["captured_sizes"] == [1]
            assert g["eager_sizes"] == [2]
            assert not g.get("graphs_released", False)
        restored_p1 = _generate(box, "graph-narrow")
        assert restored_p1["output"]["token_ids"] == [6, 7]
        assert restored_p1["witnesses"][TARGET]["replay_calls"] == 8
        assert restored_p1["witnesses"][TARGET]["eager_calls"] == 0

        # 3. Default uninstall of p1 (released=True, no rebuild) -> all ranks degrade to eager.
        undone_p1 = _assert_ok(box.uninstall("ro-p1"))
        for rank in range(4):
            g = undone_p1["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["captured_sizes"] == []
            assert g["eager_sizes"] == [1, 2]
            assert g["graphs_released"] is True
            assert "pool_reused" not in g
            assert g["freed_graphs_count"] == 1
        for prompt in ("graph-narrow", "graph-wide"):
            eager_out = _generate(box, prompt)
            assert eager_out["output"]["token_ids"] == [1, 2]
            assert eager_out["witnesses"][TARGET]["replay_calls"] == 0
            assert eager_out["witnesses"][TARGET]["eager_calls"] == 8

        # 4. Install p3 with release_old=True, then explicit uninstall(rebuild=["recapture"]).
        p3 = _patch(box, "ro-p3")
        _assert_ok(box.install(p3, rebuild=["recapture"], sizes=[1], release_old=True))
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [6, 7]
        recaptured = _assert_ok(box.uninstall("ro-p3", rebuild=["recapture"], sizes=[1, 2]))
        for rank in range(4):
            g = recaptured["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["captured_sizes"] == [1, 2]
            assert g["eager_sizes"] == []
            assert "pool_reused" not in g
        narrow_base = _generate(box, "graph-narrow")
        assert narrow_base["output"]["token_ids"] == [1, 2]
        assert narrow_base["witnesses"][TARGET]["replay_calls"] == 8
        assert narrow_base["participants"]["workers/rank0"]["replay_buckets"] == {"1": 2}
        wide_base = _generate(box, "graph-wide")
        assert wide_base["output"]["token_ids"] == [1, 2]
        assert wide_base["witnesses"][TARGET]["replay_calls"] == 8
        assert wide_base["participants"]["workers/rank3"]["replay_buckets"] == {"2": 2}
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]


def test_release_old_multi_rank_rollback_mixed_teardown_stream_stuck_and_prepare_mismatch(
    tmp_path,
):
    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=True)
    try:
        # 1. Single-rank capture failure after release_old=True teardown -> all ranks roll back
        #    code and converge consistently to eager mode.
        fault = box.install(
            _patch(box, "graph-fault"), rebuild=["recapture"], sizes=[1], release_old=True
        )
        assert fault["code"] == "rolled_back", fault
        assert not box.isolated
        assert fault["details"]["commit_errors"] == {"workers/rank2": "rebuild_failed"}
        for rank in range(4):
            g = fault["details"]["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["captured_sizes"] == []
            assert g["eager_sizes"] == [1, 2]
            assert g["graphs_released"] is True
        after_fault = _generate(box, "graph-narrow")
        assert after_fault["output"]["token_ids"] == [1, 2]
        assert after_fault["witnesses"][TARGET]["replay_calls"] == 0
        assert after_fault["witnesses"][TARGET]["eager_calls"] == 8

        # 2. Partial-teardown mixed failure: restore live graphs on all 4 ranks first, then
        #    inject rank 0 failure BEFORE teardown ("commit-fault") while ranks 1-3 teardown &
        #    capture. All 4 ranks must converge to identical eager state (never mixed graphs).
        _assert_ok(box.install(_patch(box, "restore-seed"), rebuild=["recapture"], sizes=[1, 2]))
        _assert_ok(box.uninstall("restore-seed", rebuild=["recapture"], sizes=[1, 2]))
        assert _generate(box, "graph-narrow")["witnesses"][TARGET]["replay_calls"] == 8

        mixed = box.install(
            _patch(box, "commit-fault"), rebuild=["recapture"], sizes=[1], release_old=True
        )
        assert mixed["code"] == "rolled_back", mixed
        assert not box.isolated
        assert mixed["details"]["commit_errors"] == {"workers/rank0": "worker_error"}
        for rank in range(4):
            g = mixed["details"]["participants"][f"workers/rank{rank}"]["graphs"]
            assert g["captured_sizes"] == []
            assert g["eager_sizes"] == [1, 2]
            assert g["graphs_released"] is True
        after_mixed = _generate(box, "graph-wide")
        assert after_mixed["output"]["token_ids"] == [1, 2]
        assert after_mixed["witnesses"][TARGET]["replay_calls"] == 0
        assert after_mixed["witnesses"][TARGET]["eager_calls"] == 8

        # 3. Cross-rank prepare mismatch on release_old -> fail-closed in_doubt until respawn.
        mismatch = box.install(
            _patch(box, "ro-mismatch"),
            rebuild=["recapture"],
            sizes=[1],
            release_old=True,
            operation_id="release-old-mismatch",
        )
        assert mismatch["code"] == "in_doubt"
        assert box.isolated
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _assert_ok(box.reset("respawn"))["old_domain_empty"]
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]

        # 4. Stream stuck in capturing state on rank 2 during release_old=True -> fail-closed
        #    in_doubt until respawn.
        stuck = box.install(
            _patch(box, "graph-stream-stuck"), rebuild=["recapture"], sizes=[1], release_old=True
        )
        assert stuck["code"] == "in_doubt"
        assert box.isolated
        assert box.source(MODULE)["code"] == "in_doubt"
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _assert_ok(box.reset("respawn"))["old_domain_empty"]
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]


def test_vllm_config_rejects_removed_reuse_graph_pool_and_preserves_positional_args():
    from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig

    default_cfg = VllmConfig(model="fixture")
    assert not hasattr(default_cfg, "reuse_graph_pool")
    assert "reuse_graph_pool" not in default_cfg.to_dict()
    assert VllmConfig.from_dict(default_cfg.to_dict()) == default_cfg

    ascend_default = VllmAscendConfig(model="fixture")
    assert not hasattr(ascend_default, "reuse_graph_pool")
    assert "reuse_graph_pool" not in ascend_default.to_dict()

    # Existing positional argument order (including env) remains intact on VllmConfig & subclass.
    pos_base = VllmConfig("fixture", {}, {}, None, {"MY_ENV": "1"})
    assert pos_base.env == {"MY_ENV": "1"}
    pos_ascend = VllmAscendConfig("fixture", {}, {}, None, {"MY_ENV": "1"})
    assert pos_ascend.env == {"MY_ENV": "1"}

    for bad in (True, False, 1, 0, "true", None):
        with pytest.raises(TypeError, match="reuse_graph_pool"):
            VllmConfig(model="fixture", reuse_graph_pool=bad)
        with pytest.raises(TypeError, match="reuse_graph_pool"):
            VllmAscendConfig(model="fixture", reuse_graph_pool=bad)
        with pytest.raises(BoxError, match="reuse_graph_pool is not supported") as exc:
            VllmConfig.from_dict({**default_cfg.to_dict(), "reuse_graph_pool": bad})
        assert exc.value.code == "invalid_request"


def test_recapture_always_allocates_fresh_pool_and_teardown_clears_aliases(tmp_path, monkeypatch):
    import importlib
    import sys
    from itertools import count
    from time import monotonic

    pool_tokens = count(1)
    allocations: list[int] = []

    class PoolHandle:
        def __init__(self):
            self.token = next(pool_tokens)
            allocations.append(self.token)

    base_source = "def step(value):\n    return value + 1\n"
    mod_name = "box_fresh_pool_target"
    (tmp_path / f"{mod_name}.py").write_text(base_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(mod_name)
    try:

        class PoolTrackingBackend(FakeCudaBackend):
            @property
            def npu(self):
                return SimpleNamespace(graph_pool_handle=PoolHandle, empty_cache=lambda: None)

        class PoolTrackingEngine(FakeGraphEngine):
            def __init__(self, backend, worker, config):
                super().__init__(backend, worker, config)
                self.manager.pool = PoolHandle()
                self.pool = self.manager.pool
                self.post_teardown_checks: list[dict[str, object]] = []

            def teardown(self, extra_graphs, sizes):
                info = super().teardown(extra_graphs, sizes)
                self.verify()
                self.post_teardown_checks.append(
                    {
                        "same_alias": self.pool is self.manager.pool,
                        "pool_token": self.pool.token if self.pool is not None else None,
                    }
                )
                return info

        worker = SimpleNamespace(
            rank=0,
            device=SimpleNamespace(type="cuda", index=0),
            model_runner=SimpleNamespace(execute_model_state=None),
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(enable_prefix_caching=False)
            ),
            synchronize_device=lambda: None,
        )
        backend = PoolTrackingBackend()
        cfg = VllmConfig(
            model="fixture",
            allowed_modules=(mod_name,),
            allowed_targets=(f"{mod_name}:step",),
            source_roots={mod_name: str(tmp_path)},
        )
        eng = PoolTrackingEngine(backend, worker, cfg)
        graphs = Recapture(eng)
        ident = Identity("inst-fresh-pool", "lease-0", "workers/rank0", 0, "act-0")
        svc = WorkerService(
            worker,
            backend,
            cfg,
            ident,
            native_http=True,
            graphs=graphs,
            prefix_cache_enabled=False,
        )

        def run_op(op, op_id, payload, expected):
            cmd = Command(op, op_id, f"txn-{op_id}", monotonic() + 5, expected, payload)
            assert "authorized" in svc.prepare(cmd, grouped=True)
            reply = decode(svc.group_commit(cmd, False))
            assert reply["code"] == "ok", reply
            assert svc.group_finalize(cmd) is True
            return reply, Identity.parse(reply["identity"])

        initial_token = eng.pool.token
        seen_tokens = {initial_token}

        # 1. Install release_old=False allocates a fresh pool; undo restores original pool.
        p1 = {
            **PatchSpec(
                patch_id="fp-1",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 2"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        r1, ident = run_op("install", "fp-1", p1, ident)
        assert "pool_reused" not in r1["details"]["graphs"]
        assert "pool_reused" not in graphs.describe()
        assert eng.pool.token not in seen_tokens
        seen_tokens.add(eng.pool.token)

        r1_undo, ident = run_op("uninstall", "fp-u1", {"patch_id": "fp-1"}, ident)
        assert "pool_reused" not in r1_undo["details"]["graphs"]
        assert eng.pool.token == initial_token

        # 2. Install release_old=True unconditionally clears both pool aliases in teardown()
        #    and then allocates a brand-new pool in start().
        p2 = {
            **PatchSpec(
                patch_id="fp-2",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 3"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        r2, ident = run_op("install", "fp-2", p2, ident)
        assert eng.post_teardown_checks == [{"same_alias": True, "pool_token": None}]
        assert "pool_reused" not in r2["details"]["graphs"]
        assert eng.pool.token not in seen_tokens
        p2_pool_ref = weakref.ref(eng.pool)
        seen_tokens.add(eng.pool.token)

        # 3. Explicit uninstall recapture clears old pool and allocates another fresh pool.
        eng.post_teardown_checks.clear()
        r2_undo, ident = run_op(
            "uninstall",
            "fp-u2",
            {"patch_id": "fp-2", "rebuild": ["recapture"], "sizes": [1]},
            ident,
        )
        assert eng.post_teardown_checks == [{"same_alias": True, "pool_token": None}]
        assert p2_pool_ref() is None
        assert "pool_reused" not in r2_undo["details"]["graphs"]
        assert eng.pool.token not in seen_tokens
        seen_tokens.add(eng.pool.token)

        # 4. Mid-capture failure under release_old=True rolls back to eager with both pool
        #    aliases cleared to None.
        eng.post_teardown_checks.clear()
        p3 = {
            **PatchSpec(
                patch_id="fp-3",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 4"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        cmd_rb = Command("install", "fp-3", "txn-fp-3", monotonic() + 5, ident, p3)
        assert "authorized" in svc.prepare(cmd_rb, grouped=True)
        eng.failure = RuntimeError("injected capture failure")
        try:
            with pytest.raises(BoxError) as exc:
                svc.group_commit(cmd_rb, False)
            assert exc.value.code == "rebuild_failed"
        finally:
            eng.failure = None
        rb = decode(svc.group_rollback(cmd_rb))
        assert rb["code"] == "rolled_back"
        assert eng.pool is None and eng.manager.pool is None
        assert rb["details"]["graphs"]["graphs_released"] is True
        assert "pool_reused" not in rb["details"]["graphs"]
        assert "pool_reused" not in graphs.describe()
        assert len(allocations) == len(seen_tokens) + 1
    finally:
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()


def test_recapture_extend_preserves_pool_validates_plan_and_drops_atomically():
    from time import monotonic

    from inferrsi.box import protocol

    # Option B: Box five-operation wire surface remains unchanged.
    assert protocol.MUTATIONS == frozenset({"install", "uninstall", "reset_state"})

    release_calls: list[int] = []
    empty_cache_snapshots: list[dict[str, bool]] = []
    tracked: dict[str, weakref.ref] = {}
    pool_allocations = 0

    class ThreeBucketManager:
        def __init__(self):
            self.graphs = {
                FakeDescriptor("FULL", size, size): Captured(size) for size in (1, 2, 4)
            }
            self._decode_descs = {key.num_tokens: key for key in self.graphs}
            self._capture_descs = {"FULL": list(self.graphs)}
            self._graphs_captured = True
            self.pool = object()

        def dispatch(self, num_reqs, num_tokens, *_):
            return self._decode_descs[num_tokens]

        def run_fullgraph(self, desc):
            graph = self.graphs[desc]
            assert not graph.released
            return graph.offset

    class ExtendBackend(FakeCudaBackend):
        @property
        def npu(self):
            def alloc():
                nonlocal pool_allocations
                pool_allocations += 1
                return object()

            def on_empty_cache():
                empty_cache_snapshots.append(
                    {name: ref() is not None for name, ref in tracked.items()}
                )

            return SimpleNamespace(graph_pool_handle=alloc, empty_cache=on_empty_cache)

    class ExtendEngine(FakeGraphEngine):
        def __init__(self, backend, worker):
            super().__init__(backend, worker)
            self.manager = ThreeBucketManager()
            self.descriptors = frozenset(self.manager.graphs)
            self.params = SimpleNamespace(
                **{
                    name: {1: [object()], 2: [object()], 4: [object()]}
                    for name in ("events", "workspaces", "handles", "attn_params")
                }
            )
            self.pool = self.manager.pool
            self.start_calls = 0
            self.fail_on_size: int | None = None
            self.stick_on_fail = False
            self.replace_existing_desc: FakeDescriptor | None = None
            self.fail_memory_after_size: int | None = None

        def start(self, descriptors, sizes):
            self.start_calls += 1
            super().start(descriptors, sizes)

        def memory(self):
            if self.fail_memory_after_size is not None and any(
                desc.num_tokens == self.fail_memory_after_size for desc in self.manager.graphs
            ):
                raise RuntimeError("injected memory_after telemetry failure")
            return super().memory()

        def capture(self, desc):
            if self.fail_on_size == desc.num_tokens:
                if self.stick_on_fail:
                    self.stream_stuck = True
                raise RuntimeError(f"injected capture failure on size {desc.num_tokens}")
            if self.replace_existing_desc is not None:
                self.manager.graphs[self.replace_existing_desc] = Captured(999)
            self.manager.graphs[desc] = Captured(10 + desc.num_tokens)
            self.params.events[desc.num_tokens].append(object())
            self.manager._graphs_captured = True

        def release(self, graphs):
            release_calls.append(len(graphs))
            super().release(graphs)

    worker = SimpleNamespace(synchronize_device=lambda: None)
    engine = ExtendEngine(ExtendBackend(), worker)
    graphs = Recapture(engine)
    desc_1 = next(d for d in graphs.descriptors if d.num_tokens == 1)
    desc_2 = next(d for d in graphs.descriptors if d.num_tokens == 2)
    desc_4 = next(d for d in graphs.descriptors if d.num_tokens == 4)

    # 1. Narrow rebuild([1]) captures bucket 1 and omits {2, 4}.
    r_narrow = graphs.rebuild(graphs.plan([1]), (TARGET,), monotonic() + 5)
    assert r_narrow["captured_sizes"] == [1]
    assert r_narrow["eager_sizes"] == [2, 4]
    assert engine.start_calls == 1
    assert pool_allocations == 1
    active_pool = engine.pool
    g1 = engine.graphs[desc_1]
    events_1 = engine.params.events[1]
    epoch_before = graphs.guard.code_epoch

    # plan_extend validates against engine.descriptors minus currently captured.
    assert graphs.plan_extend([2]) == (desc_2,)
    assert graphs.plan_extend(None) == (desc_4, desc_2)
    for bad in ([], [1], [8], [1, 2], [True]):
        with pytest.raises(BoxError) as exc:
            graphs.plan_extend(bad)
        assert exc.value.code == "invalid_request"

    # 2. Extend [2] keeps self.pool & [1] intact and NEVER calls start().
    r_ext2, ext2_state = graphs.extend(graphs.plan_extend([2]), (TARGET,), monotonic() + 5)
    assert isinstance(ext2_state, ExtendState)
    assert ext2_state.descriptors == (desc_2,)
    assert ext2_state.sizes == (2,)
    assert engine.start_calls == 1
    assert pool_allocations == 1
    assert engine.pool is active_pool and engine.manager.pool is active_pool
    assert engine.graphs[desc_1] is g1
    assert engine.params.events[1] is events_1
    assert r_ext2["captured_sizes"] == [1, 2]
    assert r_ext2["extended_sizes"] == [2]
    assert r_ext2["eager_sizes"] == [4]
    assert r_ext2["code_epoch"] == epoch_before
    assert engine.manager.dispatch(1, 1).cg_mode == "FULL"
    assert engine.manager.dispatch(2, 2).cg_mode == "FULL"
    assert engine.manager.dispatch(4, 4).cg_mode == "NONE"
    assert engine.manager.run_fullgraph(desc_1) == 11
    assert engine.manager.run_fullgraph(desc_2) == 12
    assert graphs.plan_extend(None) == (desc_4,)

    # 2b. Rollback ownership: raw descriptor iterables and forged ExtendState naming the
    #     pre-existing bucket [1] are rejected without disturbing [1] or its replay stamp.
    with pytest.raises(BoxError) as exc:
        graphs.drop_extend((desc_1,))  # type: ignore[arg-type]
    assert exc.value.code == "invalid_request"
    forged_state = ExtendState(
        descriptors=(desc_1,),
        sizes=(1,),
        code_epoch=graphs.guard.code_epoch,
        pool_epochs=tuple(graphs.guard.pool_epochs.items()),
        _matchers=((desc_1, lambda current: current is g1),),
    )
    with pytest.raises(BoxError, match="stale or unknown") as exc:
        graphs.drop_extend(forged_state)
    assert exc.value.code == "invalid_request"
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11
    assert engine.manager.run_fullgraph(desc_2) == 12

    # 3. Explicit drop_extend(ext2_state) drops ONLY [2] (returns to omitted, invalidates stamp),
    #    releases [2]'s graph before empty_cache(), and keeps [1] + pool live.
    g2_ref = weakref.ref(engine.graphs[desc_2])
    tracked["g2"] = g2_ref
    empty_cache_snapshots.clear()
    after_drop = graphs.drop_extend(ext2_state)
    assert after_drop["captured_sizes"] == [1]
    assert after_drop["eager_sizes"] == [2, 4]
    assert empty_cache_snapshots == [{"g2": False}]
    assert desc_2 in engine.omitted and desc_2 not in engine.graphs
    assert engine.manager.dispatch(2, 2).cg_mode == "NONE"
    assert engine.pool is active_pool and engine.manager.pool is active_pool
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11
    # Re-dropping an already-consumed ExtendState fails closed without touching [1].
    with pytest.raises(BoxError, match="stale or unknown") as exc:
        graphs.drop_extend(ext2_state)
    assert exc.value.code == "invalid_request"
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11
    # Re-inserting stale graph for dropped bucket 2 MUST raise StaleGraphReplayError.
    engine.manager.graphs[desc_2] = Captured(12)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_2)
    engine.manager.graphs.pop(desc_2)
    tracked.clear()

    # 4. Mid-extend failure: capturing [2, 4] fails on 4 after 2 captured -> atomic rollback
    #    releases 2, returns {2, 4} to omitted, keeps [1] and pool intact.
    engine.fail_on_size = 4
    with pytest.raises(BoxError) as exc:
        graphs.extend((desc_2, desc_4), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    engine.fail_on_size = None
    assert set(engine.graphs) == {desc_1}
    assert engine.omitted == frozenset({desc_2, desc_4})
    assert engine.pool is active_pool and engine.manager.pool is active_pool
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11
    engine.manager.graphs[desc_2] = Captured(12)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_2)
    engine.manager.graphs.pop(desc_2)

    # 4b. Post-capture memory_after telemetry failure enters the same atomic cleanup path:
    #     keeps bucket [1] live, drops bucket [2], its stamp, and registers zero active tokens,
    #     so retrying extend([2]) succeeds cleanly.
    engine.fail_memory_after_size = 2
    with pytest.raises(BoxError) as exc:
        graphs.extend(graphs.plan_extend([2]), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    engine.fail_memory_after_size = None
    assert set(engine.graphs) == {desc_1}
    assert engine.omitted == frozenset({desc_2, desc_4})
    assert graphs._active_extends == {}
    assert engine.pool is active_pool and engine.manager.pool is active_pool
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11
    engine.manager.graphs[desc_2] = Captured(12)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_2)
    engine.manager.graphs.pop(desc_2)

    # 5. Retry extend remaining [2] then [4] -> plan_extend(None) rejects when nothing omitted.
    r_ext2_again, ext2_again_state = graphs.extend(
        graphs.plan_extend([2]), (TARGET,), monotonic() + 5
    )
    assert r_ext2_again["captured_sizes"] == [1, 2]
    r_ext4, ext4_state = graphs.extend(graphs.plan_extend(None), (TARGET,), monotonic() + 5)
    assert r_ext4["captured_sizes"] == [1, 2, 4]
    assert r_ext4["extended_sizes"] == [4]
    assert r_ext4["eager_sizes"] == []
    assert engine.start_calls == 1
    assert pool_allocations == 1
    assert engine.manager.run_fullgraph(desc_4) == 14
    with pytest.raises(BoxError) as exc:
        graphs.plan_extend(None)
    assert exc.value.code == "invalid_request"

    # 6. Stream stuck in capturing state -> fail-closed in_doubt, skips unsafe release(),
    #    drops failed descriptor stamp, and leaves surviving bucket [1] replayable.
    graphs.drop_extend(ext4_state)
    releases_before = len(release_calls)
    engine.fail_on_size = 4
    engine.stick_on_fail = True
    with pytest.raises(BoxError, match="ACLGraph stream is still capturing") as exc:
        graphs.extend((desc_4,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "in_doubt"
    assert len(release_calls) == releases_before
    engine.manager.graphs[desc_4] = Captured(14)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_4)
    engine.manager.graphs.pop(desc_4)
    assert engine.graphs[desc_1] is g1 and engine.manager.run_fullgraph(desc_1) == 11

    with pytest.raises(BoxError, match="ACLGraph stream is still capturing") as exc:
        graphs.drop_extend(ext2_again_state)
    assert exc.value.code == "in_doubt"
    assert len(release_calls) == releases_before

    # 7. Stale ExtendState from a prior activation cannot drop a bucket after a new rebuild.
    engine.stream_stuck = False
    engine.fail_on_size = None
    engine.stick_on_fail = False
    graphs.rebuild(graphs.plan([1, 2]), (TARGET,), monotonic() + 5)
    new_g1, new_g2 = engine.graphs[desc_1], engine.graphs[desc_2]
    with pytest.raises(BoxError, match="stale or unknown") as exc:
        graphs.drop_extend(ext2_again_state)
    assert exc.value.code == "invalid_request"
    assert engine.graphs[desc_1] is new_g1 and engine.manager.run_fullgraph(desc_1) == 11
    assert engine.graphs[desc_2] is new_g2 and engine.manager.run_fullgraph(desc_2) == 12

    # 8. Pre-existing graph object replaced under the same descriptor key MUST fail closed
    #    with in_doubt rather than reporting success with a stale retained stamp.
    engine.replace_existing_desc = desc_1
    with pytest.raises(BoxError, match="replaced or removed a previously captured graph") as exc:
        graphs.extend((desc_4,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "in_doubt"
    engine.replace_existing_desc = None
    assert engine.graphs[desc_1] is not new_g1
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_1)
    with pytest.raises(StaleGraphReplayError):
        engine.manager.run_fullgraph(desc_4)

    # 9. After teardown (pool is None), extend rejects fail-closed with invalid_request.
    graphs.teardown()
    assert engine.pool is None and engine.manager.pool is None
    with pytest.raises(BoxError, match="without an active graph pool") as exc:
        graphs.extend((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "invalid_request"


def test_recapture_extend_uninstall_releases_initial_and_extended_graphs(tmp_path, monkeypatch):
    import importlib
    import sys
    from time import monotonic

    base_source = "def step(value):\n    return value + 1\n"
    mod_name = "box_extend_uninstall_target"
    (tmp_path / f"{mod_name}.py").write_text(base_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(mod_name)
    try:
        tracked: dict[str, weakref.ref] = {}
        empty_cache_events: list[dict[str, bool]] = []

        class TrackBackend(FakeCudaBackend):
            @property
            def npu(self):
                return SimpleNamespace(
                    graph_pool_handle=object,
                    empty_cache=lambda: empty_cache_events.append(
                        {name: ref() is not None for name, ref in tracked.items()}
                    ),
                )

        worker = SimpleNamespace(
            rank=0,
            device=SimpleNamespace(type="cuda", index=0),
            model_runner=SimpleNamespace(execute_model_state=None),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
            synchronize_device=lambda: None,
        )
        backend = TrackBackend()
        cfg = VllmConfig(
            model="fixture",
            allowed_modules=(mod_name,),
            allowed_targets=(f"{mod_name}:step",),
            source_roots={mod_name: str(tmp_path)},
        )
        engine = FakeGraphEngine(backend, worker, cfg)
        graphs = Recapture(engine)
        ident = Identity("inst-ext", "lease-0", "workers/rank0", 0, "act-0")
        svc = WorkerService(
            worker,
            backend,
            cfg,
            ident,
            native_http=True,
            graphs=graphs,
            prefix_cache_enabled=False,
        )
        desc_1 = next(d for d in graphs.descriptors if d.num_tokens == 1)
        desc_2 = next(d for d in graphs.descriptors if d.num_tokens == 2)

        def run_op(op, op_id, payload, expected):
            cmd = Command(op, op_id, f"txn-{op_id}", monotonic() + 5, expected, payload)
            assert "authorized" in svc.prepare(cmd, grouped=True)
            reply = decode(svc.group_commit(cmd, False))
            assert reply["code"] == "ok", reply
            assert svc.group_finalize(cmd) is True
            return reply, Identity.parse(reply["identity"])

        # Path A (released=False): install sizes=[1] -> extend([2]) -> uninstall retires BOTH.
        p1_payload = {
            **PatchSpec(
                patch_id="ext-p1",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 2"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        _, ident = run_op("install", "ext-1", p1_payload, ident)
        _, ext1_state = graphs.extend(
            graphs.plan_extend([2]), (f"{mod_name}:step",), monotonic() + 5
        )
        tracked["p1_init"] = weakref.ref(engine.graphs[desc_1])
        tracked["p1_ext"] = weakref.ref(engine.graphs[desc_2])
        empty_cache_events.clear()

        # Holding ext1_state locally must not pin the extended graph past uninstall.
        r_u1, ident = run_op("uninstall", "ext-u1", {"patch_id": "ext-p1"}, ident)
        assert r_u1["details"]["graphs"]["captured_sizes"] == [1, 2]
        assert empty_cache_events == [{"p1_init": False, "p1_ext": False}]
        assert engine.manager.run_fullgraph(desc_1) == 1
        assert engine.manager.run_fullgraph(desc_2) == 1
        with pytest.raises(BoxError, match="stale or unknown") as exc:
            graphs.drop_extend(ext1_state)
        assert exc.value.code == "invalid_request"
        tracked.clear()

        # Path B (released=True): install release_old=True sizes=[1] -> extend([2]) ->
        # eager uninstall tears down BOTH initial and extended graphs.
        p2_payload = {
            **PatchSpec(
                patch_id="ext-p2",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 3"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        _, ident = run_op("install", "ext-2", p2_payload, ident)
        _, ext2_state = graphs.extend(
            graphs.plan_extend([2]), (f"{mod_name}:step",), monotonic() + 5
        )
        tracked["p2_init"] = weakref.ref(engine.graphs[desc_1])
        tracked["p2_ext"] = weakref.ref(engine.graphs[desc_2])
        empty_cache_events.clear()

        r_u2, _ = run_op("uninstall", "ext-u2", {"patch_id": "ext-p2"}, ident)
        assert r_u2["details"]["graphs"]["graphs_released"] is True
        assert r_u2["details"]["graphs"]["freed_graphs_count"] == 2
        assert empty_cache_events == [{"p2_init": False, "p2_ext": False}]
        assert engine.pool is None and engine.manager.pool is None
        with pytest.raises(BoxError, match="stale or unknown") as exc:
            graphs.drop_extend(ext2_state)
        assert exc.value.code == "invalid_request"
    finally:
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()


def test_participants_mutation_receipt_checks_managed_graphs_agreement():
    from dataclasses import asdict

    from inferrsi.box.protocol import Command, Identity
    from inferrsi.box.repos.vllm_common.participants import Participants

    settled = Identity("inst-mg", 100, "lease-mg", 2, "act-mg")
    command = Command(
        operation="install",
        operation_id="op-mg",
        transaction_id="txn-mg",
        deadline=10.0,
        expected=settled,
        payload={},
    )
    group = Participants.__new__(Participants)

    def make_pair(graph_0: dict, graph_1: dict):
        frames = {
            f"workers/rank{rank}": {
                "role": "worker",
                "rank": rank,
                "pid": 100 + rank,
                "device": f"npu:{rank}",
                "operation_id": command.operation_id,
                "transaction_id": command.transaction_id,
                "identity": asdict(settled),
                "error": None,
            }
            for rank in (0, 1)
        }
        base_details = {
            "patch_stack": ["p1"],
            "source_hashes": {"m": "h1"},
            "bindings": {"m": {"f": {
                "code_hash": "c" * 64, "binding_id": "f", "verified_aliases": 0,
            }}},
        }
        replies = {
            "workers/rank0": {
                "code": "ok",
                "phase": "committed",
                "identity": asdict(settled),
                "details": {**base_details, "graphs": graph_0},
            },
            "workers/rank1": {
                "code": "ok",
                "phase": "committed",
                "identity": asdict(settled),
                "details": {**base_details, "graphs": graph_1},
            },
        }
        return frames, replies

    g_ok = {
        "captured_sizes": [6],
        "eager_sizes": [12],
        "managed_graphs": {
            "speculator": {"captured_sizes": [6], "eager_sizes": [12], "code_epoch": 2}
        },
    }
    frames, replies = make_pair(g_ok, g_ok)
    doc = group._mutation_receipt(command, frames, replies, "ok", settled)
    assert doc["details"]["participants"]["workers/rank0"]["graphs"]["managed_graphs"] == (
        g_ok["managed_graphs"]
    )

    # Disagreement on speculator captured/eager sizes across ranks fails closed.
    g_diff = {
        "captured_sizes": [6],
        "eager_sizes": [12],
        "managed_graphs": {
            "speculator": {"captured_sizes": [12], "eager_sizes": [6], "code_epoch": 2}
        },
    }
    frames, replies = make_pair(g_ok, g_diff)
    with pytest.raises(BoxError, match="workers disagree") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"

    # Missing managed_graphs on one rank fails closed.
    g_missing = {"captured_sizes": [6], "eager_sizes": [12]}
    frames, replies = make_pair(g_ok, g_missing)
    with pytest.raises(BoxError, match="workers disagree") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"

    # Malformed managed_graphs payload fails closed.
    g_bad = {
        "captured_sizes": [6],
        "eager_sizes": [12],
        "managed_graphs": {"speculator": {"captured_sizes": ["6"], "eager_sizes": []}},
    }
    frames, replies = make_pair(g_bad, g_bad)
    with pytest.raises(BoxError, match="invalid managed_graphs") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"


def test_recapture_and_extend_preserve_bounded_rebuild_error_details():
    from time import monotonic

    class FaultBackend(FakeCudaBackend):
        def memory(self):
            return {"allocated": 100}

        @property
        def npu(self):
            return SimpleNamespace(graph_pool_handle=lambda: object(), empty_cache=lambda: None)

    class TwoBucketManager:
        def __init__(self):
            self.pool = object()
            self.graphs = {
                FakeDescriptor("FULL", 1, 1): Captured(1),
                FakeDescriptor("FULL", 2, 2): Captured(2),
            }
            self._graphs_captured = True

        def dispatch(self, num_tokens, batch_size):
            for desc in self.graphs:
                if desc.num_tokens == num_tokens:
                    return desc
            return FakeDescriptor("NONE", num_tokens, batch_size)

        def run_fullgraph(self, desc):
            return self.graphs[desc].value

    class FaultEngine(FakeGraphEngine):
        def __init__(self):
            super().__init__(FaultBackend(), SimpleNamespace(synchronize_device=lambda: None))
            self.manager = TwoBucketManager()
            self.descriptors = frozenset(self.manager.graphs)
            self.params = SimpleNamespace(
                **{
                    name: {1: [object()], 2: [object()]}
                    for name in ("events", "workspaces", "handles", "attn_params")
                }
            )
            self.pool = self.manager.pool
            self.injected_error: Exception | None = None

        def capture(self, desc):
            if self.injected_error is not None:
                raise self.injected_error
            self.manager.graphs[desc] = Captured(10 + desc.num_tokens)
            self.manager._graphs_captured = True

    engine = FaultEngine()
    graphs = Recapture(engine)
    desc_1 = next(d for d in graphs.descriptors if d.num_tokens == 1)
    desc_2 = next(d for d in graphs.descriptors if d.num_tokens == 2)

    # 1. Arbitrary multiline RuntimeError preserves type + collapsed single-line message.
    engine.injected_error = RuntimeError(
        "NPUCachingAllocator.cpp:2208:\n  it->second->use_count > 0"
    )
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert (
        str(exc.value)
        == "graph recapture did not complete: RuntimeError: "
        "NPUCachingAllocator.cpp:2208: it->second->use_count > 0"
    )
    assert "\n" not in str(exc.value)

    # 2. Empty-message exception still preserves exception class name.
    engine.injected_error = RuntimeError("   \n\t ")
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == "graph recapture did not complete: RuntimeError"

    # 3. Oversized exception messages are truncated to a bounded single-line detail.
    engine.injected_error = RuntimeError("z" * 600)
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value).startswith("graph recapture did not complete: RuntimeError: ")
    assert str(exc.value).endswith("...")
    assert len(str(exc.value)) <= len("graph recapture did not complete: ") + 240

    # 4. Specific BoxError("rebuild_failed", reason) is preserved instead of overwritten;
    #    blank rebuild_failed falls back to the generic prefix; other BoxError codes are retained.
    engine.injected_error = BoxError(
        "rebuild_failed", "vllm_ascend.worker.v2.utils.communicator_switch must be callable"
    )
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == "vllm_ascend.worker.v2.utils.communicator_switch must be callable"

    engine.injected_error = BoxError("rebuild_failed", "   ")
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == "graph recapture did not complete"

    engine.injected_error = BoxError("unsafe_point", "worker busy")
    with pytest.raises(BoxError) as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == "graph recapture did not complete: unsafe_point: worker busy"

    # 5. BoxError("in_doubt", ...) and TimeoutError still propagate unchanged.
    engine.injected_error = BoxError("in_doubt", "graph state corrupted")
    with pytest.raises(BoxError, match="graph state corrupted") as exc:
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "in_doubt"

    engine.injected_error = TimeoutError("capture timed out")
    with pytest.raises(TimeoutError, match="capture timed out"):
        graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)

    # 6. Recapture.extend() uses the same bounded diagnostics and pass-through rules.
    engine.injected_error = None
    graphs.rebuild((desc_1,), (TARGET,), monotonic() + 5)

    engine.injected_error = RuntimeError("CUDA out of memory\nduring extend")
    with pytest.raises(BoxError) as exc:
        graphs.extend((desc_2,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == (
        "graph extend did not complete: RuntimeError: CUDA out of memory during extend"
    )

    engine.injected_error = BoxError("rebuild_failed", "extend capture did not publish descriptor")
    with pytest.raises(BoxError) as exc:
        graphs.extend((desc_2,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "rebuild_failed"
    assert str(exc.value) == "extend capture did not publish descriptor"

    engine.injected_error = TimeoutError("extend timed out")
    with pytest.raises(TimeoutError, match="extend timed out"):
        graphs.extend((desc_2,), (TARGET,), monotonic() + 5)

    engine.injected_error = BoxError("in_doubt", "extend corrupted state")
    with pytest.raises(BoxError, match="extend corrupted state") as exc:
        graphs.extend((desc_2,), (TARGET,), monotonic() + 5)
    assert exc.value.code == "in_doubt"


def test_stacked_graph_recapture_and_uninstall_stamp_all_active_managed_targets(
    tmp_path, monkeypatch
):
    import importlib
    import sys
    from time import monotonic

    mod_a = "box_stacked_graph_mod_a"
    mod_b = "box_stacked_graph_mod_b"
    src_a = "def step_a(value):\n    return value + 1\n"
    src_b = "def step_b(value):\n    return value + 10\n"
    (tmp_path / f"{mod_a}.py").write_text(src_a, encoding="utf-8")
    (tmp_path / f"{mod_b}.py").write_text(src_b, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    m_a = importlib.import_module(mod_a)
    m_b = importlib.import_module(mod_b)
    target_a = f"{mod_a}:step_a"
    target_b = f"{mod_b}:step_b"

    try:
        class DualModGraphEngine(FakeGraphEngine):
            def capture(self, desc):
                # Simulate model forward calling both stacked modules during stream capture.
                val = m_a.step_a(desc.num_tokens) + m_b.step_b(desc.num_tokens)
                self.manager.graphs[desc] = Captured(val)
                self.manager._graphs_captured = True

        worker = SimpleNamespace(
            rank=0,
            device=SimpleNamespace(type="cuda", index=0),
            model_runner=SimpleNamespace(execute_model_state=None),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
            synchronize_device=lambda: None,
        )
        backend = FakeCudaBackend()
        engine = DualModGraphEngine(backend, worker)
        graphs = Recapture(engine)
        identity = Identity("inst-stacked", "lease-0", "workers/rank0", 0, "act-0")
        config = VllmConfig(
            model="fixture",
            allowed_modules=None,
            allowed_targets=None,
            auto_bind_modules=True,
            module_prefixes=(mod_a, mod_b),
            source_roots={mod_a: str(tmp_path), mod_b: str(tmp_path)},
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

        def cmd(op, op_id, payload, expected):
            return Command(op, op_id, f"tx-{op_id}", monotonic() + 5, expected, payload)

        # 1. Install p1 on mod_a with release_old=True -> stamps target_a.
        p1 = {
            **PatchSpec(
                patch_id="p1",
                module=mod_a,
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(src_a),
                targets=(),
                source=src_a.replace("+ 1", "+ 2"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        c1 = cmd("install", "op-1", p1, identity)
        assert "authorized" in service.prepare(c1, grouped=True)
        r1 = decode(service.group_commit(c1, False))
        assert r1["code"] == "ok"
        assert service.group_finalize(c1) is True
        assert r1["details"]["graphs"]["recorded_capture_calls"][target_a] == 1
        id1 = Identity.parse(r1["identity"])

        # 2. Stack p2 on mod_b with release_old=True -> MUST stamp BOTH target_a and target_b!
        p2 = {
            **PatchSpec(
                patch_id="p2",
                module=mod_b,
                instance_id=id1.instance_id,
                generation=id1.generation,
                base_hash=source_hash(src_b),
                targets=(),
                source=src_b.replace("+ 10", "+ 20"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        c2 = cmd("install", "op-2", p2, id1)
        assert "authorized" in service.prepare(c2, grouped=True)
        r2 = decode(service.group_commit(c2, False))
        assert r2["code"] == "ok"
        assert service.group_finalize(c2) is True
        assert r2["details"]["graphs"]["recorded_capture_calls"][target_a] == 1
        assert r2["details"]["graphs"]["recorded_capture_calls"][target_b] == 1
        desc1 = next(iter(engine.graphs))
        w2 = WitnessWindow((target_a, target_b), track_graphs=True)
        assert engine.manager.run_fullgraph(desc1) == 24
        obs2 = w2.finish()[1]
        assert obs2[target_a]["replay_calls"] == 1
        assert obs2[target_b]["replay_calls"] == 1
        id2 = Identity.parse(r2["identity"])

        # 3. Uninstall p2 with recapture -> MUST keep stamping still-active target_a!
        c3 = cmd(
            "uninstall",
            "op-3",
            {"patch_id": "p2", "rebuild": ["recapture"], "sizes": [1]},
            id2,
        )
        assert "authorized" in service.prepare(c3, grouped=True)
        r3 = decode(service.group_commit(c3, False))
        assert r3["code"] == "ok"
        assert service.group_finalize(c3) is True
        assert r3["details"]["graphs"]["recorded_capture_calls"][target_a] == 1
        assert r3["details"]["graphs"]["recorded_capture_calls"][target_b] == 0
        w3 = WitnessWindow((target_a,), track_graphs=True)
        assert engine.manager.run_fullgraph(desc1) == 14
        obs3 = w3.finish()[1]
        assert obs3[target_a]["replay_calls"] == 1
    finally:
        sys.modules.pop(mod_a, None)
        sys.modules.pop(mod_b, None)
        importlib.invalidate_caches()


def test_auto_bind_native_jit_graph_recapture_and_instrumentation_toggle(tmp_path, monkeypatch):
    import importlib
    import json
    import sys
    from pathlib import Path
    from time import monotonic

    from inferrsi.box.repos.vllm_common.worker_base import WorkerExtension

    monkeypatch.syspath_prepend(str(Path(__file__).parent))
    mod_name = "box_auto_bind_jit_graph_mod"
    src = (
        "from fake_jit import FakeJit\n\n"
        "@FakeJit\n"
        "def render_kernel(value):\n"
        "    return value + 1\n"
    )
    (tmp_path / f"{mod_name}.py").write_text(src, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = importlib.import_module(mod_name)
    target = f"{mod_name}:render_kernel"

    try:
        def user_hook(*_):
            pass

        def rogue_hook(*_):
            pass

        mod.render_kernel.pre_run_hooks.append(user_hook)
        assert mod.render_kernel.run(1) == 2
        old_cache = mod.render_kernel.device_caches

        class JitGraphEngine(FakeGraphEngine):
            def capture(self, desc):
                val = mod.render_kernel.run(desc.num_tokens)
                self.manager.graphs[desc] = Captured(val)
                self.manager._graphs_captured = True

        worker = SimpleNamespace(
            rank=0,
            device=SimpleNamespace(type="cuda", index=0),
            model_runner=SimpleNamespace(execute_model_state=None),
            vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
            synchronize_device=lambda: None,
        )
        backend = FakeCudaBackend()
        engine = JitGraphEngine(backend, worker)
        graphs = Recapture(engine)
        identity = Identity("inst-auto-jit-graph", "lease-0", "workers/rank0", 0, "act-0")
        class RuntimeGraphConfig(VllmConfig):
            runtime_graph_binding = True

        config = RuntimeGraphConfig(
            model="fixture",
            allowed_modules=None,
            allowed_targets=None,
            auto_bind_modules=True,
            module_prefixes=(mod_name,),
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
        ext = WorkerExtension()
        ext.rank = 0
        ext.box_service = service

        def cmd(op, op_id, payload, expected):
            return Command(op, op_id, f"tx-{op_id}", monotonic() + 5, expected, payload)

        p1 = {
            **PatchSpec(
                patch_id="jit-p1",
                module=mod_name,
                instance_id=identity.instance_id,
                generation=identity.generation,
                base_hash=source_hash(src),
                targets=(),
                source=src.replace("value + 1", "value + 9"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        c1 = cmd("install", "op-1", p1, identity)
        assert "authorized" in service.prepare(c1, grouped=True)
        r1 = decode(service.group_commit(c1, False))
        assert r1["code"] == "ok", r1
        assert service.group_finalize(c1) is True
        assert r1["details"]["runtime_targets"] == {mod_name: ["render_kernel"]}
        assert r1["details"]["graphs"]["recorded_capture_calls"][target] == 1
        assert r1["details"]["graphs"]["triton"][target]["triton_launches"] == 1
        assert r1["details"]["graphs"]["triton"][target]["compiled_cache_entries"] == 1
        id1 = Identity.parse(r1["identity"])

        desc1 = next(iter(engine.graphs))
        w1 = WitnessWindow((target,), track_graphs=True)
        assert engine.manager.run_fullgraph(desc1) == 10
        assert w1.finish()[1][target]["replay_calls"] == 1

        saved_hooks = list(mod.render_kernel.pre_run_hooks)
        mod.render_kernel.pre_run_hooks = [
            rogue_hook if hook is user_hook else hook for hook in saved_hooks
        ]
        with pytest.raises(BoxError) as tampered:
            ext.box_set_instrumentation_json(
                json.dumps({"identity": r1["identity"], "enabled": False})
            )
        assert tampered.value.code == "binding_mismatch"
        mod.render_kernel.pre_run_hooks = saved_hooks

        off = ext.box_set_instrumentation_json(
            json.dumps({"identity": r1["identity"], "enabled": False})
        )
        assert off["enabled"] is False
        assert mod.render_kernel.pre_run_hooks == [user_hook]
        assert engine.manager.run_fullgraph(desc1) == 10

        on = ext.box_set_instrumentation_json(
            json.dumps({"identity": r1["identity"], "enabled": True})
        )
        assert on["enabled"] is True
        assert len(mod.render_kernel.pre_run_hooks) == 2
        assert mod.render_kernel.pre_run_hooks[0] is user_hook

        c2 = cmd(
            "uninstall",
            "op-2",
            {"patch_id": "jit-p1", "rebuild": ["recapture"], "sizes": [1]},
            id1,
        )
        assert "authorized" in service.prepare(c2, grouped=True)
        r2 = decode(service.group_commit(c2, False))
        assert r2["code"] == "ok", r2
        assert service.group_finalize(c2) is True
        assert mod.render_kernel.device_caches is old_cache
        assert mod.render_kernel.pre_run_hooks == [user_hook]
        assert engine.manager.run_fullgraph(next(iter(engine.graphs))) == 2
    finally:
        sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()

