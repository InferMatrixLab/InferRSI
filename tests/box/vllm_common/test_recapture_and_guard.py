"""Graph identity, selective replay, and multi-rank rollback contracts."""

import weakref
from types import SimpleNamespace

import pytest
from native_fixture import Captured, FakeCudaBackend, FakeDescriptor, FakeGraphEngine
from test_native_serve import MODULE, TARGET, _assert_ok, _launch, _patch, _status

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
        assert g2["pool_reused"] is False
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
        assert g_undo["pool_reused"] is False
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
        assert r_undo_recap["details"]["graphs"]["pool_reused"] is False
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
            assert g["pool_reused"] is False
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
            assert g["pool_reused"] is False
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
            assert g["pool_reused"] is False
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


def test_vllm_config_reuse_graph_pool_round_trip_and_strict_bool():
    from inferrsi.box.repos.vllm_ascend.config import VllmAscendConfig

    default_cfg = VllmConfig(model="fixture")
    assert default_cfg.reuse_graph_pool is False
    assert default_cfg.to_dict()["reuse_graph_pool"] is False
    assert VllmConfig.from_dict(default_cfg.to_dict()) == default_cfg

    ascend_default = VllmAscendConfig(model="fixture")
    assert ascend_default.reuse_graph_pool is False
    assert ascend_default.to_dict()["reuse_graph_pool"] is False

    # Existing positional argument order (including env) remains intact on VllmConfig & subclass.
    pos_base = VllmConfig("fixture", {}, {}, None, {"MY_ENV": "1"})
    assert pos_base.env == {"MY_ENV": "1"}
    assert pos_base.reuse_graph_pool is False
    pos_ascend = VllmAscendConfig("fixture", {}, {}, None, {"MY_ENV": "1"})
    assert pos_ascend.env == {"MY_ENV": "1"}
    assert pos_ascend.reuse_graph_pool is False
    pos_opt_in = VllmAscendConfig("fixture", {}, {}, None, {"MY_ENV": "1"}, reuse_graph_pool=True)
    assert pos_opt_in.env == {"MY_ENV": "1"}
    assert pos_opt_in.reuse_graph_pool is True

    opt_in = VllmConfig(model="fixture", reuse_graph_pool=True)
    assert opt_in.reuse_graph_pool is True
    assert opt_in.to_dict()["reuse_graph_pool"] is True
    assert VllmConfig.from_dict(opt_in.to_dict()) == opt_in

    # Missing key in legacy serialized config defaults to False.
    legacy = default_cfg.to_dict()
    legacy.pop("reuse_graph_pool")
    assert VllmConfig.from_dict(legacy).reuse_graph_pool is False

    for bad in (1, 0, "true", None):
        with pytest.raises(ValueError, match="reuse_graph_pool must be a bool"):
            VllmConfig(model="fixture", reuse_graph_pool=bad)
        with pytest.raises(BoxError, match="reuse_graph_pool must be a bool") as exc:
            VllmConfig.from_dict({**default_cfg.to_dict(), "reuse_graph_pool": bad})
        assert exc.value.code == "invalid_request"


def test_opt_in_reuse_graph_pool_install_teardown_uninstall_and_rollback(tmp_path, monkeypatch):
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
    mod_default = "box_reuse_pool_default_target"
    mod_optin = "box_reuse_pool_optin_target"
    for name in (mod_default, mod_optin):
        (tmp_path / f"{name}.py").write_text(base_source, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in (mod_default, mod_optin):
        importlib.import_module(name)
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

            def teardown(self, extra_graphs, sizes, *, keep_pool: bool = False):
                info = super().teardown(extra_graphs, sizes, keep_pool=keep_pool)
                self.verify()
                self.post_teardown_checks.append(
                    {
                        "keep_pool": keep_pool,
                        "same_alias": self.pool is self.manager.pool,
                        "pool_token": self.pool.token if self.pool is not None else None,
                        "last_pool_reused": self.last_pool_reused,
                    }
                )
                return info

        def build_service(mod_name: str, reuse_graph_pool: bool):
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
                reuse_graph_pool=reuse_graph_pool,
            )
            engine = PoolTrackingEngine(backend, worker, cfg)
            graphs = Recapture(engine)
            identity = Identity(
                f"inst-rp-{int(reuse_graph_pool)}", "lease-0", "workers/rank0", 0, "act-0"
            )
            service = WorkerService(
                worker,
                backend,
                cfg,
                identity,
                native_http=True,
                graphs=graphs,
                prefix_cache_enabled=False,
            )
            return service, engine, graphs, identity

        def run_op(service, op, op_id, payload, expected):
            cmd = Command(op, op_id, f"txn-{op_id}", monotonic() + 5, expected, payload)
            assert "authorized" in service.prepare(cmd, grouped=True)
            reply = decode(service.group_commit(cmd, False))
            assert reply["code"] == "ok", reply
            assert service.group_finalize(cmd) is True
            return reply, Identity.parse(reply["identity"])

        # 1. Default reuse_graph_pool=False keeps #870 fresh-pool behavior on both paths.
        default_svc, default_eng, default_graphs, default_id = build_service(mod_default, False)
        init_default_token = default_eng.pool.token
        p_def = {
            **PatchSpec(
                patch_id="def-1",
                module=mod_default,
                instance_id=default_id.instance_id,
                generation=default_id.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 2"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        r_def, default_id = run_op(default_svc, "install", "def-1", p_def, default_id)
        assert r_def["details"]["graphs"]["pool_reused"] is False
        assert default_graphs.describe()["pool_reused"] is False
        assert default_eng.pool.token != init_default_token
        r_def_undo, _ = run_op(
            default_svc, "uninstall", "def-u1", {"patch_id": "def-1"}, default_id
        )
        assert r_def_undo["details"]["graphs"]["pool_reused"] is False
        assert default_eng.pool.token == init_default_token

        # 2. Opt-in reuse_graph_pool=True on install release_old=False (never calls teardown).
        svc, eng, graphs, ident = build_service(mod_optin, True)
        mod_name = mod_optin
        initial_pool = eng.pool
        initial_token = initial_pool.token
        alloc_before = len(allocations)
        p1_src = base_source.replace("+ 1", "+ 3")
        p1_payload = {
            **PatchSpec(
                patch_id="rp-1",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=p1_src,
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
        }
        r1, ident = run_op(svc, "install", "rp-1", p1_payload, ident)
        assert len(allocations) == alloc_before
        assert eng.pool is initial_pool and eng.manager.pool is initial_pool
        assert eng.post_teardown_checks == []
        assert r1["details"]["graphs"]["pool_reused"] is True
        assert graphs.describe()["pool_reused"] is True

        # Non-released uninstall restores baseline graphs, remains replayable, resets pool_reused.
        r1_undo, ident = run_op(svc, "uninstall", "rp-u1", {"patch_id": "rp-1"}, ident)
        assert r1_undo["details"]["graphs"]["pool_reused"] is False
        assert graphs.describe()["pool_reused"] is False
        assert eng.pool is initial_pool and eng.manager.pool is initial_pool
        desc_1 = next(d for d in eng.descriptors if d.num_tokens == 1)
        assert eng.manager.run_fullgraph(desc_1) == 1

        # 3. Opt-in reuse_graph_pool=True on install release_old=True:
        #    teardown(keep_pool=True) keeps BOTH aliases intact and passes verify() before start().
        p2_src = base_source.replace("+ 1", "+ 4")
        p2_payload = {
            **PatchSpec(
                patch_id="rp-2",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=p2_src,
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        r2, ident = run_op(svc, "install", "rp-2", p2_payload, ident)
        assert len(allocations) == alloc_before
        assert eng.post_teardown_checks == [
            {
                "keep_pool": True,
                "same_alias": True,
                "pool_token": initial_token,
                "last_pool_reused": False,
            }
        ]
        assert eng.pool is initial_pool and eng.manager.pool is initial_pool
        assert r2["details"]["graphs"]["release_old"] is True
        assert r2["details"]["graphs"]["pool_reused"] is True
        assert graphs.describe()["pool_reused"] is True
        eng.post_teardown_checks.clear()

        # 4. Eager uninstall NEVER keeps pool even with reuse_graph_pool=True.
        r2_undo, ident = run_op(svc, "uninstall", "rp-u2", {"patch_id": "rp-2"}, ident)
        assert eng.post_teardown_checks == [
            {
                "keep_pool": False,
                "same_alias": True,
                "pool_token": None,
                "last_pool_reused": False,
            }
        ]
        assert eng.pool is None and eng.manager.pool is None
        assert r2_undo["details"]["graphs"]["graphs_released"] is True
        assert r2_undo["details"]["graphs"]["pool_reused"] is False
        assert graphs.describe()["pool_reused"] is False
        eng.post_teardown_checks.clear()

        # 5. Next install when self.pool is None allocates once and reports pool_reused=False.
        p3_src = base_source.replace("+ 1", "+ 5")
        p3_payload = {
            **PatchSpec(
                patch_id="rp-3",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=p3_src,
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        r3, ident = run_op(svc, "install", "rp-3", p3_payload, ident)
        assert len(allocations) == alloc_before + 1
        assert eng.pool is not None and eng.pool is eng.manager.pool
        p3_pool_token = eng.pool.token
        p3_pool_ref = weakref.ref(eng.pool)
        assert p3_pool_token != initial_token
        assert r3["details"]["graphs"]["pool_reused"] is False
        assert graphs.describe()["pool_reused"] is False
        eng.post_teardown_checks.clear()

        # 6. Explicit uninstall(rebuild=["recapture"]) NEVER keeps or reuses pool (strict #870).
        r3_undo, ident = run_op(
            svc,
            "uninstall",
            "rp-u3",
            {"patch_id": "rp-3", "rebuild": ["recapture"], "sizes": [1]},
            ident,
        )
        assert eng.post_teardown_checks == [
            {
                "keep_pool": False,
                "same_alias": True,
                "pool_token": None,
                "last_pool_reused": False,
            }
        ]
        assert p3_pool_ref() is None
        assert eng.pool is not None and eng.pool is eng.manager.pool
        assert eng.pool.token not in {initial_token, p3_pool_token}
        assert r3_undo["details"]["graphs"]["pool_reused"] is False
        assert graphs.describe()["pool_reused"] is False
        eng.post_teardown_checks.clear()

        # 7. Eager group_rollback NEVER keeps pool even with reuse_graph_pool=True.
        p4_payload = {
            **PatchSpec(
                patch_id="rp-4",
                module=mod_name,
                instance_id=ident.instance_id,
                generation=ident.generation,
                base_hash=source_hash(base_source),
                targets=("step",),
                source=base_source.replace("+ 1", "+ 6"),
            ).payload(),
            "rebuild": ["recapture"],
            "sizes": [1],
            "release_old": True,
        }
        cmd4 = Command("install", "rp-4", "txn-rp-4", monotonic() + 5, ident, p4_payload)
        assert "authorized" in svc.prepare(cmd4, grouped=True)
        eng.failure = RuntimeError("injected capture failure")
        try:
            with pytest.raises(BoxError) as exc:
                svc.group_commit(cmd4, False)
            assert exc.value.code == "rebuild_failed"
        finally:
            eng.failure = None
        rb4 = decode(svc.group_rollback(cmd4))
        assert rb4["code"] == "rolled_back"
        assert eng.pool is None and eng.manager.pool is None
        assert rb4["details"]["graphs"]["graphs_released"] is True
        assert rb4["details"]["graphs"]["pool_reused"] is False
        assert graphs.describe()["pool_reused"] is False
    finally:
        for name in (mod_default, mod_optin):
            sys.modules.pop(name, None)
        importlib.invalidate_caches()


def test_opt_in_reuse_graph_pool_multi_rank_and_cross_rank_divergence_fails_closed(tmp_path):
    lab, box = _launch(tmp_path, "Cuda", ranks=4, graphs=True, reuse_graph_pool=True)
    try:
        def make_patch(patch_id: str, old_expr: str, new_expr: str) -> PatchSpec:
            observed = _assert_ok(box.source(MODULE))
            old = observed["source"]
            new = old.replace(old_expr, new_expr)
            assert old != new
            return PatchSpec(
                patch_id=patch_id,
                module=MODULE,
                instance_id=box.identity.instance_id,
                generation=box.identity.generation,
                base_hash=observed["source_hash"],
                targets=("render_token",),
                source=new,
            )

        # 1. Install release_old=False -> all 4 ranks reuse pool and report pool_reused=True.
        r1 = _assert_ok(box.install(_patch(box, "mr-rp-1"), rebuild=["recapture"], sizes=[1]))
        assert r1["graphs"]["pool_reused"] is True
        for rank in range(4):
            assert r1["participants"][f"workers/rank{rank}"]["graphs"]["pool_reused"] is True
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [6, 7]

        # Undo restores baseline cleanly with pool_reused=False and baseline replays.
        u1 = _assert_ok(box.uninstall("mr-rp-1"))
        assert u1["graphs"]["pool_reused"] is False
        for rank in range(4):
            assert u1["participants"][f"workers/rank{rank}"]["graphs"]["pool_reused"] is False
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]

        # 2. Install release_old=True -> all 4 ranks keep pool through teardown and reuse it.
        r2 = _assert_ok(
            box.install(_patch(box, "mr-rp-2"), rebuild=["recapture"], sizes=[1], release_old=True)
        )
        assert r2["graphs"]["release_old"] is True
        assert r2["graphs"]["pool_reused"] is True
        for rank in range(4):
            assert r2["participants"][f"workers/rank{rank}"]["graphs"]["pool_reused"] is True

        # Eager uninstall clears pool across all ranks -> next install allocates once (False),
        # then subsequent install reuses that new pool (True), and explicit uninstall-recapture
        # allocates fresh pool (False).
        u2 = _assert_ok(box.uninstall("mr-rp-2"))
        assert u2["graphs"]["graphs_released"] is True
        assert u2["graphs"]["pool_reused"] is False

        r3 = _assert_ok(
            box.install(_patch(box, "mr-rp-3"), rebuild=["recapture"], sizes=[1], release_old=True)
        )
        assert r3["graphs"]["pool_reused"] is False

        r4 = _assert_ok(
            box.install(
                make_patch("mr-rp-4", "return value + 6", "return value + 9"),
                rebuild=["recapture"],
                sizes=[1],
                release_old=True,
            )
        )
        assert r4["graphs"]["pool_reused"] is True

        u4 = _assert_ok(box.uninstall("mr-rp-3", rebuild=["recapture"], sizes=[1]))
        assert u4["graphs"]["pool_reused"] is False
        for rank in range(4):
            assert u4["participants"][f"workers/rank{rank}"]["graphs"]["pool_reused"] is False

        # 3. Cross-rank pool_reused divergence (rank 2 allocates fresh pool while ranks 0/1/3 reuse)
        #    MUST fail closed into in_doubt and isolate Box until respawn.
        diverged = box.install(
            _patch(box, "pool-reuse-mismatch"), rebuild=["recapture"], sizes=[1]
        )
        assert diverged["code"] == "in_doubt", diverged
        assert box.isolated
        assert _status(lab, "/tokenize", {"prompt": "closed"}) == 503
        assert _assert_ok(box.reset("respawn"))["old_domain_empty"]
        assert _generate(box, "graph-narrow")["output"]["token_ids"] == [1, 2]
    finally:
        assert box.close()
        assert lab.cleanup_proof["domain_empty"]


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

        def start(self, descriptors, sizes, *, allow_pool_reuse: bool = False):
            self.start_calls += 1
            super().start(descriptors, sizes, allow_pool_reuse=allow_pool_reuse)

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
            "bindings": {"m": {"f": {"code_hash": "c1", "kind": "function"}}},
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
        "pool_reused": False,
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
        "pool_reused": False,
        "managed_graphs": {
            "speculator": {"captured_sizes": [12], "eager_sizes": [6], "code_epoch": 2}
        },
    }
    frames, replies = make_pair(g_ok, g_diff)
    with pytest.raises(BoxError, match="workers disagree") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"

    # Missing managed_graphs on one rank fails closed.
    g_missing = {"captured_sizes": [6], "eager_sizes": [12], "pool_reused": False}
    frames, replies = make_pair(g_ok, g_missing)
    with pytest.raises(BoxError, match="workers disagree") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"

    # Malformed managed_graphs payload fails closed.
    g_bad = {
        "captured_sizes": [6],
        "eager_sizes": [12],
        "pool_reused": False,
        "managed_graphs": {"speculator": {"captured_sizes": ["6"], "eager_sizes": []}},
    }
    frames, replies = make_pair(g_bad, g_bad)
    with pytest.raises(BoxError, match="invalid managed_graphs") as exc:
        group._mutation_receipt(command, frames, replies, "ok", settled)
    assert exc.value.code == "in_doubt"
